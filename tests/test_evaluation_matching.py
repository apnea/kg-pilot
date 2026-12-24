"""The matching rules, on mentions built by hand.

Each test states the rule it checks. The rules themselves are fixed in
``kgp.evaluation.matching`` and were written before any result existed.
"""

from __future__ import annotations

import kgp_contract as c
import pytest

from kgp.evaluation import matching
from kgp.evaluation.matching import Mention, Relation


def m(text: str, kind: str = "", key: str | None = None) -> Mention:
    return Mention(text, key if key is not None else c.normalize(text), kind)


def r(subject: Mention, predicate: str, obj: Mention) -> Relation:
    return Relation(subject, predicate, obj)


# ------------------------------------------------------------- entities


def test_entity_strict_needs_the_same_key_and_the_same_type():
    gold = m("Permutation Entropy", "Concept", "permutation entropy")
    assert (
        matching.entity_pair(gold, m("permutation entropy", "Concept", "permutation entropy"), True)
        == 1.0
    )
    assert (
        matching.entity_pair(gold, m("permutation entropy", "Method", "permutation entropy"), True)
        is None
    )
    assert matching.entity_pair(gold, m("sample entropy", "Concept"), True) is None


def test_entity_strict_survives_an_alias_because_both_sides_use_the_same_key():
    aliases = c.AliasTable({"pe": "permutation entropy"})
    gold = matching.mention("PE", "Concept", aliases)
    system = matching.mention("Permutation Entropy", "Concept", aliases)
    assert gold.key == system.key == "permutation entropy"
    overlap = matching.entity_pair(gold, system, True)
    assert overlap is not None  # same key, same type; the texts share no token
    assert overlap == 0.0


def test_entity_lenient_ignores_the_type():
    gold = m("permutation entropy", "Concept")
    assert matching.entity_pair(gold, m("permutation entropy", "Dataset"), False) == 1.0
    assert matching.entity_pair(gold, m("permutation entropy", ""), False) == 1.0


def test_entity_lenient_accepts_half_the_tokens_in_common():
    gold = m("weighted permutation entropy")
    short = m("permutation entropy")  # 2 shared of 3 distinct tokens
    assert c.token_jaccard(gold.text, short.text) == pytest.approx(2 / 3)
    assert matching.entity_pair(gold, short, False) == pytest.approx(2 / 3)
    assert matching.entity_pair(gold, short, True) is None  # different keys
    other = m("sample entropy")  # 1 shared of 3: below the bar
    assert matching.entity_pair(gold, other, False) is None


def test_lenient_threshold_is_exactly_one_half():
    gold = m("weighted pe")  # tokens {weighted, pe}
    half = m("pe")  # 1 shared of 2 distinct tokens
    assert matching.entity_pair(gold, half, False) == 0.5
    below = m("weighted pe extra")  # 2 shared of 3
    assert matching.entity_pair(m("pe"), below, False) is None


# ------------------------------------------------------------ relations


def test_relation_strict_needs_strict_endpoints_and_the_same_predicate():
    gold = r(m("permutation entropy", "Concept"), "evaluated-on", m("sunspot dataset", "Dataset"))
    same = r(
        m("Permutation Entropy", "Concept", "permutation entropy"),
        "evaluated-on",
        m("sunspot dataset", "Dataset"),
    )
    assert matching.relation_pair(gold, same, True) == 1.0
    other_label = r(gold.subject, "applied-to", gold.object)
    assert matching.relation_pair(gold, other_label, True) is None
    typed = r(gold.subject, "evaluated-on", m("sunspot dataset", "Concept"))
    assert matching.relation_pair(gold, typed, True) is None
    assert matching.relation_pair(gold, typed, False) == 1.0  # lenient: any predicate, any type
    assert matching.relation_pair(gold, other_label, False) == 1.0


def test_relation_lenient_needs_both_endpoints_lenient():
    gold = r(m("weighted permutation entropy"), "evaluated-on", m("sunspot dataset"))
    subject_only = r(m("permutation entropy"), "evaluated-on", m("lorenz dataset"))
    assert matching.relation_pair(gold, subject_only, False) is None
    object_short = r(m("unrelated thing"), "used-for", m("sunspot"))  # 1 of 2 tokens: at the bar
    assert matching.relation_pair(gold, object_short, False) is None
    both = r(m("permutation entropy"), "used-for", m("sunspot"))  # 2 of 3, and 1 of 2
    overlap = matching.relation_pair(gold, both, False)
    assert overlap == pytest.approx((2 / 3 + 1 / 2) / 2)  # the mean of the two overlaps
    assert matching.relation_pair(gold, both, True) is None  # another predicate


# ------------------------------------------------------- one to one


def test_a_tie_goes_to_the_earlier_gold_mention():
    gold = [m("permutation entropy"), m("sample entropy")]
    one = [m("entropy")]  # half the tokens of each: a tie
    assert matching.match_entities(gold, one, False) == [(0, 0)]
    two = [m("entropy"), m("sample")]  # the tie is broken, then the rest is matched
    assert matching.match_entities(gold, two, False) == [(0, 0), (1, 1)]


def test_a_system_row_matches_at_most_one_gold_row_and_vice_versa():
    two_gold = [m("weighted permutation entropy"), m("permutation entropy")]
    one_system = [m("permutation entropy")]  # fits both, leniently and strictly
    assert matching.match_entities(two_gold, one_system, False) == [(1, 0)]
    one_gold = [m("permutation entropy", "Concept")]
    two_system = [m("Permutation Entropy", "Concept"), m("permutation entropy!", "Concept")]
    assert matching.match_entities(one_gold, two_system, False) == [(0, 0)]


def test_highest_overlap_is_taken_first():
    gold = [m("weighted permutation entropy"), m("permutation entropy")]
    # "permutation entropy" fits both; it is the second gold mention's exact text
    system = [m("permutation entropy")]
    assert matching.match_entities(gold, system, False) == [(1, 0)]


def test_relations_match_one_to_one_too():
    gold = [
        r(m("svm"), "compared-with", m("lstm")),
        r(m("svm"), "compared-with", m("arima")),
    ]
    system = [r(m("SVM"), "compared-with", m("LSTM"))]
    assert matching.match_relations(gold, system, False) == [(0, 0)]


# ----------------------------------------------------------- collapse


def test_the_same_strict_identity_counts_once_inside_a_sentence():
    first = matching.mention("PE", "Concept", c.AliasTable())
    twice = [first, m("PE", "Concept"), m("PE", "Method"), m("pe", "Concept")]
    assert matching.collapse(twice) == [first, m("PE", "Method")]
    relations = [
        r(m("svm"), "compared-with", m("lstm")),
        r(m("svm"), "compared-with", m("lstm")),
        r(m("svm"), "compared-with", m("arima")),
    ]
    assert len(matching.collapse(relations)) == 2


# ------------------------------------------------------- gold spans


def test_a_unique_occurrence_is_located():
    sentence = "Permutation entropy depends on the delay."
    span = matching.locate(sentence, "delay")
    assert (span.start, span.end, span.occurrences) == (
        sentence.index("delay"),
        sentence.index("delay") + 5,
        1,
    )
    assert sentence[span.start : span.end] == "delay"


def test_several_occurrences_count_and_the_first_is_used():
    sentence = "PE is fast, and weighted PE is robust."
    span = matching.locate(sentence, "PE")
    assert span.occurrences == 2 and (span.start, span.end) == (0, 2)
    assert matching.locate("aaa", "aa").occurrences == 2  # overlapping ones count too


def test_a_text_that_is_not_in_the_sentence_is_not_located():
    span = matching.locate("PE is fast.", "sample entropy")
    assert (span.start, span.end, span.occurrences) == (0, 0, 0)
    assert matching.locate(None, "PE").occurrences == 0
    found = matching.mention("sample entropy", "Concept", c.AliasTable(), "PE is fast.")
    assert found.occurrences == 0 and found.start is None and found.end is None


def test_mention_strips_and_keys_through_the_alias_table():
    aliases = c.AliasTable({"sampen": "sample entropy"})
    got = matching.mention("  SampEn ", " Concept ", aliases, "We use SampEn here.")
    assert got.text == "SampEn" and got.type == "Concept"
    assert got.key == "sample entropy"
    assert (got.start, got.end) == (7, 13)
    bare = matching.mention("SampEn", "Concept", aliases)  # no sentence: no span
    assert (bare.start, bare.end, bare.occurrences) == (None, None, 1)
