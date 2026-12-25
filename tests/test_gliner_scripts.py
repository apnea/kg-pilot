"""Host tests for stacks/gliner/: what needs no model stack.

Covered here: span trimming, the antecedent rule, upstream matching, and the
rows that fake model output is turned into, checked with the contract validator.
The models themselves run inside kgp/gliner; see stacks/gliner/README.md.
"""

import importlib.util
import math
import os
import sys

import kgp_contract as c
import pytest

HERE = os.path.dirname(__file__)
STACK = os.path.join(os.path.dirname(HERE), "stacks", "gliner")
FIXTURES = os.path.join(os.path.dirname(HERE), "contract", "tests", "fixtures")


def load(name: str, filename: str, **needs):
    """Import a module of stacks/gliner by path, under a private name.

    A job script imports its siblings as top-level modules (``common``,
    ``gliner_io``) because it runs with ``/work`` as its script directory.
    Those names are lent from ``needs`` only while the module loads, so nothing
    generic stays in ``sys.modules`` for the rest of the test session.
    """
    for key, module in needs.items():
        sys.modules[key] = module
    try:
        spec = importlib.util.spec_from_file_location(name, os.path.join(STACK, filename))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for key in needs:
            sys.modules.pop(key, None)
    return module


@pytest.fixture(scope="module")
def common():
    return load("kgp_gliner_common", "common.py")


@pytest.fixture(scope="module")
def io(common):
    return load("kgp_gliner_io", "gliner_io.py", common=common)


@pytest.fixture(scope="module")
def ner(common, io):
    return load("kgp_gliner_ner", "ner.py", common=common, gliner_io=io)


@pytest.fixture(scope="module")
def rel(common, io):
    return load("kgp_gliner_rel", "rel.py", common=common, gliner_io=io)


@pytest.fixture(scope="module")
def coref(common):
    return load("kgp_gliner_coref", "coref.py", common=common)


@pytest.fixture(scope="module")
def doc():
    return c.load_sentences(os.path.join(FIXTURES, "standin_00.sentences.json"))


@pytest.fixture(scope="module")
def schema():
    return c.load_schema(os.path.join(FIXTURES, "schema_min.json"))


@pytest.fixture(scope="module")
def text(doc):
    return c.sentence_index(doc)


S2, S3, S5, S6, S7, S8 = (f"standin_00-S{n:04d}" for n in (2, 3, 5, 6, 7, 8))


# ------------------------------------------------------------------ helpers


def test_in_scope_sentences_are_the_contract_rule(common, doc):
    assert [s["sent_id"] for s in common.in_scope_sentences(doc)] == c.scope_ids(doc)


@pytest.mark.parametrize(
    "given,expected",
    [
        ("permutation entropy", "permutation entropy"),  # nothing to do
        ('"permutation entropy,"', "permutation entropy"),  # quote and comma
        ("(permutation entropy).", "permutation entropy"),  # wrapping pair, full stop
        ("(BIC", "BIC"),  # opener never closed inside the span
        ("BIC)", "BIC"),  # closer opened outside the span
        ("(a) and (b)", "(a) and (b)"),  # both pairs matched inside: kept whole
        ("support vector- ", "support vector"),  # dangling hyphen and space
        ("et al.", "et al"),  # a full stop at the edge goes
        ("0.5", "0.5"),
        ("...", None),  # nothing but punctuation
    ],
)
def test_trim_span(common, given, expected):
    start = len("Prefix word ")  # the span sits in the middle of a longer sentence
    sentence = "Prefix word " + given + " and the rest."
    end = start + len(given)
    span = common.trim_span(sentence, start, end)
    assert (sentence[span[0] : span[1]] if span else None) == expected


def test_trim_span_always_selects_a_substring(common):
    sentence = 'He used (permutation entropy) and "sample entropy," today.'
    kept = 0
    for start in range(len(sentence)):
        for end in range(start + 1, len(sentence) + 1):
            span = common.trim_span(sentence, start, end)
            if span is not None:
                kept += 1
                assert start <= span[0] < span[1] <= end
                assert sentence[span[0] : span[1]].strip()
    assert kept > 500


def test_pick_antecedent_prefers_the_most_specific_earlier_mention(common):
    # (start, end, is_pronoun) in text order; the pronoun sits at 40
    mention = (40, 42)
    chain = [(10, 30, False), (35, 37, True)]
    assert common.pick_antecedent(mention, chain, most_specific=0) == 0
    # the most specific mention is itself a pronoun: nearest earlier noun phrase
    chain = [(10, 12, True), (35, 37, True), (20, 30, False)]
    assert common.pick_antecedent(mention, chain, most_specific=1) == 2
    # the most specific mention follows the pronoun: never an antecedent
    chain = [(10, 30, False), (60, 80, False)]
    assert common.pick_antecedent(mention, chain, most_specific=1) == 0


def test_pick_antecedent_never_returns_a_pronoun_or_nothing(common):
    mention = (40, 42)
    assert common.pick_antecedent(mention, [(10, 12, True), (30, 32, True)], 0) is None
    assert common.pick_antecedent(mention, [], 0) is None
    assert common.pick_antecedent(mention, [(60, 70, False)], 0) is None


def test_resolve_argument_by_offsets_then_containment(common):
    rows = [
        {
            "record_type": "coref",
            "sent_id": S7,
            "subject_start": 0,
            "subject_end": 2,
            "object": "permutation entropy",
        },
        {
            "record_type": "coref",
            "sent_id": S7,
            "subject_start": 4,
            "subject_end": 8,
            "object": "the method",
        },
    ]
    index = common.index_coref(rows)
    assert common.resolve_argument(index, S7, 0, 2) == "permutation entropy"
    assert common.resolve_argument(index, S7, 0, 10) == "permutation entropy"  # contains a mention
    assert common.resolve_argument(index, S7, 20, 33) == ""
    assert common.resolve_argument(index, S3, 0, 2) == ""


def test_type_from_entities_prefers_the_exact_span(common):
    rows = [
        {"subject_start": 0, "subject_end": 20, "subject_type": "OtherScientificTerm"},
        {"subject_start": 11, "subject_end": 20, "subject_type": "Metric"},
        {"subject_start": None, "subject_end": None, "subject_type": "Material"},
    ]
    by_sentence = {S2: rows}
    assert common.type_from_entities(by_sentence, S2, 11, 20) == "Metric"  # exact match wins
    assert (
        common.type_from_entities(by_sentence, S2, 12, 19) == "Metric"
    )  # narrower row on an equal overlap
    assert common.type_from_entities(by_sentence, S2, 0, 15) == "OtherScientificTerm"
    assert common.type_from_entities(by_sentence, S2, 30, 40) == ""
    assert common.type_from_entities(by_sentence, S3, 0, 20) == ""


def test_label_prompts_names_or_descriptions(common, schema):
    assert common.label_prompts(schema, False) == schema.entity_labels
    described = common.label_prompts(schema, True)
    assert list(described) == schema.entity_labels
    assert described["Method"] == schema.entities["Method"]
    twice = c.Schema("t", {"Method": "same", "Task": "same"}, {})
    assert common.label_prompts(twice, True) == {"Method": "same (Method)", "Task": "same (Task)"}


def test_leading_determiner_is_dropped_with_its_space(common):
    sentence = "The method is sensitive."
    assert common.strip_leading_determiner(sentence, 0, 10, 3) == (
        4,
        10,
    )  # "The method" -> "method"
    assert common.strip_leading_determiner(sentence, 0, 3, 3) == (0, 3)  # nothing left: kept
    assert common.strip_leading_determiner(sentence, 4, 10, 3) == (4, 10)  # determiner is outside
    assert sentence[4:10] == "method"


def test_switches_take_a_flag_or_a_value(common, ner, rel):
    base = ["--input", "i", "--output", "o"]
    parser = rel.build_parser()
    args = parser.parse_args(
        [*base, "--with-descriptions", "false", "--flat-entities", "true", "--batch_size", "3"]
    )
    assert (args.with_descriptions, args.flat_entities, args.batch_size) == (False, True, 3)
    args = parser.parse_args([*base, "--with-descriptions", "--batch-size", "4"])
    assert (args.with_descriptions, args.flat_entities, args.batch_size) == (True, False, 4)
    args = ner.build_parser().parse_args(base)
    assert (args.with_descriptions, args.download, args.threshold, args.model) == (
        False,
        False,
        0.5,
        common.DEFAULT_NER_MODEL,
    )
    assert rel.build_parser().parse_args(base).model == common.DEFAULT_REL_MODEL


def test_every_multi_word_flag_accepts_both_spellings(common, coref, rel):
    base = ["--input", "i", "--output", "o"]
    args = coref.build_parser().parse_args(
        [*base, "--spacy_model", "en_core_web_md", "--max_block_chars", "1000"]
    )
    assert (args.spacy_model, args.max_block_chars) == ("en_core_web_md", 1000)
    args = rel.build_parser().parse_args(
        [*base, "--adjacency_threshold", "0.6", "--relation_threshold", "0.8"]
    )
    assert (args.adjacency_threshold, args.relation_threshold) == (0.6, 0.8)
    assert common.spellings("--a-b") == ["--a-b", "--a_b"]


def test_batch_sizes_and_scores(common):
    assert common.next_batch_sizes(8) == [8, 4, 2, 1]
    assert common.next_batch_sizes(1) == [1]
    assert common.score01(0.42) == 0.42
    assert common.score01(1.5) == 1.0 and common.score01(-0.5) == 0.0
    assert common.score01(math.nan) is None and common.score01("x") is None
    assert common.score01(None) is None


# ------------------------------------------------- rows from fake model output


def test_ner_rows_quote_the_sentence_and_pass_the_contract(ner, common, doc, schema, text):
    sentence = text[
        S2
    ]  # "Permutation entropy counts the ordinal patterns hidden in a time series."
    assert sentence[:19] == "Permutation entropy" and sentence[19] == " "
    patterns = sentence.index("ordinal patterns")
    assert sentence[patterns : patterns + 16] == "ordinal patterns"
    sentences = common.in_scope_sentences(doc)
    found = [[] for _ in sentences]
    found[0] = [
        {
            "start": 0,
            "end": 20,
            "text": "ignored",  # never read: the row quotes the sentence
            "label": "OtherScientificTerm",
            "score": 0.91,
        },  # carries a trailing space
        {
            "start": patterns - 1,
            "end": patterns + 16,
            "text": "ignored",
            "label": "OtherScientificTerm",
            "score": 0.5,
        },  # carries a leading space
        {
            "start": 0,
            "end": 19,
            "text": "ignored",
            "label": "Gadget",
            "score": 0.9,
        },  # not in the schema
        {
            "start": len(sentence) - 1,
            "end": len(sentence),
            "text": "ignored",
            "label": "OtherScientificTerm",
            "score": 0.9,
        },  # the full stop alone
    ]
    rows = ner.rows_from_outputs("standin_00", sentences, found, schema)
    assert c.validate_rows(rows, text, schema) == []
    assert [(r["subject"], r["subject_start"], r["subject_end"]) for r in rows] == [
        ("Permutation entropy", 0, 19),
        ("ordinal patterns", patterns, patterns + 16),
    ]
    for row in rows:
        assert row["sent_id"] == S2 and row["component"] == "gliner-ner"
        assert row["subject"] == text[S2][row["subject_start"] : row["subject_end"]]
        assert row["object_sent_id"] == S2
    assert rows[0]["score"] == 0.91


def relation(head, tail, label, score=0.8):
    return {
        "head": {"start": head[0], "end": head[1], "type": head[2]},
        "tail": {"start": tail[0], "end": tail[1], "type": tail[2]},
        "relation": label,
        "score": score,
    }


def test_rel_rows_resolve_pronouns_from_upstream_coref(rel, common, doc, schema, text):
    sentences = common.in_scope_sentences(doc)
    index = [s["sent_id"] for s in sentences].index(S7)
    found = [[] for _ in sentences]
    found[index] = [
        relation(
            (0, 2, "OtherScientificTerm"), (20, 34, "Material"), "evaluate-for", 0.84
        ),  # "logistic maps," trimmed
        relation(
            (20, 33, "Material"), (48, 64, "Material"), "sounds like", 0.6
        ),  # label outside the schema
    ]
    coref = common.index_coref(
        [
            {
                "record_type": "coref",
                "sent_id": S7,
                "subject_start": 0,
                "subject_end": 2,
                "object": "permutation entropy",
            }
        ]
    )
    rows = rel.rows_from_outputs("standin_00", sentences, found, schema, {}, coref, False)
    assert c.validate_rows(rows, text, schema) == []
    assert len(rows) == 2
    first, second = rows
    assert (first["subject"], first["object"]) == ("It", "logistic maps")
    assert (first["predicate"], first["raw_predicate"]) == ("evaluate-for", "evaluate-for")
    assert first["subject_resolved"] == "permutation entropy" and first["object_resolved"] == ""
    assert (first["subject_type"], first["object_type"]) == ("OtherScientificTerm", "Material")
    assert first["score"] == 0.84 and first["object_start"] == 20 and first["object_end"] == 33
    assert (second["predicate"], second["raw_predicate"]) == ("", "sounds like")
    assert (
        second["subject_resolved"] == ""
    )  # "logistic maps" is no pronoun: no coref row, no resolution


def test_rel_types_fall_back_to_upstream_entities(rel, common, doc, schema, text):
    sentences = common.in_scope_sentences(doc)
    index = [s["sent_id"] for s in sentences].index(S5)
    found = [[] for _ in sentences]
    # "embedding dimension" (52:71) typed "other" by the model; upstream ner types the exact span
    found[index] = [relation((52, 71, "other"), (27, 46, "OtherScientificTerm"), "feature-of")]
    ner_rows = {
        S5: [
            {
                "record_type": "entity",
                "subject_start": 52,
                "subject_end": 71,
                "subject_type": "OtherScientificTerm",
            },
            {
                "record_type": "entity",
                "subject_start": 78,
                "subject_end": 83,
                "subject_type": "OtherScientificTerm",
            },
        ]
    }
    rows = rel.rows_from_outputs("standin_00", sentences, found, schema, ner_rows, {}, False)
    assert c.validate_rows(rows, text, schema) == []
    assert (rows[0]["subject_type"], rows[0]["object_type"]) == (
        "OtherScientificTerm",
        "OtherScientificTerm",
    )
    # `ner` mode: the type comes from the upstream row, whatever the model said
    rows = rel.rows_from_outputs(
        "standin_00",
        sentences,
        [
            [relation((52, 71, "Method"), (78, 83, "OtherScientificTerm"), "feature-of")]
            if i == index
            else []
            for i in range(len(sentences))
        ],
        schema,
        ner_rows,
        {},
        True,
    )
    assert c.validate_rows(rows, text, schema) == []
    assert (rows[0]["subject_type"], rows[0]["object_type"]) == (
        "OtherScientificTerm",
        "OtherScientificTerm",
    )


def test_rel_upstream_spans_are_distinct_word_spans(rel, common, doc):
    sentences = common.in_scope_sentences(doc)
    ner_rows = {
        S5: [
            {"subject_start": 52, "subject_end": 71, "subject_type": "OtherScientificTerm"},
            {
                "subject_start": 52,
                "subject_end": 71,
                "subject_type": "OtherScientificTerm",
            },  # same span twice
            {"subject_start": None, "subject_end": None, "subject_type": "Metric"},  # unusable
        ]
    }
    spans = rel.upstream_spans(ner_rows, sentences)
    assert spans[[s["sent_id"] for s in sentences].index(S5)] == [{"start": 52, "end": 71}]
    assert sum(len(s) for s in spans) == 1


def test_coref_blocks_map_offsets_back_to_sentences(coref, doc):
    sentences = coref.prose_sentences(doc)
    assert [s["sent_id"] for s in sentences] == [S2, S3, S5, S6, S7, S8]
    block = coref.Block(sentences)
    assert block.text() == "\n".join(s["text"] for s in sentences)
    for index, sentence in enumerate(sentences):
        start = block.starts[index]
        assert block.sentence_at(start) == index
        assert block.sentence_at(start + len(sentence["text"]) - 1) == index
        assert block.holds(index, start, start + len(sentence["text"]))
        if index:  # the separator before the sentence belongs to neither
            assert block.sentence_at(start - 1) is None
    # a small limit packs the same sentences into several blocks, in order
    blocks = list(coref.blocks_of(sentences, 120))
    assert len(blocks) > 1
    assert [s for b in blocks for s in b.sentences] == sentences
    assert all(b.length <= 120 for b in blocks)
