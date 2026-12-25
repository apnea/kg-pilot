"""The ``openie`` component: CoreNLP's JSON answer to ``relation`` rows, the
one place that interprets a span, and the rule table."""

from __future__ import annotations

import json
import re
from pathlib import Path

import kgp_contract as kc
import pytest
import requests
import responses
from conftest import FIXTURES, fixture_rows_for

from kgp import openie
from kgp.errors import HarnessError, ServiceError
from kgp.openie import java_substring, parse_span, rows_for_sentence, span_to_offsets, type_at
from kgp.rules import DEFAULT_RULES, DROP, RuleTable
from kgp.services import CoreNlpClient
from kgp.stage import StageOptions, run_openie

REPO_ROOT = Path(__file__).resolve().parents[1]
SENT_ID = "standin_00-S0007"
TEXT = "It was evaluated on logistic maps, on noisy sinusoids and on sunspot counts."
#: CoreNLP splits punctuation off words; the spans below count these tokens.
WORDS = [
    "It", "was", "evaluated", "on", "logistic", "maps", ",", "on", "noisy", "sinusoids", "and",
    "on", "sunspot", "counts", ".",
]  # fmt: skip
RULES = RuleTable.from_csv(REPO_ROOT / "stacks" / "openie" / "relation_rules.csv")
SCHEMA = kc.load_schema(str(REPO_ROOT / "schema" / "scierc.json"))
READY = "http://localhost:9000/ready"
ASK = "http://localhost:9000/"


def tokens_of(text: str) -> list[dict]:
    """Tokens the way CoreNLP reports them: punctuation on its own, 1-based
    ``index``, and character offsets into ``text``."""
    found, cursor = [], 0
    for index, word in enumerate(re.findall(r"\w+|[^\w\s]", text), start=1):
        start = text.index(word, cursor)
        found.append(
            {
                "index": index,
                "word": word,
                "characterOffsetBegin": start,
                "characterOffsetEnd": start + len(word),
            }
        )
        cursor = start + len(word)
    return found


TOKENS = tokens_of(TEXT)
TRIPLES = [
    {
        "subject": "It",
        "subjectSpan": [0, 1],
        "relation": "was",
        "relationSpan": [1, 2],
        "object": "evaluated on maps on sunspot counts",
        "objectSpan": [2, 14],
    },
    {
        "subject": "It",
        "subjectSpan": [0, 1],
        "relation": "was evaluated on",
        "relationSpan": [1, 3],
        "object": "sunspot counts",
        "objectSpan": [12, 14],
    },
    {
        "subject": "It",
        "subjectSpan": [0, 1],
        "relation": "was evaluated on",
        "relationSpan": [1, 3],
        "object": "noisy sinusoids",
        "objectSpan": [8, 10],
    },
    {
        "subject": "It",
        "subjectSpan": [0, 1],
        "relation": "is characterized by",  # three words after the copula: kept
        "relationSpan": [1, 2],
        "object": "noisy sinusoids",
        "objectSpan": [8, 10],
    },
]
ANSWER = {"sentences": [{"index": 0, "tokens": TOKENS, "openie": TRIPLES}]}


def test_parse_span_shapes():
    assert parse_span([1, 2]) == (1, 2)
    assert parse_span((1, 2)) == (1, 2)
    assert parse_span({"begin": 1, "end": 2}) == (1, 2)
    assert parse_span({"start": 1, "end": 2}) == (1, 2)
    for bad in ([1], "1-2", [1, "2"], [True, 2], None, 3, {"begin": 1}, {"end": 2}):
        assert parse_span(bad) is None, bad


def test_spans_are_token_offsets_mapped_through_the_tokens():
    # Verified on CoreNLP 4.6.0 on 2026-12-24: half-open token positions.
    assert [t["word"] for t in TOKENS] == WORDS  # 15 tokens, punctuation apart
    assert [t["word"] for t in TOKENS[12:14]] == ["sunspot", "counts"]
    assert span_to_offsets([12, 14], TOKENS, TEXT) == (61, 75)
    assert TEXT[61:75] == "sunspot counts"
    assert span_to_offsets([0, 1], TOKENS, TEXT) == (0, 2)
    assert span_to_offsets([1, 3], TOKENS, TEXT) == (3, 16)


@pytest.mark.parametrize("span", [[12, 16], [15, 16], [5, 5], [7, 3], [-1, 2], None, [1], "x"])
def test_a_span_that_cannot_be_resolved_is_none(span):
    assert span_to_offsets(span, TOKENS, TEXT) is None


def test_token_spans_need_tokens():
    assert span_to_offsets([1, 2], [], TEXT) is None
    assert span_to_offsets([1, 2], [{"word": "was"}], TEXT) is None


def test_span_mode_char_reads_character_offsets(monkeypatch):
    monkeypatch.setattr(openie, "SPAN_MODE", "char")
    assert span_to_offsets([61, 75], [], TEXT) == (61, 75)
    assert span_to_offsets([0, 900], [], TEXT) is None
    assert openie.SPAN_MODE == "char"


def test_offsets_follow_java_not_python_for_astral_letters():
    text = "\U0001d465 was evaluated on sunspot counts."  # 𝑥 takes two UTF-16 units
    tokens = [
        {"characterOffsetBegin": 0, "characterOffsetEnd": 2},
        {"characterOffsetBegin": 3, "characterOffsetEnd": 6},
        {"characterOffsetBegin": 7, "characterOffsetEnd": 16},
        {"characterOffsetBegin": 17, "characterOffsetEnd": 19},
        {"characterOffsetBegin": 20, "characterOffsetEnd": 27},
        {"characterOffsetBegin": 28, "characterOffsetEnd": 34},
    ]
    assert java_substring(text, 20, 34) == "sunspot counts"
    start, end = span_to_offsets([4, 6], tokens, text)
    assert text[start:end] == "sunspot counts"
    assert (start, end) == (19, 33)  # Python counts the astral letter once


def test_a_span_with_surrounding_spaces_is_trimmed(monkeypatch):
    monkeypatch.setattr(openie, "SPAN_MODE", "char")
    padded = " It was fine today. "
    assert span_to_offsets([0, 3], [], padded) == (1, 3)  # " It" gives "It"
    assert span_to_offsets([16, 20], [], padded) == (16, 19)  # "y. " gives "y."
    assert span_to_offsets([0, 1], [], padded) is None  # a space is no mention


def test_rows_for_one_sentence():
    """Three classes side by side: the copula is dropped, "was evaluated on" is
    mapped, "is characterized by" is kept with no label."""
    rows, counts = rows_for_sentence("standin_00", SENT_ID, TEXT, ANSWER, [], RULES, SCHEMA)
    assert len(rows) == 3
    assert counts == {"triples": 4, "mapped": 2, "unmapped": 1, "dropped": 1}
    by_relation = {row["raw_predicate"]: row for row in rows}
    evaluated = by_relation["was evaluated on"]
    assert evaluated["predicate"] == "evaluate-for"
    assert evaluated["object"] == "noisy sinusoids"
    assert (evaluated["object_start"], evaluated["object_end"]) == (38, 53)
    assert "was" not in by_relation  # (It; was; evaluated on maps ...) is not a relation
    kept = by_relation["is characterized by"]
    assert kept["predicate"] == "" and kept["object"] == "noisy sinusoids"
    assert all(
        row["subject"] == "It" and row["subject_start"] == 0 and row["subject_end"] == 2
        for row in rows
    )
    assert all(row["score"] is None and row["component"] == "openie" for row in rows)
    assert all(row["sent_id"] == SENT_ID and row["object_sent_id"] == SENT_ID for row in rows)
    assert kc.validate_rows(rows, {SENT_ID: TEXT}, SCHEMA) == []
    for row in rows:
        assert TEXT[row["subject_start"] : row["subject_end"]] == row["subject"]
        assert TEXT[row["object_start"] : row["object_end"]] == row["object"]


def test_arguments_take_the_type_of_the_overlapping_ner_row():
    maps = kc.entity("standin_00", SENT_ID, "gliner-ner", "logistic maps", "Dataset", 20, 33)
    sinusoids = kc.entity("standin_00", SENT_ID, "gliner-ner", "sinusoids", "Dataset", 44, 53)
    rows, _ = rows_for_sentence(
        "standin_00", SENT_ID, TEXT, ANSWER, [maps, sinusoids], RULES, SCHEMA
    )
    by_object = {row["object"]: row for row in rows}
    assert by_object["noisy sinusoids"]["object_type"] == "Dataset"
    assert by_object["sunspot counts"]["object_type"] == ""
    assert all(row["subject_type"] == "" for row in rows)  # "It" has no ner row
    pronoun = kc.entity("standin_00", SENT_ID, "gliner-ner", "It", "Method", 0, 2)
    rows, _ = rows_for_sentence("standin_00", SENT_ID, TEXT, ANSWER, [maps, pronoun], RULES, SCHEMA)
    assert {row["subject_type"] for row in rows} == {"Method"}


def test_type_at_prefers_the_largest_overlap_then_the_shortest_row():
    broad = kc.entity("p", "s", "n", "noisy sinusoids and on sunspot", "Dataset", 38, 68)
    tight = kc.entity("p", "s", "n", "sunspot", "Metric", 61, 68)
    assert type_at([broad, tight], 61, 75) == "Metric"
    counts = kc.entity("p", "s", "n", "counts", "Task", 69, 75)
    assert type_at([broad, counts], 61, 75) == "Dataset"  # overlap 7 against 6
    assert type_at([kc.entity("p", "s", "n", "no text", "Task")], 61, 75) == ""


def test_a_label_the_schema_lacks_is_left_empty_and_counted():
    small = kc.load_schema(str(FIXTURES / "schema_min.json"))
    without = kc.Schema("x", small.entities, {"used-for": small.relations["used-for"]}, None)
    rows, counts = rows_for_sentence("standin_00", SENT_ID, TEXT, ANSWER, [], RULES, without)
    assert {row["predicate"] for row in rows} == {""}
    assert counts["label_outside_schema"] == 2 and counts["mapped"] == 0
    assert kc.validate_rows(rows, {SENT_ID: TEXT}, without) == []


def test_repeated_and_unresolvable_triples():
    loose = {
        "subject": "It",
        "subjectSpan": [0, 1],
        "relation": "shows",  # kept, but its object span is out of range
        "relationSpan": [1, 2],
        "object": "x",
        "objectSpan": [5, 99],
    }
    wordless = {
        "subject": "It",
        "subjectSpan": [0, 1],
        "relation": "",
        "relationSpan": [1, 2],
        "object": "x",
        "objectSpan": [4, 6],
    }
    twice = {
        "sentences": [
            {"index": 0, "tokens": TOKENS, "openie": [TRIPLES[1], TRIPLES[1], loose, wordless]}
        ]
    }
    rows, counts = rows_for_sentence("standin_00", SENT_ID, TEXT, twice, [], RULES, SCHEMA)
    assert len(rows) == 1
    assert (
        counts["duplicate"] == 1 and counts["span_unresolved"] == 1 and counts["no_relation"] == 1
    )


def test_a_dropped_triple_is_decided_before_its_span_is_looked_at():
    loose = {
        "subject": "It",
        "subjectSpan": [0, 1],
        "relation": "are",
        "relationSpan": [1, 2],
        "object": "x",
        "objectSpan": [5, 99],
    }
    answer = {"sentences": [{"index": 0, "tokens": [], "openie": [TRIPLES[0], loose]}]}
    rows, counts = rows_for_sentence("standin_00", SENT_ID, TEXT, answer, [], RULES, SCHEMA)
    assert rows == [] and counts == {"triples": 2, "dropped": 2}


def test_an_answer_without_openie_gives_no_rows():
    empty = {"sentences": [{"index": 0, "tokens": TOKENS}]}
    assert rows_for_sentence("standin_00", SENT_ID, TEXT, empty, [], RULES, SCHEMA) == ([], {})
    assert rows_for_sentence("standin_00", SENT_ID, TEXT, {}, [], RULES, SCHEMA) == ([], {})


# -- extract: the service stage --------------------------------------------------------


def corenlp(mock, callback, ready_body: str = "ready", ready_status: int = 200):
    """Make ``mock`` answer like CoreNLP: ``/ready`` and one OpenIE request."""
    mock.get(READY, body=ready_body, status=ready_status)
    mock.add_callback(responses.POST, ASK, callback=callback)


def answer_for(text: str) -> dict:
    """One triple for the sentence that starts with "It was evaluated on"."""
    tokens = tokens_of(text)
    triples = []
    if text.startswith("It was evaluated on"):
        triples.append(
            {
                "subject": "It",
                "subjectSpan": [0, 1],
                "relation": "was evaluated on",
                "relationSpan": [1, 4],
                "object": "logistic maps",
                "objectSpan": [4, 6],
            }
        )
    return {"sentences": [{"index": 0, "tokens": tokens, "openie": triples}]}


def answering(request):
    return 200, {}, json.dumps(answer_for(request.body.decode("utf-8")))


@pytest.fixture
def doc():
    return kc.load_sentences(str(FIXTURES / "standin_00.sentences.json"))


def test_extract_sends_one_in_scope_sentence_per_request(repo, doc):
    bodies = []

    def callback(request):
        bodies.append(request.body)
        return answering(request)

    with responses.RequestsMock(assert_all_requests_are_fired=False) as mock:
        corenlp(mock, callback)
        rows, stats = openie.extract(repo, doc, {}, {}, SCHEMA, CoreNlpClient())
    in_scope = [kc.sentence_index(doc)[sent_id] for sent_id in kc.scope_ids(doc)]
    assert sorted(bodies) == sorted(text.encode("utf-8") for text in in_scope)
    assert len(bodies) == 6  # not the title, the heading, the caption or the reference
    assert [row["sent_id"] for row in rows] == [SENT_ID]
    assert rows[0]["predicate"] == "evaluate-for" and rows[0]["object"] == "logistic maps"
    assert rows[0]["object_type"] == ""
    assert stats["sentences"] == 6 and stats["rows"] == 1 and stats["mapped"] == 1
    assert stats["by_label"] == {"evaluate-for": 1}
    assert stats["rules"] == "stacks/openie/relation_rules.csv"
    assert kc.validate_rows(rows, kc.sentence_index(doc), SCHEMA) == []


def test_extract_types_arguments_from_the_upstream_ner_rows(repo, doc):
    ner = fixture_rows_for("standin_00", ("entity",), "gliner-ner")
    ner.append(kc.entity("standin_00", SENT_ID, "gliner-ner", "logistic maps", "Dataset", 20, 33))
    with responses.RequestsMock(assert_all_requests_are_fired=False) as mock:
        corenlp(mock, answering)
        rows, stats = openie.extract(repo, doc, {"ner": ner}, {}, SCHEMA, CoreNlpClient())
    assert rows[0]["object_type"] == "Dataset"
    assert stats["typed_objects"] == 1


def test_extract_honours_the_rules_and_workers_parameters(repo, doc, tmp_path):
    rules = tmp_path / "rules.csv"
    rules.write_text("pattern,label\n.*,compare\n", encoding="utf-8")
    with responses.RequestsMock(assert_all_requests_are_fired=False) as mock:
        corenlp(mock, answering)
        params = {"rules": str(rules), "workers": 2}
        rows, stats = openie.extract(repo, doc, {}, params, SCHEMA, CoreNlpClient())
    assert rows[0]["predicate"] == "compare" and stats["workers"] == 2


def test_extract_counts_dropped_next_to_mapped_and_unmapped(repo, doc):
    """Every sentence gets a copula triple and a "shows" triple; one also gets
    a mapped one. The counts sit side by side and the unmapped phrases are
    listed by frequency."""
    asked = []

    def callback(request):
        text = request.body.decode("utf-8")
        asked.append(text)
        span = [0, 1]
        triples = [
            {
                "subject": "x",
                "subjectSpan": span,
                "relation": "is",
                "relationSpan": span,
                "object": "x",
                "objectSpan": span,
            },
            {
                "subject": "x",
                "subjectSpan": span,
                "relation": "shows",
                "relationSpan": span,
                "object": "x",
                "objectSpan": span,
            },
        ]
        if text.startswith("It was evaluated on"):
            triples.append(
                {
                    "subject": "It",
                    "subjectSpan": [0, 1],
                    "relation": "was evaluated on",
                    "relationSpan": [1, 4],
                    "object": "logistic maps",
                    "objectSpan": [4, 6],
                }
            )
        return (
            200,
            {},
            json.dumps({"sentences": [{"index": 0, "tokens": tokens_of(text), "openie": triples}]}),
        )

    with responses.RequestsMock(assert_all_requests_are_fired=False) as mock:
        corenlp(mock, callback)
        rows, stats = openie.extract(repo, doc, {}, {}, SCHEMA, CoreNlpClient())
    assert len(asked) == 6
    assert (stats["triples"], stats["mapped"], stats["unmapped"], stats["dropped"]) == (13, 1, 6, 6)
    assert stats["rows"] == 7 and stats["by_label"] == {"evaluate-for": 1}
    assert stats["unmapped_phrases"] == [["shows", 6]]
    assert all(row["raw_predicate"] != "is" for row in rows)
    assert kc.validate_rows(rows, kc.sentence_index(doc), SCHEMA) == []


def test_the_stage_fails_when_corenlp_is_not_ready(repo, doc):
    with responses.RequestsMock(assert_all_requests_are_fired=False) as mock:
        corenlp(mock, answering, ready_body="loading", ready_status=503)
        with pytest.raises(ServiceError, match="not ready"):
            run_openie(repo, doc, {}, {}, SCHEMA, StageOptions())
        assert len(mock.calls) == 1  # it asked once and stopped


def test_extract_retries_a_transient_failure_then_gives_up(repo, doc, monkeypatch):
    monkeypatch.setattr(openie, "RETRY_PAUSE", 0)
    asked = []

    def callback(request):
        asked.append(request.body)
        if b"sunspot" in request.body:
            return 500, {}, "server overloaded"
        return answering(request)

    with responses.RequestsMock(assert_all_requests_are_fired=False) as mock:
        corenlp(mock, callback)
        with pytest.raises(ServiceError, match="failed on 1 of 6 sentence"):
            openie.extract(repo, doc, {}, {}, SCHEMA, CoreNlpClient())
    assert len(asked) == 5 + openie.ATTEMPTS


def test_extract_does_not_retry_a_bad_request(repo, doc, monkeypatch):
    monkeypatch.setattr(openie, "RETRY_PAUSE", 0)
    asked = []

    def callback(request):
        asked.append(request.body)
        return 400, {}, "annotator not found"

    with responses.RequestsMock(assert_all_requests_are_fired=False) as mock:
        corenlp(mock, callback)
        with pytest.raises(ServiceError, match="failed on 6 of 6"):
            openie.extract(repo, doc, {}, {}, SCHEMA, CoreNlpClient())
    assert len(asked) == 6


def test_extract_reports_an_unreachable_service(repo, doc, monkeypatch):
    monkeypatch.setattr(openie, "RETRY_PAUSE", 0)

    def callback(request):
        raise requests.ConnectionError("connection refused")

    with responses.RequestsMock(assert_all_requests_are_fired=False) as mock:
        corenlp(mock, callback)
        with pytest.raises(ServiceError, match="did not answer"):
            openie.extract(repo, doc, {}, {}, SCHEMA, CoreNlpClient())


# -- the rule table ----------------------------------------------------------------------

EXAMPLES = {
    "evaluate-for": [
        "was evaluated on",
        "is tested on",
        "was validated on",
        "benchmarked against",
        "be evaluate on",
    ],
    "compare": [
        "was compared with",
        "compared to",
        "is compared against",
        "versus",
        "vs",
        "outperforms",
        "underperformed",
        "contrasts with",
    ],
    "hyponym-of": [
        "is a variant of",
        "is an extension of",
        "is a generalized version of",
        "extends",
    ],
    "part-of": ["is a part of", "is a component of", "are members of"],
    "feature-of": ["is a feature of", "is a characteristic of", "is a property of"],
    "used-for": [
        "is based on",
        "was derived from",
        "built upon",
        "is applied to",
        "applied in",
        "was used in",
        "is used for",
        "was used to",
        "be use for",
        "is implemented in",
        "was written in",
        "uses",
        "employs",
        "utilized",
        "relies on",
    ],
}
#: A bare copula, with at most one function word after it, states no relation.
DROPPED = [
    "be",
    "is",
    "are",
    "was",
    "were",
    "been",
    "being",
    "has",
    "have",
    "had",
    "do",
    "does",
    "did",
    "is in",
    "are not",
    "was also",
    "does not",
    "is a",
    "Is  IN",
    "was—",  # normalised to "was"
]
KEPT_UNMAPPED = [
    "shows",
    "denotes",
    "is intended",
    "is characterized by",
    "has three parameters",
    "is a measure of",
    "was introduced in",
    "was proposed by",
    "proposed",
    "we introduce",
    "was measured by",
    "is scored with",
    "be measure by",
    "is designed for",
    "is meant to",
    "is a parameter of",
    "the settings of",
    "parameterizes",
    "depends on",
    "is controlled by",
    "with",
    "",
    "   ",
]


def test_the_default_table_is_the_one_the_experiment_points_at():
    assert DEFAULT_RULES == "stacks/openie/relation_rules.csv"
    assert RULES.source is not None and RULES.source.name == "relation_rules.csv"
    assert set(RULES.labels()) == {*EXAMPLES, DROP}


@pytest.mark.parametrize("phrase", DROPPED)
def test_a_bare_copula_is_dropped(phrase):
    assert RULES.lookup(phrase) == DROP


@pytest.mark.parametrize("phrase", KEPT_UNMAPPED)
def test_other_phrases_are_kept_without_a_label(phrase):
    assert RULES.lookup(phrase) is None


def test_the_mapping_examples_are_kept_and_mapped():
    """No mapping example falls to the drop rule: "is a variant of" and the
    like keep their label."""
    for label, phrases in EXAMPLES.items():
        for phrase in phrases:
            assert RULES.lookup(phrase) == label, phrase
    assert "proposes" not in RULES.labels()


def test_drop_rules_precede_every_mapping_rule():
    assert RULES.drop_rules_first
    drops = [rule for rule in RULES.rules if rule.label == DROP]
    assert len(drops) == 1 and RULES.rules[0] is drops[0]
    for rule in drops:
        assert rule.pattern.startswith("^") and rule.pattern.endswith("$")  # the whole phrase
    path = REPO_ROOT / "stacks" / "openie" / "relation_rules.csv"
    lines = path.read_text(encoding="utf-8").splitlines()
    rules = [line for line in lines if line and not line.startswith("#")]
    assert rules[0] == "pattern,label" and rules[1].endswith(",drop")  # first after the header
    assert "proposes" not in path.read_text(encoding="utf-8")


def test_drop_rules_first_is_false_for_a_misordered_table(tmp_path):
    path = tmp_path / "rules.csv"
    path.write_text("pattern,label\n.*,used-for\n^is$,drop\n", encoding="utf-8")
    table = RuleTable.from_csv(path)
    assert table.drop_rules_first is False
    assert table.lookup("is") == "used-for"  # the first match wins, even over a drop rule


@pytest.mark.parametrize("label", sorted(EXAMPLES))
def test_each_label_maps_at_least_one_phrase(label):
    assert any(RULES.lookup(phrase) == label for phrase in EXAMPLES[label])


def test_every_rule_is_reached_by_some_phrase():
    """A rule that no phrase can reach is dead: an earlier rule shadows it."""
    for rule in RULES.rules:
        phrases = DROPPED if rule.label == DROP else EXAMPLES[rule.label]
        assert any(RULES.lookup(phrase) == rule.label for phrase in phrases), rule.pattern


def test_lookup_normalises_and_matches_case_insensitively(tmp_path):
    path = tmp_path / "rules.csv"
    path.write_text(
        "# a comment line\n"
        "\n"
        "pattern,label\n"
        "\\b(?:IS|Was) EVALUATED on\\b,EVALUATED-ON\n"
        ".*,fallback\n",
        encoding="utf-8",
    )
    table = RuleTable.from_csv(path)
    assert [rule.label for rule in table.rules] == ["EVALUATED-ON", "fallback"]
    assert table.lookup("  was   EVALUATED ON ") == "EVALUATED-ON"
    assert table.lookup("something else") == "fallback"
    assert table.labels() == ["EVALUATED-ON", "fallback"]


def test_a_broken_table_is_a_harness_error(tmp_path):
    path = tmp_path / "rules.csv"
    path.write_text("from,to\nx,y\n", encoding="utf-8")
    with pytest.raises(HarnessError, match="first row must be 'pattern,label'"):
        RuleTable.from_csv(path)
    path.write_text("pattern,label\n(a,used-for\n", encoding="utf-8")
    with pytest.raises(HarnessError, match="line 2: bad pattern"):
        RuleTable.from_csv(path)
    path.write_text("pattern,label\na,b\nonly-one-column\n", encoding="utf-8")
    with pytest.raises(HarnessError, match="line 3"):
        RuleTable.from_csv(path)
    with pytest.raises(HarnessError, match="cannot read"):
        RuleTable.from_csv(tmp_path / "missing.csv")
