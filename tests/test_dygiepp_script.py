"""Host tests for stacks/dygiepp/extract.py.

They cover what needs no model stack: the label map, the mapping from the
model's token offsets to character offsets, and the rows a prediction is turned
into. The model itself is exercised inside the image; see stacks/dygiepp/README.md.
"""

import importlib.util
import json
import os
import re
import sys

import kgp_contract as c
import pytest

HERE = os.path.dirname(__file__)
STACK = os.path.join(os.path.dirname(HERE), "stacks", "dygiepp")
FIXTURES = os.path.join(os.path.dirname(HERE), "contract", "tests", "fixtures")
LABEL_MAP = os.path.join(STACK, "label_map.json")

#: The labels in the vocabulary of the SciERC checkpoint, in its order.
CHECKPOINT_ENTITY_LABELS = [
    "OtherScientificTerm",
    "Method",
    "Generic",
    "Task",
    "Material",
    "Metric",
]
CHECKPOINT_RELATION_LABELS = [
    "USED-FOR",
    "CONJUNCTION",
    "EVALUATE-FOR",
    "HYPONYM-OF",
    "FEATURE-OF",
    "PART-OF",
    "COMPARE",
]


@pytest.fixture(scope="module")
def extract():
    """The job script, imported by path: it is not a package.

    No bytecode is written: ``stacks/dygiepp`` is mounted into job containers
    and should hold source only.
    """
    location = os.path.join(STACK, "extract.py")
    spec = importlib.util.spec_from_file_location("dygiepp_extract", location)
    module = importlib.util.module_from_spec(spec)
    saved = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = saved
    return module


@pytest.fixture(scope="module")
def doc():
    return c.load_sentences(os.path.join(FIXTURES, "standin_00.sentences.json"))


@pytest.fixture(scope="module")
def schema():
    return c.load_schema(os.path.join(FIXTURES, "schema_min.json"))


@pytest.fixture(scope="module")
def labels(extract):
    return extract.load_label_map(LABEL_MAP)


def split_on_spaces(text):
    """A stand-in for the spaCy tokenizer: every run of non-space characters is a token."""
    return [(match.start(), match.end()) for match in re.finditer(r"\S+", text)]


def predicates(table):
    """Every schema label a part of the label map can produce."""
    found = set()
    for entry in table.values():
        if isinstance(entry, str):
            found.add(entry)
        else:
            found.add(entry["predicate"])
            found.update(entry["by_first_label"].values())
    return found


def test_every_checkpoint_label_has_an_entry(labels):
    assert set(labels) == {"entities", "relations"}
    assert set(labels["entities"]) == set(CHECKPOINT_ENTITY_LABELS)
    assert set(labels["relations"]) == set(CHECKPOINT_RELATION_LABELS)
    # The schema labels the map aims at.
    assert set(labels["entities"].values()) == {
        "",
        "Material",
        "Method",
        "Metric",
        "OtherScientificTerm",
        "Task",
    }
    assert predicates(labels["relations"]) == {
        "",
        "compare",
        "evaluate-for",
        "feature-of",
        "hyponym-of",
        "part-of",
        "used-for",
    }


def test_relation_entry_accepts_a_string_or_a_full_entry(extract, tmp_path):
    assert extract.relation_entry("used-for") == {
        "predicate": "used-for",
        "reverse": False,
        "by_first_label": {},
    }
    full = {"predicate": "evaluated-on", "reverse": True, "by_first_label": {"Metric": "x"}}
    assert extract.relation_entry(full) == full
    with pytest.raises(ValueError, match="unknown keys"):
        extract.relation_entry({"predicate": "x", "sideways": True})

    path = tmp_path / "map.json"
    path.write_text(
        json.dumps({"entities": {"Task": "Task"}, "relations": {"A": "a", "B": full}}),
        encoding="utf-8",
    )
    loaded = extract.load_label_map(str(path))
    assert loaded["entities"] == {"Task": "Task"}
    assert loaded["relations"] == {"A": extract.relation_entry("a"), "B": full}


def test_mapped_label_follows_the_map_and_the_schema(extract, labels, schema):
    entities = labels["entities"]

    assert extract.mapped_label("Material", entities, schema, "entities") == "Material"
    # Mapped to "" on purpose.
    assert extract.mapped_label("Generic", entities, schema, "entities") == ""
    # Not in the map at all.
    assert extract.mapped_label("Nope", entities, schema, "entities") == ""
    # Mapped, but this schema has no such label: the contract would reject it.
    assert extract.mapped_label("Method", entities, None, "entities") == "Method"


def test_relation_direction_from_the_label_map(extract, labels, schema):
    relations = labels["relations"]

    # The model's order, and a label this schema has.
    assert extract.relation_direction(relations["USED-FOR"], "", schema) == ("used-for", False)
    # Symmetric, and the schema adopts SciERC's label.
    assert extract.relation_direction(relations["COMPARE"], "", schema) == ("compare", False)
    assert extract.relation_direction(relations["COMPARE"], "", None) == ("compare", False)
    # EVALUATE-FOR maps plainly: no reversal in the adopted label map.
    evaluate = relations["EVALUATE-FOR"]
    assert extract.relation_direction(evaluate, "Material", schema) == ("evaluate-for", False)
    assert extract.relation_direction(evaluate, "", None) == ("evaluate-for", False)
    assert extract.relation_direction(evaluate, "Metric", schema) == ("evaluate-for", False)
    assert extract.relation_direction(evaluate, "Metric", None) == ("evaluate-for", False)
    # A label the map does not know.
    assert extract.relation_direction(extract.EMPTY_RELATION, "Metric", None) == ("", False)


def test_doc_span_to_chars_returns_an_exact_slice(extract):
    text = "Bandt and Pompe introduced permutation entropy."
    sent = extract.Sent("p-S0001", text, split_on_spaces(text), token_start=10)
    surface, start, end = extract.doc_span_to_chars(sent, 10 + 4, 10 + 5)
    assert (surface, start, end) == ("permutation entropy.", 27, 47)
    assert text[start:end] == surface
    with pytest.raises(ValueError):
        extract.doc_span_to_chars(sent, 10 + 5, 10 + 4)  # ends before it starts
    with pytest.raises(ValueError):
        extract.doc_span_to_chars(sent, 10 + 4, 10 + 6)  # runs past the sentence
    with pytest.raises(ValueError):
        extract.doc_span_to_chars(sent, 9, 10 + 3)  # starts before the sentence


def test_build_document_sends_the_in_scope_sentences_in_order(extract, doc):
    [(document, sents)] = extract.build_documents(doc, split_on_spaces, "scierc")
    assert document["doc_key"] == doc["paper_id"]
    assert document["dataset"] == "scierc"
    assert [sent.sent_id for sent in sents] == c.scope_ids(doc)
    assert len(sents) == 6
    by_id = {s["sent_id"]: s["text"] for s in doc["sentences"]}
    for sent, tokens in zip(sents, document["sentences"], strict=True):
        assert tokens == [sent.text[start:end] for start, end in sent.tokens]
        assert sent.text == by_id[sent.sent_id]
    # Token indices run on from one sentence to the next, as the model expects.
    # The six sentences have 11, 10, 13, 10, 13 and 11 tokens.
    assert [sent.token_start for sent in sents] == [0, 11, 21, 34, 44, 57]


def test_build_document_skips_sentences_the_model_cannot_take(extract, caplog):
    doc = c.new_document("short", "Short", "short.pdf", "hand-written", "0")
    c.add_section(doc, "INTRO", "Introduction")
    c.add_sentence(doc, "INTRO", "prose", "Okay")
    kept = c.add_sentence(doc, "INTRO", "prose", "Two tokens.")
    [(document, sents)] = extract.build_documents(doc, split_on_spaces, "scierc")
    assert [sent.sent_id for sent in sents] == [kept]
    assert document["sentences"] == [["Two", "tokens."]]
    assert "short-S0001" in caplog.text


def test_build_documents_cuts_the_paper_at_a_token_budget(extract, doc):
    # The six in-scope sentences have 11, 10, 13, 10, 13 and 11 tokens.
    whole = extract.build_documents(doc, split_on_spaces, "scierc", max_tokens=0)
    assert len(whole) == 1
    assert whole[0][0]["doc_key"] == doc["paper_id"]
    assert [sent.sent_id for sent in whole[0][1]] == c.scope_ids(doc)

    cut = extract.build_documents(doc, split_on_spaces, "scierc", max_tokens=24)
    assert [[sent.sent_id for sent in sents] for _, sents in cut] == [
        ["standin_00-S0002", "standin_00-S0003"],
        ["standin_00-S0005", "standin_00-S0006"],
        ["standin_00-S0007", "standin_00-S0008"],
    ]
    assert [document["doc_key"] for document, _ in cut] == [
        "standin_00-001",
        "standin_00-002",
        "standin_00-003",
    ]
    # Every document numbers its own tokens, from zero.
    assert [sent.token_start for _, sents in cut for sent in sents] == [0, 11, 0, 13, 0, 13]
    assert [len(document["sentences"]) for document, _ in cut] == [2, 2, 2]


def test_a_long_sentence_gets_a_document_of_its_own(extract):
    doc = c.new_document("long", "Long", "long.pdf", "hand-written", "0")
    c.add_section(doc, "INTRO", "Introduction")
    c.add_sentence(doc, "INTRO", "prose", "Two tokens.")
    long_sentence = c.add_sentence(doc, "INTRO", "prose", "One two three four five six .")
    c.add_sentence(doc, "INTRO", "prose", "Eight nine.")
    documents = extract.build_documents(doc, split_on_spaces, "scierc", max_tokens=5)
    assert [[sent.sent_id for sent in sents] for _, sents in documents] == [
        ["long-S0001"],
        [long_sentence],
        ["long-S0003"],
    ]


def test_join_hyphenated_merges_only_a_hyphen_without_spaces(extract):
    text = "a state-of-the-art method: non-rigid, 3-7 and well - known"
    # spaCy-like pieces: hyphens between letters and digits are tokens of their own.
    pieces = re.finditer(r"[A-Za-z0-9]+|-|[:,]", text)
    spans = [(m.start(), m.end()) for m in pieces]
    joined = extract.join_hyphenated(text, spans)
    assert [text[a:b] for a, b in joined] == [
        "a",
        "state-of-the-art",
        "method",
        ":",
        "non-rigid",
        ",",
        "3-7",
        "and",
        "well",
        "-",
        "known",
    ]


def fake_prediction(base):
    """Entities and relations on "Bandt and Pompe introduced permutation entropy
    with embedding dimension m and delay tau.", as the model reports them."""
    permutation_entropy = (base + 4, base + 5)
    embedding_dimension = (base + 7, base + 8)
    m = (base + 9, base + 9)
    empty = [[], []]
    return {
        "predicted_ner": [
            empty[0],
            empty[1],
            [
                [permutation_entropy[0], permutation_entropy[1], "OtherScientificTerm", 1.25, 0.71],
                [embedding_dimension[0], embedding_dimension[1], "OtherScientificTerm", 2.0, 0.5],
                [m[0], m[1], "Metric", 3.0, 0.9],
            ],
            [],
            [],
            [],
        ],
        "predicted_relations": [
            [],
            [],
            [
                [
                    embedding_dimension[0],
                    embedding_dimension[1],
                    permutation_entropy[0],
                    permutation_entropy[1],
                    "USED-FOR",
                    0.9,
                    0.42,
                ],
                # An argument that is not a predicted entity: its type stays empty.
                [base + 12, base + 12, base + 3, base + 3, "COMPARE", 1.5, 0.33],
                # EVALUATE-FOR with a non-metric in front: plain, evaluate-for.
                [
                    permutation_entropy[0],
                    permutation_entropy[1],
                    embedding_dimension[0],
                    embedding_dimension[1],
                    "EVALUATE-FOR",
                    1.0,
                    0.6,
                ],
                # EVALUATE-FOR with a metric in front: plain, evaluate-for.
                [
                    m[0],
                    m[1],
                    embedding_dimension[0],
                    embedding_dimension[1],
                    "EVALUATE-FOR",
                    1.0,
                    0.8,
                ],
                # DyGIE++ repeats relations; exact repeats are dropped.
                [
                    embedding_dimension[0],
                    embedding_dimension[1],
                    permutation_entropy[0],
                    permutation_entropy[1],
                    "USED-FOR",
                    0.9,
                    0.42,
                ],
                # An entity related to itself is dropped.
                [
                    permutation_entropy[0],
                    permutation_entropy[1],
                    permutation_entropy[0],
                    permutation_entropy[1],
                    "USED-FOR",
                    5.0,
                    0.99,
                ],
            ],
            [],
            [],
            [],
        ],
    }


@pytest.fixture(scope="module")
def predicted(extract, doc):
    _, sents = extract.build_documents(doc, split_on_spaces, "scierc")[0]
    prediction = fake_prediction(sents[2].token_start)
    return sents, prediction


def test_rows_from_prediction_pass_the_contract(extract, doc, schema, labels, predicted, tmp_path):
    sents, prediction = predicted
    rows = extract.rows_from_prediction(prediction, sents, labels, schema, doc["paper_id"])

    assert [row["record_type"] for row in rows] == ["entity"] * 3 + ["relation"] * 4
    # Every row has exactly the keys of the contract. Their order is fixed by
    # write_assertions, so it is checked on the file.
    assert all(set(row) == set(c.ROW_KEYS) for row in rows)
    assert c.validate_rows(rows, c.sentence_index(doc), schema) == []

    out = tmp_path / "assertions.jsonl"
    c.write_assertions(rows, out, c.sentence_index(doc), schema)
    written = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert all(list(row) == list(c.ROW_KEYS) for row in written)
    assert written == rows

    entropy, dimension, m, used_for, compare, evaluated, _measured = rows

    assert (entropy["subject"], entropy["subject_type"]) == (
        "permutation entropy",
        "OtherScientificTerm",
    )
    assert (entropy["subject_start"], entropy["subject_end"]) == (27, 46)
    assert entropy["sent_id"] == "standin_00-S0005"
    assert entropy["paper_id"] == "standin_00"
    assert entropy["score"] == pytest.approx(0.71)
    assert (dimension["subject"], dimension["subject_type"]) == (
        "embedding dimension",
        "OtherScientificTerm",
    )
    assert (m["subject"], m["subject_type"], m["score"]) == ("m", "Metric", pytest.approx(0.9))

    # USED-FOR keeps the order of the model.
    assert (used_for["subject"], used_for["object"]) == (
        "embedding dimension",
        "permutation entropy",
    )
    assert (used_for["subject_type"], used_for["object_type"]) == (
        "OtherScientificTerm",
        "OtherScientificTerm",
    )
    assert (used_for["predicate"], used_for["raw_predicate"]) == ("used-for", "USED-FOR")
    assert (used_for["subject_start"], used_for["subject_end"]) == (52, 71)
    assert (used_for["object_start"], used_for["object_end"]) == (27, 46)
    assert used_for["object_sent_id"] == used_for["sent_id"] == "standin_00-S0005"
    assert (used_for["component"], used_for["stack"]) == ("dygiepp", "")
    assert used_for["score"] == pytest.approx(0.42)

    # COMPARE maps to a label this schema does not have: predicate left empty,
    # and the order is the model's.
    assert (compare["subject"], compare["object"]) == ("tau.", "introduced")
    assert (compare["predicate"], compare["raw_predicate"]) == ("compare", "COMPARE")
    assert (compare["subject_type"], compare["object_type"]) == ("", "")

    # EVALUATE-FOR keeps the model's order: the first span is the subject.
    assert (evaluated["subject"], evaluated["predicate"]) == (
        "permutation entropy",
        "evaluate-for",
    )
    assert (evaluated["object"], evaluated["raw_predicate"]) == (
        "embedding dimension",
        "EVALUATE-FOR",
    )
    assert (evaluated["subject_start"], evaluated["object_start"]) == (27, 52)
    assert (evaluated["subject_type"], evaluated["object_type"]) == (
        "OtherScientificTerm",
        "OtherScientificTerm",
    )


def test_evaluate_for_keeps_the_model_order_with_a_metric_first(
    extract, doc, labels, predicted, schema
):
    sents, prediction = predicted
    rows = extract.rows_from_prediction(prediction, sents, labels, schema, doc["paper_id"])
    metric_first = next(
        row for row in rows if row["raw_predicate"] == "EVALUATE-FOR" and row["subject"] == "m"
    )
    # No reversal, no measured-by special case: the adopted label map maps
    # EVALUATE-FOR plainly, and the model's first span stays the subject.
    assert (metric_first["subject"], metric_first["object"]) == ("m", "embedding dimension")
    assert metric_first["predicate"] == "evaluate-for"
    assert c.validate_rows(rows, c.sentence_index(doc), schema) == []


def test_no_prediction_gives_no_rows_and_that_is_valid(extract, doc, schema, labels):
    _, sents = extract.build_documents(doc, split_on_spaces, "scierc")[0]
    empty = {"predicted_ner": [[] for _ in sents], "predicted_relations": [[] for _ in sents]}
    rows = extract.rows_from_prediction(empty, sents, labels, schema, doc["paper_id"])
    assert rows == []
    assert c.validate_rows(rows, c.sentence_index(doc), schema) == []


def test_a_prediction_for_another_document_is_an_error(extract, doc, labels):
    _, sents = extract.build_documents(doc, split_on_spaces, "scierc")[0]
    shorter = {
        "predicted_ner": [[] for _ in sents],
        "predicted_relations": [[] for _ in sents][:-1],
    }
    with pytest.raises(ValueError, match="sentences"):
        extract.rows_from_prediction(shorter, sents, labels, None, doc["paper_id"])
