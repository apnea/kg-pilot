"""The defensive parquet reader: what it relies on when column names vary.

``kgp.evaluation.tables`` documents the columns the evaluation relies on.
These tests pin that contract from both sides: which spellings are understood,
and what happens when a needed column is not there.
"""

from __future__ import annotations

from pathlib import Path

import eval_fixtures as fx
import kgp_contract as c
import numpy as np
import pytest

from kgp.evaluation import tables
from kgp.evaluation.errors import InvalidInput, MissingInput

_PATH = Path(__file__).resolve()


def row(**cells) -> dict:
    return cells


# ------------------------------------------------------------- cells


def test_cells_become_plain_python_values(tmp_path):
    path = fx.write_parquet(
        tmp_path / "t.parquet",
        [
            row(a="x", n=7, f=1.5, off=12, keep=None, lst=["p", "q"]),
            row(a=None, n=None, f=None, off=None, keep=True, lst=[]),
        ],
    )
    table = tables.read_table(path)
    assert table.columns == ["a", "n", "f", "off", "keep", "lst"]
    assert table.rows[0] == {"a": "x", "n": 7, "f": 1.5, "off": 12, "keep": None, "lst": ["p", "q"]}
    assert table.rows[1]["a"] is None and table.rows[1]["n"] is None  # null, never NaN


def test_text_to_int_and_strings():
    assert tables.text(None) == "" and tables.text("") == ""
    assert tables.text(7) == "7" and tables.text(7.0) == "7" and tables.text(0.5) == "0.5"
    assert tables.text(["a", "b"]) == "a|b"
    assert tables.clean("  x y ") == "x y"
    assert tables.to_int(None) is None and tables.to_int(True) is None
    assert tables.to_int(6) == 6 and tables.to_int(6.0) == 6 and tables.to_int(" 6 ") == 6
    assert tables.to_int(6.5) is None and tables.to_int("six") is None
    assert tables.strings(None) == []
    assert tables.strings("p1-S0001") == ["p1-S0001"]  # an id has no separator in it
    assert tables.strings("a|b, c;d") == ["a", "b", "c", "d"]
    assert tables.strings(np.array(["a", "b"])) == ["a", "b"]
    assert tables.strings([{"sent_id": "p-S0001"}, {"paper_id": "p"}]) == ["p-S0001", "p"]
    assert tables.strings({"x": 1}) == []


def test_paper_of_a_sentence_id():
    assert tables.paper_of("2312.00964v3-S0001") == "2312.00964v3"
    assert tables.paper_of("a-S12345") == "a"
    assert tables.paper_of("S0001") is None  # no paper part
    assert tables.paper_of("p1") is None


# ----------------------------------------------------------- columns


def test_names_match_ignoring_case_underscores_and_hyphens():
    table = tables.Table(_PATH, ["Sent ID", "subjectKey", "Object-Type"], [])
    assert table.find(("sent_id",)) == "Sent ID"
    assert table.find(("subject_key", "subject")) == "subjectKey"
    assert table.find(("object_key", "object_type")) == "Object-Type"
    assert table.find(("predicate",)) is None
    assert table.find(("object_type",), exclude=("Object-Type",)) is None  # already taken


def test_a_missing_required_column_names_the_candidates():
    table = tables.Table(_PATH, ["subject", "predicate"], [])
    with pytest.raises(InvalidInput) as caught:
        table.need("object_key", tables.TRIPLE_FIELDS["object_key"])
    message = str(caught.value)
    assert "no column for 'object_key'" in message
    assert "looked for object_key, object_canonical_key, object_canonical" in message
    assert "columns are subject, predicate" in message


def test_resolve_keeps_optional_fields_out_when_absent():
    table = tables.Table(_PATH, ["s", "p", "o"], [])  # the shortest spellings
    columns = tables.resolve(
        table, tables.TRIPLE_FIELDS, ("subject_key", "predicate", "object_key")
    )
    assert columns == {"subject_key": "s", "predicate": "p", "object_key": "o"}
    assert "papers" not in columns and "sentences" not in columns


def test_a_column_serves_one_field_only(tmp_path):
    # ``subject`` can be a key; it is then not also taken as the display
    path = fx.write_parquet(tmp_path / "e.parquet", [row(subject="svm", subject_type="Method")])
    table = tables.read_table(path)
    columns = tables.resolve(table, tables.ENTITY_FIELDS, ("key", "type"))
    assert columns == {"key": "subject", "type": "subject_type"}
    assert "display" not in columns


# ------------------------------------------------------------- tables


def test_a_missing_table_is_a_missing_input(tmp_path):
    with pytest.raises(MissingInput, match=r"triples\.parquet"):
        tables.read_triples(tmp_path / "triples.parquet", c.AliasTable())


def test_keys_are_reduced_through_the_alias_table_whatever_the_table_stores(tmp_path):
    aliases = c.AliasTable({"svm": "support vector machine", "pe": "permutation entropy"})
    raw = fx.write_parquet(
        tmp_path / "raw.parquet",
        [
            tables_row("svm", "used-for", "forecasting"),
            tables_row("SVM", "evaluated-on", "sunspot dataset"),
        ],
    )
    spelled = fx.write_parquet(
        tmp_path / "spelled.parquet",
        [
            tables_row("support vector machine", "used-for", "forecasting"),
            tables_row("Support Vector Machine", "evaluated-on", "Sunspot dataset"),
        ],
    )

    def keys(table: Path) -> set[tuple[str, str, str]]:
        return {
            (t.subject, t.predicate, t.object) for t in tables.read_triples(table, aliases).triples
        }

    assert (
        keys(raw)
        == keys(spelled)
        == {
            ("support vector machine", "used-for", "forecasting"),
            ("support vector machine", "evaluated-on", "sunspot dataset"),
        }
    )


def tables_row(subject: str, predicate: str, obj: str, **more) -> dict:
    return {"subject_key": subject, "predicate": predicate, "object_key": obj, **more}


def test_types_come_from_the_row_then_the_entity_table_then_nothing(tmp_path):
    entities = tables.read_entity_table(
        fx.write_entities(tmp_path, "e1", [("svm", "Method"), ("forecasting", "Task")]),
        c.AliasTable(),
    )
    path = fx.write_triples(
        tmp_path,
        "e1",
        [tables_row("svm", "used-for", "forecasting"), tables_row("svm", "used-for", "clustering")],
    )
    triples = tables.read_triples(path, c.AliasTable(), entities.types).triples
    assert (triples[0].subject_type, triples[0].object_type) == ("Method", "Task")
    assert (triples[1].subject_type, triples[1].object_type) == ("Method", "")  # not in the table
    typed = fx.write_triples(
        tmp_path / "typed",
        "e1",
        [tables_row("svm", "used-for", "forecasting", subject_type="Concept", object_type="Task")],
    )
    (one,) = tables.read_triples(typed, c.AliasTable(), entities.types).triples
    assert one.subject_type == "Concept"  # the row wins


@pytest.mark.parametrize(
    "cells, papers, sentences",
    [
        (
            {"paper_ids": ["p1", "p2"], "sent_ids": ["p1-S0002", "p2-S0001"]},
            ("p1", "p2"),
            ("p1-S0002", "p2-S0001"),
        ),
        (
            {"paper_id": "p1", "sent_id": "p1-S0002"},
            ("p1",),
            ("p1-S0002",),
        ),  # the singular spellings
        ({"sent_ids": ["p3-S0007"]}, ("p3",), ("p3-S0007",)),  # the paper is read off the sentence
        ({}, (), ()),
        (
            {"evidence": [{"sent_id": "p4-S0001"}, {"sent_id": "p4-S0009"}]},
            ("p4",),
            ("p4-S0001", "p4-S0009"),
        ),
        (
            {"provenance": "p5-S0001 p5-S0004"},
            ("p5",),
            ("p5-S0001", "p5-S0004"),
        ),  # one separated string
        ({"papers": "p1", "sentences": "p1-S0002"}, ("p1",), ("p1-S0002",)),
    ],
)
def test_provenance_in_whatever_shape_the_table_uses(tmp_path, cells, papers, sentences):
    path = fx.write_triples(tmp_path, "e1", [tables_row("a", "used-for", "b", **cells)])
    (triple,) = tables.read_triples(path, c.AliasTable()).triples
    assert (triple.papers, triple.sentences) == (papers, sentences)


def test_rows_without_a_label_are_counted_not_read(tmp_path):
    path = fx.write_triples(
        tmp_path,
        "e1",
        [
            tables_row("a", "", "b"),
            tables_row("", "used-for", "b"),
            tables_row("a", "used-for", "c"),
        ],
    )
    table = tables.read_triples(path, c.AliasTable())
    assert len(table.triples) == 1 and table.unlabeled == 2
    assert table.has_papers is False and table.has_sentences is False
    assert table.columns == ["subject_key", "predicate", "object_key"]


def test_the_entity_table_keeps_the_first_type_and_counts_the_rest(tmp_path):
    path = fx.write_parquet(
        tmp_path / "entities.parquet",
        [
            {"key": "svm", "type": "Method", "display": "SVM", "n": 3},
            {"key": "SVM", "type": "Concept", "display": "svm", "n": 2},
            {"key": "  ", "type": "Task", "display": "", "n": 1},
        ],
    )
    entities = tables.read_entity_table(path, c.AliasTable())
    assert entities.types == {"svm": "Method"}
    assert entities.displays == {"svm": "SVM"} and entities.counts == {"svm": 2}
    aliases = c.AliasTable({"svm": "support vector machine"})
    assert tables.read_entity_table(path, aliases).types == {"support vector machine": "Method"}


def test_a_readable_spelling_for_a_key():
    # keys are canonical, so that is what is asked for; the alias table's spelling wins
    aliases = c.AliasTable({"svm": "Support Vector Machine"})
    canonical = "support vector machine"
    assert aliases.key("SVM") == canonical
    assert tables.display_of(canonical, aliases, {canonical: "SVM"}) == "Support Vector Machine"
    assert (
        tables.display_of("lstm", aliases, {"lstm": "LSTM"}) == "LSTM"
    )  # no alias: the table's spelling
    assert tables.display_of("pe", aliases) == "pe"  # nothing known: the key
