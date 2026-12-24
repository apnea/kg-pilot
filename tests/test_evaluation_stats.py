"""``kgp-eval stats`` on a small synthetic graph.

The graph is built here and every number was counted by hand before the code
ran on it; ``EXPECTED`` holds the counts.
"""

from __future__ import annotations

import json
from pathlib import Path

import eval_fixtures as fx
import kgp_contract as c
import pytest

from kgp.evaluation import graph_stats, tables

#: key, type: what ``entities.parquet`` lists.
ENTITIES = [
    ("svm", "Method"),
    ("forecasting", "Task"),
    ("sunspot dataset", "Dataset"),
    ("rmse", "Metric"),
    ("permutation entropy", "Concept"),
    ("embedding dimension", "Parameter"),
    ("support vector machine", "Method"),
    ("spss", "Software"),
]
#: subject, predicate, object, subject type, object type, papers, sentences.
#: ``arima`` is an endpoint the entity table does not list.
TRIPLES = [
    ("svm", "used-for", "forecasting", "Method", "Task", ["p1"], ["p1-S0002"]),
    ("svm", "evaluated-on", "sunspot dataset", "Method", "Dataset", ["p1"], ["p1-S0003"]),
    ("svm", "measured-by", "rmse", "Method", "Metric", ["p1"], ["p1-S0004"]),
    (
        "permutation entropy",
        "evaluated-on",
        "sunspot dataset",
        "Concept",
        "Dataset",
        ["p2"],
        ["p2-S0002"],
    ),
    (
        "embedding dimension",
        "parameter-of",
        "permutation entropy",
        "Parameter",
        "Concept",
        ["p2"],
        ["p2-S0003"],
    ),
    ("forecasting", "evaluated-on", "sunspot dataset", "Task", "Dataset", ["p2"], []),  # breaks
    # breaks: used-for wants a Concept or a Method as its subject
    ("permutation entropy", "used-for", "forecasting", "Dataset", "Task", ["p3"], []),
    ("support vector machine", "used-for", "forecasting", "Method", "Task", ["p3"], []),
    ("svm", "parameter-of", "rmse", "Method", "Metric", ["p3"], []),  # breaks, both ends
    ("arima", "compared-with", "svm", "Method", "Method", ["p3"], []),
]
#: Surface mentions in ``assertions.parquet``. Eleven distinct strings; ``SVM``
#: and ``svm`` are one after ``normalize()``, and so are ``forecasting`` and
#: ``Forecasting``; ``pe`` joins ``Permutation Entropy`` through the alias
#: table; so eight remain, as ``entities.parquet`` lists eight entities.
RAW = [
    "SVM",
    "svm",
    "Support vector machine",
    "forecasting",
    "Forecasting",
    "sunspot dataset",
    "RMSE",
    "pe",
    "Permutation Entropy",
    "embedding dimension",
    "spss",
]
EXPECTED = {
    "entities": 9,
    "entity_table_rows": 8,
    "endpoints_not_in_entity_table": 1,
    "triples": 10,
    "papers": 3,
    "entity_types": {
        "Concept": 1,
        "Dataset": 1,
        "Method": 3,
        "Metric": 1,
        "Parameter": 1,
        "Software": 1,
        "Task": 1,
    },
    "relation_labels": {
        "compared-with": 1,
        "evaluated-on": 3,
        "measured-by": 1,
        "parameter-of": 2,
        "used-for": 3,
    },
    "components": {"count": 2, "singletons": 1, "largest": 8, "share_in_largest": 8 / 9},
    "degrees": {
        "svm": 5,
        "forecasting": 4,
        "permutation entropy": 3,
        "sunspot dataset": 3,
        "rmse": 2,
        "arima": 1,
        "embedding dimension": 1,
        "support vector machine": 1,
        "spss": 0,
    },
    "breaking": 3,
    "per_relation_breaking": {"used-for": 1, "evaluated-on": 1, "parameter-of": 1},
}


def triple_rows(rename: dict[str, str] | None = None) -> list[dict]:
    rename = rename or {}
    rows = []
    for subject, predicate, obj, stype, otype, papers, sentences in TRIPLES:
        row = {
            "subject_key": subject,
            "predicate": predicate,
            "object_key": obj,
            "subject_type": stype,
            "object_type": otype,
            "paper_ids": papers,
            "sent_ids": sentences,
        }
        rows.append({rename.get(key, key): value for key, value in row.items()})
    return rows


def assertion_rows() -> list[dict]:
    rows = [{"record_type": "entity", "subject": mention} for mention in RAW]
    rows.append({"record_type": "relation", "subject": "pe", "object": "sunspot dataset"})
    rows.append({"record_type": "coref", "subject": "It", "object": "svm"})  # not a mention here
    return rows


def built(tmp_path, aliases=fx.ALIASES) -> Path:
    fx.make_repo(tmp_path, ("e1",), aliases=aliases)
    fx.write_entities(tmp_path, "e1", ENTITIES)
    fx.write_triples(tmp_path, "e1", triple_rows())
    fx.write_parquet(tmp_path / "out" / "e1" / "assertions.parquet", assertion_rows())
    return tmp_path


def stats_of(root, capsys) -> dict:
    done = fx.run_cli(["stats", "--exp", "e1"], root, capsys)
    assert done.code == 0, done.err
    return json.loads((root / "out" / "e1" / "stats.json").read_text())


def test_counts_and_type_histograms(tmp_path, capsys):
    stats = stats_of(built(tmp_path), capsys)
    for key in (
        "entities",
        "entity_table_rows",
        "endpoints_not_in_entity_table",
        "triples",
        "papers",
    ):
        assert stats[key] == EXPECTED[key], key
    assert stats["entity_types"] == EXPECTED["entity_types"]  # arima counts as a Method
    assert stats["relation_labels"] == EXPECTED["relation_labels"]
    assert stats["endpoint_types"]["Method -> Task"] == 2
    assert stats["endpoint_types"]["Method -> Metric"] == 2
    assert sum(stats["endpoint_types"].values()) == EXPECTED["triples"]


def test_components_and_the_share_in_the_largest(tmp_path, capsys):
    stats = stats_of(built(tmp_path), capsys)
    assert stats["components"] == EXPECTED["components"]  # spss is alone; the rest is one component


def test_the_ten_highest_degree_entities(tmp_path, capsys):
    stats = stats_of(built(tmp_path), capsys)
    hubs = stats["hubs"]
    assert [hub["entity"] for hub in hubs] == sorted(
        EXPECTED["degrees"], key=lambda key: (-EXPECTED["degrees"][key], key)
    )
    assert {hub["entity"]: hub["degree"] for hub in hubs} == EXPECTED["degrees"]
    svm = hubs[0]
    assert (svm["type"], svm["degree"], svm["as_subject"], svm["as_object"]) == ("Method", 5, 4, 1)
    assert hubs[-1] == {
        "entity": "spss",
        "display": "spss",
        "type": "Software",
        "degree": 0,
        "as_subject": 0,
        "as_object": 0,
    }
    assert len(hubs) <= graph_stats.TOP_DEGREES


def test_duplicate_rate(tmp_path, capsys):
    stats = stats_of(built(tmp_path), capsys)
    duplicates = stats["duplicates"]
    assert duplicates["raw_distinct_mentions"] == 11
    assert duplicates["normalized_distinct_mentions"] == 9  # two pairs merge
    assert duplicates["canonical_distinct_mentions"] == 8  # pe joins Permutation Entropy
    assert duplicates["canonical_entities"] == 8
    assert duplicates["rate"] == pytest.approx(1 - 8 / 11)
    assert duplicates["rate_after_normalize_only"] == pytest.approx(1 - 9 / 11)
    assert duplicates["entity_table_matches_alias_table"] is True
    assert (
        "Duplicate rate, one minus distinct canonical entities over distinct raw mentions: 0.273"
        in (tmp_path / "out" / "e1" / "stats.md").read_text()
    )


def test_duplicate_rate_when_a_table_disagrees_with_the_mentions(tmp_path, capsys):
    root = built(tmp_path, aliases=(*fx.ALIASES, ("svm", "support vector machine")))
    fx.write_entities(root, "e1", [("support vector machine", "Method"), ("forecasting", "Task")])
    stats = stats_of(root, capsys)
    duplicates = stats["duplicates"]
    assert duplicates["canonical_distinct_mentions"] == 7  # svm is now support vector machine
    assert duplicates["canonical_entities"] == 2
    assert duplicates["rate"] == pytest.approx(1 - 2 / 11)
    assert duplicates["entity_table_matches_alias_table"] is False
    assert "THEY DISAGREE" in (root / "out" / "e1" / "stats.md").read_text()


def test_entities_with_no_relation(tmp_path, capsys):
    stats = stats_of(built(tmp_path), capsys)
    alone = stats["entities_without_relation"]
    assert (alone["count"], alone["share"]) == (1, pytest.approx(1 / 9))
    assert alone["examples"] == [{"entity": "spss", "type": "Software"}]


def test_the_share_of_triples_that_break_the_schema(tmp_path, capsys):
    stats = stats_of(built(tmp_path), capsys)
    breaks = stats["schema_breaks"]
    assert (breaks["breaking"], breaks["triples"], breaks["share"]) == (3, 10, pytest.approx(0.3))
    assert breaks["per_relation"] == EXPECTED["per_relation_breaking"]
    assert "evaluated-on: subject is Task, not Concept or Method" in breaks["kinds"]
    assert "used-for: subject is Dataset, not Concept or Method" in breaks["kinds"]
    assert (
        "parameter-of: subject is Method, not Parameter; object is Metric, not Concept or Method"
        in breaks["kinds"]
    )
    # an empty expectation accepts anything, even an untyped endpoint; a
    # non-empty one does not; a predicate outside the schema has none to break
    loose = c.Schema(
        "loose",
        {"Method": "m", "Concept": "c", "Task": "t"},
        {"feels-like": {"description": "d", "subject": [], "object": ["Concept"]}},
    )
    assert (
        graph_stats.schema_break(
            loose, tables.Triple("x", "feels-like", "y", "", "Concept", (), ())
        )
        is None
    )
    assert (
        graph_stats.schema_break(loose, tables.Triple("x", "feels-like", "y", "", "", (), ()))
        == "object is untyped, not Concept"
    )
    assert (
        graph_stats.schema_break(
            loose, tables.Triple("x", "feels-like", "y", "Method", "Task", (), ())
        )
        == "object is Task, not Concept"
    )
    assert (
        graph_stats.schema_break(loose, tables.Triple("x", "raw/loves", "y", "x", "y", (), ()))
        is None
    )


def test_alternative_column_names_read_the_same(tmp_path, capsys):
    reference = stats_of(built(tmp_path / "primary"), capsys)
    other = tmp_path / "other"
    fx.make_repo(other, ("e1",), aliases=fx.ALIASES)
    # the contract's row-key spelling, and other spellings instead of keys
    fx.write_entities(
        other,
        "e1",
        [("SVM", "Method")] + [row for row in ENTITIES if row[0] != "svm"],
        columns=("entity", "entity_type"),
    )
    renamed = {
        "subject_key": "subject",
        "predicate": "relation",
        "object_key": "object",
        "paper_ids": "paper_id",
        "sent_ids": "sent_id",
    }
    rows = triple_rows(renamed)
    for row in rows:
        if row["subject"] == "svm":
            row["subject"] = "SVM"
        row["paper_id"] = row["paper_id"][0] if row["paper_id"] else None
        row["sent_id"] = row["sent_id"][0] if row["sent_id"] else None
    fx.write_triples(other, "e1", rows)
    fx.write_parquet(other / "out" / "e1" / "assertions.parquet", assertion_rows())
    same = stats_of(other, capsys)
    for key in (
        "entities",
        "triples",
        "entity_types",
        "relation_labels",
        "components",
        "schema_breaks",
    ):
        assert same[key] == reference[key], key
    assert [hub["entity"] for hub in same["hubs"]] == [hub["entity"] for hub in reference["hubs"]]
    assert (
        same["duplicates"]["canonical_distinct_mentions"]
        == reference["duplicates"]["canonical_distinct_mentions"]
    )


def test_a_table_without_a_needed_column_is_an_invalid_input(tmp_path, capsys):
    root = built(tmp_path)
    rows = triple_rows()
    for row in rows:
        del row["object_key"]
    fx.write_triples(root, "e1", rows)
    done = fx.run_cli(["stats", "--exp", "e1"], root, capsys)
    assert done.code == 4
    assert "out/e1/triples.parquet: no column for 'object_key'" in done.err
    assert "looked for object_key, object_canonical_key" in done.err
    assert "columns are subject_key, predicate" in done.err


def test_a_raw_predicate_is_counted_apart_and_never_as_a_break(tmp_path, capsys):
    root = built(tmp_path)
    rows = [
        *triple_rows(),
        {"subject_key": "svm", "predicate": "raw/was-evaluated-on", "object_key": "rmse"},
    ]
    fx.write_triples(root, "e1", rows)
    stats = stats_of(root, capsys)
    assert stats["triples"] == 11
    assert stats["schema_breaks"]["breaking"] == EXPECTED["breaking"]  # unchanged
    assert stats["outside_schema"] == {"count": 1, "share": pytest.approx(1 / 11)}
    text = (root / "out" / "e1" / "stats.md").read_text()
    assert "1 of 11 (0.091) triple(s) carry a predicate outside the schema (raw/...)" in text
    assert stats["relation_labels"]["raw/was-evaluated-on"] == 1


def test_rows_without_a_label_are_left_out_and_counted(tmp_path, capsys):
    root = built(tmp_path)
    fx.write_triples(
        root,
        "e1",
        [*triple_rows(), {"subject_key": "svm", "predicate": "", "object_key": "rmse"}],
    )
    stats = stats_of(root, capsys)
    assert stats["triples"] == 10 and stats["rows_without_label"] == 1
    assert (
        "1 row(s) without an edge label left out" in (root / "out" / "e1" / "stats.md").read_text()
    )


def test_stats_markdown_shows_the_numbers(tmp_path, capsys):
    root = built(tmp_path)
    stats_of(root, capsys)
    text = (root / "out" / "e1" / "stats.md").read_text()
    assert "Entities: 9 (8 in entities.parquet, 1 endpoints it does not list)" in text
    assert (
        "Connected components: 2 (1 are a lone entity). Largest: 8 of 9 entities (0.889)." in text
    )
    assert "3 of 10 (0.300)" in text
    assert "| svm | Method | 5 | 4 | 1 |" in text
