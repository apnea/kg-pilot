"""``kgp-eval score`` on the hand-worked scenario, and the rules around it.

``eval_fixtures.score_case`` writes the scenario; ``EXPECTED_SCORE`` holds
the numbers that were worked out by hand before the code ran on it.
"""

from __future__ import annotations

import json
from pathlib import Path

import eval_fixtures as fx
import kgp_contract as c
import pytest
from pyarrow import parquet as pq

from kgp.evaluation import grading, xlsx
from kgp.evaluation.metrics import Z_95, wilson

MEASURES = ("precision", "recall", "f1")


def scored(tmp_path, capsys, **options) -> tuple[dict, Path]:
    """The scenario, scored. ``options`` go to ``eval_fixtures.score_case``."""
    root = fx.score_case(tmp_path, **options)
    done = fx.run_cli(["score", "--exp", "e1"], root, capsys)
    assert done.code == 0, done.err
    return json.loads((root / "out" / "e1" / "scores.json").read_text()), root


def counts(result: dict, kind: str, level: str) -> tuple[int, int, int]:
    got = result["counts"][kind][level]
    return got["tp"], got["fp"], got["fn"]


def test_score_reproduces_the_hand_worked_numbers(tmp_path, capsys):
    result, _ = scored(tmp_path, capsys)
    expected = fx.EXPECTED_SCORE
    assert result["gold_papers"] == ["a"]
    assert result["scope_sentences"] == 5
    assert result["gold_mentions"] == expected["gold_mentions"]
    assert result["system_mentions_in_scope"] == expected["system_mentions_in_scope"]
    assert result["system_rows"] == expected["system_rows"]
    assert counts(result, "entity", "strict") == expected["entity"]["strict"]
    assert counts(result, "entity", "lenient") == expected["entity"]["lenient"]
    assert counts(result, "relation", "strict") == expected["relation"]["strict"]
    assert counts(result, "relation", "lenient") == expected["relation"]["lenient"]
    assert (
        result["label_accuracy"]["correct"],
        result["label_accuracy"]["lenient_matches"],
    ) == expected["label"]


def test_every_measure_carries_its_own_wilson_interval(tmp_path, capsys):
    result, _ = scored(tmp_path, capsys)
    strict, lenient = (
        result["measures"]["entity"]["strict"],
        result["measures"]["entity"]["lenient"],
    )
    # entity strict: TP 8, FP 5, FN 5, so precision, recall and F1 are each 8 of 13
    for name in MEASURES:
        assert strict[name]["point"] == pytest.approx(8 / 13)
        assert strict[name]["low"] == pytest.approx(0.355, abs=6e-4)
        assert strict[name]["high"] == pytest.approx(0.823, abs=6e-4)
        assert lenient[name]["point"] == pytest.approx(12 / 13)
        assert (lenient[name]["low"], lenient[name]["high"]) == wilson(12, 13, Z_95)
    relation = result["measures"]["relation"]
    assert relation["strict"]["precision"]["point"] == pytest.approx(4 / 7)
    assert relation["strict"]["recall"]["point"] == pytest.approx(4 / 6)
    assert relation["strict"]["f1"]["point"] == pytest.approx(8 / 13)
    assert relation["strict"]["f1"]["support"] == 6.5  # TP + (FP + FN) / 2
    assert relation["strict"]["f1"]["low"] == wilson(4, 6.5)[0]
    assert relation["lenient"]["recall"]["point"] == 1.0
    for kind in ("entity", "relation"):
        for level in ("strict", "lenient"):
            for name in MEASURES:
                estimate = result["measures"][kind][level][name]
                assert estimate["low"] <= estimate["point"] <= estimate["high"]


def test_label_accuracy_is_the_share_of_lenient_matches_with_the_right_predicate(tmp_path, capsys):
    result, _ = scored(tmp_path, capsys)
    accuracy = result["label_accuracy"]
    assert (accuracy["correct"], accuracy["lenient_matches"]) == (5, 6)
    assert accuracy["accuracy"]["point"] == pytest.approx(5 / 6)
    assert (accuracy["accuracy"]["low"], accuracy["accuracy"]["high"]) == wilson(5, 6)
    # the unmapped relation and the reversed one: one is a lenient match with no label
    relations = result["per_label"]["relation"]
    assert relations["evaluated-on"]["label_correct"] == 1  # of 2 lenient matches
    assert relations["evaluated-on"]["label_accuracy"]["point"] == pytest.approx(0.5)
    assert relations["parameter-of"]["label_correct"] == 2


def test_per_label_breakdown(tmp_path, capsys):
    result, _ = scored(tmp_path, capsys)
    entity = result["per_label"]["entity"]
    assert (
        entity["Concept"]["gold"],
        entity["Concept"]["matched_strict"],
        entity["Concept"]["matched_lenient"],
    ) == (7, 3, 6)
    assert entity["Concept"]["unmatched_system"] == 2  # two unmatched system Concept mentions
    assert (entity["Dataset"]["gold"], entity["Dataset"]["matched_strict"]) == (2, 1)
    assert entity["Dataset"]["unmatched_system"] == 1  # "Permutation entropy" typed Dataset
    assert (entity["Parameter"]["gold"], entity["Parameter"]["matched_strict"]) == (2, 2)
    assert entity["Task"] == {
        "gold": 0,
        "matched_strict": 0,
        "matched_lenient": 0,
        "recall_strict": {"point": None, "low": None, "high": None, "support": 0},
        "recall_lenient": {"point": None, "low": None, "high": None, "support": 0},
        "unmatched_system": 1,
    }
    relations = result["per_label"]["relation"]
    assert (relations["evaluated-on"]["gold"], relations["evaluated-on"]["matched_strict"]) == (
        2,
        1,
    )
    assert relations["variant-of"]["unmatched_system"] == 1  # the reversed, mislabelled one
    assert relations[""]["unmatched_system"] == 1  # the unmapped system relation
    # every schema label has a row, so a reader can tell "no gold" from "missing"
    assert set(relations) >= set(fx.SCHEMA["relations"]) | {""}
    assert set(entity) >= set(fx.SCHEMA["entities"])


def test_scope_restriction_counts_in_both_directions(tmp_path, capsys):
    with_outside, _ = scored(tmp_path, capsys)
    assert with_outside["system_rows"]["outside_scope"] == 6
    # the same scenario without the rows outside the scope scores the same
    without, _ = scored(tmp_path / "plain", capsys, outside=False)
    assert without["counts"] == with_outside["counts"]
    assert without["measures"] == with_outside["measures"]
    assert without["system_rows"]["outside_scope"] == 0
    # the other direction: a narrower scope file removes gold and system rows alike
    narrow = fx.score_case(tmp_path / "narrow")
    fx.write_scope(narrow, "a", ["a-S0002"])
    done = fx.run_cli(["score", "--exp", "e1"], narrow, capsys)
    assert done.code == 0, done.err
    result = json.loads((narrow / "out" / "e1" / "scores.json").read_text())
    assert result["scope_sentences"] == 1
    assert result["gold_mentions"] == {"entity": 2, "relation": 0}
    assert result["system_mentions_in_scope"] == {"entity": 3, "relation": 0}
    assert counts(result, "entity", "strict") == (1, 2, 1)
    assert counts(result, "entity", "lenient") == (2, 1, 0)
    assert result["system_rows"]["outside_scope"] == 24  # 27 rows, 3 left in the scope


def test_a_gold_row_outside_the_scope_is_ignored_with_a_warning(tmp_path, capsys):
    result, _ = scored(
        tmp_path,
        capsys,
        gold_extra=[("a-S0008", "permutation entropy", "Concept", "", "", "")],
    )
    assert result["gold_mentions"] == fx.EXPECTED_SCORE["gold_mentions"]  # the row is not counted
    assert any(
        "1 gold row(s) of a are outside the scope" in warning for warning in result["warnings"]
    )
    assert counts(result, "entity", "strict") == (8, 5, 5)


def test_a_paper_without_a_gold_file_is_not_scored(tmp_path, capsys):
    result, _ = scored(tmp_path, capsys)
    assert result["gold_papers"] == ["a"]
    assert result["system_rows"]["outside_scope"] == 6  # three of them are paper b's rows
    # give paper b a gold file of its own: its rows come into the score
    fx.write_scope(tmp_path, "b", ["b-S0002", "b-S0003"])
    fx.write_gold(tmp_path, [("b", "b-S0003", "rmse", "Metric", "", "", "")], paper_id="b")
    done = fx.run_cli(["score", "--exp", "e1"], tmp_path, capsys)
    assert done.code == 0, done.err
    result = json.loads((tmp_path / "out" / "e1" / "scores.json").read_text())
    assert result["gold_papers"] == ["a", "b"]
    assert result["gold_mentions"]["entity"] == 14
    assert result["system_mentions_in_scope"]["entity"] == 15  # b's two entities now count
    assert result["system_rows"]["outside_scope"] == 3  # only paper a's out-of-scope rows remain


def test_ambiguous_gold_texts_are_listed_and_the_first_occurrence_is_used(tmp_path, capsys):
    result, root = scored(tmp_path, capsys)
    listed = (root / "out" / "e1" / "gold_ambiguities.txt").read_text()
    assert listed.count("ambiguous\ta\ta-S0007\t") == 2  # "PE" as subject and as object
    assert "ambiguous\ta\ta-S0007\tsubject\t2\tPE" in listed
    assert result["gold_ambiguities"] == {"ambiguous": 2, "not found": 0}
    assert (
        "2 gold entity text(s) occur more than once"
        in (root / "out" / "e1" / "scores.md").read_text()
    )


def test_a_gold_text_missing_from_its_sentence_counts_as_a_miss(tmp_path, capsys):
    result, root = scored(
        tmp_path,
        capsys,
        gold_extra=[("a-S0002", "Fuzzy entropy", "Concept", "", "", "")],
    )
    assert result["gold_ambiguities"]["not found"] == 1
    assert result["gold_mentions"]["entity"] == 14
    assert counts(result, "entity", "strict") == (8, 5, 6)  # one more gold, one more miss
    assert (
        "not found\ta\ta-S0002\tsubject\t0\tFuzzy entropy"
        in (root / "out" / "e1" / "gold_ambiguities.txt").read_text()
    )


def test_both_sides_go_through_the_alias_table(tmp_path, capsys):
    """``SampEn`` (system) matches ``sample entropy`` (gold) only through the
    alias table, strictly, although they share no token."""
    with_aliases, _ = scored(tmp_path, capsys)
    none = tmp_path / "noaliases"
    without, _ = scored(none, capsys, aliases=())
    assert counts(with_aliases, "entity", "strict") == (8, 5, 5)
    assert counts(without, "entity", "strict") == (7, 6, 6)  # SampEn no longer matches
    # "PE" and "weighted PE" still match without aliases: their keys are equal on both sides
    assert counts(without, "entity", "lenient") == (11, 2, 2)  # not even leniently: no shared token
    assert without["counts"]["relation"] == with_aliases["counts"]["relation"]


def test_system_relation_endpoints_are_the_graph_mentions(tmp_path, capsys):
    """A coreference-resolved subject is matched by what it was resolved to."""
    fx.make_repo(tmp_path, ("e1",))
    sentences = [("ABS", "prose", "Permutation entropy is used for forecasting and it works.")]
    doc = fx.write_paper(tmp_path, "p", [("ABS", "Abstract", None)], sentences)
    fx.write_scope(tmp_path, "p", ["p-S0001"])
    fx.write_gold(
        tmp_path,
        [("p", "p-S0001", "Permutation entropy", "Concept", "used-for", "forecasting", "Task")],
        paper_id="p",
    )
    schema = c.load_schema(str(tmp_path / "schema" / "schema_v1.json"))
    rows = fx.assertion_rows(doc, schema, "e1", [], [])
    rows.append(
        c.relation(
            "p",
            "p-S0001",
            "rel",
            "it",
            "forecasting",
            "used-for",
            "is used for",
            "Concept",
            "Task",
            subject_resolved="Permutation entropy",
        )
    )
    rows[-1]["stack"] = "e1"
    fx.write_assertions(tmp_path, "e1", rows)
    done = fx.run_cli(["score", "--exp", "e1"], tmp_path, capsys)
    assert done.code == 0, done.err
    result = json.loads((tmp_path / "out" / "e1" / "scores.json").read_text())
    assert counts(result, "relation", "strict") == (1, 0, 0)  # "it" alone would not have matched
    assert counts(result, "relation", "lenient") == (1, 0, 0)
    assert counts(result, "entity", "strict") == (0, 0, 2)  # entity rows only, and there are none


def test_unmapped_system_relations_are_reported(tmp_path, capsys):
    result, _ = scored(tmp_path, capsys)
    assert any("no mapped predicate" in warning for warning in result["warnings"])
    assert "Label accuracy" in (tmp_path / "out" / "e1" / "scores.md").read_text()


#: (id, subject, predicate, object, sentence, paper_id, stacks, kind, verdict, note)
MAPPED = [
    ("t-01", "svm", "used-for", "forecasting", "s", "p", "e1", "mapped", "accept", ""),
    ("t-02", "svm", "used-for", "classification", "s", "p", "e1", "mapped", "reject", ""),
    ("t-03", "svm", "used-for", "regression", "s", "p", "e1", "mapped", "unsure", ""),
    ("t-04", "svm", "used-for", "clustering", "s", "p", "e1", "mapped", "Accept", ""),  # case
    ("t-05", "pe", "used-for", "forecasting", "s", "p", "e1|e9", "mapped", "accept", ""),
    ("t-06", "pe", "used-for", "clustering", "s", "p", "e9", "mapped", "accept", ""),  # e9 only
    ("t-07", "pe", "used-for", "regression", "s", "p", "e9", "mapped", "reject", ""),  # e9 only
    ("t-08", "pe", "used-for", "x", "s", "p", "e1", "mapped", "maybe", ""),  # unreadable
    ("t-09", "pe", "used-for", "y", "s", "p", "e1", "mapped", "", ""),  # not graded yet
]
RAW = [
    ("t-11", "svm", "raw/was-evaluated-on", "sunspot dataset", "s", "p", "e1", "raw", "accept", ""),
    ("t-12", "pe", "raw/depends-on", "the delay", "s", "p", "e1", "raw", "accept", ""),
    ("t-13", "lstm", "raw/works-with", "svm", "s", "p", "e1", "raw", "accept", ""),
    ("t-14", "svm", "raw/is-faster-than", "lstm", "s", "p", "e1", "raw", "reject", ""),
]
#: Seven mapped rows and four raw rows are e1's (the other two mapped are e9's alone).
SIZES = {"e1": {"mapped": {"sample": 7, "frame": 59}, "raw": {"sample": 4, "frame": 400}}}


def write_grading_sheet(root: Path, rows: list[tuple], sample: dict | None = None) -> Path:
    """The sheet, its csv twin, and (unless ``sample`` is ``None``) its sample file."""
    path = root / "out" / "grading" / "grading_sheet.xlsx"
    xlsx.write_sheet(path, grading.GRADING_COLUMNS, rows, title="grading")
    if sample is not None:
        grading.sizes_path(path).write_text(
            json.dumps({"seed": 1, "mapped_per_stack": 80, "raw_per_stack": 30, "stacks": sample})
        )
    return path


@pytest.mark.parametrize("twin", ["xlsx", "csv"])
def test_graded_precision_comes_from_mapped_rows_only(tmp_path, capsys, twin):
    _, root = scored(tmp_path, capsys)
    path = write_grading_sheet(root, MAPPED + RAW, SIZES)
    (path if twin == "csv" else path.with_suffix(".csv")).unlink()  # one of the two is left
    done = fx.run_cli(["score", "--exp", "e1"], root, capsys)
    assert done.code == 0, done.err
    result = json.loads((root / "out" / "e1" / "scores.json").read_text())
    graded = result["graded_precision"]
    assert (graded["accepted"], graded["rejected"], graded["unsure"], graded["unreadable"]) == (
        3,
        1,
        1,
        1,
    )
    assert (graded["rows"], graded["graded"], graded["sample"], graded["frame"]) == (7, 4, 7, 59)
    assert graded["precision"]["point"] == pytest.approx(0.75)
    assert graded["comparable"] is False and graded["minimum_rows"] == 30  # 4 graded rows
    assert graded["sizes_from"].endswith("out/grading/grading_sheet.sample.json")
    # the raw rows have their own name and are not in the number above
    raw = result["raw_edge_precision"]
    assert (raw["accepted"], raw["rejected"], raw["graded"], raw["sample"], raw["frame"]) == (
        3,
        1,
        4,
        4,
        400,
    )
    assert raw["precision"]["point"] == pytest.approx(0.75)
    assert "comparable" not in raw  # the too-small rule is about graded mapped rows
    text = (root / "out" / "e1" / "scores.md").read_text()
    assert "accepted 3, rejected 1, unsure 1 (left out), unreadable 1: 0.750" in text
    assert "graded 4 of a sample of 7, from a frame of 59. Too small to compare" in text
    assert "Raw-edge precision (graded raw rows, kept apart from graded precision)" in text
    assert "graded 4 of a sample of 4, from a frame of 400" in text
    assert "(too small to compare: fewer than 30)" in done.out


def test_raw_verdicts_never_enter_graded_precision(tmp_path, capsys):
    _, root = scored(tmp_path, capsys)
    write_grading_sheet(root, MAPPED + RAW, SIZES)
    fx.run_cli(["score", "--exp", "e1"], root, capsys)
    first = json.loads((root / "out" / "e1" / "scores.json").read_text())
    flipped = [(*row[:7], "raw", "reject" if row[8] == "accept" else "accept", "") for row in RAW]
    write_grading_sheet(root, [*MAPPED, *flipped], SIZES)
    fx.run_cli(["score", "--exp", "e1"], root, capsys)
    second = json.loads((root / "out" / "e1" / "scores.json").read_text())
    assert first["graded_precision"] == second["graded_precision"]  # not moved by the raw rows
    assert (
        first["raw_edge_precision"]["accepted"] == 3
        and second["raw_edge_precision"]["accepted"] == 1
    )


def test_the_sizes_fall_back_to_the_triples_table_without_a_sample_file(tmp_path, capsys):
    _, root = scored(tmp_path, capsys)
    write_grading_sheet(root, MAPPED + RAW)  # no sample file
    mapped = [("m", "used-for", f"t{i}") for i in range(59)]
    raw = [("m", f"raw/phrase-{i}", "t") for i in range(400)]
    fx.write_triples(
        root,
        "e1",
        [{"subject_key": s, "predicate": p, "object_key": o} for s, p, o in mapped + raw],
    )
    done = fx.run_cli(["score", "--exp", "e1"], root, capsys)
    assert done.code == 0, done.err
    result = json.loads((root / "out" / "e1" / "scores.json").read_text())
    assert (
        "out/e1/triples.parquet; the sheet has no sample file"
        in result["graded_precision"]["sizes_from"]
    )
    # the frames are counted; the samples are the rows the stack stands on
    assert (result["graded_precision"]["sample"], result["graded_precision"]["frame"]) == (7, 59)
    assert (result["raw_edge_precision"]["sample"], result["raw_edge_precision"]["frame"]) == (
        4,
        400,
    )


def test_without_a_grading_sheet_both_precisions_are_absent_not_zero(tmp_path, capsys):
    result, root = scored(tmp_path, capsys)
    assert result["graded_precision"] is None and result["raw_edge_precision"] is None
    assert "No grading sheet with verdicts" in (root / "out" / "e1" / "scores.md").read_text()


@pytest.mark.parametrize("graded_rows, comparable", [(29, False), (30, True)])
def test_the_too_small_rule_is_thirty_graded_mapped_rows(tmp_path, capsys, graded_rows, comparable):
    _, root = scored(tmp_path, capsys)
    rows = [
        (
            f"t-{i:03d}",
            "svm",
            "used-for",
            f"task {i}",
            "s",
            "p",
            "e1",
            "mapped",
            "accept" if i < graded_rows else "unsure",
            "",
        )
        for i in range(40)
    ]
    write_grading_sheet(
        root,
        rows,
        {"e1": {"mapped": {"sample": 40, "frame": 1000}, "raw": {"sample": 0, "frame": 0}}},
    )
    done = fx.run_cli(["score", "--exp", "e1"], root, capsys)
    assert done.code == 0, done.err
    result = json.loads((root / "out" / "e1" / "scores.json").read_text())
    graded = result["graded_precision"]
    assert (graded["graded"], graded["comparable"]) == (graded_rows, comparable)
    text = (root / "out" / "e1" / "scores.md").read_text()
    assert ("Too small to compare: fewer than 30 graded rows." in text) is not comparable
    assert ("(too small to compare: fewer than 30)" in done.out) is not comparable


def test_the_grading_sheet_can_be_named(tmp_path, capsys):
    _, root = scored(tmp_path, capsys)
    xlsx.write_sheet(
        root / "elsewhere.xlsx",
        grading.GRADING_COLUMNS,
        [("t-01", "a", "used-for", "b", "s", "p", "e1", "mapped", "accept", "")],
        title="grading",
    )
    done = fx.run_cli(
        ["score", "--exp", "e1", "--grading", str(root / "elsewhere.xlsx")], root, capsys
    )
    assert done.code == 0, done.err
    result = json.loads((root / "out" / "e1" / "scores.json").read_text())
    assert result["graded_precision"]["accepted"] == 1
    assert result["graded_precision"]["frame"] is None  # no sample file and no triples.parquet
    assert "nowhere" in result["graded_precision"]["sizes_from"]
    done = fx.run_cli(["score", "--exp", "e1", "--grading", str(root / "nope.xlsx")], root, capsys)
    assert done.code == 3 and "nope.xlsx" in done.err


# ------------------------------------------------- phrase=referent (rule 3)

EXAMPLE_6 = (
    "In the original work classifying this dataset the authors found at a best "
    "performance of approximately 98% using a ResNet with 41 layers and 1.4 million parameters."
)
REFERENCE = "this dataset=Panoradio data set"


def reference_case(root, resolved: bool) -> Path:
    """Worked example 6 against a stack that did, or did not, resolve the
    reference with a coreference step."""
    fx.make_repo(root, ("e1",))
    doc = fx.write_paper(root, "ref", [("ABS", "Abstract", None)], [("ABS", "abstract", EXAMPLE_6)])
    fx.write_scope(root, "ref", ["ref-S0001"])
    fx.write_gold(
        root,
        [
            ("ref", "ref-S0001", "ResNet", "Method", "evaluated-on", REFERENCE, "Dataset"),
        ],
        paper_id="ref",
    )
    schema = c.load_schema(str(root / "schema" / "schema_v1.json"))
    antecedent = "Panoradio data set" if resolved else ""
    at = EXAMPLE_6.index("this dataset")
    rows = [
        c.entity("ref", "ref-S0001", "ner", "ResNet", "Method"),
        c.entity(
            "ref", "ref-S0001", "ner", "this dataset", "Dataset", at, at + len("this dataset")
        ),
    ]
    rows.append(
        c.relation(
            "ref",
            "ref-S0001",
            "rel",
            "ResNet",
            "this dataset",
            "evaluated-on",
            "was evaluated on",
            "Method",
            "Dataset",
            object_resolved=antecedent,
        )
    )
    assert c.validate_rows(rows, c.sentence_index(doc), schema) == []
    for row in rows:
        row["stack"] = "e1"
    fx.write_assertions(root, "e1", rows)
    return root


def test_a_gold_reference_is_matched_on_its_referent(tmp_path, capsys):
    root = reference_case(tmp_path, resolved=False)
    fx.run_cli(["score", "--exp", "e1"], root, capsys)
    unresolved = json.loads((root / "out" / "e1" / "scores.json").read_text())
    # the phrase "this dataset" is ignored: an unresolved system mention does not match
    assert counts(unresolved, "relation", "strict") == (0, 1, 1)
    assert counts(unresolved, "entity", "strict") == (1, 1, 1)
    assert counts(unresolved, "entity", "lenient") == (1, 1, 1)  # not even leniently

    root = reference_case(tmp_path / "resolved", resolved=True)
    fx.run_cli(["score", "--exp", "e1"], root, capsys)
    resolved = json.loads((root / "out" / "e1" / "scores.json").read_text())
    # what a coreference step filled in is the referent: a strict match
    assert counts(resolved, "relation", "strict") == (1, 0, 0)
    assert counts(resolved, "entity", "strict") == (1, 1, 1)  # the entity row keeps its surface
    assert resolved["per_label"]["relation"]["evaluated-on"]["matched_strict"] == 1


def test_a_system_entity_row_resolved_by_coreference_matches_the_referent(tmp_path, capsys):
    root = reference_case(tmp_path, resolved=True)
    rows = pq.read_table(root / "out" / "e1" / "assertions.parquet").to_pylist()
    for row in rows:
        if row["record_type"] == "entity" and row["subject"] == "this dataset":
            row["subject_resolved"] = "Panoradio data set"
    fx.write_assertions(root, "e1", rows)
    fx.run_cli(["score", "--exp", "e1"], root, capsys)
    result = json.loads((root / "out" / "e1" / "scores.json").read_text())
    assert counts(result, "entity", "strict") == (2, 0, 0)  # the graph mention is the referent


def test_a_reference_is_never_ambiguous_and_is_counted(tmp_path, capsys):
    root = tmp_path
    fx.make_repo(root, ("e1",))
    sentence = "It classifies it well, and it is fast."
    doc = fx.write_paper(root, "ref", [("ABS", "Abstract", None)], [("ABS", "abstract", sentence)])
    fx.write_scope(root, "ref", ["ref-S0001"])
    fx.write_gold(
        root,
        [
            (
                "ref",
                "ref-S0001",
                "it=ResNet",
                "Method",
                "evaluated-on",
                "it=Panoradio data set",
                "Dataset",
            ),
        ],
        paper_id="ref",
    )
    schema = c.load_schema(str(root / "schema" / "schema_v1.json"))
    rows = fx.assertion_rows(doc, schema, "e1", [], [])
    fx.write_assertions(root, "e1", rows)
    fx.run_cli(["score", "--exp", "e1"], root, capsys)
    result = json.loads((root / "out" / "e1" / "scores.json").read_text())
    # the phrase "it" occurs three times, but neither reference is located
    assert result["gold_ambiguities"] == {"ambiguous": 0, "not found": 0}
    assert result["gold_references"] == 2
    assert result["gold_mentions"] == {"entity": 2, "relation": 1}
    assert (
        "2 gold entity mention(s) are references written as phrase=referent"
        in (root / "out" / "e1" / "scores.md").read_text()
    )
    assert (root / "out" / "e1" / "gold_ambiguities.txt").read_text().splitlines()[-1] == "none"
