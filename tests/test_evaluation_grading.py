"""``kgp-eval grading``: one sheet for the union of what the stacks found."""

from __future__ import annotations

import csv
from pathlib import Path

import eval_fixtures as fx
import openpyxl
import pytest

from kgp.evaluation import grading

SENTENCES = [
    ("ABS", "title", "A synthetic paper"),
    ("ABS", "abstract", "SVM is compared with LSTM on the sunspot dataset."),
    ("ABS", "abstract", "The rmse is reported for SVM."),
    ("ABS", "abstract", "Permutation entropy is applied to the lorenz dataset."),
    ("SEC1", "prose", "SVM is compared with LSTM again."),
    ("SEC1", "prose", "LSTM is compared with SVM at last."),
]
TEXT = {f"p-S{index:04d}": text for index, (_, _, text) in enumerate(SENTENCES, start=1)}
SECTIONS = [("ABS", "Abstract", None), ("SEC1", "Experiments", "1")]
ALIASES = (*fx.ALIASES, ("svm", "support vector machine"))

#: subject, predicate, object, paper ids, sentence ids, the experiments that found it
FOUND = [
    ("svm", "compared-with", "lstm", ["p"], ["p-S0002"], ["s1", "s2", "s3"]),
    ("svm", "measured-by", "rmse", ["p"], ["p-S0003"], ["s1", "s2"]),
    ("permutation entropy", "applied-to", "lorenz dataset", ["p"], ["p-S0004"], ["s3"]),
    ("lstm", "compared-with", "svm", ["p"], ["p-S0006"], ["s2"]),
    ("lstm", "compared-with", "svm", ["p"], ["p-S0002", "p-S0005"], ["s3"]),
]
ENTITIES = [
    ("svm", "Method"),
    ("lstm", "Method"),
    ("rmse", "Metric"),
    ("permutation entropy", "Concept"),
    ("lorenz dataset", "Dataset"),
]


def built(tmp_path, experiments=("s1", "s2", "s3"), with_tables=("s1", "s2", "s3")) -> Path:
    fx.make_repo(tmp_path, experiments, aliases=ALIASES)
    fx.write_paper(tmp_path, "p", SECTIONS, SENTENCES)
    for name in with_tables:
        fx.write_entities(tmp_path, name, ENTITIES)
        rows = [
            {
                "subject_key": subject,
                "predicate": predicate,
                "object_key": obj,
                "paper_ids": papers,
                "sent_ids": sentences,
            }
            for subject, predicate, obj, papers, sentences, stacks in FOUND
            if name in stacks
        ]
        if name == "s1":
            rows.append({"subject_key": "svm", "predicate": "", "object_key": "rmse"})
        fx.write_triples(tmp_path, name, rows)
    return tmp_path


def build(tmp_path, capsys, *extra):
    """The scenario, with the sheet built."""
    built(tmp_path)
    done = fx.run_cli(["grading", "--exp", "s1,s2,s3", *extra], tmp_path, capsys)
    assert done.code == 0, done.err
    return xlsx_rows(tmp_path / "out" / "grading" / "grading_sheet.xlsx")


def xlsx_rows(path):
    workbook = openpyxl.load_workbook(path)
    sheet = workbook["grading"]
    return list(sheet.iter_rows(values_only=True))


def test_a_fact_found_by_three_stacks_is_graded_once(tmp_path, capsys):
    rows = build(tmp_path, capsys)
    header, body = rows[0], rows[1:]
    assert header == grading.COLUMN_NAMES
    assert len(body) == 4  # five table rows, two of them the same fact
    once = [row for row in body if row[6] == "s1|s2|s3"]
    assert len(once) == 1 and once[0][1:4] == ("support vector machine", "compared-with", "lstm")
    # sorted by predicate, then by the subject as displayed: "lstm" before "support vector machine"
    assert [row[6] for row in body] == ["s3", "s2|s3", "s1|s2|s3", "s1|s2"]
    done = fx.run_cli(["grading", "--exp", "s1,s2,s3", "--force"], tmp_path, capsys)
    assert "found by 1 stack(s): 1" in done.out
    assert "found by 2 stack(s): 2" in done.out
    assert "found by 3 stack(s): 1" in done.out


def test_rows_are_sorted_by_predicate_then_subject(tmp_path, capsys):
    rows = build(tmp_path, capsys)
    body = rows[1:]
    assert [(row[2], row[1]) for row in body] == [
        ("applied-to", "permutation entropy"),
        ("compared-with", "lstm"),
        ("compared-with", "support vector machine"),
        ("measured-by", "support vector machine"),
    ]


def test_the_sentence_is_the_first_supporting_one_at_most_two_joined(tmp_path, capsys):
    rows = build(tmp_path, capsys)
    by_fact = {(row[1], row[2], row[3]): row for row in rows[1:]}
    support = by_fact[("lstm", "compared-with", "support vector machine")]
    # s2 saw it in sentence 6, s3 in sentences 2 and 5: the first two by number
    assert support[4] == TEXT["p-S0002"] + " | " + TEXT["p-S0005"]
    assert (support[5], support[6]) == ("p", "s2|s3")
    single = by_fact[("support vector machine", "compared-with", "lstm")]
    assert single[4] == TEXT["p-S0002"] and single[5] == "p"
    assert (single[7], single[8]) == (None, None)  # verdict and note are empty


def test_ids_are_stable_hashes_of_the_three_parts(tmp_path, capsys):
    rows = build(tmp_path, capsys)
    ids = {row[0] for row in rows[1:]}
    assert len(ids) == 4 and all(value.startswith("t-") and len(value) == 14 for value in ids)
    assert grading.fact_id("a", "b", "c") == grading.fact_id("a", "b", "c")
    assert grading.fact_id("a", "b", "c") != grading.fact_id("a", "b", "d")
    first = tmp_path / "out" / "grading" / "grading_sheet.xlsx"
    fx.run_cli(["grading", "--exp", "s1,s2,s3", "--force"], tmp_path, capsys)
    assert {row[0] for row in xlsx_rows(first)[1:]} == ids  # a rebuilt sheet keeps its ids


def test_the_sheet_has_a_verdict_drop_down_and_locked_fact_columns(tmp_path, capsys):
    build(tmp_path, capsys)
    path = tmp_path / "out" / "grading" / "grading_sheet.xlsx"
    workbook = openpyxl.load_workbook(path)
    sheet = workbook["grading"]
    assert sheet.freeze_panes == "A2" and sheet.protection.sheet is True
    assert [cell.protection.locked for cell in sheet[2]] == [True] * 7 + [False, False]
    (rule,) = sheet.data_validations.dataValidation
    assert rule.formula1 == '"accept,reject,unsure"' and rule.type == "list"
    assert str(rule.sqref) == "H2:H5"
    assert sheet.auto_filter.ref == "A1:I5"
    assert path.with_suffix(".csv").is_file()
    twin = list(csv.reader(path.with_suffix(".csv").open(newline="", encoding="utf-8")))
    assert twin[0] == list(grading.COLUMN_NAMES) and len(twin) == 5


def test_a_sheet_that_holds_verdicts_is_not_replaced_without_force(tmp_path, capsys):
    build(tmp_path, capsys)
    path = tmp_path / "out" / "grading" / "grading_sheet.xlsx"
    workbook = openpyxl.load_workbook(path)
    workbook["grading"].cell(row=2, column=8, value="accept")
    workbook.save(path)
    done = fx.run_cli(["grading", "--exp", "s1,s2,s3"], tmp_path, capsys)
    assert done.code == 4
    assert "already holds 1 verdict(s); pass --force" in done.err
    assert xlsx_rows(path)[1][7] == "accept"  # untouched
    done = fx.run_cli(["grading", "--exp", "s1,s2,s3", "--force"], tmp_path, capsys)
    assert done.code == 0, done.err
    assert xlsx_rows(path)[1][7] is None
    # a verdict on the csv twin protects it too
    twin = path.with_suffix(".csv")
    lines = twin.read_text().splitlines()
    twin.write_text("\n".join([lines[0], lines[1][:-1] + "reject", *lines[2:]]) + "\n")
    done = fx.run_cli(["grading", "--exp", "s1,s2,s3"], tmp_path, capsys)
    assert done.code == 4 and "grading_sheet.csv" in done.err


def test_out_names_the_sheet_or_its_directory(tmp_path, capsys):
    built(tmp_path)
    done = fx.run_cli(
        ["grading", "--exp", "s1,s2,s3", "--out", str(tmp_path / "elsewhere")], tmp_path, capsys
    )
    assert done.code == 0, done.err
    assert (tmp_path / "elsewhere" / "grading_sheet.xlsx").is_file()
    assert not (tmp_path / "out" / "grading").exists()
    done = fx.run_cli(
        ["grading", "--exp", "s1,s2,s3", "--out", str(tmp_path / "named.csv")], tmp_path, capsys
    )
    assert done.code == 0, done.err
    assert (tmp_path / "named.csv").is_file()


def test_rows_without_a_label_are_left_out_and_counted(tmp_path, capsys):
    done = fx.run_cli(["grading", "--exp", "s1,s2,s3"], built(tmp_path), capsys)
    assert done.code == 0, done.err
    assert "s1: 2 triples, 1 without a label left out" in done.out
    assert len(xlsx_rows(tmp_path / "out" / "grading" / "grading_sheet.xlsx")) == 5


def test_a_raw_predicate_is_a_fact_and_is_counted(tmp_path, capsys):
    built(tmp_path)
    fx.write_triples(
        tmp_path,
        "s2",
        [
            {
                "subject_key": "svm",
                "predicate": "raw/was-evaluated-on",
                "object_key": "rmse",
                "paper_ids": ["p"],
            },
            {
                "subject_key": "svm",
                "predicate": "",
                "object_key": "lstm",
            },  # no edge label: not a fact
        ],
    )
    done = fx.run_cli(["grading", "--exp", "s2"], tmp_path, capsys)
    assert done.code == 0, done.err
    rows = xlsx_rows(tmp_path / "out" / "grading" / "grading_sheet.xlsx")
    assert [row[2] for row in rows[1:]] == ["raw/was-evaluated-on"]
    assert "facts: 1" in done.out
    assert "with a raw predicate (raw/...), not a schema label: 1" in done.out
    assert "1 without a label left out" in done.out


def test_a_fact_with_no_sentence_says_so(tmp_path, capsys):
    built(tmp_path)
    fx.write_triples(
        tmp_path,
        "s2",
        [
            {
                "subject_key": "rmse",
                "predicate": "proposes",
                "object_key": "lstm",
                "paper_ids": ["p"],
            }
        ],
    )
    done = fx.run_cli(["grading", "--exp", "s2"], tmp_path, capsys)
    assert done.code == 0, done.err
    assert "warning: 1 fact(s) have no supporting sentence" in done.out
    row = xlsx_rows(tmp_path / "out" / "grading" / "grading_sheet.xlsx")[1]
    assert (row[4] or "", row[5]) == ("", "p")  # an empty cell reads back as None


def test_missing_inputs_are_named(tmp_path, capsys):
    built(tmp_path, with_tables=("s1",))
    done = fx.run_cli(["grading", "--exp", "s1,s2"], tmp_path, capsys)
    assert done.code == 3 and "out/s2/entities.parquet" in done.err  # the first file it needs
    fx.write_entities(tmp_path, "s2", ENTITIES)
    done = fx.run_cli(["grading", "--exp", "s1,s2"], tmp_path, capsys)
    assert done.code == 3 and "out/s2/triples.parquet" in done.err
    (tmp_path / "text" / "p.sentences.json").unlink()
    done = fx.run_cli(["grading", "--exp", "s1"], tmp_path, capsys)
    assert done.code == 3 and "text/p.sentences.json" in done.err
    done = fx.run_cli(["grading", "--exp", "../elsewhere"], tmp_path, capsys)
    assert done.code == 4


@pytest.mark.parametrize(
    "written, expected",
    [
        ("accept", "accept"),
        (" Accept ", "accept"),
        ("REJECT", "reject"),
        ("Unsure", "unsure"),
        ("", None),
        ("maybe", "invalid"),
    ],
)
def test_verdicts_are_read_loosely_but_never_guessed(written, expected):
    assert grading.normalise_verdict(written) == expected
    assert grading.split_stacks("s1 | s2,s3") == frozenset({"s1", "s2", "s3"})


def test_verdicts_read_back(tmp_path, capsys):
    build(tmp_path, capsys)
    path = tmp_path / "out" / "grading" / "grading_sheet.xlsx"
    workbook = openpyxl.load_workbook(path)
    workbook["grading"].cell(row=2, column=8, value="accept")
    workbook["grading"].cell(row=3, column=9, value="right label")
    workbook.save(path)
    rows = grading.read_verdicts(path)
    assert [(row.verdict, row.note) for row in rows[:2]] == [("accept", ""), (None, "right label")]
    assert [sorted(row.stacks) for row in rows] == [
        ["s3"],
        ["s2", "s3"],
        ["s1", "s2", "s3"],
        ["s1", "s2"],
    ]
