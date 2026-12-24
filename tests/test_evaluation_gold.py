"""``kgp-eval scope`` and ``kgp-eval gold-import``: the marking sheet."""

from __future__ import annotations

import csv
import itertools
from pathlib import Path

import eval_fixtures as fx
import kgp_contract as c
import openpyxl
import pytest
from openpyxl.utils import get_column_letter

from kgp.evaluation import gold, matching, xlsx

COLUMNS = [column.name for column in gold.SCOPE_COLUMNS]


def prepared(tmp_path) -> dict:
    fx.make_repo(tmp_path, ("e1",))
    return fx.write_paper(tmp_path, "a", fx.SECTIONS_A, fx.SENTENCES_A)


def fill(sheet: Path, rows: list[tuple[str, ...]]) -> Path:
    """Write markings into the workbook the way a human would: the first
    marking of a sentence on its own row, a second on a row inserted below it
    with the four locked cells copied. Rows: sentence, subject, type,
    relation, object, type, in sheet order."""
    workbook = openpyxl.load_workbook(sheet)
    marked = workbook["gold"]
    line_of = {marked.cell(row=r, column=2).value: r for r in range(2, marked.max_row + 1)}
    shifted = 0  # rows inserted so far, all above the sentence being written
    for sent_id, group in itertools.groupby(rows, key=lambda row: row[0]):
        base = line_of[sent_id] + shifted
        extra = 0
        for number, (_, *cells) in enumerate(group):
            if number:
                marked.insert_rows(base + number)
                for column in range(1, 5):
                    value = marked.cell(row=base, column=column).value
                    marked.cell(row=base + number, column=column).value = value
                extra = number
            for offset, value in enumerate(cells):
                marked.cell(row=base + number, column=5 + offset, value=value)
        shifted += extra
    workbook.save(sheet)
    return sheet


def marking_csv(
    path: Path, rows: list[tuple[str, ...]], paper_id: str = "a", text: dict | None = None
) -> Path:
    """A filled sheet as CSV: one line per marking, blank cells for the rest.
    ``text`` maps a sentence id to its text (default: paper A's)."""
    text = text or fx.TEXT_A
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for sent_id, *cells in rows:
            writer.writerow(
                [paper_id, sent_id, "Introduction", text[sent_id], *cells, ""]
                + [""] * (4 - len(cells))
            )
    return path


def gold_rows() -> list[tuple[str, ...]]:
    """What ``gold-import`` must write for ``GOLD_A``: the eight gold columns."""
    return [("a", *row, "") for row in fx.GOLD_A]


def test_scope_is_the_rule_the_contract_computes(tmp_path, capsys):
    doc = prepared(tmp_path)
    done = fx.run_cli(["scope", "--paper", "a"], tmp_path, capsys)
    assert done.code == 0, done.err
    assert (tmp_path / "gold" / "a.scope.txt").read_text().split() == c.scope_ids(doc) == fx.SCOPE_A
    assert "5 sentences" in done.out
    assert "gold/a.scope.txt" in done.out


def test_the_sheet_has_one_row_per_scope_sentence_with_the_first_four_columns_filled(
    tmp_path, capsys
):
    prepared(tmp_path)
    fx.run_cli(["scope", "--paper", "a"], tmp_path, capsys)
    book = xlsx.read_sheet(tmp_path / "gold" / "sheets" / "a.xlsx")
    twin = xlsx.read_sheet(tmp_path / "gold" / "sheets" / "a.csv")
    assert book.header == COLUMNS
    assert twin.header == COLUMNS and twin.rows == book.rows
    assert [row["sent_id"] for row in book.rows] == fx.SCOPE_A
    assert [row["section"] for row in book.rows] == [
        "Abstract",
        "Abstract",
        "Introduction",
        "Introduction",
        "Introduction",
    ]
    text = {
        sentence["sent_id"]: sentence["text"]
        for sentence in c.load_sentences(str(tmp_path / "text" / "a.sentences.json"))["sentences"]
    }
    for row in book.rows:
        assert row["paper_id"] == "a" and row["sentence"] == text[row["sent_id"]]
        assert all(
            row[column] == ""
            for column in ("subject", "subject_type", "relation", "object", "object_type", "note")
        )
    assert book.lines == [2, 3, 4, 5, 6]


def test_the_first_four_columns_are_locked_and_the_drop_downs_come_from_the_schema(
    tmp_path, capsys
):
    prepared(tmp_path)
    fx.run_cli(["scope", "--paper", "a"], tmp_path, capsys)
    workbook = openpyxl.load_workbook(tmp_path / "gold" / "sheets" / "a.xlsx")
    sheet = workbook["gold"]
    assert sheet.freeze_panes == "E2"  # the header row, and the four columns that identify it
    assert sheet.protection.sheet is True
    assert sheet.protection.insertRows is False  # a sentence with two relations needs a row
    assert [cell.protection.locked for cell in sheet[2]] == [True] * 4 + [False] * 6
    assert [cell.protection.locked for cell in sheet[6]] == [True] * 4 + [False] * 6
    assert all((sheet.column_dimensions[get_column_letter(i)].width or 0) > 0 for i in range(1, 11))
    validations = {
        str(rule.sqref).split(":")[0][0]: rule for rule in sheet.data_validations.dataValidation
    }
    schema = c.load_schema(str(tmp_path / "schema" / "schema_v1.json"))
    assert set(validations) == {"F", "G", "I"}  # subject_type, relation, object_type
    assert validations["F"].formula1 == '"' + ",".join(schema.entity_labels) + '"'
    assert validations["I"].formula1 == validations["F"].formula1
    assert validations["G"].formula1 == '"' + ",".join(schema.relation_labels) + '"'
    assert str(validations["F"].sqref) == "F2:F31"  # 5 rows, plus 25 for rows the human adds
    assert validations["F"].type == "list" and validations["F"].showErrorMessage


def test_the_labels_sheet_lists_every_label_with_its_description(tmp_path, capsys):
    prepared(tmp_path)
    fx.run_cli(["scope", "--paper", "a"], tmp_path, capsys)
    workbook = openpyxl.load_workbook(tmp_path / "gold" / "sheets" / "a.xlsx")
    labels = workbook["labels"]
    rows = list(labels.iter_rows(values_only=True))
    assert rows[0] == ("label", "kind", "description", "subject types", "object types")
    body = {(row[0], row[1]): row for row in rows[1:]}
    assert (body[("Method", "entity")][2]) == fx.SCHEMA["entities"]["Method"]
    assert body[("used-for", "relation")][3] == "Concept or Method"
    assert body[("used-for", "relation")][4] == "Task"
    assert body[("uses", "relation")][3] == "Method"
    assert body[("uses", "relation")][4] == "Concept or Dataset or Method or Metric or Software"
    assert len(body) == len(fx.SCHEMA["entities"]) + len(fx.SCHEMA["relations"])


def test_a_sheet_is_never_replaced_without_force(tmp_path, capsys):
    prepared(tmp_path)
    fx.run_cli(["scope", "--paper", "a"], tmp_path, capsys)
    sheet = tmp_path / "gold" / "sheets" / "a.xlsx"
    fill(sheet, [("a-S0002", "sample entropy", "Concept", "", "", "")])
    done = fx.run_cli(["scope", "--paper", "a"], tmp_path, capsys)
    assert done.code == 4
    assert "already exists" in done.err and "gold/sheets/a.xlsx" in done.err
    assert xlsx.read_sheet(sheet).rows[0]["subject"] == "sample entropy"  # untouched
    done = fx.run_cli(["scope", "--paper", "a", "--force"], tmp_path, capsys)
    assert done.code == 0, done.err
    assert xlsx.read_sheet(sheet).rows[0]["subject"] == ""


def test_the_scope_never_changes_behind_a_gold_file(tmp_path, capsys):
    prepared(tmp_path)
    fx.run_cli(["scope", "--paper", "a"], tmp_path, capsys)
    fx.write_gold(tmp_path, gold_rows())
    fx.write_paper(
        tmp_path,
        "a",
        fx.SECTIONS_A,
        [*fx.SENTENCES_A, ("SEC1", "prose", "One more in-scope sentence.")],
    )
    done = fx.run_cli(["scope", "--paper", "a", "--force"], tmp_path, capsys)
    assert done.code == 4
    assert "gold/a.gold.csv refers to the old sentence ids" in done.err
    assert (tmp_path / "gold" / "a.scope.txt").read_text().split() == fx.SCOPE_A


def test_the_scope_is_replaced_when_no_gold_depends_on_it(tmp_path, capsys):
    prepared(tmp_path)
    fx.run_cli(["scope", "--paper", "a"], tmp_path, capsys)
    fx.write_paper(
        tmp_path,
        "a",
        fx.SECTIONS_A,
        [*fx.SENTENCES_A, ("SEC1", "prose", "One more in-scope sentence.")],
    )
    done = fx.run_cli(["scope", "--paper", "a", "--force"], tmp_path, capsys)
    assert done.code == 0, done.err
    assert "note: gold/a.scope.txt changed: 5 ids before, 6 now (0 gone, 1 new)" in done.out
    assert len((tmp_path / "gold" / "a.scope.txt").read_text().split()) == 6


def test_out_dir_writes_somewhere_else(tmp_path, capsys):
    prepared(tmp_path)
    done = fx.run_cli(
        ["scope", "--paper", "a", "--out-dir", str(tmp_path / "scratch")], tmp_path, capsys
    )
    assert done.code == 0, done.err
    assert (tmp_path / "scratch" / "a.scope.txt").is_file()
    assert (tmp_path / "scratch" / "sheets" / "a.xlsx").is_file()
    assert not (tmp_path / "gold").exists()  # nothing under gold/


def test_gold_import_from_a_filled_workbook(tmp_path, capsys):
    prepared(tmp_path)
    fx.run_cli(["scope", "--paper", "a"], tmp_path, capsys)
    fill(tmp_path / "gold" / "sheets" / "a.xlsx", fx.GOLD_A)
    done = fx.run_cli(["gold-import", "--sheet", "gold/sheets/a.xlsx"], tmp_path, capsys)
    assert done.code == 0, done.err
    path = tmp_path / "gold" / "a.gold.csv"
    assert path.read_text().splitlines()[0] == ",".join(gold.GOLD_COLUMNS)
    assert "sentence" not in path.read_text().splitlines()[0]
    with open(path, newline="") as handle:
        rows = list(csv.reader(handle))
    assert [tuple(row) for row in rows[1:]] == gold_rows()
    assert (
        "5 scope sentences, 5 marked, 3 entity rows, 6 relation rows, 13 entity mentions"
        in done.out
    )
    assert "relations: compared-with 1, evaluated-on 2, parameter-of 2, variant-of 1" in done.out
    # the inserted rows push sentence 7 to lines 9 and 10
    assert "warning: line 9: subject 'PE' occurs 2 times; the first is used" in done.out
    assert "warning: line 10: object 'PE' occurs 2 times; the first is used" in done.out


def test_gold_import_from_a_csv_saved_by_a_spreadsheet(tmp_path, capsys):
    prepared(tmp_path)
    twin = marking_csv(tmp_path / "filled.csv", fx.GOLD_A)
    marked = twin.read_bytes()
    twin.write_bytes(b"\xef\xbb\xbf" + marked)  # Excel writes a byte order mark
    done = fx.run_cli(["gold-import", "--sheet", str(twin)], tmp_path, capsys)
    assert done.code == 0, done.err
    with open(tmp_path / "gold" / "a.gold.csv", newline="") as handle:
        assert [tuple(row) for row in list(csv.reader(handle))[1:]] == gold_rows()


BAD_ROWS = [
    # line, sent_id, subject, type, relation, object, type, what is wrong
    (
        "a-S0002",
        "Fuzzy entropy",
        "Concept",
        "",
        "",
        "",
        "subject 'Fuzzy entropy' is not in the sentence",
    ),
    (
        "a-S0002",
        "sample entropy",
        "Measure",
        "",
        "",
        "",
        "subject_type 'Measure' is not in the schema",
    ),
    (
        "a-S0003",
        "sample entropy",
        "Concept",
        "applied-on",
        "lorenz",
        "",
        "relation 'applied-on' is not in the schema",
    ),
    (
        "a-S0003",
        "sample entropy",
        "Concept",
        "depends-on",
        "lorenz dataset",
        "Dataset",
        "relation 'depends-on' is not in the schema",
    ),
    (
        "a-S0005",
        "delay",
        "Parameter",
        "",
        "tau",
        "",
        "relation is empty but object or object_type is filled",
    ),
    (
        "a-S0005",
        "delay",
        "Parameter",
        "parameter-of",
        "",
        "Concept",
        "a relation row needs an object",
    ),
    (
        "a-S0005",
        "delay",
        "",
        "parameter-of",
        "Permutation entropy",
        "Concept",
        "subject_type is empty",
    ),
    ("a-S0006", "Permutation entropy", "Method", "", "", "", ""),
    ("a-S0008", "permutation entropy", "Concept", "", "", "", "outside the scope"),
    ("a-S0009", "forecast error", "Metric", "", "", "", "outside the scope"),
]


def bad_csv(tmp_path) -> Path:
    path = tmp_path / "filled.csv"
    text = fx.TEXT_A
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for line, (sent_id, *cells, _) in enumerate(BAD_ROWS, start=2):
            row = ["a", sent_id, "Introduction", text[sent_id], *cells, ""]
            if sent_id == "a-S0006":  # one good row among the bad ones
                row[4:9] = [
                    "Permutation entropy",
                    "Method",
                    "compared-with",
                    "sample entropy",
                    "Method",
                ]
            if line == 6:  # the sentence cell was edited
                row[3] = "A sentence that is not the paper's"
            writer.writerow(row)
    return path


def test_every_bad_row_is_reported_with_its_line_and_nothing_is_written(tmp_path, capsys):
    prepared(tmp_path)
    fx.run_cli(["scope", "--paper", "a"], tmp_path, capsys)
    path = bad_csv(tmp_path)
    done = fx.run_cli(["gold-import", "--sheet", str(path)], tmp_path, capsys)
    assert done.code == 4
    assert not (tmp_path / "gold" / "a.gold.csv").exists()
    reported = [line.strip() for line in done.err.splitlines() if line.startswith("  line ")]
    assert len(reported) == 9  # lines 2 to 8, 10 and 11; line 9 is a good row
    for number, (_sent_id, *_, problem) in enumerate(BAD_ROWS, start=2):
        if problem:
            assert any(
                line.startswith(f"line {number}:") and problem in line for line in reported
            ), (
                number,
                problem,
                reported,
            )
    assert any("the sentence text differs from the parsed paper" in line for line in reported)


def test_a_row_that_names_another_paper_is_a_bad_row(tmp_path, capsys):
    prepared(tmp_path)
    fx.run_cli(["scope", "--paper", "a"], tmp_path, capsys)
    path = tmp_path / "gold" / "sheets" / "a.csv"
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    rows[1][0] = "other"
    rows[1][4:6] = ["sample entropy", "Concept"]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows(rows)
    done = fx.run_cli(["gold-import", "--sheet", str(path)], tmp_path, capsys)
    assert done.code == 4  # the file name says which paper: the stray row is what is wrong
    assert "line 2: paper_id is 'other', the sheet is for 'a'" in done.err


def test_a_paper_that_cannot_be_told_asks_for_the_flag(tmp_path, capsys):
    prepared(tmp_path)
    fx.run_cli(["scope", "--paper", "a"], tmp_path, capsys)
    path = tmp_path / "renamed sheet.csv"  # a file name that is not a paper id
    rows = list(csv.reader((tmp_path / "gold" / "sheets" / "a.csv").read_text().splitlines()))
    rows[1][0] = "other"
    with open(path, "w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows(rows)
    done = fx.run_cli(["gold-import", "--sheet", str(path)], tmp_path, capsys)
    assert done.code == 4 and "pass --paper" in done.err
    rows[1][0] = "a"
    with open(path, "w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows(rows)
    done = fx.run_cli(["gold-import", "--sheet", str(path), "--paper", "a"], tmp_path, capsys)
    assert done.code == 0, done.err


def test_unmarked_rows_are_skipped_and_a_lone_note_is_not_gold(tmp_path, capsys):
    prepared(tmp_path)
    fx.run_cli(["scope", "--paper", "a"], tmp_path, capsys)
    sheet = fill(
        tmp_path / "gold" / "sheets" / "a.xlsx",
        [("a-S0002", "sample entropy", "Concept", "", "", "")],
    )
    workbook = openpyxl.load_workbook(sheet)
    workbook["gold"].cell(row=3, column=10, value="nothing to mark here")
    workbook.save(sheet)
    done = fx.run_cli(["gold-import", "--sheet", str(sheet)], tmp_path, capsys)
    assert done.code == 0, done.err
    assert "5 scope sentences, 1 marked, 1 entity rows" in done.out
    assert "warning: 1 row(s) carry only a note" in done.out
    with open(tmp_path / "gold" / "a.gold.csv", newline="") as handle:
        assert len(list(csv.reader(handle))) == 2


def test_gold_is_not_replaced_without_force(tmp_path, capsys):
    prepared(tmp_path)
    fx.write_gold(tmp_path, gold_rows())
    path = marking_csv(tmp_path / "filled.csv", [("a-S0002", "sample entropy", "Concept", "", "")])
    done = fx.run_cli(["gold-import", "--sheet", str(path)], tmp_path, capsys)
    assert done.code == 4 and "gold/a.gold.csv: already exists" in done.err
    done = fx.run_cli(["gold-import", "--sheet", str(path), "--force"], tmp_path, capsys)
    assert done.code == 0, done.err
    assert "1 scope sentences" not in done.out and "5 scope sentences, 1 marked" in done.out


def test_a_schema_break_is_a_warning_not_an_error(tmp_path, capsys):
    prepared(tmp_path)
    path = marking_csv(
        tmp_path / "filled.csv",
        # a Dataset where used-for wants a Concept or a Method; the object fits
        [("a-S0006", "Permutation entropy", "Dataset", "used-for", "sample entropy", "Task")],
    )
    done = fx.run_cli(["gold-import", "--sheet", str(path)], tmp_path, capsys)
    assert done.code == 0, done.err
    assert (
        "warning: line 2: used-for expects a Concept or Method as subject, got Dataset" in done.out
    )
    assert "as object" not in done.out


def test_the_schema_can_be_named(tmp_path, capsys):
    prepared(tmp_path)
    (tmp_path / "schema" / "schema_v1.json").unlink()
    done = fx.run_cli(["scope", "--paper", "a"], tmp_path, capsys)
    assert done.code == 3 and "schema/schema_v1.json" in done.err
    other = tmp_path / "schema" / "small.json"
    small = {
        "schema_id": "small",
        "entities": {"Concept": "x"},
        "relations": {"used-for": {"description": "y"}},
    }
    fx.write_json(other, small)
    done = fx.run_cli(["scope", "--paper", "a", "--schema", "schema/small.json"], tmp_path, capsys)
    assert done.code == 0, done.err
    workbook = openpyxl.load_workbook(tmp_path / "gold" / "sheets" / "a.xlsx")
    formulas = [rule.formula1 for rule in workbook["gold"].data_validations.dataValidation]
    assert '"Concept"' in formulas and '"used-for"' in formulas


def test_a_long_label_list_moves_its_drop_down_to_a_hidden_sheet(tmp_path, capsys):
    schema = {
        "schema_id": "long",
        "entities": {f"Type{index}WithAVeryLongName{index:02d}": "x" for index in range(12)},
        "relations": {"used-for": {"description": "y"}},
    }
    fx.make_repo(tmp_path, ("e1",), schema=schema)
    fx.write_paper(tmp_path, "a", fx.SECTIONS_A, fx.SENTENCES_A)
    fx.run_cli(["scope", "--paper", "a"], tmp_path, capsys)
    workbook = openpyxl.load_workbook(tmp_path / "gold" / "sheets" / "a.xlsx")
    rules = {
        str(rule.sqref).split(":")[0][0]: rule.formula1
        for rule in workbook["gold"].data_validations.dataValidation
    }
    assert rules["F"] == "=lists!$A$2:$A$13"  # too long for Excel's inline list
    assert rules["I"] == "=lists!$B$2:$B$13"
    assert rules["G"] == '"used-for"'  # short lists stay inline
    lists = workbook["lists"]
    assert lists.sheet_state == "hidden"
    assert lists.cell(row=2, column=1).value == "Type0WithAVeryLongName00"
    assert lists.cell(row=13, column=1).value == "Type11WithAVeryLongName11"


def test_missing_inputs(tmp_path, capsys):
    fx.make_repo(tmp_path, ("e1",))
    done = fx.run_cli(["scope", "--paper", "nope"], tmp_path, capsys)
    assert done.code == 3 and "text/nope.sentences.json" in done.err
    done = fx.run_cli(["gold-import", "--sheet", "gold/sheets/none.xlsx"], tmp_path, capsys)
    assert done.code == 3 and "gold/sheets/none.xlsx" in done.err
    done = fx.run_cli(["scope", "--paper", "Not A Slug"], tmp_path, capsys)
    assert done.code == 4


# ------------------------------------------------- phrase=referent (rule 3)

#: Worked example 6 of the marking guide, as a one-sentence paper.
EXAMPLE_6 = (
    "In the original work classifying this dataset the authors found at a best "
    "performance of approximately 98% using a ResNet with 41 layers and 1.4 million parameters."
)
REFERENCE = "this dataset=Panoradio data set"
TEXT_REF = {"ref-S0001": EXAMPLE_6}


def example_six(tmp_path, sentence: str = EXAMPLE_6) -> Path:
    fx.make_repo(tmp_path, ("e1",))
    fx.write_paper(tmp_path, "ref", [("ABS", "Abstract", None)], [("ABS", "abstract", sentence)])
    return tmp_path


def test_a_reference_passes_when_its_phrase_is_in_the_sentence(tmp_path, capsys):
    example_six(tmp_path)
    rows = [
        ("ref-S0001", "ResNet", "Method", "", "", ""),
        ("ref-S0001", REFERENCE, "Dataset", "", "", ""),
        ("ref-S0001", "ResNet", "Method", "evaluated-on", REFERENCE, "Dataset"),
    ]
    path = marking_csv(tmp_path / "filled.csv", rows, paper_id="ref", text=TEXT_REF)
    done = fx.run_cli(["gold-import", "--sheet", str(path)], tmp_path, capsys)
    assert done.code == 0, done.err
    with open(tmp_path / "gold" / "ref.gold.csv", newline="") as handle:
        written = list(csv.reader(handle))
    # written as it was marked: the scorer reads the referent off it
    assert written[2] == ["ref", "ref-S0001", REFERENCE, "Dataset", "", "", "", ""]
    assert written[3][5] == REFERENCE  # the relation's object, as marked
    assert (
        "1 scope sentences, 1 marked, 2 entity rows, 1 relation rows, 2 entity mentions" in done.out
    )


def test_a_reference_fails_when_its_phrase_is_not_in_the_sentence(tmp_path, capsys):
    example_six(tmp_path)
    rows = [("ref-S0001", "that dataset=Panoradio data set", "Dataset", "", "", "")]
    path = marking_csv(tmp_path / "filled.csv", rows, paper_id="ref", text=TEXT_REF)
    done = fx.run_cli(["gold-import", "--sheet", str(path)], tmp_path, capsys)
    assert done.code == 4
    assert "line 2: subject 'that dataset' (before '=') is not in the sentence" in done.err
    assert not (tmp_path / "gold" / "ref.gold.csv").exists()


def test_the_object_of_a_relation_is_checked_the_same_way(tmp_path, capsys):
    example_six(tmp_path)
    rows = [
        (
            "ref-S0001",
            "ResNet",
            "Method",
            "evaluated-on",
            "the dataset=Panoradio data set",
            "Dataset",
        )
    ]
    path = marking_csv(tmp_path / "filled.csv", rows, paper_id="ref", text=TEXT_REF)
    done = fx.run_cli(["gold-import", "--sheet", str(path)], tmp_path, capsys)
    assert done.code == 4
    assert "object 'the dataset' (before '=') is not in the sentence" in done.err


@pytest.mark.parametrize(
    "cell, message",
    [
        (
            "this dataset=",
            "subject 'this dataset=' has an equals sign but names no referent after it",
        ),
        (
            "this dataset=   ",
            "subject 'this dataset=' has an equals sign but names no referent after it",
        ),
        ("=Panoradio data set", "subject '=Panoradio data set' has no phrase before '='"),
    ],
)
def test_a_malformed_reference_is_a_bad_row(tmp_path, capsys, cell, message):
    example_six(tmp_path)
    path = marking_csv(
        tmp_path / "filled.csv",
        [("ref-S0001", cell, "Dataset", "", "", "")],
        paper_id="ref",
        text=TEXT_REF,
    )
    done = fx.run_cli(["gold-import", "--sheet", str(path)], tmp_path, capsys)
    assert done.code == 4 and f"line 2: {message}" in done.err


def test_the_referent_need_not_be_in_the_sentence_and_is_never_ambiguous(tmp_path, capsys):
    example_six(tmp_path, "It works well, and it is fast.")
    path = marking_csv(
        tmp_path / "filled.csv",
        [("ref-S0001", "it=Panoradio data set", "Dataset", "", "", "")],
        paper_id="ref",
        text={"ref-S0001": "It works well, and it is fast."},
    )
    done = fx.run_cli(["gold-import", "--sheet", str(path)], tmp_path, capsys)
    assert done.code == 0, done.err
    # the phrase "it" occurs twice, but a reference is not located, so no warning
    assert "occurs" not in done.out


def test_the_first_equals_sign_starts_the_reference(tmp_path, capsys):
    example_six(tmp_path, "The dataset=this one is the Panoradio data set.")
    # the phrase is "The dataset", the referent "this one=Panoradio data set": both rules hold
    path = marking_csv(
        tmp_path / "filled.csv",
        [("ref-S0001", "The dataset=this one=Panoradio data set", "Dataset", "", "", "")],
        paper_id="ref",
        text={"ref-S0001": "The dataset=this one is the Panoradio data set."},
    )
    done = fx.run_cli(["gold-import", "--sheet", str(path)], tmp_path, capsys)
    assert done.code == 0, done.err
    assert matching.split_reference("The dataset=this one=Panoradio data set") == (
        "The dataset",
        "this one=Panoradio data set",
    )


def test_split_reference():
    assert matching.split_reference("this dataset=Panoradio data set") == (
        "this dataset",
        "Panoradio data set",
    )
    assert matching.split_reference(" permutation entropy ") == (" permutation entropy ", None)
    assert matching.split_reference("n=") == ("n=", None)  # nothing after the sign: not a reference
    cell = matching.gold_mention("this dataset=Panoradio data set", "Dataset", c.AliasTable(), "x")
    assert (cell.text, cell.type, cell.reference, cell.occurrences) == (
        "Panoradio data set",
        "Dataset",
        True,
        1,
    )
    assert cell.start is None and cell.end is None
    # a system mention is taken as it is, even with an equals sign in it
    plain = matching.mention("n=3", "Parameter", c.AliasTable(), "with n=3 here")
    assert (plain.text, plain.reference) == ("n=3", False) and plain.start == 5
