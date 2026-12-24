"""``kgp-eval grading``: a seeded sample of what each stack found.

Two scenarios. In the small one every stack holds fewer facts than the
sample size, so it gives all it has; it checks the sheet, the kinds, the
shared facts and the verdict column. In the large one the draws happen; it
checks that the same seed gives the same sheet, that another seed gives
another one, and that the frame sizes are right.
"""

from __future__ import annotations

import csv
import json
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
#: The one raw edge of the small scenario: s2's, unmapped by its rule table.
RAW_EDGE = ("svm", "raw/was-evaluated-on", "rmse")
ENTITIES = [
    ("svm", "Method"),
    ("lstm", "Method"),
    ("rmse", "Metric"),
    ("permutation entropy", "Concept"),
    ("lorenz dataset", "Dataset"),
]
SHEET = Path("out") / "grading" / "grading_sheet.xlsx"


def write_stack(root: Path, name: str, facts: list[tuple[str, str, str]], *more: dict) -> None:
    """A stack's tables: one triple per fact, each supported by sentence 2."""
    fx.write_entities(root, name, ENTITIES)
    rows = [
        {
            "subject_key": subject,
            "predicate": predicate,
            "object_key": obj,
            "paper_ids": ["p"],
            "sent_ids": ["p-S0002"],
        }
        for subject, predicate, obj in facts
    ]
    fx.write_triples(root, name, rows + list(more))


def built(tmp_path, experiments=("s1", "s2", "s3")) -> Path:
    """The small scenario: every stack holds fewer facts than the sample.
    s1: 2 mapped. s2: 3 mapped and 1 raw. s3: 3 mapped."""
    tmp_path = Path(tmp_path)
    fx.make_repo(tmp_path, experiments, aliases=ALIASES)
    fx.write_paper(tmp_path, "p", SECTIONS, SENTENCES)

    def row(subject, predicate, obj, papers, sentences):
        return {
            "subject_key": subject,
            "predicate": predicate,
            "object_key": obj,
            "paper_ids": papers,
            "sent_ids": sentences,
        }

    for name in experiments:
        fx.write_entities(tmp_path, name, ENTITIES)
        rows = [
            row(s, p, o, papers, sents)
            for s, p, o, papers, sents, stacks in FOUND
            if name in stacks
        ]
        if name == "s2":
            rows.append(row(*RAW_EDGE, ["p"], ["p-S0002"]))
        fx.write_triples(tmp_path, name, rows)
    return tmp_path


def fact(index: int, kind: str = "mapped") -> tuple[str, str, str]:
    """A fact of the large scenario, named by its number and its kind."""
    predicate = "used-for" if kind == "mapped" else f"raw/phrase-{index}"
    return (f"method {index:03d}", predicate, f"task {index:03d}")


#: Stack -> the mapped and the raw facts it holds, in the large scenario.
LARGE = {
    "s1": ([fact(i) for i in range(100)], [fact(i, "raw") for i in range(40)]),
    "s2": ([fact(i) for i in range(5)], []),  # all five are s1's too
    "s3": ([fact(i) for i in range(100, 110)] + [fact(0)], [fact(i, "raw") for i in range(5)]),
}
SIZES = ("--mapped-per-stack", "10", "--raw-per-stack", "6")


def large(tmp_path) -> Path:
    tmp_path = Path(tmp_path)
    fx.make_repo(tmp_path, tuple(LARGE), aliases=ALIASES)
    fx.write_paper(tmp_path, "p", SECTIONS, SENTENCES)
    for name, (mapped, raw) in LARGE.items():
        write_stack(tmp_path, name, mapped + raw)
    return tmp_path


def xlsx_rows(path, sheet: str = "grading"):
    return list(openpyxl.load_workbook(path)[sheet].iter_rows(values_only=True))


def body_of(root: Path) -> list[tuple]:
    return xlsx_rows(root / SHEET)[1:]


def ids(root: Path) -> set[str]:
    return {row[0] for row in body_of(root)}


def _attributed(root: Path) -> dict[str, int]:
    """How many rows each stack stands on."""
    counts: dict[str, int] = {}
    for row in body_of(root):
        for stack in row[6].split("|"):
            counts[stack] = counts.get(stack, 0) + 1
    return counts


def _rows_drawn(root: Path) -> int:
    """Rows there would be if no fact were drawn twice."""
    return sum(_attributed(root).values()) - sum(
        len(row[6].split("|")) - 1 for row in body_of(root)
    )


# ------------------------------------------------------ the small scenario


def test_a_stack_with_fewer_facts_than_the_sample_gives_all_of_them(tmp_path, capsys):
    built(tmp_path)
    done = fx.run_cli(["grading", "--exp", "s1,s2,s3"], tmp_path, capsys)
    assert done.code == 0, done.err
    rows = xlsx_rows(tmp_path / SHEET)
    assert rows[0] == grading.COLUMN_NAMES
    body = rows[1:]
    assert len(body) == 5  # four mapped facts and one raw edge
    assert [row[7] for row in body] == ["mapped"] * 4 + ["raw"]  # mapped rows come first
    # within the mapped rows: by predicate, then by the subject as displayed
    assert [(row[2], row[1]) for row in body] == [
        ("applied-to", "permutation entropy"),
        ("compared-with", "lstm"),
        ("compared-with", "support vector machine"),
        ("measured-by", "support vector machine"),
        ("raw/was-evaluated-on", "support vector machine"),
    ]
    assert "seed 20261224: up to 80 mapped facts and 30 raw edges per stack" in done.out
    assert "rows: 5 (4 mapped, 1 raw)" in done.out
    assert "  s1: 2 distinct triples" in done.out and "    mapped: 2 of 2" in done.out
    assert "    raw: 0 of 0" in done.out  # a stack with no raw edges contributes none
    assert "  s2: 4 distinct triples" in done.out and "    mapped: 3 of 3" in done.out
    assert "    raw: 1 of 1" in done.out


def test_a_fact_held_by_three_stacks_appears_once_and_counts_for_each(tmp_path, capsys):
    built(tmp_path)
    done = fx.run_cli(["grading", "--exp", "s1,s2,s3"], tmp_path, capsys)
    assert done.code == 0, done.err
    body = body_of(tmp_path)
    assert [row[6] for row in body] == ["s3", "s2|s3", "s1|s2|s3", "s1|s2", "s2"]
    once = [row for row in body if row[6] == "s1|s2|s3"]
    assert len(once) == 1 and once[0][1:4] == ("support vector machine", "compared-with", "lstm")
    assert "found by 1 stack(s): 2" in done.out
    assert "found by 2 stack(s): 2" in done.out
    assert "found by 3 stack(s): 1" in done.out
    sizes = json.loads((tmp_path / SHEET).parent.joinpath("grading_sheet.sample.json").read_text())
    # the shared fact is in each stack's sample
    assert sizes["stacks"]["s1"] == {
        "mapped": {"sample": 2, "frame": 2},
        "raw": {"sample": 0, "frame": 0},
    }
    assert sizes["stacks"]["s2"] == {
        "mapped": {"sample": 3, "frame": 3},
        "raw": {"sample": 1, "frame": 1},
    }
    assert sizes["stacks"]["s3"] == {
        "mapped": {"sample": 3, "frame": 3},
        "raw": {"sample": 0, "frame": 0},
    }


def test_the_sentence_is_the_first_supporting_one_at_most_two_joined(tmp_path, capsys):
    built(tmp_path)
    fx.run_cli(["grading", "--exp", "s1,s2,s3"], tmp_path, capsys)
    by_fact = {(row[1], row[2], row[3]): row for row in body_of(tmp_path)}
    support = by_fact[("lstm", "compared-with", "support vector machine")]
    # s2 saw it in sentence 6, s3 in sentences 2 and 5: the first two by number
    assert support[4] == TEXT["p-S0002"] + " | " + TEXT["p-S0005"]
    assert (support[5], support[6]) == ("p", "s2|s3")
    single = by_fact[("support vector machine", "compared-with", "lstm")]
    assert single[4] == TEXT["p-S0002"] and single[5] == "p"
    assert (single[8], single[9]) == (None, None)  # verdict and note are empty


def test_ids_are_stable_hashes_of_the_three_parts(tmp_path, capsys):
    built(tmp_path)
    fx.run_cli(["grading", "--exp", "s1,s2,s3"], tmp_path, capsys)
    before = ids(tmp_path)
    assert len(before) == 5
    assert all(value.startswith("t-") and len(value) == 14 for value in before)
    assert grading.fact_id("a", "b", "c") == grading.fact_id("a", "b", "c")
    assert grading.fact_id("a", "b", "c") != grading.fact_id("a", "b", "d")
    fx.run_cli(["grading", "--exp", "s1,s2,s3", "--force"], tmp_path, capsys)
    assert ids(tmp_path) == before  # a rebuilt sheet keeps its ids


def test_the_sheet_has_its_columns_a_sample_sheet_and_three_companions(tmp_path, capsys):
    built(tmp_path)
    done = fx.run_cli(["grading", "--exp", "s1,s2,s3", "--seed", "7"], tmp_path, capsys)
    assert done.code == 0, done.err
    path = tmp_path / SHEET
    workbook = openpyxl.load_workbook(path)
    sheet = workbook["grading"]
    assert sheet.freeze_panes == "A2" and sheet.protection.sheet is True
    # everything up to kind is locked; verdict and note are free
    assert [cell.protection.locked for cell in sheet[2]] == [True] * 8 + [False, False]
    (rule,) = sheet.data_validations.dataValidation
    assert rule.formula1 == '"accept,reject,unsure"' and rule.type == "list"
    assert str(rule.sqref) == "I2:I6"  # the verdict column, one right of kind
    assert sheet.auto_filter.ref == "A1:J6"
    # the sample sheet: the seed on the first row, then a table
    sample = list(workbook["sample"].iter_rows(values_only=True))
    assert sample[0][:6] == ("seed", 7, "mapped per stack", 80, "raw per stack", 30)
    table = {row[:2]: row[2:5] for row in sample if row and row[0] in ("s1", "s2", "s3")}
    assert table[("s1", "mapped")] == (2, 2, "the whole frame")
    assert table[("s2", "raw")] == (1, 1, "the whole frame")
    # an empty cell reads back as None, so look only at the cells that carry something
    assert any(row[0] == "rows" and row[2] == 5 and row[4] == "4 mapped, 1 raw" for row in sample)
    # the companions: the csv twin, the sample file, the report
    twin = list(csv.reader(path.with_suffix(".csv").open(newline="", encoding="utf-8")))
    assert twin[0] == list(grading.COLUMN_NAMES) and len(twin) == 6
    assert "grading_sheet.sample.json" in done.out and "grading_sheet.md" in done.out
    assert "Seed 7." in path.with_suffix(".md").read_text()


def test_a_sheet_that_holds_verdicts_is_not_replaced_without_force(tmp_path, capsys):
    built(tmp_path)
    path = tmp_path / SHEET
    fx.run_cli(["grading", "--exp", "s1,s2,s3"], tmp_path, capsys)
    workbook = openpyxl.load_workbook(path)
    workbook["grading"].cell(row=2, column=9, value="accept")
    workbook.save(path)
    done = fx.run_cli(["grading", "--exp", "s1,s2,s3"], tmp_path, capsys)
    assert done.code == 4
    assert "already holds 1 verdict(s); pass --force" in done.err
    assert body_of(tmp_path)[0][8] == "accept"  # untouched
    done = fx.run_cli(["grading", "--exp", "s1,s2,s3", "--force"], tmp_path, capsys)
    assert done.code == 0, done.err
    assert body_of(tmp_path)[0][8] is None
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
    for name in (
        "grading_sheet.xlsx",
        "grading_sheet.csv",
        "grading_sheet.sample.json",
        "grading_sheet.md",
    ):
        assert (tmp_path / "elsewhere" / name).is_file(), name
    assert not (tmp_path / "out" / "grading").exists()
    done = fx.run_cli(
        ["grading", "--exp", "s1,s2,s3", "--out", str(tmp_path / "named.xlsx")], tmp_path, capsys
    )
    assert done.code == 0, done.err
    assert (tmp_path / "named.sample.json").is_file() and (tmp_path / "named.md").is_file()


def test_rows_without_a_label_or_outside_the_schema_are_left_out_and_counted(tmp_path, capsys):
    built(tmp_path)
    unlabeled = {"subject_key": "svm", "predicate": "", "object_key": "rmse"}
    write_stack(
        tmp_path, "s1", [(s, p, o) for s, p, o, _, _, stacks in FOUND if "s1" in stacks], unlabeled
    )
    done = fx.run_cli(["grading", "--exp", "s1"], tmp_path, capsys)
    assert done.code == 0, done.err
    assert "s1: 2 distinct triples, 1 without a label left out" in done.out  # labelled only
    assert len(body_of(tmp_path)) == 2

    fx.write_triples(  # neither a schema label nor raw: nothing to grade it as
        tmp_path,
        "s2",
        [{"subject_key": "rmse", "predicate": "loves", "object_key": "lstm", "paper_ids": ["p"]}],
    )
    done = fx.run_cli(["grading", "--exp", "s2", "--force"], tmp_path, capsys)
    assert done.code == 0, done.err
    warning = "warning: s2: 1 triple(s) carry an edge label that is neither in the schema nor raw"
    assert warning in done.out
    assert body_of(tmp_path) == []  # the header alone


def test_a_fact_with_no_sentence_says_so(tmp_path, capsys):
    built(tmp_path)
    fx.write_triples(
        tmp_path,
        "s2",
        [{"subject_key": "rmse", "predicate": "uses", "object_key": "lstm", "paper_ids": ["p"]}],
    )
    done = fx.run_cli(["grading", "--exp", "s2"], tmp_path, capsys)
    assert done.code == 0, done.err
    assert "warning: 1 fact(s) have no supporting sentence" in done.out
    row = body_of(tmp_path)[0]
    assert (row[4] or "", row[5], row[7]) == ("", "p", "mapped")  # an empty cell reads back as None


def test_missing_inputs_are_named(tmp_path, capsys):
    built(tmp_path)
    (tmp_path / "out" / "s2" / "triples.parquet").unlink()
    done = fx.run_cli(["grading", "--exp", "s1,s2"], tmp_path, capsys)
    assert done.code == 3 and "out/s2/triples.parquet" in done.err
    (tmp_path / "out" / "s2" / "entities.parquet").unlink()
    done = fx.run_cli(["grading", "--exp", "s1,s2"], tmp_path, capsys)
    assert done.code == 3 and "out/s2/entities.parquet" in done.err  # the first file it needs
    (tmp_path / "text" / "p.sentences.json").unlink()
    done = fx.run_cli(["grading", "--exp", "s1"], tmp_path, capsys)
    assert done.code == 3 and "text/p.sentences.json" in done.err
    done = fx.run_cli(["grading", "--exp", "../elsewhere"], tmp_path, capsys)
    assert done.code == 4


def test_a_negative_sample_size_is_refused(tmp_path, capsys):
    built(tmp_path)
    done = fx.run_cli(["grading", "--exp", "s1", "--mapped-per-stack", "-1"], tmp_path, capsys)
    assert done.code == 4 and "--mapped-per-stack: must be 0 or more" in done.err
    done = fx.run_cli(["grading", "--exp", "s1", "--raw-per-stack", "-1"], tmp_path, capsys)
    assert done.code == 4 and "--raw-per-stack: must be 0 or more" in done.err


# ------------------------------------------------------ the large scenario


def test_the_same_seed_gives_the_same_sheet_and_another_seed_another(tmp_path, capsys):
    large(tmp_path)
    done = fx.run_cli(["grading", "--exp", "s1,s2,s3", *SIZES, "--seed", "11"], tmp_path, capsys)
    assert done.code == 0, done.err
    first = ids(tmp_path)
    # s1 drew 16, s2 5 and s3 15; a fact drawn by two of them is one row
    assert _attributed(tmp_path) == {"s1": 16, "s2": 5, "s3": 15}
    assert len(first) == _rows_drawn(tmp_path)
    fx.run_cli(
        ["grading", "--exp", "s1,s2,s3", *SIZES, "--seed", "11", "--force"], tmp_path, capsys
    )
    assert ids(tmp_path) == first  # reproducible
    fx.run_cli(
        ["grading", "--exp", "s1,s2,s3", *SIZES, "--seed", "12", "--force"], tmp_path, capsys
    )
    assert ids(tmp_path) != first  # another seed draws another sample
    assert "seed 11: up to 10 mapped facts and 6 raw edges per stack" in done.out
    assert f"rows: {len(first)}" in done.out


def test_a_stacks_sample_does_not_depend_on_what_else_is_in_the_sheet(tmp_path, capsys):
    large(tmp_path)
    fx.run_cli(["grading", "--exp", "s1", *SIZES], tmp_path, capsys)
    alone = ids(tmp_path)
    fx.run_cli(["grading", "--exp", "s1,s2,s3", *SIZES, "--force"], tmp_path, capsys)
    with_others = {row[0] for row in body_of(tmp_path) if "s1" in row[6].split("|")}
    assert with_others == alone
    assert len(alone) == 16  # s1 drew 10 mapped facts and 6 raw edges


def test_frame_sizes_are_stated_on_the_sheet_in_the_report_and_in_the_sample_file(tmp_path, capsys):
    large(tmp_path)
    done = fx.run_cli(["grading", "--exp", "s1,s2,s3", *SIZES, "--seed", "3"], tmp_path, capsys)
    assert done.code == 0, done.err
    folder = (tmp_path / SHEET).parent
    sizes = json.loads((folder / "grading_sheet.sample.json").read_text())
    assert sizes["seed"] == 3
    assert (sizes["mapped_per_stack"], sizes["raw_per_stack"]) == (10, 6)
    assert sizes["stacks"] == {
        "s1": {"mapped": {"sample": 10, "frame": 100}, "raw": {"sample": 6, "frame": 40}},
        "s2": {"mapped": {"sample": 5, "frame": 5}, "raw": {"sample": 0, "frame": 0}},
        "s3": {"mapped": {"sample": 10, "frame": 11}, "raw": {"sample": 5, "frame": 5}},
    }
    kinds = [row[7] for row in body_of(tmp_path)]
    assert sizes["rows"] == {"mapped": kinds.count("mapped"), "raw": kinds.count("raw")}
    # the console report
    for stack, mapped, raw in (
        ("s1", "10 of 100", "6 of 40"),
        ("s2", "5 of 5", "0 of 0"),
        ("s3", "10 of 11", "5 of 5"),
    ):
        assert f"  {stack}: " in done.out
        assert f"    mapped: {mapped}" in done.out and f"    raw: {raw}" in done.out
    # the markdown report and the workbook's sample sheet
    text = (folder / "grading_sheet.md").read_text()
    assert "| s1 | mapped | 10 | 100 | sampled |" in text
    assert "| s2 | mapped | 5 | 5 | all |" in text
    assert "| s3 | mapped | 10 | 11 | sampled |" in text
    sample = [row[:5] for row in xlsx_rows(tmp_path / SHEET, "sample")]
    assert ("s1", "mapped", 10, 100, "a sample of the frame") in sample
    assert ("s2", "raw", 0, 0, "the whole frame") in sample


def test_a_stack_gets_exactly_what_it_drew_and_a_shared_draw_is_one_row(tmp_path, capsys):
    """Fact 0 is held by all three stacks. s2 took all it has, so s2 always
    stands on the row; s1 and s3 stand on it only if they drew it. Whatever
    they drew, each stack's rows are exactly its own sample."""
    large(tmp_path)
    done = fx.run_cli(["grading", "--exp", "s1,s2,s3", *SIZES, "--seed", "3"], tmp_path, capsys)
    assert done.code == 0, done.err
    body = body_of(tmp_path)
    assert len({row[0] for row in body}) == len(body)  # one row per fact
    assert _attributed(tmp_path) == {"s1": 16, "s2": 5, "s3": 15}
    (shared,) = [row for row in body if row[0] == grading.fact_id(*fact(0))]
    on_it = set(shared[6].split("|"))
    assert "s2" in on_it and on_it <= {"s1", "s2", "s3"}
    # every stack stands only on facts inside its own frame
    frames = {
        stack: {grading.fact_id(*f) for f in mapped + raw} for stack, (mapped, raw) in LARGE.items()
    }
    for row in body:
        for stack in row[6].split("|"):
            assert row[0] in frames[stack], (stack, row[:4])
    # the mapped rows of s1 and of s3 are their samples of ten, and nothing else
    for stack in ("s1", "s3"):
        mapped = [row for row in body if stack in row[6].split("|") and row[7] == "mapped"]
        assert len(mapped) == 10
        assert len({row[0] for row in mapped}) == 10


# ------------------------------------------------------------- verdicts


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


def test_verdicts_read_back_with_their_kind(tmp_path, capsys):
    built(tmp_path)
    path = tmp_path / SHEET
    fx.run_cli(["grading", "--exp", "s1,s2,s3"], tmp_path, capsys)
    workbook = openpyxl.load_workbook(path)
    workbook["grading"].cell(row=2, column=9, value="accept")
    workbook["grading"].cell(row=3, column=10, value="right label")
    workbook.save(path)
    rows = grading.read_verdicts(path)
    assert [(row.verdict, row.note, row.kind) for row in rows[:2]] == [
        ("accept", "", "mapped"),
        (None, "right label", "mapped"),
    ]
    assert [(sorted(row.stacks), row.kind) for row in rows] == [
        (["s3"], "mapped"),
        (["s2", "s3"], "mapped"),
        (["s1", "s2", "s3"], "mapped"),
        (["s1", "s2"], "mapped"),
        (["s2"], "raw"),
    ]


def test_a_sheet_from_before_there_were_kinds_reads_raw_predicates_as_raw(tmp_path, capsys):
    built(tmp_path)
    fx.run_cli(["grading", "--exp", "s1,s2,s3"], tmp_path, capsys)
    path = tmp_path / SHEET.with_suffix(".csv")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    kind = rows[0].index("kind")
    without = [[cell for index, cell in enumerate(row) if index != kind] for row in rows]
    without.append(["t-raw", "a", "raw/x", "b", "s", "p", "s1", "reject", ""])
    with path.open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows(without)
    read = grading.read_verdicts(path)
    assert [row.kind for row in read] == ["mapped"] * 4 + ["raw"] * 2
    assert read[-1].verdict == "reject"
