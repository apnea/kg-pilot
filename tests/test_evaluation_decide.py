"""``kgp-eval decide``: the pre-registered rule, each branch on purpose.

Scores, run reports and costs are written to reach one branch of the rule at
a time. ``scores`` maps an experiment to (F1, low, high).
"""

from __future__ import annotations

from pathlib import Path

import eval_fixtures as fx
import pytest
import yaml

from kgp.evaluation import decision, stack_health

STATUS_OF_RANK = {
    rank: status for status, rank in stack_health.STATUS_RANK.items() if status != "ours"
}


def health(root: Path, setups: dict[str, float | None], ranks: dict[str, int]) -> None:
    """``experiments/stack_health.yaml`` with one component per stack."""
    stacks = {}
    for name, setup in setups.items():
        source = "measured" if setup is not None else stack_health.PENDING
        stacks[name] = {
            "title": name,
            "setup_minutes": {"value": setup, "source": source},
            "components": [
                {
                    "name": f"{name}-part",
                    "role": "part",
                    "status": STATUS_OF_RANK[ranks[name]],
                    "last_release_or_push": "2026-01-01",
                    "source": {"url": "https://example.invalid/x", "accessed": "2026-12-24"},
                    "health_rank": ranks[name],
                    "setup_minutes": {"value": setup, "source": source},
                }
            ],
        }
    (root / "experiments").mkdir(parents=True, exist_ok=True)
    (root / "experiments" / "stack_health.yaml").write_text(
        yaml.safe_dump({"schema_version": 1, "stacks": stacks}, sort_keys=False), encoding="utf-8"
    )


def scores_file(
    root: Path,
    name: str,
    f1: float | None,
    low: float | None,
    high: float | None,
    graded: dict | None = None,
) -> None:
    def interval(point: float | None, lo: float | None, hi: float | None) -> dict:
        return {"point": point, "low": lo, "high": hi, "support": 1}

    document = {
        "experiment": name,
        "measures": {
            "relation": {
                "strict": {"f1": interval(f1, low, high)},
                "lenient": {"f1": interval(0.9, 0.5, 1.0)},
            },
            "entity": {
                "strict": {"f1": interval(0.7, 0.4, 0.9)},
                "lenient": {"f1": interval(0.8, 0.5, 1.0)},
            },
        },
        "label_accuracy": {"correct": 1, "lenient_matches": 1, "accuracy": interval(1.0, 0.2, 1.0)},
        "graded_precision": graded,
        "raw_edge_precision": None,
    }
    fx.write_json(root / "out" / name / "scores.json", document)


def report(
    seconds: dict[str, float],
    papers: tuple[str, ...] = ("p1", "p2"),
    fail: tuple[str, str] | None = None,
    drop: tuple[str, str] | None = None,
    shape: str = "nested",
) -> dict:
    """A run report. ``seconds`` is the stage total; nested shapes split it
    over the papers. ``fail`` marks one (stage, paper) failed, ``drop`` omits
    one (stage, paper) record."""
    if shape == "flat":
        records = []
        for stage, total in seconds.items():
            for paper in papers:
                record = {
                    "stage": stage,
                    "paper_id": paper,
                    "seconds": total / len(papers),
                    "failures": [],
                }
                if fail == (stage, paper):
                    record["failures"] = ["exit code 1"]
                if drop == (stage, paper):
                    continue
                records.append(record)
        return {"experiment": "x", "runs": records}
    stages = {}
    for stage, total in seconds.items():
        per_paper = {paper: {"seconds": total / len(papers), "failures": []} for paper in papers}
        if fail and fail[0] == stage:
            per_paper[fail[1]] = {"seconds": 1.0, "failures": ["exit code 1"]}
        if drop and drop[0] == stage:
            del per_paper[drop[1]]
        stages[stage] = (
            {"seconds": total} if shape == "totals" else {"seconds": total, "papers": per_paper}
        )
    return {"experiment": "x", "stages": stages}


def staged(
    root: Path,
    scores: dict[str, tuple[float, float, float]],
    seconds: dict[str, float] | None = None,
    setups: dict[str, float | None] | None = None,
    ranks: dict[str, int] | None = None,
    reports: dict[str, dict] | None = None,
    graded: dict[str, dict] | None = None,
) -> Path:
    """Three things per experiment: scores, a passing run report, a cost."""
    names = list(scores)
    fx.make_repo(root, names)
    seconds = seconds or {"coref": 60.0, "ner": 120.0, "rel": 120.0}  # 5 minutes
    for name, (f1, low, high) in scores.items():
        scores_file(root, name, f1, low, high, (graded or {}).get(name))
        fx.write_run_report(root, name, (reports or {}).get(name, report(seconds)))
    health(root, setups or {name: None for name in names}, ranks or {name: 1 for name in names})
    return root


def decided(root: Path, capsys, names: str = "s1,s2,s3") -> tuple[int, str, str]:
    done = fx.run_cli(["decide", "--exp", names], root, capsys)
    text = (
        (root / "out" / "decision.md").read_text()
        if (root / "out" / "decision.md").is_file()
        else ""
    )
    return done.code, done.out + done.err, text


#: Three stacks, each separable from the others: 0.70 > 0.62 and 0.38 > 0.36.
CLEAR = {"s1": (0.80, 0.70, 0.88), "s2": (0.50, 0.38, 0.62), "s3": (0.30, 0.15, 0.36)}
#: The two leaders share an interval; the third is separable below both.
OVERLAP = {"s1": (0.80, 0.60, 0.90), "s2": (0.78, 0.60, 0.90), "s3": (0.30, 0.15, 0.36)}


def test_a_clear_winner_is_separable_from_every_other(tmp_path, capsys):
    code, _, text = decided(staged(tmp_path, CLEAR), capsys)
    assert code == 0
    assert (
        "**Pick: s1.** separable from every other gated experiment on strict relation F1." in text
    )
    assert "No detectable difference" not in text
    assert "1. s1: separable from every other gated experiment left (s2, s3)" in text


def test_the_runner_up_is_the_same_rule_applied_to_the_rest(tmp_path, capsys):
    _, _, text = decided(staged(tmp_path, CLEAR), capsys)
    assert "**Runner-up: s2.**" in text  # of {s2, s3}, s2 is separable from s3
    assert "2. s2: separable from every other gated experiment left (s3)" in text
    assert "3. s3: left over" in text
    assert (
        "Strict relation F1: s1 0.800 [0.700, 0.880], s2 0.500 [0.380, 0.620]. "
        "Their intervals do not overlap." in text
    )
    assert "s1 has the higher point estimate." in text


def test_overlapping_intervals_fall_to_cost_and_say_no_detectable_difference(tmp_path, capsys):
    root = staged(
        tmp_path,
        OVERLAP,
        setups={"s1": 30.0, "s2": 10.0, "s3": 0.0},
        ranks={"s1": 1, "s2": 4, "s3": 1},
    )
    reports = {"s1": report({"coref": 300.0}), "s2": report({"coref": 120.0})}
    for name, document in reports.items():
        fx.write_run_report(root, name, document)
    code, _, text = decided(root, capsys)
    assert code == 0
    assert "**Pick: s2. No detectable difference.**" in text
    assert (
        "the 95% intervals of s1, s2 overlap on strict relation F1, so there is no detectable "
        "difference; the pick falls to cost: lowest setup plus run minutes" in text
    )
    assert "**Runner-up: s1.**" in text  # the higher F1, at a cost the gold set cannot justify
    assert (
        "s1 would cost 23.0 min more for a difference in F1 the gold set cannot tell apart." in text
    )
    assert "1. s2: lowest cost among s1, s2 (no detectable difference)" in text
    assert (
        "2. s1: separable from every other gated experiment left (s3)" in text
    )  # s3 was out of the tie set


def test_an_unmeasured_setup_time_does_not_compete_on_cost(tmp_path, capsys):
    root = staged(tmp_path, OVERLAP, setups={"s1": None, "s2": 10.0, "s3": 0.0})
    code, _, text = decided(root, capsys)
    assert code == 0 and "**Pick: s2. No detectable difference.**" in text
    assert "Left out of the cost comparison, setup time not measured: s1" in text
    assert (
        "s1 has no measured setup time, so it was not compared on cost. "
        "Measure it and run decide again." in text
    )
    assert "Measure it and run decide again." in text


def test_without_any_measured_setup_the_pick_falls_to_health_rank(tmp_path, capsys):
    root = staged(tmp_path, OVERLAP, setups=None, ranks={"s1": 4, "s2": 1, "s3": 1})
    code, _, text = decided(root, capsys)
    assert code == 0 and "**Pick: s2. No detectable difference.**" in text
    assert "no member has a measured setup time, so the pick falls to health rank" in text
    assert "Neither has a measured setup time, so cost did not decide between them." in text
    root = staged(tmp_path / "flipped", OVERLAP, setups=None, ranks={"s1": 1, "s2": 4, "s3": 1})
    _, _, text = decided(root, capsys)
    assert "**Pick: s1. No detectable difference.**" in text


def test_intervals_that_merely_touch_are_not_separable(tmp_path, capsys):
    scores = {"s1": (0.70, 0.50, 0.80), "s2": (0.88, 0.80, 0.95)}
    root = staged(tmp_path, scores, setups={"s1": None, "s2": 10.0}, ranks={"s1": 1, "s2": 1})
    code, _, text = decided(root, capsys, "s1,s2")
    assert code == 0
    assert "| s1 | s2 | overlap |" in text  # 0.80 above 0.80 is not "above"
    assert "**Pick: s2. No detectable difference.**" in text


def test_a_tie_on_cost_goes_to_health_then_f1_then_name(tmp_path, capsys):
    even = {"s1": (0.80, 0.60, 0.90), "s2": (0.78, 0.60, 0.90)}
    root = staged(tmp_path, even, setups={"s1": 10.0, "s2": 10.0}, ranks={"s1": 4, "s2": 1})
    _, _, text = decided(root, capsys, "s1,s2")
    assert "**Pick: s2." in text  # same cost: the healthier stack
    root = staged(
        tmp_path / "healthy", even, setups={"s1": 10.0, "s2": 10.0}, ranks={"s1": 1, "s2": 1}
    )
    _, _, text = decided(root, capsys, "s1,s2")
    assert "**Pick: s1." in text  # same cost, same health: the higher F1
    twin = {"s1": (0.80, 0.60, 0.90), "s2": (0.80, 0.60, 0.90)}
    root = staged(
        tmp_path / "twin", twin, setups={"s1": 10.0, "s2": 10.0}, ranks={"s1": 1, "s2": 1}
    )
    _, _, text = decided(root, capsys, "s1,s2")
    assert "**Pick: s1." in text  # same everything: the first name


def test_a_failed_stage_fails_the_gate(tmp_path, capsys):
    root = staged(
        tmp_path,
        CLEAR,
        reports={"s1": report({"coref": 60.0, "ner": 120.0, "rel": 120.0}, fail=("rel", "p2"))},
    )
    code, _, text = decided(root, capsys)
    assert code == 0  # the rule still decides, over what passed
    assert "**Pick: s2.** separable from every other gated experiment" in text
    assert "- s1 is out: failed the gate: rel/p2: failures: 1" in text
    assert "No runner-up: one experiment passed the gate." not in text  # s3 is still there


def test_a_stage_with_no_record_for_a_paper_did_not_run_end_to_end(tmp_path, capsys):
    root = staged(tmp_path, CLEAR, reports={"s3": report({"a": 10.0, "b": 10.0}, drop=("b", "p2"))})
    code, _, text = decided(root, capsys)
    assert code == 0
    assert "no record for stage 'b' on paper 'p2'" in text
    assert "- s3 is out" in text


def test_the_gate_reads_the_usual_ways_of_saying_a_stage_failed(tmp_path, capsys):
    root = staged(tmp_path, {"s1": (0.5, 0.3, 0.7)})
    cases = {
        "count": {"stage": "rel", "paper_id": "p1", "seconds": 2, "failed": 2},
        "status": {"stage": "rel", "paper_id": "p1", "seconds": 2, "status": "failed"},
        "crash": {"stage": "rel", "paper_id": "p1", "seconds": 2, "status": "Crashed"},
        "exit": {"stage": "rel", "paper_id": "p1", "seconds": 2, "exit_code": 1},
        "flag": {"stage": "rel", "paper_id": "p1", "seconds": 2, "ok": False},
        "error": {"stage": "rel", "paper_id": "p1", "seconds": 2, "error": "CUDA out of memory"},
    }
    for name, bad in cases.items():
        good = {"stage": "ner", "paper_id": "p1", "seconds": 2, "failures": []}
        path = fx.write_run_report(root, "s1", {"runs": [good, bad]})
        result = decision.read_run_report(path)
        assert not result.passed, name
        assert result.reasons(), name
    fine = [
        {
            "stage": "ner",
            "paper_id": "p1",
            "seconds": 2,
            "failures": [],
            "status": "ok",
            "exit_code": 0,
        },
        {"stage": "rel", "paper_id": "p1", "seconds": 3, "failed": 0, "ok": True},
    ]
    path = fx.write_run_report(root, "s1", {"runs": fine})
    assert decision.read_run_report(path).passed


def test_an_undefined_f1_cannot_be_ranked(tmp_path, capsys):
    root = staged(tmp_path, {"s1": (0.5, 0.3, 0.7), "s2": (None, None, None)})
    code, _, text = decided(root, capsys, "s1,s2")
    assert code == 0
    assert "- s2 is out: cannot be ranked: strict relation F1 is undefined in its scores" in text
    assert "**Pick: s1.** It is the only experiment that passes the gate." in text
    assert "No runner-up: one experiment passed the gate." in text


def test_when_nothing_passes_the_gate_nothing_is_picked(tmp_path, capsys):
    broken = report({}, fail=("coref", "p1"))
    root = staged(tmp_path, {"s1": (0.5, 0.3, 0.7)}, reports={"s1": broken})
    code, _, text = decided(root, capsys, "s1")
    assert code == 0
    assert "No experiment passes the gate. Nothing is picked." in text
    assert "(fewer than two experiments passed the gate)" in text


def test_run_minutes_are_the_leaf_seconds_over_sixty(tmp_path, capsys):
    root = staged(tmp_path, {"s1": (0.5, 0.3, 0.7)})
    path = root / "out" / "s1" / "run_report.json"
    nested = decision.read_run_report(path)
    assert len(nested.records) == 6 and nested.seconds == pytest.approx(300.0)
    assert nested.passed and not nested.note
    flat = fx.write_run_report(
        root, "s1", report({"a": 60.0, "b": 30.0}, papers=("p1",), shape="flat")
    )
    assert decision.read_run_report(flat).seconds == pytest.approx(90.0)
    totals = fx.write_run_report(root, "s1", report({"a": 60.0, "b": 30.0}, shape="totals"))
    read = decision.read_run_report(totals)
    assert read.seconds == pytest.approx(90.0) and read.passed and read.note == ""
    bare = fx.write_run_report(root, "s1", {"seconds": 12, "failures": 0})
    read = decision.read_run_report(bare)
    assert read.seconds == 12.0 and read.passed
    empty = fx.write_run_report(root, "s1", {"experiment": "s1"})
    assert decision.read_run_report(empty).reasons() == ["no stage record at all"]


def harness_record(
    stage: str, paper: str, status: str = "ok", seconds: float = 1.5, **more
) -> dict:
    """One record as ``kgp.report.StageRecord.to_json`` writes it."""
    return {
        "stage": stage,
        "paper_id": paper,
        "kind": "job",
        "status": status,
        "outcome": "exit_0" if status == "ok" else None,
        "seconds": seconds,
        "cached": False,
        "exit_code": 0,
        "rows": 3,
        "rows_by_type": {"entity": 3, "relation": 0, "coref": 0},
        "gpu_mib": {"before_mib": 10, "delta_mib": None},
        "cache_dir": None,
        "version": None,
        "config_hash": None,
        "input_hash": None,
        "command": ["python", "/work/job.py"],
        "stderr_tail": "",
        "stdout_tail": "",
        "error": None,
        "details": {},
        **more,
    }


def harness_report(records: list[dict]) -> dict:
    """``run_report.json`` as ``kgp.run.run_report`` writes it."""
    return {
        "experiment": "s1",
        "title": "t",
        "schema": "schema/schema_v1.json",
        "aliases": "schema/aliases.csv",
        "stages": ["coreferee", "gliner-ner"],
        "gpus": None,
        "no_cache": False,
        "started": "2026-12-24T00:00:00",
        "finished": "2026-12-24T00:01:03",
        "duration_s": 63.0,
        "paper_ids": ["p1", "p2"],
        "n_records": len(records),
        "n_cached": 0,
        "n_failed": 0,
        "rows": 12,
        "rows_by_stage": {"gliner-ner": 12},
        "type_mismatches": [],
        "records": records,
    }


def test_the_report_the_harness_writes(tmp_path):
    root = staged(tmp_path, {"s1": (0.5, 0.3, 0.7)})
    records = [
        harness_record("coreferee", "p1"),
        harness_record("coreferee", "p2"),
        harness_record("gliner-ner", "p1", seconds=30.0),
        harness_record("gliner-ner", "p2", seconds=30.0),
    ]
    path = fx.write_run_report(root, "s1", harness_report(records))
    read = decision.read_run_report(path)
    assert len(read.records) == 4 and read.papers == ["p1", "p2"]
    assert read.seconds == 63.0 and read.passed and read.missing == []
    # a warm-up on the contract fixture: not a paper of the run
    records.append(harness_record("gliner-ner", "standin_00", seconds=300.0))
    path = fx.write_run_report(root, "s1", harness_report(records))
    read = decision.read_run_report(path)
    assert read.passed and read.missing == []
    assert read.seconds == 63.0  # it adds no run time
    assert read.note == (
        "1 record(s) are on papers not in the run's paper_ids and add no run time: "
        "gliner-ner/standin_00"
    )
    # a cache hit is no failure; a contract error is, and the top-level counts say nothing
    records[0].update(
        harness_record("coreferee", "p1", "cached", 0.0, exit_code=None, outcome=None)
    )
    records[1].update(
        harness_record(
            "coreferee",
            "p2",
            "failed",
            1.0,
            exit_code=2,
            outcome="contract_error",
            error="CONTRACT ERROR: row 3: subject_type 'Gadget' is not in the schema",
        )
    )
    path = fx.write_run_report(root, "s1", harness_report(records))
    read = decision.read_run_report(path)
    assert read.reasons() == ["coreferee/p2: status: failed"]
    # a stage that did not run for one paper
    records[1].update(harness_record("rel", "p2"))
    records[3].update(harness_record("rel", "p2"))  # gliner-ner now lacks p2
    path = fx.write_run_report(root, "s1", harness_report(records))
    read = decision.read_run_report(path)
    assert read.missing == [
        "'coreferee' on paper 'p2'",
        "'gliner-ner' on paper 'p2'",
        "'rel' on paper 'p1'",
    ]


def graded_number(point: float, graded: int, sample: int, frame: int) -> dict:
    """A graded precision as ``score`` writes it, from ``sample`` graded rows."""
    accepted = round(point * graded)
    return {
        "sheet": "out/grading/grading_sheet.xlsx",
        "sizes_from": "the sheet's sample file",
        "rows": sample,
        "graded": graded,
        "accepted": accepted,
        "rejected": graded - accepted,
        "unsure": sample - graded,
        "unreadable": 0,
        "sample": sample,
        "frame": frame,
        "precision": {"point": point, "low": 0.1, "high": 1.0, "support": graded},
        "minimum_rows": 30,
        "comparable": graded >= 30,
    }


def test_graded_precision_is_reported_and_never_ranked_on(tmp_path, capsys):
    """s2 grades perfectly on five rows and has the lower F1. The F1 decides;
    the report marks s2's sample too small to compare."""
    scores = {"s1": (0.80, 0.70, 0.88), "s2": (0.50, 0.38, 0.62)}
    graded = {"s1": graded_number(0.2, 80, 80, 1000), "s2": graded_number(1.0, 5, 5, 100)}
    code, _, text = decided(staged(tmp_path, scores, graded=graded), capsys, "s1,s2")
    assert code == 0
    assert "**Pick: s1.** separable from every other gated experiment" in text
    assert "| 0.200 [0.100, 1.000] |" in text  # s1: weak, comparable
    assert "| 1.000 [0.100, 1.000], too small (n=5) |" in text  # s2: perfect, too small
    assert "Graded precision is reported and never ranked on" in text
    # the pick does not move whether or not there are graded numbers
    plain = staged(tmp_path / "plain", scores)
    _, _, other = decided(plain, capsys, "s1,s2")
    assert [line for line in text.splitlines() if line.startswith("**Pick")] == [
        line for line in other.splitlines() if line.startswith("**Pick")
    ]


def test_missing_inputs_are_all_named_and_nothing_is_written(tmp_path, capsys):
    root = staged(tmp_path, CLEAR)
    (root / "out" / "s2" / "scores.json").unlink()
    (root / "out" / "s3" / "run_report.json").unlink()
    (root / "experiments" / "stack_health.yaml").unlink()
    code, out, text = decided(root, capsys)
    assert code == 3
    assert "missing input: out/s2/scores.json (the gold scores of 's2')" in out
    assert "missing input: out/s3/run_report.json (the run report of 's3')" in out
    assert "missing input: experiments/stack_health.yaml" in out
    assert not (root / "out" / "decision.md").exists() and text == ""


def test_a_stack_without_a_health_entry_is_an_error(tmp_path, capsys):
    root = staged(tmp_path, {"s1": (0.5, 0.3, 0.7), "s2": (0.4, 0.2, 0.6)})
    health(root, {"s1": None}, {"s1": 1})  # s2 is gone from the file
    code, out, _ = decided(root, capsys, "s1,s2")
    assert code == 4 and "has no entry for experiment 's2'" in out
    assert not (tmp_path / "out" / "decision.md").exists()


def test_decision_md_shows_scores_cost_and_health(tmp_path, capsys):
    root = staged(
        tmp_path,
        CLEAR,
        setups={"s1": 30.0, "s2": 10.0, "s3": None},
        ranks={"s1": 1, "s2": 4, "s3": 3},
    )
    code, out, text = decided(root, capsys)
    assert code == 0 and "wrote out/decision.md" in out
    assert "| s1 | passed | 6 | 5.0 | 0.800 [0.700, 0.880] |" in text
    assert "| s2 | s3 | separable |" in text and "| s1 | s2 | separable |" in text
    assert "setup 30.0 min + run 5.0 min = 35.0 min" in text
    assert "run 5.0 min, setup not measured (pending build report)" in text
    assert (
        "| s2 | setup 10.0 min + run 5.0 min = 15.0 min | measured | 4 | s2-part (frozen) |" in text
    )
    assert "The rule was fixed in advance" in text
