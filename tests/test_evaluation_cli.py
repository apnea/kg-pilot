"""Exit codes of ``kgp-eval``: what every command prints, and when.

The contract (plan step A7): a missing input names the file and exits 3; an
unusable one exits 4; a usage error exits 2; nothing prints a traceback.
"""

from __future__ import annotations

from pathlib import Path

import eval_fixtures as fx
import pytest

from kgp.evaluation import cli

COMMANDS = ["scope", "gold-import", "score", "stats", "sanity", "grading", "decide"]


# ------------------------------------------------------- each command


def test_scope(tmp_path, capsys):
    done = fx.run_cli(["scope", "--paper", "a"], tmp_path, capsys)
    assert (done.code, "schema/schema_v1.json" in done.err) == (3, True)
    fx.make_repo(tmp_path, ("e1",))
    done = fx.run_cli(["scope", "--paper", "a"], tmp_path, capsys)
    assert done.code == 3 and "missing input: text/a.sentences.json" in done.err


def test_gold_import(tmp_path, capsys):
    fx.make_repo(tmp_path, ("e1",))
    fx.write_paper(tmp_path, "a", fx.SECTIONS_A, fx.SENTENCES_A)
    done = fx.run_cli(["gold-import", "--sheet", "gold/sheets/a.xlsx"], tmp_path, capsys)
    assert done.code == 3 and "missing input: gold/sheets/a.xlsx" in done.err
    # a sheet whose paper was never parsed
    (tmp_path / "gold" / "sheets").mkdir(parents=True)
    (tmp_path / "gold" / "sheets" / "zz.csv").write_text(
        "paper_id,sent_id,section,sentence,subject,subject_type,relation,object,object_type,note\n"
        "zz,zz-S0001,A,B,thing,Concept,,,,\n",
        encoding="utf-8",
    )
    done = fx.run_cli(["gold-import", "--sheet", "gold/sheets/zz.csv"], tmp_path, capsys)
    assert done.code == 3 and "missing input: text/zz.sentences.json" in done.err
    assert "hint: run: make parse" in done.err


def one_missing_at_a_time(
    root: Path, args: list[str], steps: list[tuple[Path, str]], capsys
) -> None:
    """Delete one file, run, check it is the one named, put it back."""
    for path, named in steps:
        assert path.is_file(), path
        saved = path.read_bytes()
        path.unlink()
        try:
            done = fx.run_cli(args, root, capsys)
            assert done.code == 3, (named, done.err)
            assert f"missing input: {named}" in done.err, done.err
            assert "Traceback" not in done.err
        finally:
            path.write_bytes(saved)


def test_score_names_each_missing_file_in_turn(tmp_path, capsys):
    root = fx.score_case(tmp_path)
    one_missing_at_a_time(
        root,
        ["score", "--exp", "e1"],
        [
            (root / "experiments" / "e1.yaml", "experiments/e1.yaml"),
            (root / "out" / "e1" / "assertions.parquet", "out/e1/assertions.parquet"),
            (root / "gold" / "a.gold.csv", "gold/<paper_id>.gold.csv"),
            (root / "text" / "a.sentences.json", "text/a.sentences.json"),
            (root / "schema" / "aliases.csv", "schema/aliases.csv"),
            (root / "schema" / "schema_v1.json", "schema/schema_v1.json"),
        ],
        capsys,
    )
    assert fx.run_cli(["score", "--exp", "e1"], root, capsys).code == 0  # everything back


def test_score_without_any_gold_file_says_so(tmp_path, capsys):
    root = fx.score_case(tmp_path)
    (root / "gold" / "a.gold.csv").unlink()
    done = fx.run_cli(["score", "--exp", "e1"], root, capsys)
    assert done.code == 3
    assert "missing input: gold/<paper_id>.gold.csv (no paper has a gold file yet)" in done.err
    assert "kgp-eval scope --paper <id>" in done.err


def stats_case(root: Path) -> Path:
    """The smallest tables ``stats`` accepts."""
    fx.make_repo(root, ("e1",))
    fx.write_entities(root, "e1", [("svm", "Method")])
    fx.write_triples(
        root,
        "e1",
        [{"subject_key": "svm", "predicate": "used-for", "object_key": "forecasting"}],
    )
    fx.write_parquet(
        root / "out" / "e1" / "assertions.parquet",
        [{"record_type": "entity", "subject": "svm", "object": None}],
    )
    return root


def test_stats_names_each_missing_file_in_turn(tmp_path, capsys):
    root = stats_case(tmp_path)
    one_missing_at_a_time(
        root,
        ["stats", "--exp", "e1"],
        [
            (root / "experiments" / "e1.yaml", "experiments/e1.yaml"),
            (root / "out" / "e1" / "entities.parquet", "out/e1/entities.parquet"),
            (root / "out" / "e1" / "triples.parquet", "out/e1/triples.parquet"),
            (root / "out" / "e1" / "assertions.parquet", "out/e1/assertions.parquet"),
            (root / "schema" / "aliases.csv", "schema/aliases.csv"),
            (root / "schema" / "schema_v1.json", "schema/schema_v1.json"),
        ],
        capsys,
    )
    assert fx.run_cli(["stats", "--exp", "e1"], root, capsys).code == 0


def test_sanity_names_each_missing_file_in_turn(tmp_path, capsys):
    fx.make_repo(tmp_path, ("e1",))
    done = fx.run_cli(["sanity", "--exp", "e1"], tmp_path, capsys)
    assert done.code == 3 and "missing input: out/e1/entities.parquet" in done.err
    fx.write_entities(tmp_path, "e1", [("svm", "Method")])
    done = fx.run_cli(["sanity", "--exp", "e1"], tmp_path, capsys)
    assert done.code == 3 and "missing input: out/e1/triples.parquet" in done.err
    fx.write_triples(
        tmp_path,
        "e1",
        [{"subject_key": "svm", "predicate": "used-for", "object_key": "x", "paper_ids": ["p"]}],
    )
    done = fx.run_cli(["sanity", "--exp", "e1"], tmp_path, capsys)
    assert done.code == 3 and "missing input: out/e1/graph.ttl" in done.err
    assert "hint: make graph EXP=e1" in done.err


def test_grading_and_decide(tmp_path, capsys):
    fx.make_repo(tmp_path, ("s1", "s2"))
    done = fx.run_cli(["grading", "--exp", "s1,s2"], tmp_path, capsys)
    assert done.code == 3 and "missing input: out/s1/entities.parquet" in done.err
    done = fx.run_cli(["decide", "--exp", "s1,s2"], tmp_path, capsys)
    assert done.code == 3
    # every missing file at once, and nothing written
    for named in (
        "out/s1/scores.json",
        "out/s1/run_report.json",
        "out/s2/scores.json",
        "out/s2/run_report.json",
        "experiments/stack_health.yaml",
    ):
        assert f"missing input: {named}" in done.err, named
    assert not (tmp_path / "out" / "decision.md").exists()


@pytest.mark.parametrize("command", ["score", "stats", "sanity", "grading"])
def test_a_missing_experiment_file_is_named_first(tmp_path, capsys, command):
    # ``decide`` reads no experiment file: it names the outputs instead (above)
    done = fx.run_cli([command, "--exp", "s1"], tmp_path, capsys)
    assert done.code == 3
    assert "missing input: experiments/s1.yaml" in done.err
    assert "Traceback" not in done.err


# ------------------------------------------------- unusable inputs


def corrupt(root: Path) -> Path:
    """Everything ``stats`` needs, with a triple table that is not parquet."""
    fx.make_repo(root, ("e1",))
    fx.write_entities(root, "e1", [("svm", "Method")])
    (root / "out" / "e1" / "triples.parquet").write_bytes(b"not a parquet file")
    return root


def test_an_unreadable_table_exits_4_without_a_traceback(tmp_path, capsys):
    done = fx.run_cli(["stats", "--exp", "e1"], corrupt(tmp_path), capsys)
    assert done.code == 4
    assert "kgp-eval: invalid input: out/e1/triples.parquet: cannot be read as parquet" in done.err
    assert "Traceback" not in done.err


def test_a_broken_sentences_file_exits_4(tmp_path, capsys):
    fx.make_repo(tmp_path, ("e1",))
    (tmp_path / "text").mkdir()
    (tmp_path / "text" / "a.sentences.json").write_text("{not json", encoding="utf-8")
    done = fx.run_cli(["scope", "--paper", "a"], tmp_path, capsys)
    assert done.code == 4 and "text/a.sentences.json" in done.err and "Traceback" not in done.err


def test_a_broken_experiment_file_exits_4(tmp_path, capsys):
    fx.make_repo(tmp_path, ("e1",))
    (tmp_path / "experiments" / "e1.yaml").write_text("experiment: [unclosed", encoding="utf-8")
    done = fx.run_cli(["stats", "--exp", "e1"], tmp_path, capsys)
    assert done.code == 4 and "experiments/e1.yaml: not valid YAML" in done.err


def test_a_broken_scores_file_exits_4(tmp_path, capsys):
    fx.make_repo(tmp_path, ("e1",))
    fx.write_json(tmp_path / "out" / "e1" / "scores.json", {"experiment": "e1"})
    fx.write_run_report(tmp_path, "e1", {"stages": {}})
    (tmp_path / "experiments" / "stack_health.yaml").write_text(
        "stacks:\n  e1:\n    components:\n"
        "      - {name: x, role: x, status: ours, source: {url: stacks/x, accessed: '2026-12-24'}, "
        "health_rank: 1, setup_minutes: {value: null, source: pending}}\n",
        encoding="utf-8",
    )
    done = fx.run_cli(["decide", "--exp", "e1"], tmp_path, capsys)
    assert done.code == 4 and "out/e1/scores.json: is not a scores file: no 'measures'" in done.err


def test_a_directory_where_a_file_is_expected_exits_4(tmp_path, capsys):
    fx.make_repo(tmp_path, ("e1",))
    schema = tmp_path / "schema" / "schema_v1.json"
    schema.unlink()
    schema.mkdir()  # the first file ``stats`` opens, in the wrong form
    done = fx.run_cli(["stats", "--exp", "e1"], tmp_path, capsys)
    assert done.code == 4 and "schema/schema_v1.json: not a regular file" in done.err


@pytest.mark.parametrize("name", ["../elsewhere", "S1", "a/b", ""])
def test_an_experiment_name_that_is_not_a_name_exits_4(tmp_path, capsys, name):
    fx.make_repo(tmp_path, ("e1",))
    done = fx.run_cli(["stats", "--exp", name], tmp_path, capsys)
    assert done.code == 4 and "Traceback" not in done.err


# ------------------------------------------------------------ usage


def test_usage_errors_exit_2():
    for argv in ([], ["no-such-command"], ["stats"], ["score"], ["scope"], ["grading"]):
        with pytest.raises(SystemExit) as caught:
            cli.build_parser().parse_args(argv)
        assert caught.value.code == 2, argv


def test_no_experiment_at_all_exits_4(tmp_path, capsys):
    done = fx.run_cli(["grading", "--exp", ","], tmp_path, capsys)
    assert done.code == 4 and "name at least one experiment" in done.err


def test_help_lists_the_commands():
    text = cli.build_parser().format_help()
    for command in COMMANDS:
        assert command in text


def test_the_root_is_the_working_directory_by_default(tmp_path, capsys, monkeypatch):
    fx.make_repo(tmp_path, ("e1",))
    monkeypatch.chdir(tmp_path)
    code = cli.run(["stats", "--exp", "e1"])
    captured = capsys.readouterr()
    assert code == 3
    assert "missing input: out/e1/entities.parquet" in captured.err  # relative, as typed


def test_a_relative_path_falls_back_to_the_root(tmp_path, capsys, monkeypatch):
    """A path on the command line is relative to the working directory; when
    nothing is there, to ``--root``."""
    fx.make_repo(tmp_path, ("e1",))
    fx.write_paper(tmp_path, "a", fx.SECTIONS_A, fx.SENTENCES_A)
    fx.write_json(tmp_path / "schema" / "small.json", fx.SCHEMA)
    empty = tmp_path / "cwd"
    empty.mkdir()
    monkeypatch.chdir(empty)  # "schema/small.json" is not here
    done = fx.run_cli(["scope", "--paper", "a", "--schema", "schema/small.json"], tmp_path, capsys)
    assert done.code == 0, done.err
    assert (tmp_path / "gold" / "sheets" / "a.xlsx").is_file()
