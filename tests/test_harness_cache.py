"""The cache key (contract/README.md, section 8): the same input hits, and a
changed parameter, schema, code hash or upstream file misses."""

from __future__ import annotations

import json
from pathlib import Path

import kgp_contract as kc
from conftest import crash, write_rows

from kgp.cache import (
    code_files,
    config_digest,
    harness_code_hash,
    hash_code,
    input_digest,
    sha256_file,
    version_of,
)
from kgp.run import run_experiment
from kgp.stage import StageOptions


def test_hash_code_follows_content_not_timestamps(repo):
    first = hash_code(repo, ("stacks/gliner",))
    (repo.path("stacks", "gliner", "ner.py")).touch()
    assert hash_code(repo, ("stacks/gliner",)) == first
    # order and spelling of the paths are part of the key
    assert hash_code(repo, ("stacks/gliner", "stacks/dygiepp")) == hash_code(
        repo, ("stacks/dygiepp", "stacks/gliner")
    )
    assert hash_code(repo, ("stacks/gliner",)) != hash_code(repo, ("stacks/dygiepp",))


def test_hash_code_ignores_caches_and_non_source_files(repo):
    gliner = repo.path("stacks", "gliner")
    before = hash_code(repo, ("stacks/gliner",))
    (gliner / ".ruff_cache" / "0.17.8").mkdir(parents=True)
    (gliner / ".ruff_cache" / "0.17.8" / "1234").write_text("x", encoding="utf-8")
    (gliner / "__pycache__").mkdir(exist_ok=True)
    (gliner / "__pycache__" / "ner.cpython-312.pyc").write_bytes(b"\x00")
    (gliner / "notes.log").write_text("run 1\n", encoding="utf-8")
    (gliner / "ner.py.orig").write_text("old", encoding="utf-8")
    (gliner / "README.md").write_text("# notes\n", encoding="utf-8")
    assert hash_code(repo, ("stacks/gliner",)) == before
    (gliner / "new_module.py").write_text("x = 1\n", encoding="utf-8")
    assert hash_code(repo, ("stacks/gliner",)) != before
    (gliner / "labels.json").write_text("{}", encoding="utf-8")
    assert hash_code(repo, ("stacks/gliner",)) != before


def test_code_files_whitelist(tmp_path):
    (tmp_path / "a.py").write_text("x", encoding="utf-8")
    (tmp_path / "README.log").write_text("x", encoding="utf-8")
    assert [path.name for path in code_files(tmp_path)] == ["a.py"]
    assert code_files(tmp_path / "a.py") == [tmp_path / "a.py"]
    assert code_files(tmp_path / "missing") == []


def test_a_missing_code_path_hashes_as_missing(repo):
    assert hash_code(repo, ("stacks/nothing",)) != hash_code(repo, ("stacks/gliner",))
    assert len(hash_code(repo, ("stacks/nothing",))) == 64


def test_harness_code_hash_covers_the_modules_not_the_evaluation(repo, tmp_path):
    (repo.path("src", "kgp")).mkdir(parents=True)
    (repo.path("src", "kgp", "a.py")).write_text("1", encoding="utf-8")
    (repo.path("src", "kgp", "evaluation")).mkdir()
    (repo.path("src", "kgp", "evaluation", "b.py")).write_text("2", encoding="utf-8")
    before = harness_code_hash(repo)
    (repo.path("src", "kgp", "evaluation", "b.py")).write_text("3", encoding="utf-8")
    assert harness_code_hash(repo) == before
    (repo.path("src", "kgp", "a.py")).write_text("4", encoding="utf-8")
    assert harness_code_hash(repo) != before


def test_config_digest_covers_params_schema_and_named_files(repo):
    schema = repo.path("schema", "schema_v1.json")
    rules = repo.path("stacks", "openie", "relation_rules.csv")
    base = config_digest(repo, {"rules": "stacks/openie/relation_rules.csv"}, schema, {})
    assert base == config_digest(repo, {"rules": "stacks/openie/relation_rules.csv"}, schema, {})
    assert base != config_digest(
        repo, {"rules": "stacks/openie/relation_rules.csv", "workers": 2}, schema, {}
    )
    assert base != config_digest(
        repo, {"rules": "stacks/openie/relation_rules.csv"}, schema, {"contract": "x"}
    )
    rules.write_text(rules.read_text(encoding="utf-8") + "\nzzz,measured-by\n", encoding="utf-8")
    assert base != config_digest(repo, {"rules": "stacks/openie/relation_rules.csv"}, schema, {})
    original = schema.read_text(encoding="utf-8")
    schema.write_text(original.replace('"v1"', '"v2"'), encoding="utf-8")
    assert base != config_digest(repo, {"rules": "stacks/openie/relation_rules.csv"}, schema, {})


def test_input_digest_and_version():
    assert input_digest([("sentences", "a"), ("upstream:ner", None)]) == input_digest(
        [("sentences", "a"), ("upstream:ner", None)]
    )
    assert input_digest([("sentences", "a"), ("upstream:ner", None)]) != input_digest(
        [("sentences", "a"), ("upstream:ner", "b")]
    )
    assert input_digest([("sentences", "a")]) != input_digest(
        [("sentences", "a"), ("upstream:ner", None)]
    )
    assert version_of("sha256:" + "a" * 64, "b" * 64) == "a" * 12 + "-" + "b" * 12
    assert version_of(None, "b" * 64) == "noimage-" + "b" * 12


# -- through the runner -------------------------------------------------------


def run(repo, docker, log, **options):
    return run_experiment(repo, "s1", None, StageOptions(**options), docker, log.append)


def statuses(repo) -> list[tuple[str, str, bool]]:
    report = json.loads((repo.out_dir("s1") / "run_report.json").read_text(encoding="utf-8"))
    return [(record["stage"], record["status"], record["cached"]) for record in report["records"]]


def cache_dirs(repo) -> list[Path]:
    return sorted(repo.cache_root().glob("*/*/*/*/assertions.jsonl"))


def test_the_same_input_hits_the_cache(fake_docker, docker, repo, lines):
    assert run(repo, docker, lines) == 0
    assert statuses(repo) == [
        (name, "ok", False) for name in ("coreferee", "gliner-ner", "gliner-relex")
    ]
    assert len(fake_docker.run_calls()) == 3
    assert run(repo, docker, lines) == 0
    assert statuses(repo) == [
        (name, "cached", True) for name in ("coreferee", "gliner-ner", "gliner-relex")
    ]
    assert len(fake_docker.run_calls()) == 3  # nothing ran again
    report = json.loads((repo.out_dir("s1") / "run_report.json").read_text(encoding="utf-8"))
    assert all(record["seconds"] == 0 and record["exit_code"] == 0 for record in report["records"])


def test_a_changed_parameter_misses_for_that_stage_only(fake_docker, docker, repo, lines):
    run(repo, docker, lines)
    path = repo.experiment_path("s1")
    path.write_text(
        path.read_text(encoding="utf-8").replace("threshold: 0.5", "threshold: 0.4"),
        encoding="utf-8",
    )
    run(repo, docker, lines)
    assert statuses(repo) == [
        ("coreferee", "cached", True),
        ("gliner-ner", "ok", False),
        ("gliner-relex", "cached", True),  # the ner file it reads came out the same
    ]
    assert len(fake_docker.run_calls()) == 4


def test_a_changed_schema_misses_everywhere(fake_docker, docker, repo, lines):
    run(repo, docker, lines)
    schema = repo.path("schema", "schema_v1.json")
    schema.write_text(schema.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    run(repo, docker, lines)
    assert [status for _, status, _ in statuses(repo)] == ["ok", "ok", "ok"]
    assert len(fake_docker.run_calls()) == 6


def test_a_changed_code_file_misses_the_stages_that_mount_it(fake_docker, docker, repo, lines):
    run(repo, docker, lines)
    (repo.path("stacks", "gliner", "common.py")).write_text("# a comment\n", encoding="utf-8")
    run(repo, docker, lines)
    assert [cached for _, _, cached in statuses(repo)] == [False, False, False]
    assert len(fake_docker.run_calls()) == 6
    (repo.path("stacks", "dygiepp", "extract.py")).write_text("# a comment\n", encoding="utf-8")
    run(repo, docker, lines)
    assert [cached for _, _, cached in statuses(repo)] == [True, True, True]


def test_a_changed_upstream_file_misses_the_stage_that_reads_it(fake_docker, docker, repo, lines):
    run(repo, docker, lines)
    ner = next(path for path in repo.cache_root().glob("gliner-ner/*/*/*/assertions.jsonl"))
    rows = [
        json.loads(line) for line in ner.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    rows.append(dict(rows[0], subject="tau", subject_start=84, subject_end=87))
    write_rows(ner, rows)
    run(repo, docker, lines)
    assert statuses(repo) == [
        ("coreferee", "cached", True),
        ("gliner-ner", "cached", True),
        ("gliner-relex", "ok", False),
    ]
    assert len(fake_docker.run_calls()) == 4


def test_a_new_image_id_misses_every_stage_of_that_image(fake_docker, docker, repo, lines):
    run(repo, docker, lines)
    fake_docker.images["kgp/gliner:0.1.0"] = "sha256:" + "f" * 64
    run(repo, docker, lines)
    assert [cached for _, _, cached in statuses(repo)] == [False, False, False]


def test_no_cache_runs_everything_again_and_replaces_it(fake_docker, docker, lines, repo):
    run(repo, docker, lines)
    before = {path: sha256_file(path) for path in cache_dirs(repo)}
    assert run(repo, docker, lines, no_cache=True) == 0
    assert [cached for _, _, cached in statuses(repo)] == [False, False, False]
    assert len(fake_docker.run_calls()) == 6
    assert {
        path: sha256_file(path) for path in cache_dirs(repo)
    } == before  # same key, same content
    assert not list(repo.cache_root().glob("*/.staging-*"))


def test_meta_json_sits_next_to_the_rows(fake_docker, docker, repo, lines):
    run(repo, docker, lines)
    meta_path = next(repo.cache_root().glob("gliner-ner/*/*/*/meta.json"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert (
        meta["component"] == "gliner-ner"
        and meta["exit_code"] == 0
        and meta["paper_id"] == "standin_00"
    )
    assert meta["command"][0] == "docker" and meta["image"] == "kgp/gliner:0.1.0"
    assert meta["params"] == {"model": "gliner-community/gliner_medium-v2.5", "threshold": 0.5}
    assert meta["gpu_mib"]["delta_mib"] is None or isinstance(meta["gpu_mib"]["delta_mib"], int)
    rows = kc.read_assertions(str(meta_path.with_name("assertions.jsonl")))
    assert kc.summarize(rows) == {"entity": 3, "relation": 0, "coref": 0}
    assert all(row["stack"] == "" for row in rows)  # the runner stamps the stack later


def test_a_failure_is_never_cached(fake_docker, docker, repo, lines):
    fake_docker.behaviour["/work/ner.py"] = crash(1)
    assert run(repo, docker, lines) == 1
    assert not list(repo.cache_root().glob("gliner-ner/*"))
    del fake_docker.behaviour["/work/ner.py"]
    assert run(repo, docker, lines) == 0
    assert [cached for _, _, cached in statuses(repo)] == [True, False, False]


def test_a_cached_file_that_no_longer_validates_runs_again(fake_docker, docker, repo, lines):
    run(repo, docker, lines)
    ner = next(repo.cache_root().glob("gliner-ner/*/*/*/assertions.jsonl"))
    rows = [
        json.loads(line) for line in ner.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    rows[0]["subject_type"] = "Gadget"
    write_rows(ner, rows)
    run(repo, docker, lines)
    # the rows that came back are the old ones, so the stage that reads them hits
    assert statuses(repo) == [
        ("coreferee", "cached", True),
        ("gliner-ner", "ok", False),
        ("gliner-relex", "cached", True),
    ]
    assert any("unreadable" in line for line in lines)
    fixed = kc.read_assertions(str(ner))
    assert all(row["subject_type"] != "Gadget" for row in fixed)
