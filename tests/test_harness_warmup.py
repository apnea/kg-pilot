"""``kgp warmup``: each job image once, with a network, so that weights land
in the image's cache volume."""

from __future__ import annotations

import subprocess

import pytest
from conftest import crash, mounts_of, script_of

from kgp.cli import main
from kgp.errors import HarnessError
from kgp.stage import StageOptions
from kgp.warmup import warm_up


def test_warmup_runs_each_image_script_then_each_component(fake_docker, docker, repo, lines):
    assert warm_up(repo, None, StageOptions(), docker, lines.append) == 0
    runs = fake_docker.run_calls()
    assert [script_of(argv) for argv in runs] == [
        "/work/extract.py",  # DyGIE++ comes first by name; its weights are in the image
        "/work/warmup.py",
        "/work/coref.py",
        "/work/ner.py",
        "/work/rel.py",
    ]
    warmer = runs[1]
    assert "--network" not in warmer  # warm-up is the one time a container gets a network
    assert "--user" not in warmer  # a fresh cache volume lets only root write
    assert "kgp_hf_cache:/hf_cache" in warmer
    binds = [
        warmer[i + 1]
        for i, token in enumerate(warmer)
        if token == "-v" and warmer[i + 1].startswith("/")
    ]
    assert len(binds) == 1 and binds[0].endswith(":/work:ro,z")
    assert warmer[warmer.index("python") :][-2:] == [
        "--extra-model",
        "gliner-community/gliner_medium-v2.5",
    ]
    for argv in (runs[0], *runs[2:]):
        assert "--network" not in argv and "--user" in argv and "--rm" in argv
        mounts = mounts_of(argv)
        assert mounts["/input/sentences.json"].endswith(
            "contract/tests/fixtures/standin_00.sentences.json"
        )
        assert mounts["/input/schema.json"].endswith("contract/tests/fixtures/schema_min.json")
    assert sum("PASS" in line for line in lines) == 5
    assert lines[-1] == "warmup: 0 failure(s)"


def test_a_missing_image_is_a_recorded_failure(fake_docker, docker, repo, lines):
    fake_docker.images.pop("kgp/gliner:0.1.0")
    assert warm_up(repo, None, StageOptions(), docker, lines.append) == 1
    assert [script_of(argv) for argv in fake_docker.run_calls()] == ["/work/extract.py"]
    assert any("FAIL kgp/gliner:0.1.0: not installed" in line for line in lines)
    assert lines[-1] == "warmup: 1 failure(s)"


def test_a_failing_warmup_script_is_recorded_and_the_components_still_run(
    fake_docker, docker, repo, lines
):
    fake_docker.behaviour["/work/warmup.py"] = crash(1, "huggingface_hub: 404")
    assert warm_up(repo, ["kgp/gliner:0.1.0"], StageOptions(), docker, lines.append) == 1
    assert any("FAIL warmup.py: crash: exit code 1" in line for line in lines)
    assert any("huggingface_hub: 404" in line for line in lines)
    assert [script_of(argv) for argv in fake_docker.run_calls()] == [
        "/work/warmup.py",
        "/work/coref.py",
        "/work/ner.py",
        "/work/rel.py",
    ]


def test_a_failing_fixture_job_is_recorded(fake_docker, docker, repo, lines):
    fake_docker.behaviour["/work/extract.py"] = crash(2, "CONTRACT ERROR: row 1")
    assert warm_up(repo, ["kgp/dygiepp:0.1.0"], StageOptions(), docker, lines.append) == 1
    assert any("FAIL dygiepp on the fixture: contract_error" in line for line in lines)


def test_an_hanging_warmup_script_is_stopped(fake_docker, docker, repo, lines):
    def hang(mounts, output_dir):
        raise subprocess.TimeoutExpired(["docker", "run"], 1.0)

    fake_docker.behaviour["/work/warmup.py"] = hang
    assert (
        warm_up(repo, ["kgp/gliner:0.1.0"], StageOptions(job_timeout=1.0), docker, lines.append)
        == 1
    )
    assert any("FAIL warmup.py: timeout: timed out after" in line for line in lines)
    assert len(fake_docker.removed) == 1


def test_only_known_images(repo, docker, lines):
    with pytest.raises(HarnessError, match="not a job image: kgp/nope:1"):
        warm_up(repo, ["kgp/nope:1"], StageOptions(), docker, lines.append)


def test_warmup_through_the_cli(fake_docker, docker, repo, capsys):
    argv = ["warmup", "--root", str(repo.root)]
    assert main(argv, docker=docker) == 0
    assert "PASS gliner-ner on the fixture" in capsys.readouterr().out
    only = [*argv, "--gpus", "--image", "kgp/dygiepp:0.1.0"]
    assert main(only, docker=docker) == 0
    assert "--gpus" in fake_docker.run_calls()[-1]
