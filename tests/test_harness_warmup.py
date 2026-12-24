"""``kgp warmup``: each job image once, with a network, so that weights land
in the image's cache volume, which belongs to the user the jobs run as."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
from conftest import crash, mounts_of, script_of

from kgp.cli import main
from kgp.errors import HarnessError
from kgp.stage import StageOptions
from kgp.warmup import OWNERSHIP, prepare_volume, volume_name, warm_up


def test_warmup_hands_the_volume_over_then_runs_each_script(fake_docker, docker, repo, lines):
    assert warm_up(repo, None, StageOptions(), docker, lines.append) == 0
    runs = fake_docker.run_calls()
    assert [script_of(argv) for argv in runs] == [
        "/work/extract.py",  # DyGIE++ comes first by name; its weights are in the image
        "-c",  # the handover of kgp_hf_cache, as root
        "/work/warmup.py",
        "/work/coref.py",
        "/work/ner.py",
        "/work/rel.py",
    ]
    assert len(fake_docker.handovers) == 1  # DyGIE++ has no volume to hand over
    handover = fake_docker.handovers[0]
    assert handover[:9] == [
        "docker",
        "run",
        "--rm",
        "--user",
        "0:0",
        "--network",
        "none",
        "--entrypoint",
        "python",
    ]
    assert handover[9:12] == ["-v", "kgp_hf_cache:/hf_cache", "kgp/gliner:0.1.0"]
    assert handover[12:] == ["-c", OWNERSHIP, "1000", "1000", "/hf_cache"]

    warmer = runs[2]
    assert "--network" not in warmer  # warm-up is the one time a container gets a network
    assert warmer[warmer.index("--user") + 1] == "1000:1000"  # and it runs as the host user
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
    for argv in (runs[0], *runs[3:]):
        assert "--network" not in argv and "--user" in argv and "--rm" in argv
        mounts = mounts_of(argv)
        assert mounts["/input/sentences.json"].endswith(
            "contract/tests/fixtures/standin_00.sentences.json"
        )
        assert mounts["/input/schema.json"].endswith("contract/tests/fixtures/schema_min.json")
    assert sum("PASS" in line for line in lines) == 6
    handed = next(line for line in lines if "PASS volume kgp_hf_cache handed to 1000:1000" in line)
    assert handed.endswith("3 entries")
    assert lines[-1] == "warmup: 0 failure(s)"


def test_a_failing_handover_is_recorded_and_the_warmup_still_runs(fake_docker, docker, repo, lines):
    fake_docker.handover_exit = 1
    assert warm_up(repo, ["kgp/gliner:0.1.0"], StageOptions(), docker, lines.append) == 1
    assert any(
        line.startswith("  FAIL volume kgp_hf_cache handed to 1000:1000: crash: exit code 1")
        for line in lines
    )
    assert any("Operation not permitted" in line for line in lines)
    assert [script_of(argv) for argv in fake_docker.run_calls()][1] == "/work/warmup.py"
    assert lines[-1] == "warmup: 1 failure(s)"


def test_a_missing_image_is_a_recorded_failure(fake_docker, docker, repo, lines):
    fake_docker.images.pop("kgp/gliner:0.1.0")
    assert warm_up(repo, None, StageOptions(), docker, lines.append) == 1
    assert [script_of(argv) for argv in fake_docker.run_calls()] == ["/work/extract.py"]
    assert fake_docker.handovers == []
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
        "-c",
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


def test_prepare_volume_reports_what_it_changed(fake_docker, docker):
    record = prepare_volume(docker, "kgp/gliner:0.1.0", "kgp_hf_cache:/hf_cache", "1000:1000")
    assert record.status == "ok" and record.exit_code == 0 and record.rows == 3
    assert record.stage == "volume kgp_hf_cache" and record.command is not None
    fake_docker.handover_exit = 2
    record = prepare_volume(docker, "kgp/gliner:0.1.0", "kgp_hf_cache:/hf_cache", "1000:1000")
    assert record.status == "failed" and record.outcome == "crash" and record.error == "exit code 2"
    assert "Operation not permitted" in record.stderr_tail


def test_volume_name():
    assert volume_name("kgp_hf_cache:/hf_cache") == ("kgp_hf_cache", "/hf_cache")
    for bad in ("kgp_hf_cache", ":/hf_cache", "kgp_hf_cache:hf_cache", "/data/x:/y", ""):
        with pytest.raises(HarnessError, match="not a named volume"):
            volume_name(bad)


def test_the_handover_script_hands_a_tree_to_the_user(tmp_path):
    """The script ``prepare_volume`` runs as root, run here as this user: it
    can only change modes, which is what shows."""
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "readonly").write_text("weights", encoding="utf-8")
    (tmp_path / "sub" / "readonly").chmod(0o444)  # what huggingface_hub leaves
    (tmp_path / "sub" / "tree.json").write_text("{}", encoding="utf-8")
    (tmp_path / "sub" / "tree.json").chmod(0o600)
    (tmp_path / "sub" / "plain").write_text("x", encoding="utf-8")
    (tmp_path / "sub" / "link").symlink_to("plain")
    uid, gid = str(os.getuid()), str(os.getgid())
    done = subprocess.run(
        [sys.executable, "-c", OWNERSHIP, uid, gid, str(tmp_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert done.stdout.strip() == "1"  # the file without owner write
    assert os.stat(tmp_path / "sub" / "readonly").st_mode & 0o777 == 0o644
    # 0600 is right for its owner; what is wrong about a root warm-up's copy is
    # the owner, and a chown to this user is no change at all here
    assert os.stat(tmp_path / "sub" / "tree.json").st_mode & 0o777 == 0o600
    assert os.stat(tmp_path / "sub" / "plain").st_mode & 0o777 == 0o644  # untouched
    assert os.lstat(tmp_path / "sub" / "link").st_mode & 0o777 == 0o777  # a symlink is left alone
    # another user's id needs root: as this user the chown is refused
    refused = subprocess.run(
        [sys.executable, "-c", OWNERSHIP, "0", "0", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert refused.returncode != 0 and "Operation not permitted" in refused.stderr


def test_warmup_through_the_cli(fake_docker, docker, repo, capsys):
    argv = ["warmup", "--root", str(repo.root)]
    assert main(argv, docker=docker) == 0
    assert "PASS gliner-ner on the fixture" in capsys.readouterr().out
    only = [*argv, "--gpus", "--image", "kgp/dygiepp:0.1.0"]
    assert main(only, docker=docker) == 0
    assert "--gpus" in fake_docker.run_calls()[-1]
    assert main([*argv, "--image", "kgp/gliner:0.1.0", "--user", "1234:1234"], docker=docker) == 0
    assert fake_docker.handovers[-1][-3:-1] == ["1234", "1234"]
