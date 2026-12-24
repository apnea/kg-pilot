"""Shared fixtures of the harness tests.

``repo`` builds a small repository in a temporary directory with the contract
fixture as its one parsed paper. ``fake_docker`` answers like the Docker
client: it records every command line and plays container, writing the rows
of the contract fixture into whatever directory is mounted at ``/output``.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from kgp.docker import Docker
from kgp.paths import Repo

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = REPO_ROOT / "contract" / "tests" / "fixtures"

IMAGES = {
    "kgp/gliner:0.1.0": "sha256:" + "a" * 64,
    "kgp/dygiepp:0.1.0": "sha256:" + "b" * 64,
    "kgp/corenlp:4.6.0": "sha256:" + "c" * 64,
}

EXPERIMENTS = {
    "s1": """
experiment: s1
title: "GLiNER stack: coreferee + GLiNER NER + gliner-relex"
schema: schema/schema_v1.json
coref: coreferee
ner:
  component: gliner-ner
  params: {model: "gliner-community/gliner_medium-v2.5", threshold: 0.5}
rel:
  component: gliner-relex
  params: {}
cleanup:
  aliases: schema/aliases.csv
""",
    "s2": """
experiment: s2
title: "OpenIE stack"
schema: schema/schema_v1.json
coref: null
ner:
  component: gliner-ner
  params: {model: "gliner-community/gliner_medium-v2.5", threshold: 0.5}
rel:
  component: openie
  params:
    rules: stacks/openie/relation_rules.csv
cleanup:
  aliases: schema/aliases.csv
""",
    "s3": """
experiment: s3
title: "DyGIE++ stack"
schema: schema/schema_v1.json
coref: null
ner: dygiepp
rel: dygiepp
cleanup:
  aliases: schema/aliases.csv
""",
}

#: Which rows of the contract fixture each script writes, and what it needs.
SCRIPTS = {
    "/work/coref.py": ("coreferee", ("coref",)),
    "/work/ner.py": ("gliner-ner", ("entity",)),
    "/work/rel.py": ("gliner-relex", ("relation",)),
    "/work/extract.py": ("dygiepp", ("entity", "relation")),
}


def _copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def _copy_tree(source: Path, target: Path) -> bool:
    if not source.is_dir():
        return False
    shutil.copytree(
        source, target, ignore=shutil.ignore_patterns("__pycache__", ".ruff_cache", ".pytest_cache")
    )
    return True


@pytest.fixture
def repo(tmp_path: Path) -> Repo:
    """A repository with three experiments, the schema, the stacks' code and
    the contract fixture parsed as ``standin_00``."""
    for name, text in EXPERIMENTS.items():
        path = tmp_path / "experiments" / f"{name}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text.strip("\n"), encoding="utf-8")
    schema_source = REPO_ROOT / "schema" / "schema_v1.json"
    _copy(
        schema_source if schema_source.is_file() else FIXTURES / "schema_min.json",
        tmp_path / "schema" / "schema_v1.json",
    )
    aliases_source = REPO_ROOT / "schema" / "aliases.csv"
    _copy(
        aliases_source if aliases_source.is_file() else FIXTURES / "aliases.csv",
        tmp_path / "schema" / "aliases.csv",
    )
    for name in ("gliner", "dygiepp", "openie"):
        if not _copy_tree(REPO_ROOT / "stacks" / name, tmp_path / "stacks" / name):
            (tmp_path / "stacks" / name).mkdir(parents=True)
            (tmp_path / "stacks" / name / "placeholder.py").write_text(
                "# no code\n", encoding="utf-8"
            )
    _copy_tree(FIXTURES, tmp_path / "contract" / "tests" / "fixtures")
    _copy(FIXTURES / "standin_00.sentences.json", tmp_path / "text" / "standin_00.sentences.json")
    return Repo(tmp_path)


def add_paper(repo: Repo, paper_id: str = "standin_01") -> Path:
    """A second parsed paper for the fixture: the same sentences under
    another ``paper_id``."""
    doc = json.loads((FIXTURES / "standin_00.sentences.json").read_text(encoding="utf-8"))
    doc["paper_id"] = paper_id
    for sentence in doc["sentences"]:
        sentence["sent_id"] = sentence["sent_id"].replace("standin_00-", f"{paper_id}-", 1)
    path = repo.sentences_path(paper_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def fixture_rows() -> list[dict[str, Any]]:
    with open(FIXTURES / "standin_00.assertions.jsonl", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def fixture_rows_for(paper_id: str, kinds: tuple[str, ...], component: str) -> list[dict[str, Any]]:
    """The fixture's rows of some record types, re-addressed to a paper."""
    rows = []
    for row in fixture_rows():
        if row["record_type"] not in kinds:
            continue
        row = dict(row)
        row["component"] = component
        row["paper_id"] = paper_id
        row["sent_id"] = row["sent_id"].replace("standin_00-", f"{paper_id}-", 1)
        row["object_sent_id"] = row["object_sent_id"].replace("standin_00-", f"{paper_id}-", 1)
        rows.append(row)
    return rows


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def mounts_of(argv: list[str]) -> dict[str, str]:
    """``container path -> host path`` of a ``docker run`` command line."""
    mounts: dict[str, str] = {}
    for position, token in enumerate(argv):
        if token == "-v":
            value = argv[position + 1]
            if ":" in value:
                parts = value.split(":")
                mounts[parts[1]] = parts[0]
    return mounts


#: Options of ``docker run`` that take a value.
OPTIONS_WITH_VALUE = {
    "--name",
    "--user",
    "--network",
    "--entrypoint",
    "-v",
    "--gpus",
    "--env",
    "-e",
    "-w",
}


def image_of(argv: list[str]) -> str:
    """The image a ``docker run`` command line runs: the first word after the
    options that is neither a flag nor the value of one."""
    tokens = iter(argv[2:])
    for token in tokens:
        if token in OPTIONS_WITH_VALUE:
            next(tokens)
        elif not token.startswith("-"):
            return token
    raise AssertionError(f"no image in {argv}")


def script_of(argv: list[str]) -> str:
    """The script a ``docker run`` command line runs, as ``/work/<script>``.
    The volume handover (``--entrypoint python -c``) shows as ``-c``."""
    if "--entrypoint" in argv:
        return "-c"
    return argv[argv.index("python") + 1]


class FakeDocker:
    """Stands in for the Docker client through ``Docker(execute_fn=...)``.

    Every command line is recorded in ``calls``. ``images`` is what is
    installed; ``behaviour`` maps a script (``/work/ner.py``) to a function
    that receives the mounts and the output directory and returns a completed
    process. A script without an entry writes the fixture's rows.
    """

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.images: dict[str, str] = dict(IMAGES)
        self.behaviour: dict[
            str, Callable[[dict[str, str], Path], subprocess.CompletedProcess]
        ] = {}
        self.removed: list[str] = []
        #: The volume handovers seen (``--entrypoint python ... -c``) and the
        #: exit code the next one returns.
        self.handovers: list[list[str]] = []
        self.handover_exit = 0

    def run_calls(self) -> list[list[str]]:
        return [argv for argv in self.calls if argv[:2] == ["docker", "run"]]

    def __call__(
        self, argv: list[str], timeout: float | None = None
    ) -> subprocess.CompletedProcess[str]:
        self.calls.append(list(argv))
        if argv[:3] == ["docker", "image", "inspect"]:
            image = argv[-1]
            if image in self.images:
                return subprocess.CompletedProcess(
                    argv, 0, stdout=self.images[image] + "\n", stderr=""
                )
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr="Error: No such image")
        if argv[:3] == ["docker", "rm", "--force"]:
            self.removed.append(argv[-1])
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
        assert argv[:2] == ["docker", "run"], argv
        image = image_of(argv)
        if image not in self.images:
            return subprocess.CompletedProcess(
                argv, 125, stdout="", stderr=f"docker: Unable to find image '{image}' locally\n"
            )
        if "--entrypoint" in argv:
            self.handovers.append(list(argv))
            if self.handover_exit != 0:
                return subprocess.CompletedProcess(
                    argv, self.handover_exit, stdout="", stderr="os.chown: Operation not permitted"
                )
            return subprocess.CompletedProcess(argv, 0, stdout="3\n", stderr="")
        mounts = mounts_of(argv)
        script = script_of(argv)
        # a warm-up script has no /output: hand it a path that is never used
        output_dir = Path(mounts.get("/output", "/nonexistent"))
        handler = self.behaviour.get(script)
        if handler is not None:
            return handler(mounts, output_dir)
        return self.default(script, mounts, output_dir)

    def default(
        self, script: str, mounts: dict[str, str], output_dir: Path
    ) -> subprocess.CompletedProcess[str]:
        argv = self.calls[-1]
        if script == "/work/warmup.py":
            return subprocess.CompletedProcess(
                argv, 0, stdout="", stderr="wrote 3 models into /hf_cache\n"
            )
        if script not in SCRIPTS:
            return subprocess.CompletedProcess(
                argv, 127, stdout="", stderr=f"python: can't open file '{script}'"
            )
        sentences = Path(mounts["/input/sentences.json"]).read_text(encoding="utf-8")
        paper = json.loads(sentences)["paper_id"]
        component, kinds = SCRIPTS[script]
        upstream = Path(mounts.get("/input/upstream", "/nonexistent")) / "ner.assertions.jsonl"
        if component == "gliner-relex" and not upstream.is_file():
            # no ner rows to link: the stage still runs and finds nothing
            write_rows(output_dir / "assertions.jsonl", [])
            return subprocess.CompletedProcess(
                argv, 0, stdout="", stderr="no upstream ner rows: wrote 0 rows\n"
            )
        write_rows(output_dir / "assertions.jsonl", fixture_rows_for(paper, kinds, component))
        return subprocess.CompletedProcess(
            argv, 0, stdout="", stderr=f"wrote {len(kinds)} kind(s) of rows\n"
        )


def crash(
    exit_code: int, message: str = "torch exploded"
) -> Callable[..., subprocess.CompletedProcess]:
    """A script behaviour: the container dies without writing anything."""

    def run(mounts: dict[str, str], output_dir: Path) -> subprocess.CompletedProcess[str]:
        argv = ["docker", "run", "..."]
        return subprocess.CompletedProcess(
            argv, exit_code, stdout="", stderr=f"loading model\n{message}\n"
        )

    return run


def exit_zero_without_output(
    mounts: dict[str, str], output_dir: Path
) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(["docker"], 0, stdout="", stderr="")


@pytest.fixture
def fake_docker() -> FakeDocker:
    return FakeDocker()


@pytest.fixture
def docker(fake_docker: FakeDocker) -> Docker:
    return Docker(execute_fn=fake_docker)


@pytest.fixture
def lines() -> list[str]:
    """Collects what a command logs."""
    return []
