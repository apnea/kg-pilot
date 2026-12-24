"""Where the evaluation reads its inputs, relative to the repository root.

The layout is the one in ``contract/README.md`` sections 5, 9 and 10:

    experiments/<exp>.yaml            stack definition: names the schema and
                                     the alias table
    experiments/stack_health.yaml     maintenance health and setup cost
    text/<paper_id>.sentences.json    parsed paper, shared by every experiment
    out/<exp>/assertions.parquet      every row of one experiment
    out/<exp>/triples.parquet         distinct canonical relations
    out/<exp>/entities.parquet        distinct canonical entities
    out/<exp>/graph.ttl               RDF export, namespace kgp.local/<exp>/
    out/<exp>/run_report.json         per stage and paper: seconds, failures
    gold/<paper_id>.scope.txt         one sent_id per line
    gold/<paper_id>.gold.csv          the hand marking, no sentence text
    gold/sheets/<paper_id>.xlsx       the working sheet (kept out of git)

The root is ``--root``, the working directory by default, because the
Makefile runs ``uv run kgp-eval`` from the repository root.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import kgp_contract as contract
import yaml
from kgp_contract.sentences import PAPER_ID_RE

from .errors import InvalidInput, MissingInput

#: Experiment names are file names under ``experiments/`` and ``out/``.
EXPERIMENT_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")

STACK_HEALTH_FILE = "experiments/stack_health.yaml"
GRADING_SHEET = "out/grading/grading_sheet.xlsx"


class Repo:
    """The repository root, and the paths under it."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)

    def path(self, *parts: str) -> Path:
        return self.root.joinpath(*parts)

    def rel(self, path: Path | str) -> str:
        """A path as printed in messages: relative to the root when inside it."""
        path = Path(path)
        try:
            return str(path.relative_to(self.root))
        except ValueError:
            return str(path)

    # ---- experiments and schema

    def experiment_path(self, name: str) -> Path:
        return self.path("experiments", f"{name}.yaml")

    def default_schema_path(self) -> Path:
        """The schema the experiments share. ``experiments/<exp>.yaml`` names
        it; when every experiment names the same file, that file is used.
        Without experiments the plan's ``schema/schema_v1.json`` is the
        answer. ``experiments/stack_health.yaml`` is not an experiment.

        Experiments that name different schema files leave no single schema
        for a gold sheet: pass ``--schema``."""
        named = []
        for path in sorted(self.path("experiments").glob("*.yaml")):
            if path.name == "stack_health.yaml":
                continue
            config = load_yaml(path)
            schema = config.get("schema") if isinstance(config, dict) else None
            if isinstance(schema, str) and schema and schema not in named:
                named.append(schema)
        if len(named) == 1:
            return self.resolve(named[0])
        if len(named) > 1:
            raise InvalidInput(
                "experiments/",
                "the experiments name different schema files ("
                + ", ".join(named)
                + "); pass --schema",
            )
        return self.path("schema", "schema_v1.json")

    def resolve(self, value: str) -> Path:
        """A path from a YAML file: relative to the root unless absolute."""
        path = Path(value)
        return path if path.is_absolute() else self.path(value)

    # ---- papers and gold

    def sentences_path(self, paper_id: str) -> Path:
        return self.path("text", f"{paper_id}.sentences.json")

    def scope_path(self, paper_id: str) -> Path:
        return self.path("gold", f"{paper_id}.scope.txt")

    def gold_path(self, paper_id: str) -> Path:
        return self.path("gold", f"{paper_id}.gold.csv")

    def sheet_path(self, paper_id: str, suffix: str = ".xlsx") -> Path:
        return self.path("gold", "sheets", f"{paper_id}{suffix}")

    def gold_paper_ids(self) -> list[str]:
        """Papers that have a gold file, sorted."""
        return sorted(
            path.name[: -len(".gold.csv")]
            for path in self.path("gold").glob("*.gold.csv")
            if path.is_file()
        )


@dataclass(frozen=True)
class Experiment:
    """One stack: ``experiments/<name>.yaml`` and its output directory."""

    repo: Repo
    name: str
    config: dict[str, Any]

    def out(self, filename: str) -> Path:
        return self.repo.path("out", self.name, filename)

    @property
    def schema_path(self) -> Path:
        schema = self.config.get("schema")
        if not isinstance(schema, str) or not schema:
            raise InvalidInput(self.repo.experiment_path(self.name), "has no 'schema' key")
        return self.repo.resolve(schema)

    @property
    def aliases_path(self) -> Path | None:
        """The alias table of the cleanup stage, or ``None`` when the stack
        does not name one (scoring then uses no aliases)."""
        cleanup = self.config.get("cleanup")
        if not isinstance(cleanup, dict):
            return None
        aliases = cleanup.get("aliases")
        if not isinstance(aliases, str) or not aliases:
            return None
        return self.repo.resolve(aliases)


def check_experiment_name(name: str) -> str:
    if not EXPERIMENT_NAME_RE.match(name):
        raise InvalidInput(name, "experiment names are lower-case words like 's1'")
    return name


def experiment_names(value: str) -> list[str]:
    """``s1,s2,s3`` as a list, in order, without repeats."""
    names: list[str] = []
    for part in value.split(","):
        part = part.strip()
        if part and part not in names:
            names.append(check_experiment_name(part))
    return names


def check_paper_id(paper_id: str) -> str:
    if not PAPER_ID_RE.match(paper_id):
        raise InvalidInput(paper_id, "a paper_id is lower-case letters, digits, '.', '_' and '-'")
    return paper_id


def require_file(path: Path, what: str = "", hint: str = "") -> Path:
    """The file is there, or ``MissingInput`` says which one is not."""
    if path.is_file():
        return path
    if path.exists():
        raise InvalidInput(path, "not a regular file")
    raise MissingInput(path, what, hint)


def load_json(path: Path, what: str = "") -> Any:
    require_file(path, what)
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError) as error:
        raise InvalidInput(path, f"not valid JSON: {error}") from error


def load_yaml(path: Path, what: str = "") -> Any:
    require_file(path, what)
    try:
        with open(path, encoding="utf-8") as handle:
            return yaml.safe_load(handle)
    except (OSError, yaml.YAMLError) as error:
        raise InvalidInput(path, f"not valid YAML: {error}") from error


def load_experiment(repo: Repo, name: str) -> Experiment:
    """Read ``experiments/<name>.yaml``. It must be a mapping."""
    check_experiment_name(name)
    path = repo.experiment_path(name)
    config = load_yaml(path, f"the experiment file of '{name}'")
    if not isinstance(config, dict):
        raise InvalidInput(path, "must be a mapping of keys to values")
    return Experiment(repo, name, config)


def load_schema(path: Path, what: str = "the schema file") -> contract.Schema:
    """``kgp_contract.load_schema`` with this package's error types."""
    require_file(path, what)
    try:
        return contract.load_schema(str(path))
    except contract.ContractError as error:
        raise InvalidInput(path, f"not a valid schema: {error}") from error


def load_schema_document(path: Path, what: str = "the schema file") -> Any:
    """The schema as raw JSON, for keys ``kgp_contract.Schema`` does not keep."""
    document = load_json(path, what)
    load_schema(path, what)  # the contract's validation
    return document


def load_alias_table(path: Path | None, what: str = "the alias table") -> contract.AliasTable:
    """Read ``aliases.csv``. ``None`` gives an empty table."""
    if path is None:
        return contract.AliasTable()
    require_file(path, what)
    try:
        return contract.AliasTable.from_csv(str(path))
    except contract.ContractError as error:
        raise InvalidInput(path, f"not a valid alias table: {error}") from error
    except (OSError, UnicodeDecodeError) as error:
        raise InvalidInput(path, f"cannot be read: {error}") from error


def load_sentences(repo: Repo, paper_id: str) -> dict[str, Any]:
    """Read ``text/<paper_id>.sentences.json``; its ``paper_id`` must match."""
    path = repo.sentences_path(paper_id)
    require_file(path, f"the parsed paper '{paper_id}'", "run: make parse")
    try:
        doc = contract.load_sentences(str(path))
    except contract.ContractError as error:
        raise InvalidInput(path, f"not a valid sentences file: {error}") from error
    except ValueError as error:
        raise InvalidInput(path, f"not valid JSON: {error}") from error
    if doc["paper_id"] != paper_id:
        raise InvalidInput(path, f"holds paper_id '{doc['paper_id']}', not '{paper_id}'")
    return doc


def load_scope_ids(path: Path) -> list[str]:
    """One sent_id per line. Blank lines are dropped."""
    require_file(path, "the scope file", "run: kgp-eval scope --paper <id>")
    try:
        with open(path, encoding="utf-8-sig") as handle:
            return [line.strip() for line in handle if line.strip()]
    except (OSError, UnicodeDecodeError) as error:
        raise InvalidInput(path, f"cannot be read: {error}") from error


def scope_for(repo: Repo, paper_id: str, doc: dict[str, Any]) -> tuple[list[str], str]:
    """The scope of a paper: ``gold/<paper_id>.scope.txt`` when it exists,
    else ``kgp_contract.scope_ids(doc)``, which is the rule the file was
    written from. Returns the ids and the source they came from."""
    path = repo.scope_path(paper_id)
    if path.is_file():
        return load_scope_ids(path), repo.rel(path)
    return contract.scope_ids(doc), "kgp_contract.scope_ids"
