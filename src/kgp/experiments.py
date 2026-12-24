"""Experiment files: ``experiments/<name>.yaml`` (contract/README.md, section 5).

``coref``, ``ner`` and ``rel`` are roles. A role names a component, as a
plain name or as ``component`` plus ``params``. ``coref: null`` means none.
``ner`` and ``rel`` must be set.

One component may fill both ``ner`` and ``rel``, as DyGIE++ does. It then
runs once per paper, and its one output file stands for both roles:
``Experiment.stages`` lists each component once, in the order ``coref``,
``ner``, ``rel``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from kgp.errors import HarnessError
from kgp.paths import EXPERIMENT_NAME_RE, Repo
from kgp.registry import COMPONENTS

ROLE_ORDER = ("coref", "ner", "rel")
REQUIRED_ROLES = ("ner", "rel")
TOP_LEVEL_KEYS = ("experiment", "title", "schema", "coref", "ner", "rel", "cleanup")


@dataclass(frozen=True)
class RoleSpec:
    """What a role names: a component and the parameters passed to it."""

    component: str
    params: dict[str, Any]


@dataclass(frozen=True)
class StagePlan:
    """One run per paper: a component, the roles it fills, its parameters."""

    component: str
    roles: tuple[str, ...]
    params: dict[str, Any]


@dataclass(frozen=True)
class Experiment:
    """One experiment file."""

    name: str
    title: str
    schema: Path
    roles: dict[str, RoleSpec | None]
    aliases: Path | None
    source: Path
    unknown_keys: tuple[str, ...] = ()

    def role(self, role: str) -> RoleSpec | None:
        return self.roles.get(role)

    def stages(self) -> list[StagePlan]:
        """Each component once, in the order ``coref``, ``ner``, ``rel``. A
        component that fills two roles runs once, with both roles."""
        stages: list[StagePlan] = []
        for role in ROLE_ORDER:
            spec = self.roles.get(role)
            if spec is None:
                continue
            known = next((stage for stage in stages if stage.component == spec.component), None)
            if known is None:
                stages.append(StagePlan(spec.component, (role,), dict(spec.params)))
                continue
            if known.params != spec.params:
                raise HarnessError(
                    f"{self.source}: '{spec.component}' fills {', '.join(known.roles)} and "
                    f"'{role}' with different params; give it the same params in both"
                )
            position = stages.index(known)
            stages[position] = StagePlan(known.component, (*known.roles, role), known.params)
        return stages

    def stage_filling(self, role: str) -> StagePlan | None:
        """The stage whose output file stands for ``role``, if any."""
        return next((stage for stage in self.stages() if role in stage.roles), None)


def _check_value(source: Path, where: str, value: Any) -> None:
    if value is None or isinstance(value, (str, int, float, bool)):
        return
    if isinstance(value, list) and all(
        item is None or isinstance(item, (str, int, float, bool)) for item in value
    ):
        return
    raise HarnessError(f"{source}: {where} must be a string, number, boolean or null")


def _role_spec(source: Path, role: str, value: Any) -> RoleSpec:
    if isinstance(value, str):
        value = {"component": value}
    if not isinstance(value, dict):
        raise HarnessError(
            f"{source}: '{role}' must be a component name or component: plus params:"
        )
    unknown = sorted(set(value) - {"component", "params"})
    if unknown:
        raise HarnessError(
            f"{source}: '{role}' has unknown keys {', '.join(unknown)}; "
            "a role takes 'component' and 'params'"
        )
    component = value.get("component")
    if not isinstance(component, str) or not component:
        raise HarnessError(f"{source}: '{role}' needs a 'component' name")
    if component not in COMPONENTS:
        raise HarnessError(
            f"{source}: '{role}' names '{component}', which is not a component; "
            f"the components are {', '.join(COMPONENTS)}"
        )
    params = value.get("params") or {}
    if not isinstance(params, dict):
        raise HarnessError(f"{source}: '{role}'.params must be a mapping of parameter to value")
    for key, item in params.items():
        if not isinstance(key, str) or not key:
            raise HarnessError(f"{source}: '{role}'.params keys must be strings")
        _check_value(source, f"'{role}'.params.{key}", item)
    return RoleSpec(component, dict(params))


def load_experiment(repo: Repo, name: str) -> Experiment:
    """Read ``experiments/<name>.yaml``. Raises ``HarnessError`` when the file
    breaks the contract."""
    if not EXPERIMENT_NAME_RE.match(name or ""):
        raise HarnessError(f"{name!r} is not an experiment name: use lower-case words like 's1'")
    source = repo.experiment_path(name)
    if not source.is_file():
        known = ", ".join(repo.experiment_names()) or "none"
        raise HarnessError(f"no experiment file {repo.rel(source)}; experiments are: {known}")
    try:
        with open(source, encoding="utf-8") as handle:
            document = yaml.safe_load(handle)
    except (OSError, yaml.YAMLError) as error:
        raise HarnessError(f"{repo.rel(source)} is not valid YAML: {error}") from error
    if not isinstance(document, dict):
        raise HarnessError(f"{repo.rel(source)} must be a mapping of keys to values")

    declared = document.get("experiment")
    if declared is not None and declared != name:
        raise HarnessError(
            f"{repo.rel(source)} says 'experiment: {declared}', but it is loaded as '{name}'"
        )
    title = document.get("title")
    if title is None:
        title = name
    if not isinstance(title, str):
        raise HarnessError(f"{repo.rel(source)}: 'title' must be a string")
    schema = document.get("schema")
    if not isinstance(schema, str) or not schema:
        raise HarnessError(f"{repo.rel(source)}: needs the schema file, as 'schema: schema/...'")

    roles: dict[str, RoleSpec | None] = {}
    for role in ROLE_ORDER:
        value = document.get(role)
        if value is None:
            roles[role] = None
            if role in REQUIRED_ROLES:
                raise HarnessError(f"{repo.rel(source)}: role '{role}' must be set")
            continue
        roles[role] = _role_spec(source, role, value)

    aliases = None
    cleanup = document.get("cleanup") or {}
    if not isinstance(cleanup, dict):
        raise HarnessError(f"{repo.rel(source)}: 'cleanup' must be a mapping")
    if cleanup.get("aliases") is not None:
        if not isinstance(cleanup["aliases"], str):
            raise HarnessError(f"{repo.rel(source)}: 'cleanup.aliases' must be a file path")
        aliases = repo.resolve(cleanup["aliases"])

    unknown = tuple(sorted(set(document) - set(TOP_LEVEL_KEYS)))
    experiment = Experiment(
        name=name,
        title=title,
        schema=repo.resolve(schema),
        roles=roles,
        aliases=aliases,
        source=source,
        unknown_keys=unknown,
    )
    experiment.stages()  # a component filling two roles must agree with itself
    return experiment
