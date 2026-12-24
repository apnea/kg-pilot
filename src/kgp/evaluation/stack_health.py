"""``experiments/stack_health.yaml``: maintenance health and setup cost.

Read by ``decide``. The file describes each stack's components:

    status                  active | slow-moving | frozen | frozen-by-dependency
                            | dead | ours
    last_release_or_push    the date a source gives for a release or a push
    source                  a URL and the date it was accessed
    health_rank             lower is better; fixed by the status (``STATUS_RANK``)
    setup_minutes           {value: minutes or null, source: where that came from}

Two numbers come out per stack:

- ``setup_minutes``: the stack's own value when it has one; else the sum of
  its components' when every one is measured; else ``None`` (unknown). An
  unmeasured component never counts as zero. Every number carries its
  ``source``; a number without one is refused.
- ``health_rank``: the worst rank among its components. A stack is as hard to
  keep alive as its weakest part.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import paths
from .errors import InvalidInput
from .paths import Repo

STATUSES: tuple[str, ...] = (
    "active",
    "slow-moving",
    "frozen",
    "frozen-by-dependency",
    "dead",
    "ours",
)
#: Status -> health rank. Lower is better.
STATUS_RANK: dict[str, int] = {
    "active": 1,
    "slow-moving": 2,
    "frozen-by-dependency": 3,
    "frozen": 4,
    "dead": 5,
    "ours": 1,
}
PENDING = "pending build report"


@dataclass
class Component:
    name: str
    role: str
    status: str
    last_release_or_push: str | None
    url: str
    accessed: str
    health_rank: int
    setup_minutes: float | None
    setup_source: str
    note: str = ""


@dataclass
class Stack:
    name: str
    title: str
    components: list[Component] = field(default_factory=list)
    setup_minutes: float | None = None
    setup_source: str = PENDING
    #: The worst rank among the components; ``None`` when there are none.
    health_rank: int | None = None
    declared_health_rank: int | None = None


def _minutes(value: Any, where: str, path: Path) -> tuple[float | None, str]:
    """Read ``setup_minutes``: ``{value: minutes or null, source: text}``.

    A number without a source is refused: every figure in this file must say
    where it came from. An absent block is unknown, pending."""
    if value is None:
        return None, PENDING
    if not isinstance(value, dict):
        raise InvalidInput(path, f"{where}: setup_minutes must be a mapping of value and source")
    source = value.get("source")
    if not isinstance(source, str) or not source.strip():
        raise InvalidInput(path, f"{where}: setup_minutes.source must be a text")
    inner = value.get("value")
    if inner is None:
        return None, source
    if isinstance(inner, bool) or not isinstance(inner, (int, float)) or inner < 0:
        raise InvalidInput(
            path, f"{where}: setup_minutes.value must be a number from 0 up, or null"
        )
    return float(inner), source


def load(repo: Repo) -> dict[str, Stack]:
    """Read and check the file. Returns the stacks by experiment name."""
    path = repo.path(paths.STACK_HEALTH_FILE)
    document = paths.load_yaml(path, "the stack health and setup cost file")
    if not isinstance(document, dict) or not isinstance(document.get("stacks"), dict):
        raise InvalidInput(path, "must hold a 'stacks' mapping")

    stacks: dict[str, Stack] = {}
    for name, body in document["stacks"].items():
        paths.check_experiment_name(str(name))
        where = f"stacks.{name}"
        if not isinstance(body, dict):
            raise InvalidInput(path, f"{where}: must be a mapping")
        components_body = body.get("components")
        if not isinstance(components_body, list) or not components_body:
            raise InvalidInput(path, f"{where}: needs a list of components")

        minutes, source = _minutes(body.get("setup_minutes"), where, path)
        stack = Stack(str(name), str(body.get("title", "")), [], minutes, source)
        for index, item in enumerate(components_body):
            where = f"stacks.{name}.components[{index}]"
            if not isinstance(item, dict):
                raise InvalidInput(path, f"{where}: must be a mapping")
            status = item.get("status")
            if status not in STATUSES:
                raise InvalidInput(
                    path, f"{where}.status: {status!r} is not one of {', '.join(STATUSES)}"
                )
            rank = item.get("health_rank")
            if rank != STATUS_RANK[status]:
                raise InvalidInput(
                    path,
                    f"{where}.health_rank: {rank!r} does not match status '{status}' "
                    f"(rank {STATUS_RANK[status]})",
                )
            source_block = item.get("source")
            if not isinstance(source_block, dict) or not str(source_block.get("url", "")).strip():
                raise InvalidInput(path, f"{where}.source: needs a url")
            c_minutes, c_source = _minutes(item.get("setup_minutes"), where, path)
            stack.components.append(
                Component(
                    str(item.get("name", f"component{index}")),
                    str(item.get("role", "")),
                    status,
                    None
                    if item.get("last_release_or_push") is None
                    else str(item["last_release_or_push"]),
                    str(source_block["url"]),
                    str(source_block.get("accessed", "")),
                    rank,
                    c_minutes,
                    c_source,
                    str(item.get("note", "") or ""),
                )
            )
        if stack.setup_minutes is None:
            values = [component.setup_minutes for component in stack.components]
            if all(value is not None for value in values):
                stack.setup_minutes = float(sum(value for value in values if value is not None))
                stack.setup_source = "sum of components"
        stack.health_rank = max(component.health_rank for component in stack.components)
        declared = body.get("health_rank")
        if declared is not None and declared != stack.health_rank:
            raise InvalidInput(
                path,
                f"stacks.{name}.health_rank: {declared!r} but the worst component rank is "
                f"{stack.health_rank}",
            )
        stack.declared_health_rank = declared
        stacks[str(name)] = stack
    return stacks
