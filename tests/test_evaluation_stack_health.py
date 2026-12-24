"""``experiments/stack_health.yaml`` and the loader that reads it."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from kgp.evaluation import stack_health
from kgp.evaluation.errors import InvalidInput, MissingInput
from kgp.evaluation.paths import Repo

REPO = Path(__file__).resolve().parents[1]
#: The file as committed, read from the repository.
REAL = Repo(REPO)

DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def document(root: Path) -> dict:
    return yaml.safe_load((root / "experiments" / "stack_health.yaml").read_text())


def test_the_committed_file_loads_and_validates():
    stacks = stack_health.load(REAL)
    assert sorted(stacks) == ["s1", "s2", "s3"]


def test_the_committed_file_dates_and_sources_every_component():
    stacks = stack_health.load(REAL)
    for name, stack in stacks.items():
        assert stack.components, name
        for part in stack.components:
            assert part.status in stack_health.STATUSES, part
            assert part.health_rank == stack_health.STATUS_RANK[part.status]
            assert part.url.startswith("https://github.com/") or part.url.startswith("stacks/"), (
                part
            )
            assert DATE.match(part.accessed), part
            if part.status != "ours":
                assert part.last_release_or_push is not None and DATE.match(
                    part.last_release_or_push
                ), part
            else:
                assert part.last_release_or_push is None  # nothing has been pushed yet


def test_the_facts_come_from_the_census():
    raw = document(REPO)
    assert raw["census"]["note"].endswith("2026-12-23-knowledge-graph-construction-without-llms.md")
    assert raw["census"]["accessed"] == "2026-12-23"
    for stack in raw["stacks"].values():
        for component in stack["components"]:
            evidence = component["evidence"]
            assert evidence.strip()
            if component["status"] != "ours":
                assert evidence.startswith("Census"), component["name"]  # where the note has it
    assert (
        "inference" in (REPO / "experiments" / "stack_health.yaml").read_text()
    )  # kept as the note marks it


def test_gliner_relex_does_not_pass_off_another_repositorys_date_as_its_own():
    raw = document(REPO)
    relex = next(
        part for part in raw["stacks"]["s1"]["components"] if part["name"] == "gliner-relex"
    )
    assert relex["last_release_or_push"] == "2026-12-23"  # the census date of urchade/GLiNER
    assert "no entry of its own" in relex["evidence"]
    assert "search results only; a direct fetch failed" in relex["evidence"]


def test_the_stack_rank_is_its_worst_component():
    stacks = stack_health.load(REAL)
    assert {name: stack.health_rank for name, stack in stacks.items()} == {
        "s1": 1,
        "s2": 1,
        "s3": 4,
    }
    s3 = stacks["s3"]
    assert [part.name for part in s3.components if part.health_rank == s3.health_rank] == [
        "allennlp"
    ]


def test_setup_times_are_pending_until_measured():
    for stack in stack_health.load(REAL).values():
        assert stack.setup_minutes is None and stack.setup_source == stack_health.PENDING
        for part in stack.components:
            assert part.setup_minutes is None and part.setup_source == stack_health.PENDING


def write(root: Path, stacks: dict) -> Path:
    path = root / "experiments" / "stack_health.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({"schema_version": 1, "stacks": stacks}, sort_keys=False))
    return path


def part(status: str = "active", minutes=None, **changes) -> dict:
    component = {
        "name": "thing",
        "role": "ner",
        "status": status,
        "last_release_or_push": "2026-12-01",
        "source": {"url": "https://example.invalid/thing", "accessed": "2026-12-24"},
        "health_rank": stack_health.STATUS_RANK.get(status, 0),
        "setup_minutes": {
            "value": minutes,
            "source": "measured" if minutes else stack_health.PENDING,
        },
    }
    component.update(changes)
    return component


def test_a_stack_setup_time_is_its_own_value_else_the_sum_of_its_components(tmp_path):
    write(
        tmp_path,
        {
            "own": {
                "components": [part(minutes=5), part(minutes=7)],
                "setup_minutes": {"value": 20, "source": "x"},
            },
            "sum": {
                "components": [part(minutes=5), part(minutes=7)],
                "setup_minutes": {"value": None, "source": "pending build report"},
            },
            "gap": {
                "components": [part(minutes=5), part(minutes=None)],
                "setup_minutes": {"value": None, "source": "pending build report"},
            },
            "bare": {"components": [part(minutes=5)]},
        },
    )
    stacks = stack_health.load(Repo(tmp_path))
    assert (stacks["own"].setup_minutes, stacks["own"].setup_source) == (20.0, "x")
    assert (stacks["sum"].setup_minutes, stacks["sum"].setup_source) == (12.0, "sum of components")
    # an unmeasured component never counts as zero
    assert (
        stacks["gap"].setup_minutes is None and stacks["gap"].setup_source == stack_health.PENDING
    )
    assert stacks["bare"].setup_minutes == 5.0  # no block at all: the components decide


def test_the_worst_component_decides_the_stack_rank(tmp_path):
    write(
        tmp_path,
        {
            "mixed": {
                "components": [part("active"), part("frozen"), part("slow-moving")],
                "setup_minutes": {"value": None, "source": "pending build report"},
            }
        },
    )
    assert stack_health.load(Repo(tmp_path))["mixed"].health_rank == 4


@pytest.mark.parametrize(
    "change, message",
    [
        ({"status": "archived"}, "'archived' is not one of active, slow-moving"),
        ({"health_rank": 3}, "does not match status 'active'"),
        ({"source": {"url": "", "accessed": "2026-12-24"}}, "source: needs a url"),
        (
            {"setup_minutes": {"value": "two hours", "source": "x"}},
            "must be a number from 0 up, or null",
        ),
        ({"setup_minutes": {"value": -1, "source": "x"}}, "must be a number from 0 up, or null"),
        (
            {"setup_minutes": {"value": 5}},
            "setup_minutes.source must be a text",
        ),  # a number, no source
        ({"setup_minutes": -1}, "must be a mapping of value and source"),  # a bare number
    ],
)
def test_a_component_that_breaks_the_file_is_rejected(tmp_path, change, message):
    write(tmp_path, {"s1": {"components": [part(**change)]}})
    with pytest.raises(InvalidInput, match=message):
        stack_health.load(Repo(tmp_path))


def test_a_declared_stack_rank_must_match_the_components(tmp_path):
    write(tmp_path, {"s1": {"components": [part("active")], "health_rank": 4}})
    with pytest.raises(InvalidInput, match="worst component rank is 1"):
        stack_health.load(Repo(tmp_path))


def test_a_file_without_stacks_is_rejected(tmp_path):
    path = tmp_path / "experiments" / "stack_health.yaml"
    path.parent.mkdir(parents=True)
    path.write_text("schema_version: 1\n")
    with pytest.raises(InvalidInput, match="must hold a 'stacks' mapping"):
        stack_health.load(Repo(tmp_path))


def test_ours_ranks_as_healthy_because_nothing_upstream_can_break_it():
    assert stack_health.STATUS_RANK["ours"] == 1
    assert stack_health.STATUS_RANK["dead"] == 5
    assert set(stack_health.STATUS_RANK) == set(stack_health.STATUSES)


def test_a_missing_file_is_a_missing_input(tmp_path):
    with pytest.raises(MissingInput, match=r"stack_health\.yaml"):
        stack_health.load(Repo(tmp_path))
