"""``decide``: the pre-registered rule as code.

From the plan, "How a winner is picked (fixed in advance)":

1. Gate: the experiment ran end to end, meaning no failed stage in its run
   report for any paper.
2. Primary metric: strict relation F1 on the gold papers, with its 95%
   interval from ``out/<exp>/scores.json``.
3. Two experiments are separable when their intervals for that F1 do not
   overlap. If the best gated experiment is separable from every other, it
   wins. Otherwise the report says "no detectable difference" and the pick
   falls to cost, then to health rank.
4. The runner-up and its tradeoff are always recorded.

Graded precision, from the human's sample of each stack's facts, is shown
beside the scores and takes no part in the pick: a sample of about a hundred
rows cannot separate stacks the way two hand-marked papers can. A stack with
fewer than 30 graded mapped rows (``score.MIN_GRADED_ROWS``) is marked too
small to compare.

The points the plan leaves open were fixed here, before any result existed:

- Separable means strictly apart: one lower bound above the other's upper
  bound. Intervals that merely touch are not separable.
- The tie set is the best plus every gated experiment not separable from it.
  An experiment separable below the best is out of the contest.
- Cost is setup minutes (``experiments/stack_health.yaml``) plus run minutes
  (the seconds of the run report's leaf records, over 60). An experiment
  without a measured setup time does not compete on cost: known beats unknown.
  When no member of the tie set has one, the pick falls to health rank.
- A tie on cost goes to the lower health rank, then to the higher F1, then to
  the first name in alphabetical order.
- The runner-up is what the same rule picks from the gated experiments left
  after the winner is removed.

A run report fails the gate when it holds no record, or when any record has
a failure: a non-empty ``failures`` list, a ``failed`` count above zero, a
``status`` of failed, error, crash or timeout, ``ok`` or ``success`` false, a
non-zero ``exit_code``, or an ``error``. It also fails when a stage has no
record for a paper that other stages have one for: that stage did not run end
to end. The seconds are taken as the counted run's; when a stack is run
twice, the harness writes the second run here.

The report's shape is read, not assumed. A record is the innermost dictionary
with a ``seconds`` or a failure key, so a stage total never adds to its
per-paper times. A record's stage comes from a ``stage`` (or ``component``)
key inside it, or from the key of the ``stages`` dictionary it sits under;
its paper from a ``paper_id`` key or from the key of a ``papers`` dictionary.
A list under ``paper_ids`` at the top of the report names the papers of the
run: it bounds the stage-per-paper check and the run time, so a warm-up
record on a test fixture neither fails the gate nor adds seconds.

The harness writes records flat under ``records``, each with ``stage``,
``paper_id``, ``status`` (``ok``, ``cached`` or ``failed``), ``outcome``,
``seconds`` and ``exit_code``, next to a top-level ``paper_ids`` list. So do
these, all records of stage ``rel`` on paper ``p1``:

    {"paper_ids": ["p1"], "records": [{"stage": "rel", "paper_id": "p1", "seconds": 3.0}]}
    {"stages": {"rel": {"papers": {"p1": {"seconds": 3.0, "failures": []}}}}}
    {"runs": [{"stage": "rel", "paper_id": "p1", "seconds": 3.0}]}
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import paths, report, stack_health
from .errors import InvalidInput
from .paths import Repo

_SECONDS = ("seconds", "elapsedseconds", "durationseconds", "wallseconds", "duration", "elapsed")
_FAILURES = ("failures", "failed", "errors", "failurecount")
_STATUS = ("status", "state", "outcome", "result")
_BAD_STATUS = ("failed", "fail", "error", "crash", "crashed", "timeout", "timedout", "aborted")
_OK = ("ok", "success", "succeeded")
_EXIT = ("exitcode", "returncode", "exit")
_ERROR = ("error", "exception", "errormessage")
#: A key whose value names the stage of its dictionary: ``stage: coref``.
_STAGE = ("stage", "stagename", "component", "step")
#: A key whose dictionary is keyed by stage names: ``stages: {coref: ...}``.
_STAGES = ("stages", "components", "steps", "bystage")
#: A key at the top of the report whose list names the papers of the run.
_RUN_PAPERS = ("paperids", "papers", "paperidsrun")
_PAPER = ("paperid", "paper")
#: A key whose dictionary is keyed by paper ids: ``papers: {p1: ...}``.
_PAPERS = ("papers", "paper", "perpaper", "bypaper")
_RECORD_KEYS = set(_SECONDS + _FAILURES + _STATUS + _OK + _EXIT + _ERROR)


def _skeleton(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.casefold())


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip().rstrip("s"))
        except ValueError:
            return None
    return None


def _first(node: dict[str, Any], names: tuple[str, ...]) -> tuple[str, Any] | None:
    """The first key of ``node`` whose skeleton is in ``names``, with its value."""
    for key, value in node.items():
        if _skeleton(str(key)) in names:
            return str(key), value
    return None


@dataclass
class Record:
    """One stage's run for one paper (either may be unknown)."""

    stage: str | None
    paper_id: str | None
    seconds: float | None
    failure: str | None
    path: tuple[str | int, ...] = ()


@dataclass
class RunReport:
    """``run_report.json`` as records, plus what they say about the run."""

    path: Path
    records: list[Record] = field(default_factory=list)
    #: The papers the run was for (``paper_ids`` at the top of the report).
    papers: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    note: str = ""

    @property
    def failures(self) -> list[str]:
        """Every failure, on a paper of the run or not (a warm-up can fail)."""
        return [record.failure for record in self.records if record.failure]

    @property
    def of_the_run(self) -> list[Record]:
        """The records that are the run itself. A record on a paper the run
        was not for, a warm-up on a fixture, is not: it adds no run time and
        no stage is expected of it."""
        return [
            record
            for record in self.records
            if record.paper_id is None or not self.papers or record.paper_id in self.papers
        ]

    @property
    def passed(self) -> bool:
        return bool(self.records) and not self.failures and not self.missing

    @property
    def seconds(self) -> float:
        return sum(record.seconds or 0 for record in self.of_the_run)

    def reasons(self) -> list[str]:
        if not self.records:
            return ["no stage record at all"]
        reasons = list(self.failures)
        reasons.extend(f"no record for stage {item}" for item in self.missing)
        return reasons


def _failure(node: dict[str, Any]) -> str | None:
    """Why a record failed, or ``None``."""
    found = _first(node, _FAILURES)
    if found is not None:
        key, value = found
        if isinstance(value, (list, dict)) and value:
            return f"{key}: {len(value)}"
        count = _number(value)
        if count is not None and count > 0:
            return f"{key}: {value}"
        if isinstance(value, str) and value.strip().casefold() not in ("", "0", "false", "none"):
            return f"{key}: {value.strip()}"
    found = _first(node, _STATUS)
    if (
        found is not None
        and isinstance(found[1], str)
        and found[1].strip().casefold() in _BAD_STATUS
    ):
        return f"{found[0]}: {found[1].strip()}"
    found = _first(node, _OK)
    if found is not None and found[1] is False:
        return f"{found[0]}: false"
    found = _first(node, _EXIT)
    if found is not None:
        code = _number(found[1])
        if code is not None and code != 0:
            return f"{found[0]}: {found[1]}"
    found = _first(node, _ERROR)
    if found is not None and isinstance(found[1], str) and found[1].strip():
        return f"{found[0]}: {found[1].strip()}"
    return None


def _walk(
    node: Any,
    stage: str | None,
    paper_id: str | None,
    path: tuple[str | int, ...],
    found: list[tuple[tuple[str | int, ...], str | None, str | None, dict[str, Any]]],
    run_papers: list[str],
) -> None:
    if isinstance(node, dict):
        own_stage, own_paper = stage, paper_id
        context = _first(node, _STAGE)
        if context is not None and isinstance(context[1], str) and context[1].strip():
            own_stage = context[1].strip()
        context = _first(node, _PAPER)
        if context is not None and isinstance(context[1], str) and context[1].strip():
            own_paper = context[1].strip()
        if any(_skeleton(str(key)) in _RECORD_KEYS for key in node):
            found.append((path, own_stage, own_paper, node))
        for key, value in node.items():
            skeleton = _skeleton(str(key))
            if skeleton in _RUN_PAPERS and isinstance(value, list) and not path:
                run_papers.extend(str(item) for item in value)  # the run's own paper list
            if skeleton in _STAGE and isinstance(value, (dict, list)):
                _walk(value, str(key), own_paper, (*path, str(key)), found, run_papers)
            elif skeleton in _STAGES and isinstance(value, dict):
                for stage, item in value.items():
                    _walk(
                        item,
                        str(stage),
                        own_paper,
                        (*path, str(key), str(stage)),
                        found,
                        run_papers,
                    )
            elif skeleton in _PAPERS and isinstance(value, dict):
                for name, item in value.items():
                    _walk(
                        item, own_stage, str(name), (*path, str(key), str(name)), found, run_papers
                    )
            else:
                part = key if isinstance(key, int) else str(key)
                _walk(value, own_stage, own_paper, (*path, part), found, run_papers)
    elif isinstance(node, list):
        for index, item in enumerate(node):
            _walk(item, stage, paper_id, (*path, index), found, run_papers)


def _is_leaf(path: tuple[str | int, ...], all_paths: list[tuple[str | int, ...]]) -> bool:
    """A record is a leaf when no other record sits below it."""
    return not any(len(other) > len(path) and other[: len(path)] == path for other in all_paths)


def read_run_report(path: Path) -> RunReport:
    """Read ``run_report.json`` into records, whatever its nesting."""
    document = paths.load_json(path, "the run report of the experiment")
    found: list[tuple[tuple[str | int, ...], str | None, str | None, dict[str, Any]]] = []
    run_papers: list[str] = []
    _walk(document, None, None, (), found, run_papers)
    paths_seen = [item[0] for item in found]
    report = RunReport(path, papers=list(dict.fromkeys(run_papers)))
    for record_path, stage, paper_id, node in found:
        if not _is_leaf(record_path, paths_seen):
            continue
        seconds = None
        timing = _first(node, _SECONDS)
        if timing is not None:
            seconds = _number(timing[1])
        where = "/".join(str(part) for part in record_path) or "."
        failure = _failure(node)
        report.records.append(
            Record(
                stage,
                paper_id,
                seconds,
                f"{'/'.join(part for part in (stage, paper_id) if part) or where}: {failure}"
                if failure
                else None,
                record_path,
            )
        )
    # Every stage must have run for every paper of the run. A record on a
    # paper the run was not for (a warm-up on a fixture) is left out of this.
    with_paper = [record for record in report.of_the_run if record.paper_id]
    if with_paper and all(record.stage for record in with_paper):
        stages = sorted({record.stage for record in with_paper})
        papers = sorted({record.paper_id for record in with_paper})
        seen = {(record.stage, record.paper_id) for record in with_paper}
        report.missing = [
            f"'{stage}' on paper '{paper}'"
            for stage in stages
            for paper in papers
            if (stage, paper) not in seen
        ]
    elif with_paper:
        report.note = "some records carry no stage name; missing stage-paper pairs were not checked"
    elsewhere = sorted(
        {
            f"{record.stage or '?'}/{record.paper_id}"
            for record in report.records
            if record.paper_id and report.papers and record.paper_id not in report.papers
        }
    )
    if elsewhere:
        report.note = (
            f"{len(elsewhere)} record(s) are on papers not in the run's paper_ids and add no run "
            f"time: {', '.join(elsewhere)}"
        )
    return report


@dataclass
class Candidate:
    name: str
    report: RunReport
    f1: float | None
    low: float | None
    high: float | None
    measures: dict[str, Any]
    label_accuracy: dict[str, Any]
    graded: dict[str, Any] | None
    setup_minutes: float | None
    setup_source: str
    health_rank: int | None
    worst_components: list[str]
    gate: str = ""

    @property
    def run_minutes(self) -> float | None:
        return self.report.seconds / 60 if self.report.records else None

    def total_minutes(self) -> float | None:
        """Setup plus run, or ``None`` while the setup time is unmeasured."""
        if self.setup_minutes is None:
            return None
        return self.setup_minutes + (self.run_minutes or 0.0)

    def f1_text(self) -> str:
        estimate = {"point": self.f1, "low": self.low, "high": self.high}
        return report.interval(estimate)


def load_candidate(repo: Repo, name: str, stacks: dict[str, stack_health.Stack]) -> Candidate:
    """Everything ``decide`` knows about one experiment."""
    scores_path = repo.path("out", name, "scores.json")
    scores = paths.load_json(scores_path, f"the gold scores of '{name}'")
    if not isinstance(scores, dict) or not isinstance(scores.get("measures"), dict):
        raise InvalidInput(scores_path, "is not a scores file: no 'measures'")
    report_path = repo.path("out", name, "run_report.json")
    run_report = read_run_report(report_path)
    if name not in stacks:
        raise InvalidInput(
            repo.path(paths.STACK_HEALTH_FILE), f"has no entry for experiment '{name}'"
        )
    stack = stacks[name]

    strict = scores["measures"].get("relation", {}).get("strict", {})
    f1 = strict.get("f1") or {}
    candidate = Candidate(
        name,
        run_report,
        f1.get("point"),
        f1.get("low"),
        f1.get("high"),
        scores["measures"],
        scores.get("label_accuracy", {}),
        scores.get("graded_precision"),
        stack.setup_minutes,
        stack.setup_source,
        stack.health_rank,
        [
            f"{component.name} ({component.status})"
            for component in stack.components
            if component.health_rank == stack.health_rank
        ],
    )
    if run_report.reasons():
        candidate.gate = "failed the gate: " + "; ".join(run_report.reasons())
    elif candidate.f1 is None:
        candidate.gate = "cannot be ranked: strict relation F1 is undefined in its scores"
    return candidate


@dataclass
class Step:
    """One pick: who was chosen, from which tie set, on what ground."""

    picked: Candidate
    best: Candidate
    tie_set: list[Candidate]
    others: list[Candidate]
    mode: str  # "separable", "cost" or "health"
    note: str


def _separable(best: Candidate, other: Candidate) -> bool:
    """Strictly apart: the best's lower bound is above the other's upper bound."""
    return best.low > other.high


def decide(candidates: list[Candidate]) -> tuple[list[Candidate], list[Step]]:
    """Apply the rule. Returns the gated candidates in the order picked, and
    one step per pick (the last candidate is left over)."""
    gated = [candidate for candidate in candidates if not candidate.gate]
    remaining = sorted(gated, key=lambda c: (-(c.f1 or 0.0), c.name))
    order: list[Candidate] = []
    steps: list[Step] = []
    while len(remaining) > 1:
        best, rest = remaining[0], remaining[1:]
        apart = {other.name: _separable(best, other) for other in rest}
        if all(apart.values()):
            step = Step(
                best,
                best,
                [best],
                rest,
                "separable",
                "separable from every other gated experiment on strict relation F1",
            )
        else:
            tie = [best] + [other for other in rest if not apart[other.name]]
            step = _cheapest_or_healthiest(
                best, tie, [other for other in rest if apart[other.name]]
            )
        if not any(candidate is step.picked for candidate in remaining):
            # Cannot happen by construction; it must raise, never loop.
            raise RuntimeError(
                f"the rule picked {step.picked.name}, which is not left to pick from"
            )
        order.append(step.picked)
        steps.append(step)
        remaining = [candidate for candidate in remaining if candidate is not step.picked]
    order.extend(remaining)
    return order, steps


def _rank(candidate: Candidate) -> int:
    return candidate.health_rank if candidate.health_rank is not None else 99


def _cheapest_or_healthiest(best: Candidate, tie: list[Candidate], others: list[Candidate]) -> Step:
    """The pick inside a tie set: cost, then health rank."""
    known = [candidate for candidate in tie if candidate.total_minutes() is not None]
    unknown = sorted(candidate.name for candidate in tie if candidate.total_minutes() is None)
    opening = (
        f"the 95% intervals of {', '.join(sorted(c.name for c in tie))} overlap on strict "
        "relation F1, so there is no detectable difference"
    )
    if known:
        pick = min(known, key=lambda c: (c.total_minutes(), _rank(c), -(c.f1 or 0.0), c.name))
        note = f"{opening}; the pick falls to cost: lowest setup plus run minutes"
        if unknown:
            note += (
                f". Left out of the cost comparison, setup time not measured: {', '.join(unknown)}"
            )
        return Step(pick, best, tie, others, "cost", note)
    pick = min(tie, key=lambda c: (_rank(c), -(c.f1 or 0.0), c.name))
    note = f"{opening}; no member has a measured setup time, so the pick falls to health rank"
    return Step(pick, best, tie, others, "health", note)


def _cost(candidate: Candidate) -> str:
    run = report.number(candidate.run_minutes, 1)
    if candidate.setup_minutes is None:
        return f"run {run} min, setup not measured ({candidate.setup_source})"
    setup = report.number(candidate.setup_minutes, 1)
    total = report.number(candidate.total_minutes(), 1)
    return f"setup {setup} min + run {run} min = {total} min"


def _graded_text(candidate: Candidate) -> str:
    """Graded precision for the table: reported, never ranked on. A sample
    too small to compare says so instead of showing a number alone."""
    graded = candidate.graded
    if not graded:
        return "n/a"
    if graded.get("precision") is None:
        return f"n/a ({graded.get('graded', 0)} graded)"
    shown = report.interval(graded["precision"])
    if graded.get("comparable") is False:
        return f"{shown}, too small (n={graded.get('graded')})"
    return shown


def tradeoff(winner: Candidate, runner_up: Candidate) -> list[str]:
    """What the runner-up gives up, and what it offers, next to the winner."""
    apart = _separable(winner, runner_up) or _separable(runner_up, winner)
    higher = winner.name if (winner.f1 or 0) >= (runner_up.f1 or 0) else runner_up.name
    lines = [
        f"Strict relation F1: {winner.name} {winner.f1_text()}, "
        f"{runner_up.name} {runner_up.f1_text()}. "
        + ("Their intervals do not overlap." if apart else "Their intervals overlap.")
        + f" {higher} has the higher point estimate.",
        f"Cost: {winner.name} {_cost(winner)}; {runner_up.name} {_cost(runner_up)}.",
        f"Health rank (lower is better): {winner.name} {_rank(winner)}, its weakest part "
        f"{report.join(winner.worst_components)}; "
        f"{runner_up.name} {_rank(runner_up)}, its weakest part "
        f"{report.join(runner_up.worst_components)}.",
    ]
    if not apart:
        winner_cost, runner_cost = winner.total_minutes(), runner_up.total_minutes()
        if winner_cost is not None and runner_cost is not None:
            difference = runner_cost - winner_cost
            lines.append(
                f"{runner_up.name} would cost {report.number(abs(difference), 1)} min "
                + ("more" if difference >= 0 else "less")
                + " for a difference in F1 the gold set cannot tell apart."
            )
        else:
            unmeasured = sorted(c.name for c in (winner, runner_up) if c.setup_minutes is None)
            if len(unmeasured) == 2:
                lines.append(
                    "Neither has a measured setup time, so cost did not decide between them. "
                    "Measure both and run decide again."
                )
            elif unmeasured:
                lines.append(
                    f"{unmeasured[0]} has no measured setup time, so it was not compared on cost. "
                    "Measure it and run decide again."
                )
    return lines


def render_markdown(candidates: list[Candidate], order: list[Candidate], steps: list[Step]) -> str:
    winner = order[0] if order else None
    runner_up = order[1] if len(order) > 1 else None
    lines = [
        "# Decision",
        "",
        'The rule was fixed in advance (plan, "How a winner is picked"): gate on running end to '
        "end; primary metric strict relation F1 on the gold papers with its 95% interval; a best "
        'that is separable from every other wins; otherwise the report says "no detectable '
        'difference" and the pick falls to setup plus run cost, then to health rank. The '
        "runner-up and its tradeoff are always recorded. Graded precision is reported and "
        "never ranked on; a stack with fewer than 30 graded mapped rows is marked too small "
        "to compare.",
        "",
        "## Gate and scores",
        "",
    ]
    rows = []
    for candidate in candidates:
        rows.append(
            [
                candidate.name,
                "passed" if not candidate.gate else candidate.gate,
                f"{len(candidate.report.records)}",
                report.number(candidate.run_minutes, 1),
                candidate.f1_text(),
                report.interval(candidate.measures.get("entity", {}).get("strict", {}).get("f1")),
                report.interval(candidate.measures.get("entity", {}).get("lenient", {}).get("f1")),
                report.interval(
                    candidate.measures.get("relation", {}).get("lenient", {}).get("f1")
                ),
                report.interval(candidate.label_accuracy.get("accuracy")),
                _graded_text(candidate),
            ]
        )
    lines.append(
        report.table(
            [
                "experiment",
                "gate",
                "records",
                "run min",
                "relation F1 strict [95%]",
                "entity F1 strict",
                "entity F1 lenient",
                "relation F1 lenient",
                "label accuracy",
                "graded precision",
            ],
            rows,
        )
    )
    gated = [candidate for candidate in candidates if not candidate.gate]
    lines += [
        "",
        "## Separability",
        "",
        "Strict relation F1 with 95% intervals. Separable means one lower bound "
        "above the other's upper bound.",
        "",
    ]
    pairs = []
    for index, first in enumerate(gated):
        for second in gated[index + 1 :]:
            apart = first.low > second.high or second.low > first.high
            pairs.append([first.name, second.name, "separable" if apart else "overlap"])
    lines.append(
        report.table(["experiment", "experiment", "intervals"], pairs)
        if pairs
        else "(fewer than two experiments passed the gate)"
    )

    lines += ["", "## Decision", ""]
    if winner is None:
        lines.append("No experiment passes the gate. Nothing is picked.")
    else:
        step = steps[0] if steps else None
        mode = step.mode if step else "separable"
        if len(gated) == 1:
            lines.append(
                f"**Pick: {winner.name}.** It is the only experiment that passes the gate."
            )
        elif mode == "separable":
            lines.append(f"**Pick: {winner.name}.** {step.note}.")
        else:
            lines.append(f"**Pick: {winner.name}. No detectable difference.** {step.note}.")
        if runner_up is None:
            lines += ["", "No runner-up: one experiment passed the gate."]
        else:
            lines += ["", f"**Runner-up: {runner_up.name}.** Its tradeoff against {winner.name}:"]
            lines.extend(f"- {line}" for line in tradeoff(winner, runner_up))

    lines += ["", "## Order", "", "The rule, applied again to what is left after each pick.", ""]
    position = 1
    for step in steps:
        picked = step.picked.name
        tie = ", ".join(sorted(c.name for c in step.tie_set))
        if step.mode == "separable":
            lines.append(
                f"{position}. {picked}: separable from every other gated experiment left "
                f"({', '.join(sorted(c.name for c in step.others))})"
            )
        elif step.mode == "cost":
            lines.append(
                f"{position}. {picked}: lowest cost among {tie} (no detectable difference)"
            )
        else:
            lines.append(
                f"{position}. {picked}: lowest health rank among {tie} "
                "(no detectable difference, no cost known)"
            )
        position += 1
    if len(order) > len(steps):
        lines.append(f"{position}. {order[-1].name}: left over after the others were picked")
    for candidate in candidates:
        if candidate.gate:
            lines.append(f"- {candidate.name} is out: {candidate.gate}")
    lines += [
        "",
        "## Cost and health",
        "",
        report.table(
            ["experiment", "cost", "setup source", "health rank", "weakest part"],
            [
                (
                    candidate.name,
                    _cost(candidate),
                    candidate.setup_source,
                    _rank(candidate),
                    report.join(candidate.worst_components),
                )
                for candidate in candidates
            ],
        ),
    ]
    notes = [candidate.report.note for candidate in candidates if candidate.report.note]
    if notes:
        lines += ["", "## Notes", ""]
        lines.extend(f"- {note}" for note in notes)
    return "\n".join(lines) + "\n"


def write_markdown(repo: Repo, text: str) -> Path:
    path = repo.path("out", "decision.md")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path
