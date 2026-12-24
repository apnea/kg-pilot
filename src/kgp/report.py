"""One stage's run for one paper: what was done, how long it took, and how
it ended. ``kgp.run`` collects these into ``out/<exp>/run_report.json``.

A record is a flat dictionary. The evaluation reads the report "whatever its
nesting" (``kgp.evaluation.decision.read_run_report``) and treats a few key
names as the mark of a record or of a failure: ``seconds``, ``status``,
``error``, ``failed``, ``ok``, ``exit_code`` and the like. So nothing nested
inside a record uses one of those names (``RESERVED_KEYS``); a test checks
that.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from kgp.docker import tail

OK = "ok"
CACHED = "cached"
FAILED = "failed"

#: Key names that mean "record" or "failure" to the evaluation's reader,
#: stripped of case and punctuation.
RESERVED_KEYS = frozenset(
    {
        "seconds",
        "elapsedseconds",
        "durationseconds",
        "wallseconds",
        "duration",
        "elapsed",
        "failures",
        "failed",
        "errors",
        "failurecount",
        "status",
        "state",
        "outcome",
        "result",
        "ok",
        "success",
        "succeeded",
        "exitcode",
        "returncode",
        "exit",
        "error",
        "exception",
        "errormessage",
        "stage",
        "stagename",
        "component",
        "step",
        "paperid",
        "paper",
        "papers",
        "perpaper",
        "bypaper",
    }
)


def skeleton(name: str) -> str:
    """A key as the evaluation compares it: lower case, without punctuation."""
    return "".join(char for char in name.casefold() if char.isalnum())


def uses_reserved_keys(value: Any) -> list[str]:
    """Reserved key names used inside nested dictionaries or lists of a
    record, where the evaluation would count them as another record."""
    found: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if skeleton(str(key)) in RESERVED_KEYS:
                found.append(str(key))
            found.extend(uses_reserved_keys(item))
    elif isinstance(value, (list, tuple)):
        for item in value:
            found.extend(uses_reserved_keys(item))
    return found


@dataclass
class StageRecord:
    """One stage of an experiment, run for one paper (or, for warm-up, for
    the contract fixture)."""

    stage: str
    paper_id: str | None
    kind: str  # "job" or "service"
    status: str = FAILED
    #: ``exit_0``, ``contract_error``, ``crash``, ``image_missing``,
    #: ``timeout``, ``service_error`` or ``None`` for a cache hit.
    outcome: str | None = None
    seconds: float = 0.0
    cached: bool = False
    exit_code: int | None = None
    rows: int | None = None
    rows_by_type: dict[str, int] = field(default_factory=dict)
    gpu_mib: dict[str, int | None] = field(default_factory=dict)
    cache_dir: str | None = None
    version: str | None = None
    config_hash: str | None = None
    input_hash: str | None = None
    command: list[str] | None = None
    stderr_tail: str = ""
    stdout_tail: str = ""
    error: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def failed(self) -> bool:
        return self.status == FAILED

    def to_json(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "paper_id": self.paper_id,
            "kind": self.kind,
            "status": self.status,
            "outcome": self.outcome,
            "seconds": round(self.seconds, 3),
            "cached": self.cached,
            "exit_code": self.exit_code,
            "rows": self.rows,
            "rows_by_type": dict(self.rows_by_type),
            "gpu_mib": dict(self.gpu_mib),
            "cache_dir": self.cache_dir,
            "version": self.version,
            "config_hash": self.config_hash,
            "input_hash": self.input_hash,
            "command": self.command,
            "stderr_tail": self.stderr_tail,
            "stdout_tail": self.stdout_tail,
            "error": self.error,
            "details": self.details,
        }

    def one_line(self) -> str:
        """A summary for the console."""
        parts = [f"{self.stage:14s} {self.paper_id or '-':20s} {self.status:8s}"]
        if self.cached:
            parts.append("cached, 0 s")
        else:
            parts.append(f"{self.seconds:8.2f} s")
        gpu = self.gpu_mib.get("delta_mib")
        if gpu is None:
            parts.append("gpu     null")
        else:
            parts.append(f"gpu {gpu:+6d} MiB")
        if self.rows is not None:
            parts.append(f"{self.rows} rows")
        if {"mapped", "unmapped", "dropped"} <= self.details.keys():
            parts.append(
                f"({self.details['mapped']} mapped, {self.details['unmapped']} unmapped, "
                f"{self.details['dropped']} dropped)"
            )
        if self.failed:
            parts.append(f"{self.outcome}: {self.error}")
        return "  ".join(parts)


def tails(stdout: str, stderr: str) -> tuple[str, str]:
    """The last lines of a finished command's output."""
    return tail(stdout), tail(stderr)
