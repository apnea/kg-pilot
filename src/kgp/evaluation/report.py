"""Small helpers for the Markdown reports the commands write."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any


def cell(value: Any) -> str:
    """A table cell: no line breaks, no pipes that would break the table."""
    return str(value).replace("|", "\\|").replace("\n", " ")


def table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    """A Markdown table with a header row."""
    lines = ["| " + " | ".join(cell(header) for header in headers) + " |"]
    lines.append("|" + "|".join("---" for _ in headers) + "|")
    for row in rows:
        lines.append("| " + " | ".join(cell(value) for value in row) + " |")
    return "\n".join(lines)


def number(value: float | None, digits: int = 3) -> str:
    """A point estimate; ``n/a`` when undefined."""
    return "n/a" if value is None else f"{value:.{digits}f}"


def interval(estimate: dict[str, Any], digits: int = 3) -> str:
    """``0.62 [0.45, 0.77]`` from a ``metrics.ratio`` dictionary."""
    if estimate.get("point") is None:
        return "n/a"
    low = number(estimate["low"], digits)
    high = number(estimate["high"], digits)
    return f"{number(estimate['point'], digits)} [{low}, {high}]"


def share(part: float, whole: float, digits: int = 3) -> str:
    """``12 of 40 (0.300)``."""
    if not whole:
        return f"{int(part)} of 0 (n/a)"
    return f"{int(part)} of {int(whole)} ({part / whole:.{digits}f})"


def join(items: Iterable[str], none: str = "(none)") -> str:
    items = list(items)
    return ", ".join(items) if items else none
