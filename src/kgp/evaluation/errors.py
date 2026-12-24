"""Exit codes and the errors a ``kgp-eval`` command raises on bad input.

Nothing crashes with a traceback on a missing or unusable input: ``cli.py``
turns these into one-line messages and an exit code.

    0  done
    1  sanity check failed: SPARQL and pandas disagree (``sanity.md`` is written)
    2  usage error (argparse)
    3  a file the command needs is missing (``MissingInput``)
    4  a file is there but unusable (``InvalidInput``): bad gold rows, a table
       without a needed column, a write that would destroy hand-marked work
"""

from __future__ import annotations

from pathlib import Path

EXIT_OK = 0
EXIT_CHECK_FAILED = 1
EXIT_USAGE = 2
EXIT_MISSING = 3
EXIT_INVALID = 4


def _display(path: Path | str) -> str:
    return str(path)


class MissingInput(Exception):
    """A file the command needs is not there. Exit 3. ``path`` is printed."""

    def __init__(self, path: Path | str, what: str = "", hint: str = "") -> None:
        self.path = _display(path)
        self.what = what
        self.hint = hint
        super().__init__(self.message)

    @property
    def message(self) -> str:
        text = self.path
        if self.what:
            text += f" ({self.what})"
        return text


class InvalidInput(Exception):
    """A file is there but cannot be used. Exit 4; nothing is written."""

    def __init__(self, path: Path | str, reason: str) -> None:
        self.path = _display(path)
        self.reason = reason
        super().__init__(f"{self.path}: {reason}")


class CheckFailed(Exception):
    """A sanity assertion failed. Exit 1; ``sanity.md`` is still written."""

    def __init__(self, results: list[tuple[str, int, int]]) -> None:
        self.results = results
        names = ", ".join(f"({q}) SPARQL {a} vs pandas {b}" for q, a, b in results)
        super().__init__(f"SPARQL and pandas disagree: {names}")


class MissingInputs(Exception):
    """Several files are missing at once. Exit 3; each one is named, and
    nothing is written. ``decide`` uses it, so a half-present experiment set
    never produces a half decision."""

    def __init__(self, items: list[MissingInput]) -> None:
        self.items = items
        super().__init__("; ".join(item.message for item in items))
