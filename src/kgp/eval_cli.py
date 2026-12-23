"""Command line for evaluation: ``kgp-eval <command>``.

Placeholder until the scoring code is built. Commands planned: stats, score,
grading, sanity, decide.
"""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    sys.stderr.write("kgp-eval: not built yet (plan step A7)\n")
    return 2


if __name__ == "__main__":
    sys.exit(main())
