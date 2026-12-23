"""Command line for the runner: ``kgp <command>``.

Placeholder until the harness is built. Commands planned: warmup, parse,
run, graph.
"""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    sys.stderr.write("kgp: not built yet (plan step A6)\n")
    return 2


if __name__ == "__main__":
    sys.exit(main())
