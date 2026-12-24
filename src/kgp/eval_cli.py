"""Command line for evaluation: ``kgp-eval <command>``.

The entry point the Makefile calls (``uv run kgp-eval ...``). The commands
are in ``kgp.evaluation.cli``:

    scope         gold/<ID>.scope.txt and the marking sheet for one paper
    gold-import   check a filled sheet, write gold/<ID>.gold.csv
    score         strict and lenient P/R/F1 against the gold files
    stats         graph statistics of one experiment
    sanity        three questions on the RDF, checked against pandas
    grading       a seeded sample of each stack's facts, one sheet to grade
    decide        the pre-registered decision rule
"""

from __future__ import annotations

import sys

from kgp.evaluation.cli import run


def main(argv: list[str] | None = None) -> int:
    return run(argv)


if __name__ == "__main__":
    sys.exit(main())
