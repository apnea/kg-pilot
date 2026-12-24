"""Scoring for the no-LLM knowledge-graph pilot (plan step A7).

Written before any experiment result exists, so the yardstick cannot be tuned
to a result afterwards. Each ``kgp-eval`` command lives in its own module:

    gold.py         ``scope`` and ``gold-import``: the marking sheet
    score.py        ``score``: strict and lenient P/R/F1 against the gold files
    graph_stats.py  ``stats``: graph statistics from the parquet exports
    sanity.py       ``sanity``: three SPARQL questions, checked against pandas
    grading.py      ``grading``: a seeded sample of each stack's facts, to grade
    decision.py     ``decide``: the pre-registered decision rule as code

``matching.py`` and ``metrics.py`` hold the rules; ``stack_health.py`` reads
``experiments/stack_health.yaml``. ``cli.py`` is the dispatcher behind the
``kgp-eval`` entry point.
"""

from .errors import (
    EXIT_CHECK_FAILED,
    EXIT_INVALID,
    EXIT_MISSING,
    EXIT_OK,
    EXIT_USAGE,
    CheckFailed,
    InvalidInput,
    MissingInput,
)

__all__ = [
    "EXIT_CHECK_FAILED",
    "EXIT_INVALID",
    "EXIT_MISSING",
    "EXIT_OK",
    "EXIT_USAGE",
    "CheckFailed",
    "InvalidInput",
    "MissingInput",
]
