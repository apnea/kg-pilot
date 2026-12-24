"""Precision, recall, F1 and their 95% Wilson intervals.

Fixed here, before any result exists (plan step A7).

- Precision is TP / (TP + FP), recall TP / (TP + FN), F1 their harmonic
  mean. An undefined ratio (nothing to divide by) is ``None``, never 0.
- Every ratio carries a Wilson score interval at 95%, with z the exact normal
  quantile 1.959963984540054. Precision and recall are proportions, so the
  interval is exact in the usual sense.
- F1 is not a proportion. Its interval applies Wilson to TP out of
  TP + (FP + FN) / 2, the sample size at which TP / n equals F1. That is an
  approximation whose coverage is not exact, chosen now because the decision
  rule compares stacks on these intervals.
"""

from __future__ import annotations

import math
from typing import Any

#: The normal quantile of the 97.5th percentile: two-sided 95%.
Z_95 = 1.959963984540054


def wilson(successes: float, trials: float, z: float = Z_95) -> tuple[float | None, float | None]:
    """The Wilson score interval of ``successes / trials``.

    ``trials`` may be fractional (it is for F1). No trials gives ``(None, None)``.
    """
    if not trials or trials <= 0:
        return None, None
    low, high = _bounds(successes / trials, trials, z)
    # The algebra puts the bounds at exactly 0 with no success and at exactly
    # 1 with all successes; in floating point they land a hair inside.
    return (0.0 if successes <= 0 else low), (1.0 if successes >= trials else high)


def _bounds(share: float, trials: float, z: float) -> tuple[float, float]:
    z2 = z * z
    scale = 1 + z2 / trials
    center = (share + z2 / (2 * trials)) / scale
    spread = z * math.sqrt(share * (1 - share) / trials + z2 / (4 * trials * trials)) / scale
    return max(0.0, center - spread), min(1.0, center + spread)


def ratio(successes: float, trials: float, support: float | None = None) -> dict[str, Any]:
    """A ratio with its Wilson interval.

    ``support`` is what the denominator counts, for the reader: system
    mentions for precision, gold mentions for recall. It defaults to
    ``trials``.
    """
    if support is None:
        support = trials
    if not trials or trials <= 0:
        return {"point": None, "low": None, "high": None, "support": support}
    low, high = wilson(successes, trials)
    return {"point": successes / trials, "low": low, "high": high, "support": support}


def prf(tp: int, fp: int, fn: int) -> dict[str, dict[str, Any]]:
    """Precision, recall and F1 with intervals, from three counts."""
    precision = ratio(tp, tp + fp)
    recall = ratio(tp, tp + fn)
    f1 = ratio(tp, tp + (fp + fn) / 2)
    return {"precision": precision, "recall": recall, "f1": f1}


def f1(tp: int, fp: int, fn: int) -> float | None:
    if tp == 0 and fp == 0 and fn == 0:
        return None
    return 2 * tp / (2 * tp + fp + fn)
