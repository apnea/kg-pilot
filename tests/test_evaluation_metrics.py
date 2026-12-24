"""Wilson intervals against numbers worked out by hand, and the F1 interval.

The hand values use z = 1.96 and were checked against the quadratic form of
the Wilson interval, written independently of the implementation
(``wilson_by_quadratic``), so a wrong formula cannot agree with itself.
"""

from __future__ import annotations

import math

import pytest

from kgp.evaluation import metrics

#: (successes, trials, low, high) at 95%, z = 1.96, to three decimals.
HAND = [
    (0, 10, 0.000, 0.278),
    (10, 10, 0.722, 1.000),
    (8, 10, 0.490, 0.943),
    (1, 1, 0.207, 1.000),
    (3, 4, 0.301, 0.954),
    (50, 100, 0.404, 0.596),
    (8, 13, 0.355, 0.823),
]


def wilson_by_quadratic(successes: float, trials: float, z: float) -> tuple[float, float]:
    """The Wilson interval as the two roots of the quadratic it solves."""
    share = successes / trials
    z2 = z * z
    a = trials + z2
    root = z * math.sqrt(z2 + 4 * trials * share * (1 - share))
    return (2 * trials * share + z2 - root) / (2 * a), (2 * trials * share + z2 + root) / (2 * a)


@pytest.mark.parametrize("successes, trials, low, high", HAND)
def test_wilson_matches_hand_values(successes, trials, low, high):
    got_low, got_high = metrics.wilson(successes, trials, z=1.96)
    assert got_low == pytest.approx(low, abs=6e-4)
    assert got_high == pytest.approx(high, abs=6e-4)


@pytest.mark.parametrize("successes, trials, low, high", HAND)
def test_wilson_matches_the_independent_quadratic_form(successes, trials, low, high):
    expected = wilson_by_quadratic(successes, trials, metrics.Z_95)
    assert metrics.wilson(successes, trials) == pytest.approx(expected, abs=1e-12)


def test_wilson_edges():
    assert metrics.wilson(0, 0) == (None, None)
    assert metrics.wilson(3, 0) == (None, None)
    assert metrics.wilson(0, 10)[0] == 0.0
    assert metrics.wilson(10, 10)[1] == 1.0
    low, high = metrics.wilson(4, 6.5)  # a fractional sample size, as for F1
    assert 0.0 <= low <= 4 / 6.5 <= high <= 1.0


def test_interval_is_not_the_naive_one():
    """Eight of ten is 0.8; the naive interval is about [0.55, 1.05], Wilson [0.49, 0.94]."""
    low, high = metrics.wilson(8, 10)
    assert low == pytest.approx(0.490, abs=6e-4)
    assert high == pytest.approx(0.943, abs=6e-4)
    assert high < 1.0


def test_ratio_carries_its_support():
    estimate = metrics.ratio(8, 13, support=99)
    assert estimate["point"] == pytest.approx(8 / 13)
    assert estimate["support"] == 99
    assert metrics.ratio(0, 0) == {"point": None, "low": None, "high": None, "support": 0}


def test_prf_points_and_intervals():
    got = metrics.prf(tp=8, fp=5, fn=5)
    assert got["precision"]["point"] == pytest.approx(8 / 13)
    assert got["recall"]["point"] == pytest.approx(8 / 13)
    assert got["f1"]["point"] == pytest.approx(8 / 13)
    # all three are 8 of 13 here, so all three intervals are the hand value
    for name in ("precision", "recall", "f1"):
        assert got[name]["low"] == pytest.approx(0.355, abs=6e-4)
        assert got[name]["high"] == pytest.approx(0.823, abs=6e-4)


def test_f1_interval_uses_the_sample_size_at_which_tp_over_n_is_f1():
    """4 TP, 3 FP, 2 FN: F1 is 8/13, which is 4 of 6.5. The interval is
    Wilson on 4 of 6.5, not on any of the raw counts."""
    got = metrics.prf(tp=4, fp=3, fn=2)
    assert got["f1"]["point"] == pytest.approx(8 / 13)
    assert got["f1"]["support"] == 6.5
    assert got["f1"]["support"] / got["f1"]["point"] == pytest.approx(got["f1"]["support"] * 13 / 8)
    low, high = metrics.wilson(4, 6.5)
    assert (got["f1"]["low"], got["f1"]["high"]) == (low, high)
    # precision is 4 of 7, recall 4 of 6: each its own interval
    assert got["precision"]["support"] == 7 and got["recall"]["support"] == 6
    assert got["precision"]["point"] == pytest.approx(4 / 7)


def test_undefined_ratios_are_none_never_zero():
    nothing = metrics.prf(tp=0, fp=0, fn=0)
    assert nothing == {
        "precision": {"point": None, "low": None, "high": None, "support": 0},
        "recall": {"point": None, "low": None, "high": None, "support": 0},
        "f1": {"point": None, "low": None, "high": None, "support": 0.0},
    }
    no_gold = metrics.prf(tp=0, fp=3, fn=0)  # the system found what is not there
    assert no_gold["recall"]["point"] is None
    assert no_gold["precision"]["point"] == 0.0
    assert no_gold["f1"]["point"] == 0.0
    assert no_gold["f1"]["low"] == 0.0 and no_gold["f1"]["high"] > 0.0
    assert metrics.f1(0, 0, 0) is None
