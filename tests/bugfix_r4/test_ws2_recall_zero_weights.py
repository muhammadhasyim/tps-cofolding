"""Round 4 WS2: recall weighted_success_at_b must not silently use uniform weights."""

from __future__ import annotations

import numpy as np

from tps_cofolding.evaluation.suite.recall import weighted_success_at_b


def test_weighted_success_at_b_non_positive_weight_sum_returns_nan() -> None:
    hits = np.array([1, 0, 1, 0], dtype=bool)
    stat = weighted_success_at_b(hits, np.zeros(4), b=2, n_boot=100, seed=0)
    assert np.isnan(stat.mean)
    assert np.isnan(stat.low)
    assert np.isnan(stat.high)


def test_weighted_success_at_b_negative_weight_sum_returns_nan() -> None:
    hits = np.array([1, 0, 1, 0], dtype=bool)
    stat = weighted_success_at_b(
        hits,
        np.array([-1.0, -1.0, -1.0, -1.0]),
        b=2,
        n_boot=100,
        seed=0,
    )
    assert np.isnan(stat.mean)
