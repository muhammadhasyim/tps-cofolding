"""Tests for recall / coverage metrics (Section 2.1)."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from tps_cofolding.evaluation.suite.recall import (
    both_states_coverage,
    counts_within,
    coverage_curve,
    expected_min_rmsd,
    success_at_b,
    weighted_success_at_b,
)


def _brute_force_success_at_b(k: int, n: int, b: int) -> float:
    if n <= 0:
        return float("nan")
    if b <= 0:
        return 0.0
    b_eff = min(b, n)
    if k <= 0:
        return 0.0
    hits = set(range(k))
    total = 0
    success = 0
    for subset in itertools.combinations(range(n), b_eff):
        total += 1
        if hits.intersection(subset):
            success += 1
    return success / total


class TestSuccessAtB:
    @pytest.mark.parametrize(
        "n,k,b",
        [
            (10, 3, 2),
            (10, 0, 3),
            (10, 10, 5),
            (10, 5, 10),
            (10, 5, 15),
            (5, 2, 1),
            (8, 4, 4),
        ],
    )
    def test_matches_brute_force(self, n: int, k: int, b: int) -> None:
        expected = _brute_force_success_at_b(k, n, b)
        got = success_at_b(k, n, b)
        assert math.isclose(got, expected, rel_tol=0.0, abs_tol=1e-15)

    def test_k_zero(self) -> None:
        assert success_at_b(0, 10, 3) == 0.0

    def test_k_equals_n(self) -> None:
        assert success_at_b(10, 10, 1) == 1.0
        assert success_at_b(10, 10, 5) == 1.0
        assert success_at_b(10, 10, 0) == 0.0

    def test_b_zero(self) -> None:
        assert success_at_b(3, 10, 0) == 0.0

    def test_b_greater_than_n(self) -> None:
        assert success_at_b(3, 10, 20) == success_at_b(3, 10, 10)

    def test_n_non_positive(self) -> None:
        assert math.isnan(success_at_b(0, 0, 1))
        assert math.isnan(success_at_b(0, -1, 1))


class TestWeightedSuccessAtB:
    def test_uniform_matches_hypergeometric_mean(self) -> None:
        hits = np.array([1, 0, 1, 0, 1, 0, 0, 0, 0, 0], dtype=bool)
        weights = np.ones(10)
        stat = weighted_success_at_b(hits, weights, b=3, n_boot=3000, seed=0)
        k = int(np.sum(hits))
        expected = success_at_b(k, len(hits), 3)
        assert abs(stat.mean - expected) < 0.08

    def test_weighted_favors_high_weight_hits(self) -> None:
        hits = np.array([1, 0, 0], dtype=bool)
        weights = np.array([10.0, 1.0, 1.0])
        stat = weighted_success_at_b(hits, weights, b=1, n_boot=500, seed=1)
        assert stat.mean > 0.7


class TestCountsWithin:
    def test_hand_computed(self) -> None:
        rmsd = np.array([0.5, 1.0, 1.5, 2.0, 2.5])
        taus = np.array([0.8, 1.0, 1.5, 2.0])
        expected = np.array([1, 2, 3, 4])
        np.testing.assert_array_equal(counts_within(rmsd, taus), expected)


class TestCoverageCurve:
    def test_monotone_non_decreasing(self) -> None:
        rng = np.random.default_rng(42)
        rmsd = rng.uniform(0.0, 5.0, size=50)
        tau_grid = np.linspace(0.0, 6.0, 30)
        curve = coverage_curve(rmsd, b=5, tau_grid=tau_grid)
        assert np.all(np.diff(curve) >= -1e-15)


def _exact_both_states_coverage(
    rmsd_by_state: np.ndarray,
    taus: np.ndarray,
    b: int,
) -> float:
    n = rmsd_by_state.shape[0]
    b_eff = min(b, n)
    if b_eff <= 0:
        return 0.0
    total = 0
    hits = 0
    for subset in itertools.combinations(range(n), b_eff):
        total += 1
        mins = np.min(rmsd_by_state[list(subset), :], axis=0)
        if np.all(mins <= taus):
            hits += 1
    return hits / total


class TestBootstrapRecall:
    def test_both_states_coverage_near_exact(self) -> None:
        rmsd = np.array(
            [
                [0.1, 0.5],
                [0.4, 0.2],
                [2.0, 2.0],
                [0.3, 0.3],
            ]
        )
        taus = np.array([0.5, 0.5])
        exact = _exact_both_states_coverage(rmsd, taus, b=2)
        stat = both_states_coverage(rmsd, taus, b=2, n_boot=2000, seed=123)
        assert abs(stat.mean - exact) < 0.05

    def test_expected_min_rmsd(self) -> None:
        rmsd = np.array([3.0, 1.0, 2.0, 0.5])
        stat = expected_min_rmsd(rmsd, b=2, n_boot=2000, seed=7)
        exact = _exact_min_rmsd_mean(rmsd, b=2)
        assert abs(stat.mean - exact) < 0.05


def _exact_min_rmsd_mean(rmsd: np.ndarray, b: int) -> float:
    n = len(rmsd)
    b_eff = min(b, n)
    vals = []
    for subset in itertools.combinations(range(n), b_eff):
        vals.append(float(np.min(rmsd[list(subset)])))
    return float(np.mean(vals))
