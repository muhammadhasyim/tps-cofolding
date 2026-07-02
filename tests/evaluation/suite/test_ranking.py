"""Tests for ranking metrics (Section 2.3)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tps_cofolding.evaluation.suite.ranking import ranking_auroc, ranking_decomposition


class TestRankingDecomposition:
    def test_best_leq_top(self) -> None:
        rmsd = np.array([3.0, 1.0, 2.0, 0.5, 4.0])
        scores = np.array([0.1, 0.9, 0.5, 0.2, 0.3])
        result = ranking_decomposition(rmsd, scores, b=3, n_boot=500, seed=0)
        assert result["best"] <= result["top"] + 1e-9
        assert result["best"] <= result["random"] + 1e-9
        assert result["gap"] == result["top"] - result["best"]

    def test_random_baseline_matches_uniform_expectation(self) -> None:
        """The "random" baseline should converge to mean(rmsd_to_state).

        A marginal uniform pick from a uniformly-random subset (without
        replacement) is, by symmetry, itself a uniform pick over the full
        population — so its expectation over many bootstrap trials should
        match the analytically-known mean of the full RMSD array, regardless
        of the ranking ``scores`` (which the random baseline ignores).
        """
        rng = np.random.default_rng(1)
        rmsd = rng.uniform(0.0, 10.0, size=20)
        scores = rng.uniform(0.0, 1.0, size=20)
        exact_mean = float(np.mean(rmsd))

        result = ranking_decomposition(rmsd, scores, b=5, n_boot=5000, seed=42)
        assert result["random"] == pytest.approx(exact_mean, abs=0.15)


class TestRankingAuroc:
    def test_perfect_separation(self) -> None:
        in_basin = np.array([True, True, False, False])
        scores = np.array([1.0, 0.9, 0.1, 0.0])
        assert ranking_auroc(in_basin, scores) == 1.0

    def test_perfect_anti_separation(self) -> None:
        in_basin = np.array([True, True, False, False])
        scores = np.array([0.0, 0.1, 0.9, 1.0])
        assert ranking_auroc(in_basin, scores) == 0.0

    def test_no_positives(self) -> None:
        in_basin = np.array([False, False])
        scores = np.array([0.5, 0.6])
        assert math.isnan(ranking_auroc(in_basin, scores))

    def test_no_negatives(self) -> None:
        in_basin = np.array([True, True])
        scores = np.array([0.5, 0.6])
        assert math.isnan(ranking_auroc(in_basin, scores))
