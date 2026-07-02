"""Tests for SuCOS-pocket stratification metrics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tps_cofolding.evaluation.suite.stratify import (
    SimilarityBin,
    aggregate_by_sucos_bin,
    assign_sucos_bin,
    generalization_slope,
    parse_sucos_bins,
    stratify_metrics_by_bin,
)


def _default_bins() -> list[SimilarityBin]:
    return [
        SimilarityBin(name="low", lo=0.0, hi=0.3),
        SimilarityBin(name="mid", lo=0.3, hi=0.6),
        SimilarityBin(name="high", lo=0.6, hi=1.01),
    ]


class TestParseSucosBins:
    def test_round_trip_from_dict(self) -> None:
        stratification = {
            "sucos_pocket": 0.42,
            "sucos_bins": [
                {"name": "low", "lo": 0.0, "hi": 0.3},
                {"name": "mid", "lo": 0.3, "hi": 0.6},
                {"name": "high", "lo": 0.6, "hi": 1.01},
            ],
        }
        bins = parse_sucos_bins(stratification)
        assert bins == _default_bins()

    def test_absent_returns_empty(self) -> None:
        assert parse_sucos_bins({"sucos_pocket": 0.42}) == []


class TestAssignSucosBin:
    @pytest.fixture
    def bins(self) -> list[SimilarityBin]:
        return _default_bins()

    def test_interior_values(self, bins: list[SimilarityBin]) -> None:
        assert assign_sucos_bin(0.1, bins) == "low"
        assert assign_sucos_bin(0.45, bins) == "mid"
        assert assign_sucos_bin(0.8, bins) == "high"

    def test_lower_boundary_exclusive_for_non_last_bins(self, bins: list[SimilarityBin]) -> None:
        assert assign_sucos_bin(0.0, bins) == "low"
        assert assign_sucos_bin(0.3, bins) == "mid"
        assert assign_sucos_bin(0.6, bins) == "high"

    def test_upper_boundary_inclusive_for_last_bin(self, bins: list[SimilarityBin]) -> None:
        assert assign_sucos_bin(1.01, bins) == "high"

    def test_outside_all_bins(self, bins: list[SimilarityBin]) -> None:
        assert assign_sucos_bin(-0.01, bins) is None
        assert assign_sucos_bin(1.02, bins) is None

    def test_empty_bins(self) -> None:
        assert assign_sucos_bin(0.5, []) is None


class TestGeneralizationSlope:
    def test_perfect_linear_relationship(self) -> None:
        slope_true = 2.5
        intercept_true = -0.3
        bin_centers = np.array([0.15, 0.45, 0.805])
        metric_values = slope_true * bin_centers + intercept_true

        result = generalization_slope(bin_centers, metric_values)
        assert result["slope"] == pytest.approx(slope_true)
        assert result["intercept"] == pytest.approx(intercept_true)
        assert result["r2"] == pytest.approx(1.0)

    def test_insufficient_bins_returns_nan(self) -> None:
        result = generalization_slope(np.array([0.2]), np.array([0.5]))
        assert math.isnan(result["slope"])
        assert math.isnan(result["intercept"])
        assert math.isnan(result["r2"])

    def test_all_nan_metric_values(self) -> None:
        result = generalization_slope(
            np.array([0.2, 0.5]),
            np.array([float("nan"), float("nan")]),
        )
        assert math.isnan(result["slope"])


class TestAggregateBySucosBin:
    def test_three_cases_two_bins(self) -> None:
        all_metrics = [
            {
                "stratification": {"sucos_bin": "low"},
                "recall": {"success_at_b": 0.2},
            },
            {
                "stratification": {"sucos_bin": "low"},
                "recall": {"success_at_b": 0.4},
            },
            {
                "stratification": {"sucos_bin": "high"},
                "recall": {"success_at_b": 0.9},
            },
        ]

        result = aggregate_by_sucos_bin(all_metrics, metric_key="recall.success_at_b")
        assert result == {
            "low": {"n_cases": 2, "mean": pytest.approx(0.3)},
            "high": {"n_cases": 1, "mean": pytest.approx(0.9)},
        }


class TestStratifyMetricsByBin:
    def test_attaches_bin_from_existing_pocket(self) -> None:
        metrics = {
            "stratification": {
                "sucos_pocket": 0.42,
                "sucos_bins": [
                    {"name": "low", "lo": 0.0, "hi": 0.3},
                    {"name": "mid", "lo": 0.3, "hi": 0.6},
                    {"name": "high", "lo": 0.6, "hi": 1.01},
                ],
            }
        }
        out = stratify_metrics_by_bin(metrics)
        assert out["stratification"]["sucos_pocket"] == 0.42
        assert out["stratification"]["sucos_bin"] == "mid"
