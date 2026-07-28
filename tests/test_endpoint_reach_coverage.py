"""Endpoint-reach coverage diagnostics (honest alternative to grid_coverage)."""

from __future__ import annotations

import numpy as np

from tps_cofolding.evaluation.tps.oneopes_cv_dump import endpoint_reach_diagnostics


def test_endpoint_reach_fails_when_one_endpoint_missing() -> None:
    # Cryptic-like: reaches apo (low cv0) but not holo (cv1 stays >= 0.44)
    cv = np.array(
        [
            [0.10, 0.60],
            [0.20, 0.55],
            [0.15, 0.50],
            [0.30, 0.44],
        ],
        dtype=np.float64,
    )
    out = endpoint_reach_diagnostics(
        cv,
        endpoints=[[0.1, 0.55], [1.0, 0.0]],
        reach_tolerance=0.15,
    )
    assert out["both_endpoints_reached"] is False
    assert out["min_distance_to_endpoints"][0] < 0.15
    assert out["min_distance_to_endpoints"][1] > 0.15
    assert out["crossing_count"] == 0


def test_endpoint_reach_counts_crossings() -> None:
    cv = np.array(
        [
            [0.05, 1.0],
            [0.10, 0.9],
            [0.9, 0.10],
            [1.0, 0.05],
            [0.08, 0.95],
        ],
        dtype=np.float64,
    )
    out = endpoint_reach_diagnostics(
        cv,
        endpoints=[[0.0, 1.0], [1.0, 0.0]],
        reach_tolerance=0.3,
    )
    assert out["both_endpoints_reached"] is True
    assert out["crossing_count"] >= 2
    assert out["observed_span_fraction"] > 0.5


def test_default_rmsd_endpoints_from_cv_names() -> None:
    cv = np.array([[0.1, 0.8], [0.9, 0.1]], dtype=np.float64)
    out = endpoint_reach_diagnostics(
        cv,
        cv_names=["rmsd_to_apo", "rmsd_to_holo"],
        reach_tolerance=0.25,
    )
    assert len(out["endpoints"]) == 2
    assert out["both_endpoints_reached"] is True
