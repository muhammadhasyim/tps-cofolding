"""Summaries for the 5-rung stochastic-Heun Q / explosion probes."""

from __future__ import annotations

import pytest

from scripts.analyze_class_ladder_probe import summarize_probe_dump


def test_probe_summary_reports_q_span_and_gamma_hot() -> None:
    dump = {
        "samples": [
            {
                "replica_idx": 0,
                "replica_score_scale": 1.0,
                "path_score_quadratic": 1.0e5,
                "cv": [6.0, 6.0],
            },
            {
                "replica_idx": 0,
                "replica_score_scale": 1.0,
                "path_score_quadratic": 1.2e5,
                "cv": [7.0, 7.0],
            },
            {
                "replica_idx": 2,
                "replica_score_scale": 0.70,
                "path_score_quadratic": 2.0e5,
                "cv": [18.0, 10.0],
            },
            {
                "replica_idx": 4,
                "replica_score_scale": 0.45,
                "path_score_quadratic": 3.0e5,
                "cv": [80.0, 12.0],
            },
        ]
    }
    summary = summarize_probe_dump(dump, explode_max=20.0)
    assert summary["n_samples"] == 4
    cold = summary["rungs"]["1.00"]
    assert cold["Q_median"] == pytest.approx(1.1e5)
    assert cold["cv0_max"] == pytest.approx(7.0)
    assert cold["exploded"] is False
    assert summary["rungs"]["0.45"]["exploded"] is True
    # Conservative Q is the hottest surviving rung's p90, not the exploded tail.
    assert summary["Q_p90"] == pytest.approx(2.0e5)
    assert summary["gamma_hot"] == pytest.approx(0.70)
