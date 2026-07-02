"""Tests for cross-baseline aggregation."""

from __future__ import annotations

import pytest

from tps_cofolding.evaluation.suite import aggregate


def test_summarize_by_baseline() -> None:
    metrics = [
        {
            "case_id": "a",
            "baseline_mode": "iid",
            "recall": {"success_at_b": 0.2},
            "precision": {"per_state_precision": 0.1},
        },
        {
            "case_id": "b",
            "baseline_mode": "iid",
            "recall": {"success_at_b": 0.4},
            "precision": {"per_state_precision": 0.3},
        },
        {
            "case_id": "c",
            "baseline_mode": "plain_tps",
            "recall": {"success_at_b": 0.8},
        },
    ]
    summary = aggregate.summarize_by_baseline(metrics)
    assert summary["iid"]["recall.success_at_b"] == pytest.approx(0.3)
    assert summary["plain_tps"]["recall.success_at_b"] == 0.8
