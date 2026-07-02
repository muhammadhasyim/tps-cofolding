"""Tests for cross-case metrics aggregation (Task 5b)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tps_cofolding.evaluation.suite import aggregate


def _write_metrics(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


class TestCollectMetricsFromDir:
    def test_finds_two_nested_metrics_files(self, tmp_path: Path) -> None:
        case_a = {
            "case_id": "case_a",
            "tier": "multistate",
            "recall": {"success_at_b": 0.8},
        }
        case_b = {
            "case_id": "case_b",
            "tier": "pli_leakage",
            "recall": {"success_at_b": 0.5},
        }
        path_a = tmp_path / "run_a" / "metrics.json"
        path_b = tmp_path / "nested" / "run_b" / "metrics.json"
        _write_metrics(path_a, case_a)
        _write_metrics(path_b, case_b)

        collected = aggregate.collect_metrics_from_dir(tmp_path)

        assert len(collected) == 2
        by_id = {m["case_id"]: m for m in collected}
        assert by_id["case_a"]["recall"]["success_at_b"] == 0.8
        assert by_id["case_b"]["recall"]["success_at_b"] == 0.5
        assert by_id["case_a"]["_path"] == str(path_a)
        assert by_id["case_b"]["_path"] == str(path_b)


class TestSummarizeByTier:
    def test_hand_computed_means(self) -> None:
        all_metrics = [
            {
                "tier": "multistate",
                "recall": {"success_at_b": 0.2},
                "precision": {"per_state_precision": 0.1},
            },
            {
                "tier": "multistate",
                "recall": {"success_at_b": 0.6},
                "precision": {"per_state_precision": 0.3},
            },
            {
                "tier": "pli_leakage",
                "recall": {"success_at_b": 1.0},
                "precision": {"per_state_precision": None},
            },
        ]

        summary = aggregate.summarize_by_tier(all_metrics)

        assert summary["multistate"]["recall.success_at_b"] == pytest.approx(0.4)
        assert summary["multistate"]["precision.per_state_precision"] == pytest.approx(
            0.2
        )
        assert summary["pli_leakage"]["recall.success_at_b"] == pytest.approx(1.0)
        assert "precision.per_state_precision" not in summary["pli_leakage"]


class TestWriteAggregateReport:
    def test_produces_valid_json(self, tmp_path: Path) -> None:
        all_metrics = [
            {
                "case_id": "alpha",
                "tier": "multistate",
                "n_terminal_samples": 10,
                "recall": {"success_at_b": 0.5},
                "precision": {"per_state_precision": 0.25},
                "stratification": {"sucos_bin": "mid"},
            },
            {
                "case_id": "beta",
                "tier": "multistate",
                "n_terminal_samples": 20,
                "recall": {"success_at_b": 0.7},
                "precision": {"per_state_precision": 0.35},
                "stratification": {"sucos_bin": "high"},
            },
        ]

        out_path = aggregate.write_aggregate_report(
            all_metrics, tmp_path / "aggregate_report.json"
        )

        assert out_path.is_file()
        loaded = json.loads(out_path.read_text(encoding="utf-8"))
        assert loaded["n_cases"] == 2
        assert loaded["tier_summary"]["multistate"]["recall.success_at_b"] == pytest.approx(
            0.6
        )
        assert len(loaded["table"]) == 2
        assert loaded["table"][0]["case_id"] == "alpha"
        assert loaded["reference_comparison"] == {}
