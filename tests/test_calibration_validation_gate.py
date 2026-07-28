"""Tests for pre-flight calibration validation gate."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.check_calibration_validation_gate import evaluate_validation_gate


def _write_fake_dump(
    run_dir: Path,
    *,
    ess_scale: float,
    in_grid: bool,
) -> None:
    cp = run_dir / "checkpoints" / "step_000000010000-deadbeef"
    cp.mkdir(parents=True)
    grid_min = [0.0, 0.0]
    grid_max = [1.0, 1.0]
    cv = [0.5, 0.5] if in_grid else [5.0, 5.0]
    samples = []
    for i in range(200):
        logw = np.random.default_rng(i).normal(0.0, ess_scale)
        samples.append(
            {
                "replica_idx": i % 8,
                "mc_step": i * 50,
                "cv": cv,
                "explore_bias_kbt": 0.0,
                "log_path_weight": float(logw),
                "replica_score_scale": 1.0,
                "tempering_mode": "score_tempering",
            },
        )
    dump = {
        "samples": samples,
        "dump_grid_min": grid_min,
        "dump_grid_max": grid_max,
    }
    (cp / "all_replicas_cv_dump.json").write_text(json.dumps(dump))


def test_validation_gate_passes_with_high_ess_and_in_grid(tmp_path: Path) -> None:
    _write_fake_dump(tmp_path, ess_scale=0.05, in_grid=True)
    passed, lines = evaluate_validation_gate(
        tmp_path,
        ess_min=0.05,
        coverage_min=0.80,
    )
    assert passed
    assert any("OVERALL PASS" in line for line in lines)


def test_validation_gate_fails_on_low_coverage(tmp_path: Path) -> None:
    _write_fake_dump(tmp_path, ess_scale=0.05, in_grid=False)
    passed, lines = evaluate_validation_gate(
        tmp_path,
        ess_min=0.05,
        coverage_min=0.80,
    )
    assert not passed
    assert any("grid_coverage" in line and "FAIL" in line for line in lines)


def test_validation_gate_uses_precomputed_grid_coverage_fraction(tmp_path: Path) -> None:
    cp = tmp_path / "checkpoints" / "step_000000010000-cafebabe"
    cp.mkdir(parents=True)
    dump = {
        "samples": [
            {
                "replica_idx": 0,
                "mc_step": 50,
                "cv": [0.5, 0.5],
                "explore_bias_kbt": 0.0,
                "log_path_weight": 0.0,
                "replica_score_scale": 1.0,
                "tempering_mode": "score_tempering",
            },
        ],
        "grid_coverage_fraction": 0.95,
    }
    (cp / "all_replicas_cv_dump.json").write_text(json.dumps(dump))
    passed, lines = evaluate_validation_gate(tmp_path, ess_min=0.05, coverage_min=0.80)
    assert passed
    assert any("grid_coverage=0.9500" in line and "PASS" in line for line in lines)
