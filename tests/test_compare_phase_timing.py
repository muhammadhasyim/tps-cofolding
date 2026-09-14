"""Regression check for compare_phase_timing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from compare_phase_timing import (
    compare_runs,
    cpu_overhead_fraction,
    load_rounds,
    phase_wall_ms,
)


def _round(shoot_ms: float, collect_ms: float = 10.0) -> dict:
    return {
        "phases": {
            "shoot": {"wall_ms": shoot_ms, "device_ms": shoot_ms * 0.9},
            "collect": {"wall_ms": collect_ms, "device_ms": 1.0},
        },
        "wall_s": shoot_ms / 1000.0,
    }


def test_phase_wall_reads_nested_ms() -> None:
    vals = phase_wall_ms([_round(100.0), _round(200.0)], "shoot")
    assert vals == [100.0, 200.0]


def test_compare_flags_a_ten_percent_regression() -> None:
    baseline = [_round(100.0), _round(100.0)]
    candidate = [_round(120.0), _round(120.0)]
    report = compare_runs(baseline, candidate, threshold=0.10)
    assert report["regressed"] is True
    assert report["relative"] == pytest.approx(0.20)


def test_compare_accepts_an_improvement() -> None:
    baseline = [_round(100.0)]
    candidate = [_round(80.0)]
    report = compare_runs(baseline, candidate, threshold=0.10)
    assert report["regressed"] is False
    assert report["relative"] == pytest.approx(-0.20)


def test_cpu_overhead_fraction_is_collect_plus_checkpoint() -> None:
    rounds = [_round(100.0, collect_ms=3.0)]
    rounds[0]["phases"]["checkpoint"] = {"wall_ms": 1.0}
    assert cpu_overhead_fraction(rounds) == pytest.approx(0.04)


def test_load_rounds_reads_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "phase_timing.jsonl"
    path.write_text(
        json.dumps(_round(50.0)) + "\n" + json.dumps(_round(70.0)) + "\n",
        encoding="utf-8",
    )
    rows = load_rounds(path)
    assert len(rows) == 2
    assert phase_wall_ms(rows, "shoot") == [50.0, 70.0]
