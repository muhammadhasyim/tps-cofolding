"""Unit tests for the lightweight OneOPES benchmark mode."""

from __future__ import annotations

import pytest

from bench_oneopes_round import (
    _device_metrics_without_profiler,
    parse_args,
)


def test_no_profiler_flag_is_opt_in() -> None:
    assert parse_args([]).no_profiler is False
    assert parse_args(["--no-profiler"]).no_profiler is True


def test_structure_dump_interval_defaults_to_disabled() -> None:
    assert parse_args([]).structure_dump_interval is None
    assert parse_args(["--structure-dump-interval", "99"]).structure_dump_interval == 99


def test_reshuffle_prob_defaults_to_yaml() -> None:
    assert parse_args([]).reshuffle_prob is None
    assert parse_args(["--reshuffle-prob", "0"]).reshuffle_prob == 0.0


def test_phase_timing_supplies_device_metrics_without_profiler() -> None:
    phase_summary = {
        "shoot": {"device_ms_per_round": 80.0},
        "exchange": {"device_ms_per_round": 5.0},
        # Deposit is nested in shoot and must not be double counted.
        "deposit": {"device_ms_per_round": 10.0},
        "collect": {"device_ms_per_round": 3.0},
    }
    device_ms, busy_fraction, launch_gap_ms = _device_metrics_without_profiler(
        wall_ms_per_round=100.0,
        phase_summary=phase_summary,
    )
    assert device_ms == pytest.approx(88.0)
    assert busy_fraction == pytest.approx(0.88)
    assert launch_gap_ms == pytest.approx(12.0)
