"""Rolling-average GPU util gate used by the ConforNet VRAM sweep."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from monitor_gpu_saturation_gate import (
    DEFAULT_INTERVAL_SEC,
    DEFAULT_MIN_UTIL,
    DEFAULT_WINDOW_SEC,
    apply_skip_sec,
    evaluate_gate,
    parse_args,
    rolling_means,
    write_gate_artifacts,
)


def test_rolling_means_uses_a_one_minute_window() -> None:
    samples = [70.0] * 6 + [90.0] * 6
    means = rolling_means(samples, window=12)
    assert len(means) == 1
    assert means[0] == pytest.approx(80.0)


def test_gate_fails_when_any_one_minute_average_drops_below_floor() -> None:
    # 5 s samples: 12 points = 1 min. A late dip must fail the consecutive-minute rule.
    samples = [95.0] * 12 + [50.0] * 12
    passed, report = evaluate_gate(
        samples,
        min_util=75.0,
        interval_sec=5.0,
        window_sec=60.0,
    )
    assert passed is False
    assert report["min_rolling_util"] < 75.0
    assert report["failed_windows"] >= 1


def test_gate_passes_when_every_one_minute_average_stays_saturated() -> None:
    samples = [80.0, 90.0, 100.0, 85.0] * 15
    passed, report = evaluate_gate(
        samples,
        min_util=75.0,
        interval_sec=5.0,
        window_sec=60.0,
    )
    assert passed is True
    assert report["min_rolling_util"] >= 75.0
    assert report["failed_windows"] == 0


def test_short_series_still_uses_the_available_window() -> None:
    passed, report = evaluate_gate(
        [90.0, 91.0, 92.0],
        min_util=75.0,
        interval_sec=5.0,
        window_sec=60.0,
    )
    assert passed is True
    assert report["window_samples"] == 3
    assert report["min_rolling_util"] == pytest.approx(91.0)


def test_empty_series_fails() -> None:
    passed, report = evaluate_gate([], min_util=75.0)
    assert passed is False
    assert report["reason"] == "no samples"


def test_cli_defaults_match_the_ten_minute_keep_alive_floor() -> None:
    args = parse_args([])
    assert args.duration_sec == 600
    assert args.skip_sec == 0.0
    assert args.min_util == DEFAULT_MIN_UTIL
    assert args.interval_sec == DEFAULT_INTERVAL_SEC
    assert args.window_sec == DEFAULT_WINDOW_SEC
    assert args.min_util == 75.0


def test_apply_skip_sec_drops_warmup_before_gate_evaluation() -> None:
    warmup = [50.0] * 12
    steady = [100.0] * 24
    all_samples = warmup + steady
    passed_all, _ = evaluate_gate(
        all_samples,
        min_util=75.0,
        interval_sec=5.0,
        window_sec=60.0,
    )
    assert passed_all is False
    eval_samples = apply_skip_sec(all_samples, skip_sec=60.0, interval_sec=5.0)
    passed_eval, report = evaluate_gate(
        eval_samples,
        min_util=75.0,
        interval_sec=5.0,
        window_sec=60.0,
    )
    assert passed_eval is True
    assert report["min_rolling_util"] >= 75.0


def test_write_gate_artifacts_emits_json_and_csv(tmp_path: Path) -> None:
    samples = [88.0, 90.0, 92.0]
    passed, report = evaluate_gate(samples, min_util=75.0, interval_sec=5.0)
    json_path, csv_path = write_gate_artifacts(tmp_path, samples, report, passed)
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["passed"] is True
    assert csv_path.is_file()
    lines = csv_path.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0] == "sample_index,util_pct"
    assert len(lines) == 4
