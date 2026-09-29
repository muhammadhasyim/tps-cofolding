"""Sizing arithmetic for the OF3p shoot-batch sweep."""

from __future__ import annotations

import pytest

from sweep_of3p_shoot_batch import (
    CAMPAIGN_ROUNDS,
    QOS_WALL_HOURS,
    _benchmark_environment,
    _benchmark_command,
    _summary_row,
    _temporary_environment,
    campaign_hours,
    main,
    parse_args,
    recommend,
)


def _row(batch: int, wall_ms: float, **extra: object) -> dict:
    row = {
        "shoot_batch": batch,
        "wall_ms_per_round": wall_ms,
        "device_ms_per_round": wall_ms * 0.9,
        "gpu_busy_fraction": 0.9,
        "peak_alloc_gib": 4.0,
        "peak_reserved_gib": 5.0,
        "kernels_per_round": 1000.0,
    }
    row.update(extra)
    return row


def test_campaign_hours_converts_ms_per_round_to_wall_clock() -> None:
    # 1000 ms/round over 10,000 rounds is 10,000 s, i.e. 2.7778 h.
    assert campaign_hours(1000.0, rounds=10_000) == pytest.approx(10_000 / 3600.0)
    # One hour is 3.6e6 ms, so a single round costing that much takes an hour.
    assert campaign_hours(3.6e6, rounds=1) == pytest.approx(1.0)


def test_the_default_round_budget_is_the_campaign_budget() -> None:
    assert CAMPAIGN_ROUNDS == 10_000
    assert campaign_hours(1.0) == pytest.approx(campaign_hours(1.0, CAMPAIGN_ROUNDS))


def test_a_cell_slower_than_the_qos_wall_is_visible_as_such() -> None:
    """Resubmission is supported, but it should not be a surprise at launch."""
    per_round_ms = QOS_WALL_HOURS * 3600.0 * 1000.0 / CAMPAIGN_ROUNDS
    assert campaign_hours(per_round_ms) == pytest.approx(QOS_WALL_HOURS)
    assert campaign_hours(per_round_ms * 2) > QOS_WALL_HOURS


def test_the_fastest_surviving_batch_is_recommended() -> None:
    rows = [_row(8, 900.0), _row(32, 400.0), _row(148, 500.0)]
    assert recommend(rows)["shoot_batch"] == 32


def test_largest_saturated_batch_wins_when_wall_does_not_regress() -> None:
    """Saturation prefers the biggest batch that stays within 5% of the fastest."""
    rows = [_row(32, 400.0), _row(74, 410.0), _row(148, 418.0)]
    assert recommend(rows)["shoot_batch"] == 148


def test_wall_regression_caps_the_recommended_batch() -> None:
    rows = [_row(32, 400.0), _row(74, 410.0), _row(148, 500.0)]
    assert recommend(rows)["shoot_batch"] == 74


def test_unsaturated_fast_batch_loses_to_saturated_larger_batch() -> None:
    rows = [
        _row(8, 200.0, gpu_busy_fraction=0.40),
        _row(148, 500.0, gpu_busy_fraction=0.95),
    ]
    assert recommend(rows)["shoot_batch"] == 148


def test_when_nothing_is_saturated_highest_busy_then_largest_non_regressing() -> None:
    rows = [
        _row(32, 300.0, gpu_busy_fraction=0.70),
        _row(74, 308.0, gpu_busy_fraction=0.70),
        _row(148, 600.0, gpu_busy_fraction=0.60),
    ]
    assert recommend(rows)["shoot_batch"] == 74


def test_an_oom_brackets_the_range_instead_of_ending_the_sweep() -> None:
    """A size that does not fit is a measurement, not a crash."""
    rows = [
        _row(32, 400.0),
        {"shoot_batch": 148, "error": "out of memory", "returncode": 1, "tail": []},
    ]
    assert recommend(rows)["shoot_batch"] == 32


def test_no_recommendation_when_nothing_ran() -> None:
    rows = [{"shoot_batch": 148, "error": "out of memory", "returncode": 1, "tail": []}]
    assert recommend(rows) is None
    assert recommend([]) is None


def test_sizing_defaults_are_short_and_profiler_free() -> None:
    args = parse_args([])
    assert args.rounds == 2
    assert args.warmup == 1
    command = _benchmark_command(args, batch=8, out_dir=args.report_dir / "b8")
    assert "--no-profiler" in command
    assert "--collect-replica0-interval" in command
    collect_idx = command.index("--collect-replica0-interval")
    assert command[collect_idx + 1] == "10"
    dump_idx = command.index("--structure-dump-interval")
    assert command[dump_idx + 1] == "4"


def test_full_confirmation_budget_is_explicit() -> None:
    args = parse_args([])
    assert args.confirm_rounds == 5
    assert args.confirm_warmup == 3


def test_in_process_sweep_is_opt_in() -> None:
    assert parse_args([]).in_process is False
    assert parse_args(["--in-process"]).in_process is True


def test_temporary_environment_restores_previous_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TPS_CROSS_REPLICA_SHOOT_BATCH", "old")
    with _temporary_environment(
        {"TPS_CROSS_REPLICA_SHOOT_BATCH": "148", "TPS_OF3P_REUSE_TRUNK": "1"},
    ):
        import os

        assert os.environ["TPS_CROSS_REPLICA_SHOOT_BATCH"] == "148"
        assert os.environ["TPS_OF3P_REUSE_TRUNK"] == "1"
    assert os.environ["TPS_CROSS_REPLICA_SHOOT_BATCH"] == "old"
    assert "TPS_OF3P_REUSE_TRUNK" not in os.environ


@pytest.mark.parametrize(
    ("mode", "compile_flag", "compile_pad"),
    [("eager", "0", ""), ("compiled", "1", "148"), ("campaign", "", "148")],
)
def test_candidate_uses_one_static_batch_shape(
    mode: str,
    compile_flag: str,
    compile_pad: str,
) -> None:
    args = parse_args(["--compile-mode", mode])
    env = _benchmark_environment(args, batch=148)
    assert env["TPS_CROSS_REPLICA_SHOOT_BATCH"] == "148"
    assert env["TPS_COMPILE_BATCH_PAD"] == compile_pad
    assert env["TPS_COMPILE_BATCH_BUCKETS"] == "4"
    assert env["TPS_OF3P_COMPILE"] == compile_flag


def test_summary_row_reports_launch_gap(tmp_path) -> None:
    summary = tmp_path / "summary.json"
    summary.write_text(
        """{
          "wall_ms_per_round": 100.0,
          "device_ms_per_round": 80.0,
          "gpu_busy_fraction": 0.8,
          "launch_gap_ms_per_round": 20.0,
          "peak_alloc_gib": 4.0,
          "peak_reserved_gib": 5.0,
          "kernels_per_round": 10.0
        }
        """,
        encoding="utf-8",
    )
    row = _summary_row(148, summary)
    assert row["launch_gap_ms_per_round"] == 20.0
    assert row["gpu_busy_fraction"] == 0.8


def test_in_process_oom_retries_in_subprocess(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """A CUDA OOM in the shared process must not end the sweep."""
    import sweep_of3p_shoot_batch as sweep

    calls: list[str] = []

    def fake_in_process(args, batch, **kwargs):
        del args, kwargs
        calls.append(f"in:{batch}")
        return {
            "shoot_batch": batch,
            "error": "out of memory",
            "returncode": 1,
            "tail": [],
        }

    def fake_subprocess(args, batch, **kwargs):
        del args, kwargs
        calls.append(f"sub:{batch}")
        return _row(batch, 400.0)

    monkeypatch.setattr(sweep, "run_one_in_process", fake_in_process)
    monkeypatch.setattr(sweep, "run_one", fake_subprocess)
    yaml_path = tmp_path / "cell.yaml"
    yaml_path.write_text("system: {}\n", encoding="utf-8")
    rc = main([
        "sweep",
        "--in-process",
        "--no-confirm-best",
        "--batches", "8",
        "--report-dir", str(tmp_path / "report"),
        "--yaml", str(yaml_path),
    ])
    assert rc == 0
    assert calls == ["in:8", "sub:8"]
