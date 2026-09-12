"""Sizing arithmetic for the OF3p shoot-batch sweep."""

from __future__ import annotations

import pytest

from sweep_of3p_shoot_batch import (
    CAMPAIGN_ROUNDS,
    QOS_WALL_HOURS,
    campaign_hours,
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
