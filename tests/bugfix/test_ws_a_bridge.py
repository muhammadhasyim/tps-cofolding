"""WS-A bug 6: rectified-flow rollout bridge variance derived from schedule."""

from __future__ import annotations

import math

import torch

from tps_cofolding.core import bridge
from tps_cofolding.core.bridge import (
    GeometricAdjointSchedule,
    LinearAdjointSchedule,
)


def test_rf_bridge_std_matches_linear_schedule():
    """For a linear schedule a_t == t, recovering sigma_max*sqrt(t(1-t))."""
    schedule = LinearAdjointSchedule(sigma=32.0)
    sigma_max = 32.0
    t = 0.3
    got = bridge._rectified_flow_bridge_std(
        schedule, t, sigma_max, terminal_diffusion_anneal=False,
    )
    expected = sigma_max * math.sqrt(t * (1.0 - t))
    assert abs(got - expected) < 1e-6


def test_rf_bridge_std_uses_schedule_interp_coeff():
    """Bug 6: for a geometric schedule a_t != t, so the bridge std must be
    derived from the schedule's bridge_interp_coeff, not from t directly."""
    schedule = GeometricAdjointSchedule(sigma_min=0.05, sigma_max=32.0)
    sigma_max = 32.0
    t = 0.5
    a_t = float(
        schedule.bridge_interp_coeff(torch.tensor([t], dtype=torch.float64)).item()
    )
    # a_t must genuinely differ from t for this schedule (otherwise no test signal).
    assert abs(a_t - t) > 1e-3

    got = bridge._rectified_flow_bridge_std(
        schedule, t, sigma_max, terminal_diffusion_anneal=False,
    )
    expected_schedule = sigma_max * math.sqrt(a_t * (1.0 - a_t))
    naive_t = sigma_max * math.sqrt(t * (1.0 - t))
    assert abs(got - expected_schedule) < 1e-6
    assert abs(got - naive_t) > 1e-3


def test_rf_bridge_std_terminal_anneal_uses_schedule():
    """Terminal anneal factor also derives from a_t (-> 0 as t -> 1)."""
    schedule = GeometricAdjointSchedule(sigma_min=0.05, sigma_max=32.0)
    sigma_max = 32.0
    t = 0.6
    a_t = float(
        schedule.bridge_interp_coeff(torch.tensor([t], dtype=torch.float64)).item()
    )
    got = bridge._rectified_flow_bridge_std(
        schedule, t, sigma_max, terminal_diffusion_anneal=True,
    )
    expected = sigma_max * math.sqrt(a_t * (1.0 - a_t)) * math.sqrt(1.0 - a_t)
    assert abs(got - expected) < 1e-6
