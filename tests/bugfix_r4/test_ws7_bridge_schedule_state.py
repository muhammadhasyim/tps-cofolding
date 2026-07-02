"""Round 4 WS7: bridge_schedule_state tensor shapes and roundtrip."""

from __future__ import annotations

import torch

from tps_cofolding.core.bridge import GeometricAdjointSchedule
from tps_cofolding.core.bridge_schedule_state import (
    bridge_state_from_sigma,
    schedule_tensors_from_sigma,
    sigma_sde_from_sigma,
)
from tps_cofolding.core.preconditioning import a_t_from_sigma_edm, sigma_edm_from_a


def test_bridge_state_from_sigma_matches_a_from_sigma() -> None:
    schedule = GeometricAdjointSchedule(sigma_min=0.05, sigma_max=32.0)
    h1 = float(schedule.h(torch.tensor([1.0], dtype=torch.float64)).item())
    sigma = torch.tensor([0.5, 1.5, 3.0], dtype=torch.float64)
    state = bridge_state_from_sigma(sigma, schedule, h1)
    expected_a = a_t_from_sigma_edm(sigma, h1)
    torch.testing.assert_close(state.a, expected_a, rtol=1e-5, atol=1e-5)
    assert state.kappa_1t().shape == sigma.shape


def test_schedule_tensors_from_sigma_broadcast_shapes() -> None:
    schedule = GeometricAdjointSchedule(sigma_min=0.05, sigma_max=32.0)
    h1 = float(schedule.h(torch.tensor([1.0], dtype=torch.float64)).item())
    sigma = torch.tensor([0.8, 2.0], dtype=torch.float32)
    sigma_sde, kappa_1t, bridge_gain = schedule_tensors_from_sigma(
        sigma,
        schedule,
        h1,
        dtype=torch.float32,
    )
    assert sigma_sde.shape == (2, 1, 1)
    assert kappa_1t.shape == (2, 1, 1)
    assert bridge_gain.shape == (2, 1, 1)
    state = bridge_state_from_sigma(sigma, schedule, h1)
    torch.testing.assert_close(
        sigma_sde.squeeze(-1).squeeze(-1),
        schedule.sigma_t(state.t),
        rtol=1e-5,
        atol=1e-5,
    )
    torch.testing.assert_close(
        sigma_sde.squeeze(-1).squeeze(-1),
        sigma_sde_from_sigma(sigma, schedule, h1),
        rtol=1e-5,
        atol=1e-5,
    )


def test_bridge_state_roundtrip_via_edm_sigma() -> None:
    schedule = GeometricAdjointSchedule(sigma_min=0.05, sigma_max=32.0)
    h1 = float(schedule.h(torch.tensor([1.0], dtype=torch.float64)).item())
    a = torch.tensor([0.25, 0.6], dtype=torch.float64)
    sigma = sigma_edm_from_a(a, h1)
    state = bridge_state_from_sigma(sigma, schedule, h1)
    torch.testing.assert_close(state.a, a, rtol=1e-5, atol=1e-5)
