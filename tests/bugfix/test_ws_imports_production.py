"""Ensure core production modules import without test stubs."""

from __future__ import annotations

import importlib


def test_core_controller_imports_without_stubs() -> None:
    mod = importlib.import_module("tps_cofolding.core.controller")
    assert hasattr(mod, "BoltzAdjointController")


def test_core_edm_sampler_imports_without_stubs() -> None:
    mod = importlib.import_module("tps_cofolding.core.inference.edm_sampler")
    assert hasattr(mod, "stochastic_heun_sigma_step")


def test_bridge_schedule_state_roundtrip() -> None:
    import torch

    from tps_cofolding.core.bridge import GeometricAdjointSchedule
    from tps_cofolding.core.bridge_schedule_state import (
        a_from_sigma,
        bridge_state_from_sigma,
    )
    from tps_cofolding.core.preconditioning import sigma_edm_from_a

    schedule = GeometricAdjointSchedule(sigma_min=0.05, sigma_max=32.0)
    h1 = float(schedule.h(torch.tensor([1.0], dtype=torch.float64)).item())
    a = torch.tensor([0.3, 0.7], dtype=torch.float64)
    sigma = sigma_edm_from_a(a, h1)
    state = bridge_state_from_sigma(sigma, schedule, h1)
    torch.testing.assert_close(state.a, a_from_sigma(sigma, h1), rtol=1e-5, atol=1e-5)
    assert state.kappa_1t().shape == a.shape
