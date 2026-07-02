"""Workstream B bug 1: HarmonicUmbrellaBias acceptance factor returns torch.Tensor."""

from __future__ import annotations

import torch

from tps_cofolding.physics.bias.umbrella import HarmonicUmbrellaBias


def test_compute_acceptance_factor_returns_zero_dim_tensor() -> None:
    bias = HarmonicUmbrellaBias(center=0.0, kappa=10.0, kbt=2.5)
    factor = bias.compute_acceptance_factor(0.0, 0.5)
    assert isinstance(factor, torch.Tensor)
    assert factor.ndim == 0
    assert float(factor.item()) > 0.0


def test_compute_acceptance_factor_log_matches_loop_usage() -> None:
    """loop.py calls opes_factor.log().reshape(()).item() — must not crash."""
    bias = HarmonicUmbrellaBias(center=1.0, kappa=50.0, kbt=2.494)
    factor = bias.compute_acceptance_factor(1.0, 1.2)
    log_ratio = float(factor.log().reshape(()).item())
    assert log_ratio <= 0.0
