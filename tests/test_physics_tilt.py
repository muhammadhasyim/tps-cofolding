"""Unified drift-tilt / Radon--Nikodym primitive tests."""

from __future__ import annotations

import math

import torch

import pytest

from tps_cofolding.enhanced.tempering.path_weight import score_tempering_log_weight_from_stats as legacy_api
from tps_cofolding.enhanced.tempering.distribution import drift_shift_scale
from tps_cofolding.enhanced.tempering.path_weight import (
    joint_tempering_log_weight_from_stats,
    log_rn_increment,
    log_rn_increment_from_lq,
    score_tempering_log_weight_from_stats,
)


def test_log_rn_increment_matches_gaussian_density_ratio() -> None:
    torch.manual_seed(0)
    h = 0.25
    mu = torch.zeros(2, 3, 3)
    a = torch.randn(2, 3, 3) * 0.1
    r = torch.randn(2, 3, 3) * math.sqrt(h)
    x_next = mu + r

    # Direct Gaussian log-density ratio log K(x|mu) - log tildeK(x|mu+a)
    def _log_n(x: torch.Tensor, mean: torch.Tensor) -> torch.Tensor:
        return -0.5 * ((x - mean) ** 2).sum(dim=(-2, -1)) / h

    expected = _log_n(x_next, mu) - _log_n(x_next, mu + a)
    got = log_rn_increment(a, r, h)
    assert torch.allclose(got, expected, atol=1e-5, rtol=1e-5)


def test_score_tempering_bit_compatible_with_lq_formula() -> None:
    torch.manual_seed(1)
    linear = torch.randn(8, dtype=torch.float64)
    quadratic = torch.rand(8, dtype=torch.float64) + 0.1
    for gamma in (1.0, 0.5, 0.25, 0.0):
        via_tilt = score_tempering_log_weight_from_stats(linear, quadratic, gamma)
        via_legacy = legacy_api(linear, quadratic, gamma)
        delta = gamma - 1.0
        direct = float((-delta * linear + 0.5 * delta * delta * quadratic).sum().item())
        assert via_tilt == via_legacy
        assert abs(via_tilt - direct) < 1e-12


def test_log_rn_from_lq_matches_log_rn_increment() -> None:
    torch.manual_seed(3)
    h = 0.5
    d = torch.randn(2, 2, 3)
    r = torch.randn(2, 2, 3)
    a = 0.3 * d
    L = (r * d).sum(dim=(-2, -1)) / h
    Q = (d * d).sum(dim=(-2, -1)) / h
    via_lq = log_rn_increment_from_lq(L, Q, scale=0.3)
    via_a = log_rn_increment(a, r, h)
    assert torch.allclose(via_lq, via_a, atol=1e-5)


# --- joint (gamma, c) FDT tempering -------------------------------------


def _brute_force_joint_log_weight(
    eps: torch.Tensor,
    d: torch.Tensor,
    h: float,
    *,
    score_scale: float,
    noise_scale: float,
) -> torch.Tensor:
    """``log p_1(eps) - log p_{gamma,c}(eps)`` from explicit Gaussian densities.

    Base law ``N(0, h I)``; tempered law ``N(s d, c^2 h I)`` with
    ``s = c^2 gamma - 1``. Includes the normalisation constants so the
    ``D log c`` term is exercised.
    """
    c = float(noise_scale)
    s = float(noise_scale) ** 2 * float(score_scale) - 1.0
    dof = float(eps[0].numel())
    log_base = -0.5 * dof * math.log(2.0 * math.pi * h) - (eps * eps).sum(
        dim=(-2, -1),
    ) / (2.0 * h)
    resid = eps - s * d
    log_tempered = -0.5 * dof * math.log(2.0 * math.pi * c * c * h) - (
        resid * resid
    ).sum(dim=(-2, -1)) / (2.0 * c * c * h)
    return log_base - log_tempered


def test_drift_shift_scale_is_c_squared_gamma_minus_one() -> None:
    assert drift_shift_scale(score_scale=1.0, noise_scale=1.0) == 0.0
    assert drift_shift_scale(score_scale=0.5, noise_scale=1.0) == pytest.approx(-0.5)
    # FDT temperature ladder: gamma = 1/tau, c = sqrt(tau) leaves the drift alone.
    for tau in (1.0, 1.05, 1.5, 4.0):
        s = drift_shift_scale(score_scale=1.0 / tau, noise_scale=math.sqrt(tau))
        assert abs(s) < 1e-12


def test_joint_reduces_to_score_tempering_at_unit_noise_scale() -> None:
    """``c = 1`` must be bit-identical to the existing score-tempering weight."""
    torch.manual_seed(12)
    linear = torch.randn(8, dtype=torch.float64)
    quadratic = torch.rand(8, dtype=torch.float64) + 0.1
    eps_quadratic = torch.rand(8, dtype=torch.float64) + 1.0
    dof = torch.full((8,), 30.0, dtype=torch.float64)
    for gamma in (1.0, 0.95, 0.6, 1.3):
        legacy = score_tempering_log_weight_from_stats(linear, quadratic, gamma)
        joint = joint_tempering_log_weight_from_stats(
            eps_quadratic,
            linear,
            quadratic,
            dof,
            score_scale=gamma,
            noise_scale=1.0,
        )
        assert joint == legacy


def test_joint_is_zero_at_identity() -> None:
    stats = torch.rand(4, dtype=torch.float64) + 0.5
    dof = torch.full((4,), 12.0, dtype=torch.float64)
    got = joint_tempering_log_weight_from_stats(
        stats, stats, stats, dof, score_scale=1.0, noise_scale=1.0,
    )
    assert got == 0.0


def test_joint_ignores_drift_stats_when_shift_vanishes() -> None:
    """On an FDT rung ``s == 0``, so ``(L, Q)`` may legitimately be absent."""
    eps_quadratic = torch.tensor([9.0, 11.0], dtype=torch.float64)
    dof = torch.tensor([12.0, 12.0], dtype=torch.float64)
    c = 1.1
    gamma = 1.0 / (c * c)
    with_stats = joint_tempering_log_weight_from_stats(
        eps_quadratic,
        torch.tensor([3.0, -2.0], dtype=torch.float64),
        torch.tensor([1.0, 4.0], dtype=torch.float64),
        dof,
        score_scale=gamma,
        noise_scale=c,
    )
    without_stats = joint_tempering_log_weight_from_stats(
        eps_quadratic, None, None, dof, score_scale=gamma, noise_scale=c,
    )
    assert with_stats == without_stats


def test_joint_requires_noise_stats_when_noise_scale_differs() -> None:
    linear = torch.zeros(2, dtype=torch.float64)
    quadratic = torch.zeros(2, dtype=torch.float64)
    dof = torch.full((2,), 12.0, dtype=torch.float64)
    with pytest.raises(RuntimeError, match="step_eps_quadratic"):
        joint_tempering_log_weight_from_stats(
            None, linear, quadratic, dof, score_scale=1.0, noise_scale=1.1,
        )
    with pytest.raises(RuntimeError, match="step_noise_dof"):
        joint_tempering_log_weight_from_stats(
            torch.zeros(2, dtype=torch.float64),
            linear,
            quadratic,
            None,
            score_scale=1.0,
            noise_scale=1.1,
        )


def test_joint_requires_drift_stats_when_shift_is_nonzero() -> None:
    eps_quadratic = torch.ones(2, dtype=torch.float64)
    dof = torch.full((2,), 12.0, dtype=torch.float64)
    with pytest.raises(RuntimeError, match="score-tempering stats"):
        joint_tempering_log_weight_from_stats(
            eps_quadratic, None, None, dof, score_scale=0.8, noise_scale=1.1,
        )


def test_joint_rejects_nonpositive_noise_scale() -> None:
    stats = torch.ones(2, dtype=torch.float64)
    with pytest.raises(ValueError, match="noise_scale"):
        joint_tempering_log_weight_from_stats(
            stats, stats, stats, stats, score_scale=1.0, noise_scale=0.0,
        )
