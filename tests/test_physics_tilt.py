"""Unified drift-tilt / Radon--Nikodym primitive tests."""

from __future__ import annotations

import math

import torch

import pytest

from tps_cofolding.backends.boltz.edm_sampler import noise_tempering_log_increment
from tps_cofolding.backends.boltz.reverse_sde_sampler import (
    score_tempering_log_weight_from_stats as legacy_api,
)
from tps_cofolding.physics.tilt import (
    CompositeTilt,
    OPESSteerTilt,
    RMSDTwistTilt,
    ScoreTemperingTilt,
    drift_shift_scale,
    joint_tempering_log_weight_from_stats,
    log_rn_increment,
    log_rn_increment_from_lq,
    log_rn_increment_joint,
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


def test_composite_tilt_preserves_cross_term() -> None:
    """Summing a before RN ≠ summing per-component RNs (cross term)."""
    torch.manual_seed(2)
    h = 1.0
    score = torch.ones(1, 2, 3)
    mu = torch.zeros_like(score)
    r = torch.randn_like(score)
    t1 = ScoreTemperingTilt(score_scale=0.5, schedule_c=1.0)
    # Fabricate a second tilt via OPES steer with constant grad_b
    grad_b = torch.ones_like(score) * 0.4
    t2 = OPESSteerTilt(grad_b=grad_b, lambda_t=1.0)
    comp = CompositeTilt(components=(t1, t2))

    a1 = t1.drift_shift(
        x=mu, mu_base=mu, score=score, h=h, sigma=1.0, step_index=0, n_steps=1
    )
    a2 = t2.drift_shift(
        x=mu, mu_base=mu, score=score, h=h, sigma=1.0, step_index=0, n_steps=1
    )
    w_sum = log_rn_increment(a1, r, h) + log_rn_increment(a2, r, h)
    w_comp = comp.log_weight(
        x=mu, mu_base=mu, score=score, r=r, h=h, sigma=1.0, step_index=0, n_steps=1
    )
    cross = (a1 * a2).sum(dim=(-2, -1)) / h
    # Composite = sum of components + cross term (from ||a1+a2||^2 expansion)
    assert torch.allclose(w_comp, w_sum + cross, atol=1e-5)
    assert not torch.allclose(w_comp, w_sum, atol=1e-4)


def test_rmsd_twist_drift_is_h_times_grad() -> None:
    g = torch.randn(1, 4, 3)
    tilt = RMSDTwistTilt(grad_log_y=g)
    a = tilt.drift_shift(
        x=g,
        mu_base=g,
        score=g,
        h=0.5,
        sigma=1.0,
        step_index=0,
        n_steps=10,
    )
    assert torch.allclose(a, 0.5 * g)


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


def test_joint_log_weight_matches_gaussian_density_ratio() -> None:
    torch.manual_seed(11)
    h = 0.37
    eps = torch.randn(3, 5, 3, dtype=torch.float64) * math.sqrt(h)
    d = torch.randn(3, 5, 3, dtype=torch.float64) * 0.2
    dof = float(eps[0].numel())
    for gamma, c in ((1.0, 1.3), (0.8, 1.0), (0.7, 1.2), (1.4, 0.85), (1.0, 1.0)):
        expected = _brute_force_joint_log_weight(
            eps, d, h, score_scale=gamma, noise_scale=c,
        )
        got = log_rn_increment_joint(
            eps, d, h, score_scale=gamma, noise_scale=c, dof=dof,
        )
        assert torch.allclose(got, expected, atol=1e-10, rtol=0.0)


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


def test_joint_reduces_to_noise_tempering_on_fdt_ladder() -> None:
    """``gamma = 1/c^2`` must reproduce ``noise_tempering_log_increment``."""
    torch.manual_seed(13)
    h = 0.21
    z = torch.randn(1, 6, 3, dtype=torch.float64)
    d = torch.randn(1, 6, 3, dtype=torch.float64) * 0.3
    n_real = 6
    dof = 3.0 * n_real
    for c in (1.02, 1.25, 0.8):
        gamma = 1.0 / (c * c)
        # On the FDT ladder the mean shift vanishes, so eps is pure scaled noise.
        eps = c * math.sqrt(h) * z
        expected = noise_tempering_log_increment(z, c, n_real=n_real)
        eps_quadratic = (eps * eps).sum(dim=(-2, -1)) / h
        linear = (eps * d).sum(dim=(-2, -1)) / h
        quadratic = (d * d).sum(dim=(-2, -1)) / h
        got = joint_tempering_log_weight_from_stats(
            eps_quadratic,
            linear,
            quadratic,
            torch.tensor([dof], dtype=torch.float64),
            score_scale=gamma,
            noise_scale=c,
        )
        assert got == pytest.approx(float(expected.sum().item()), abs=1e-10)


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
