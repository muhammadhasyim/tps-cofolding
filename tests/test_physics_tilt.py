"""Unified drift-tilt / Radon--Nikodym primitive tests."""

from __future__ import annotations

import math

import torch

from tps_cofolding.backends.boltz.reverse_sde_sampler import (
    score_tempering_log_weight_from_stats as legacy_api,
)
from tps_cofolding.physics.tilt import (
    CompositeTilt,
    OPESSteerTilt,
    RMSDTwistTilt,
    ScoreTemperingTilt,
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
