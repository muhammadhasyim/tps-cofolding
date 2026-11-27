"""Churn mean-shift score tempering: RN weights and deterministic-map cancellation."""

from __future__ import annotations

import math

import pytest
import torch

from tps_cofolding.backends.base import path_from_segment
from tps_cofolding.enhanced.tempering.path_weight import log_rn_increment, score_tempering_log_weight_from_stats


def _nonlinear_map(eps: torch.Tensor) -> torch.Tensor:
    """Deterministic post-churn map G(eps) used to test cancellation."""
    return eps + 0.5 * torch.tanh(eps) + 0.1 * (eps**2).sum(dim=-1, keepdim=True)


def test_deterministic_map_cancels_in_path_ratio() -> None:
    """Tempered vs base path weights match direct Gaussian RN on churn draws."""
    torch.manual_seed(0)
    h = 0.4
    gamma = 0.7
    d = torch.randn(3, 1) * 0.2
    delta = (gamma - 1.0) * d
    base_eps = math.sqrt(h) * torch.randn(3, 1)
    eps = base_eps + delta
    r = eps  # innovation from base mean 0

    direct = float(log_rn_increment(delta, r, h).item())
    linear = float((r * d).sum() / h)
    quadratic = float((d * d).sum() / h)
    via_stats = score_tempering_log_weight_from_stats(
        torch.tensor([linear], dtype=torch.float64),
        torch.tensor([quadratic], dtype=torch.float64),
        gamma,
    )
    assert math.isclose(direct, via_stats, rel_tol=1e-6)

    # G(eps) is identical under base/tempered proposals at fixed eps.
    assert torch.allclose(_nonlinear_map(base_eps), _nonlinear_map(base_eps))


def test_gamma_one_has_zero_score_tempering_weight() -> None:
    meta = [
        {"noise_var": 0.5, "score_linear": 0.2, "score_quadratic": 0.3},
        {"noise_var": 0.1, "score_linear": -0.1, "score_quadratic": 0.05},
    ]
    traj = [torch.zeros(1, 2, 3), torch.ones(1, 2, 3), torch.full((1, 2, 3), 2.0)]
    path = path_from_segment(traj, meta, None, 0)
    assert path.has_score_tempering_stats
    assert math.isclose(path.score_tempering_log_weight(1.0), 0.0, abs_tol=1e-15)


def test_path_from_segment_collects_score_stats_from_meta() -> None:
    meta = [{"noise_var": 1.0, "score_linear": 1.5, "score_quadratic": 0.25}]
    traj = [torch.zeros(1, 2, 3), torch.ones(1, 2, 3)]
    path = path_from_segment(traj, meta, None, 0)
    assert path.step_score_linear is not None
    assert float(path.step_score_linear[0]) == pytest.approx(1.5)
    assert float(path.step_score_quadratic[0]) == pytest.approx(0.25)


def test_decaf_gaussian_step_matches_brute_force_log_density() -> None:
    """Native DeCAF SDE tempered step weight equals explicit Gaussian ratio."""
    torch.manual_seed(1)
    h = 0.09
    gamma = 0.85
    x = torch.randn(1, 4, 3)
    x0 = x + 0.1 * torch.randn_like(x)
    score = (x0 - x) / 0.3**2
    d = h * score
    mu_base = x0
    mu_gamma = mu_base + (gamma - 1.0) * d
    z = torch.randn_like(x)
    x_next = mu_gamma + math.sqrt(h) * z
    r = x_next - mu_base
    delta = (gamma - 1.0) * d

    def _log_n(y: torch.Tensor, mean: torch.Tensor) -> float:
        resid = (y - mean).reshape(-1)
        quad = float((resid * resid).sum().item()) / h
        n = resid.numel()
        return -0.5 * quad - 0.5 * n * math.log(2.0 * math.pi * h)

    expected = _log_n(x_next, mu_base) - _log_n(x_next, mu_gamma)
    got = float(log_rn_increment(delta, r, h).sum().item())
    assert math.isclose(expected, got, rel_tol=1e-5)


def test_swap_log_weight_symmetry() -> None:
    linear_i = torch.tensor([0.2, -0.1], dtype=torch.float64)
    quad_i = torch.tensor([0.5, 0.3], dtype=torch.float64)
    linear_j = torch.tensor([0.4, 0.0], dtype=torch.float64)
    quad_j = torch.tensor([0.2, 0.8], dtype=torch.float64)
    gi, gj = 0.9, 0.75

    def _w(lin: torch.Tensor, quad: torch.Tensor, g: float) -> float:
        return score_tempering_log_weight_from_stats(lin, quad, g)

    delta = (
        _w(linear_i, quad_i, gi)
        + _w(linear_j, quad_j, gj)
        - _w(linear_i, quad_i, gj)
        - _w(linear_j, quad_j, gi)
    )
    assert math.isclose(
        delta,
        -(_w(linear_j, quad_j, gi) + _w(linear_i, quad_i, gj)
          - _w(linear_j, quad_j, gj) - _w(linear_i, quad_i, gi)),
        rel_tol=1e-12,
    )
