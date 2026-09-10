"""Backward Euler on a quadratic CV force: Newton + analytic log q."""

from __future__ import annotations

import torch

from tps_cofolding.evaluation.tps.terminal_langevin import BackwardEulerCvKernel


def _linear_force(stiffness: float):
    k = float(stiffness)

    def g_fn(s: torch.Tensor) -> torch.Tensor:
        return -k * s

    return g_fn


def test_quadratic_newton_matches_closed_form() -> None:
    k = 2.0
    dt = 0.25
    s = torch.tensor([[0.4, -0.1], [1.0, 0.5]], dtype=torch.float64)
    eta = torch.tensor([[0.2, -0.3], [0.0, 0.1]], dtype=torch.float64)
    y = s + (2.0 * dt) ** 0.5 * eta
    expected = y / (1.0 + dt * k)
    kernel = BackwardEulerCvKernel()
    s_star, _log_q, ok = kernel.propose_and_log_q(s, _linear_force(k), dt, eta)
    assert bool(ok.all())
    torch.testing.assert_close(s_star, expected)


def test_log_q_matches_gaussian_plus_logdet() -> None:
    k = 1.5
    dt = 0.1
    s = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
    eta = torch.tensor([[0.3, -0.4]], dtype=torch.float64)
    kernel = BackwardEulerCvKernel()
    s_star, log_q, ok = kernel.propose_and_log_q(s, _linear_force(k), dt, eta)
    assert bool(ok.all())
    residual = s_star - s - dt * (-k * s_star)
    gauss = -(residual * residual).sum(dim=-1) / (4.0 * dt)
    logdet = 2.0 * torch.log(torch.tensor(1.0 + dt * k, dtype=torch.float64))
    torch.testing.assert_close(log_q, gauss + logdet)


def test_reverse_log_q_uses_jacobian_at_arrival() -> None:
    k = 1.25
    dt = 0.2
    s = torch.tensor([[0.5, 0.25]], dtype=torch.float64)
    s_star = torch.tensor([[0.1, -0.2]], dtype=torch.float64)
    kernel = BackwardEulerCvKernel()
    g_fn = _linear_force(k)
    log_rev = kernel.log_q(s, s_star, g_fn, dt)
    residual = s - s_star - dt * (-k * s)
    gauss = -(residual * residual).sum(dim=-1) / (4.0 * dt)
    logdet = 2.0 * torch.log(torch.tensor(1.0 + dt * k, dtype=torch.float64))
    torch.testing.assert_close(log_rev, gauss + logdet)


def test_zero_force_is_brownian_logdet_zero() -> None:
    dt = 0.4
    s = torch.tensor([[1.0, 2.0]], dtype=torch.float64)
    eta = torch.tensor([[-0.5, 0.25]], dtype=torch.float64)

    def g_fn(u: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(u)

    kernel = BackwardEulerCvKernel()
    s_star, log_q, ok = kernel.propose_and_log_q(s, g_fn, dt, eta)
    assert bool(ok.all())
    torch.testing.assert_close(s_star, s + (2.0 * dt) ** 0.5 * eta)
    residual = s_star - s
    gauss = -(residual * residual).sum(dim=-1) / (4.0 * dt)
    torch.testing.assert_close(log_q, gauss)


def test_batched_matches_sequential_reference() -> None:
    k = 0.8
    dt = 0.15
    s = torch.randn(4, 2, dtype=torch.float64)
    eta = torch.randn(4, 2, dtype=torch.float64)
    kernel = BackwardEulerCvKernel()
    g_fn = _linear_force(k)
    batched, log_b, ok = kernel.propose_and_log_q(s, g_fn, dt, eta)
    assert bool(ok.all())
    seq_s = []
    seq_q = []
    for i in range(4):
        si, qi, _ = kernel.propose_and_log_q(s[i : i + 1], g_fn, dt, eta[i : i + 1])
        seq_s.append(si)
        seq_q.append(qi)
    torch.testing.assert_close(batched, torch.cat(seq_s, dim=0))
    torch.testing.assert_close(log_b, torch.cat(seq_q, dim=0))
