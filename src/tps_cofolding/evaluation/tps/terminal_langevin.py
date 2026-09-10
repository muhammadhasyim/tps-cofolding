"""Backward-Euler terminal kernel on the leading-CV state FES."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Protocol

import torch

from tps_cofolding.physics.bias.opes_postprocess.fes_state import (
    _leading_cv_batch,
    fes_state_point,
)

__all__ = [
    "BackwardEulerCvKernel",
    "TerminalLangevinKernel",
    "state_fes_force",
]

ForceFn = Callable[[torch.Tensor], torch.Tensor]


def _biasfactor(bias: Any) -> float:
    raw = getattr(bias, "biasfactor", 1.0)
    return float(raw)


def state_fes_force(
    bias: Any,
    cv: torch.Tensor,
    *,
    period: torch.Tensor | None = None,
) -> torch.Tensor:
    """``g_s = −(β/γ) ∇ F_state`` on leading CVs, shape ``(B, ndim)``.

    Empty kernel bank or ``γ = ∞`` yields zero (Brownian on ``s``).
    """
    grid = _leading_cv_batch(bias, cv)
    n_kernels = int(getattr(bias, "n_kernels", 0))
    gamma = _biasfactor(bias)
    if n_kernels <= 0 or not math.isfinite(gamma):
        return torch.zeros_like(grid)
    work = grid.detach().clone().requires_grad_(True)
    f_kbt = fes_state_point(bias, work, mintozero=False, period=period)
    grad = torch.autograd.grad(f_kbt.sum(), work, create_graph=False)[0]
    return (-grad / gamma).to(dtype=grid.dtype)


def _force_jacobian(g_fn: ForceFn, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(g(s), ∇g)`` with ``∇g`` shaped ``(B, d, d)``."""
    work = s.detach().clone().requires_grad_(True)
    g = g_fn(work)
    dim = int(work.shape[-1])
    if not g.requires_grad:
        zeros = torch.zeros(
            work.shape[0], dim, dim, dtype=work.dtype, device=work.device,
        )
        return g.detach(), zeros
    rows: list[torch.Tensor] = []
    for i in range(dim):
        grad_i = torch.autograd.grad(
            g[:, i].sum(),
            work,
            retain_graph=i + 1 < dim,
            create_graph=False,
            allow_unused=True,
        )[0]
        if grad_i is None:
            grad_i = torch.zeros_like(work)
        rows.append(grad_i)
    jac = torch.stack(rows, dim=1)
    return g.detach(), jac.detach()


def _period_wrap(delta: torch.Tensor, period: torch.Tensor | None) -> torch.Tensor:
    if period is None:
        return delta
    per = period.to(device=delta.device, dtype=delta.dtype).reshape(1, -1)
    return delta - per * torch.round(delta / per.clamp(min=1e-12))


def _log_q_from_arrival(
    arrival: torch.Tensor,
    start: torch.Tensor,
    g_arrival: torch.Tensor,
    jac_arrival: torch.Tensor,
    dt: float,
    *,
    period: torch.Tensor | None = None,
) -> torch.Tensor:
    dt_f = float(dt)
    mean_shift = arrival - start - dt_f * g_arrival
    mean_shift = _period_wrap(mean_shift, period)
    gauss = -(mean_shift * mean_shift).sum(dim=-1) / (4.0 * dt_f)
    eye = torch.eye(arrival.shape[-1], dtype=arrival.dtype, device=arrival.device)
    df = eye.unsqueeze(0) - dt_f * jac_arrival
    sign, logabs = torch.linalg.slogdet(df)
    finite = torch.isfinite(logabs) & (sign.abs() > 0.5)
    return torch.where(finite, gauss + logabs, torch.full_like(gauss, float("-inf")))


class TerminalLangevinKernel(Protocol):
    """Metropolizable terminal kernel on leading CVs."""

    def propose_and_log_q(
        self,
        s: torch.Tensor,
        g_fn: ForceFn,
        dt: float,
        eta: torch.Tensor,
        *,
        period: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ...

    def log_q(
        self,
        arrival: torch.Tensor,
        start: torch.Tensor,
        g_fn: ForceFn,
        dt: float,
        *,
        period: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ...


class BackwardEulerCvKernel:
    """Implicit backward Euler on ``s`` with arrival-point log-density."""

    def __init__(self, *, max_iter: int = 20, tol: float = 1e-10) -> None:
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    def propose_and_log_q(
        self,
        s: torch.Tensor,
        g_fn: ForceFn,
        dt: float,
        eta: torch.Tensor,
        *,
        period: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dt_f = float(dt)
        y = s + math.sqrt(2.0 * dt_f) * eta
        u = y.clone()
        dim = int(s.shape[-1])
        eye = torch.eye(dim, dtype=s.dtype, device=s.device).unsqueeze(0)
        converged = torch.zeros(s.shape[0], dtype=torch.bool, device=s.device)
        last_g = torch.zeros_like(s)
        last_jac = eye.expand(s.shape[0], dim, dim).clone()
        for _ in range(self.max_iter):
            g, jac = _force_jacobian(g_fn, u)
            last_g = g
            last_jac = jac
            residual = u - dt_f * g - y
            residual = _period_wrap(residual, period)
            df = eye - dt_f * jac
            try:
                delta = torch.linalg.solve(df, residual.unsqueeze(-1)).squeeze(-1)
            except RuntimeError:
                break
            u = u - delta
            converged = (delta.norm(dim=-1) < self.tol)
            if bool(converged.all()):
                break
        g, jac = _force_jacobian(g_fn, u)
        last_g, last_jac = g, jac
        log_q = _log_q_from_arrival(u, s, last_g, last_jac, dt_f, period=period)
        log_q = torch.where(converged, log_q, torch.full_like(log_q, float("-inf")))
        return u, log_q, converged

    def log_q(
        self,
        arrival: torch.Tensor,
        start: torch.Tensor,
        g_fn: ForceFn,
        dt: float,
        *,
        period: torch.Tensor | None = None,
    ) -> torch.Tensor:
        g, jac = _force_jacobian(g_fn, arrival)
        return _log_q_from_arrival(arrival, start, g, jac, float(dt), period=period)
