"""Exact latent RN weights and steer-CV helpers for guided TPS moves.

Production stochastic-Heun guidance changes the law of the stored Brownian
increment ``dW`` while leaving the Heun map unchanged.  Consequently the
Radon--Nikodym factor is evaluated directly on latents,
``log p(dW) / q_u(dW)``, rather than by pretending the nonlinear Heun output
is an Euler Gaussian transition.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch

from tps_cofolding.backends.boltz.cv_factory import cv_names_require_differentiable_for_fkc
from tps_cofolding.evaluation.tps.fkc_steer import sync_steer_kernel_bank
from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.physics.tilt import OPESSteerTilt, log_rn_increment


def _step_variance(
    sigmas: torch.Tensor,
    step_idx: int,
    *,
    noise_scale: float,
) -> float:
    j = int(step_idx)
    if j < 0 or j + 1 >= int(sigmas.shape[0]):
        return 0.0
    q = float(sigmas[j] ** 2 - sigmas[j + 1] ** 2)
    return max(0.0, float(noise_scale) ** 2 * q)


def _steer_shift(
    *,
    coords: torch.Tensor,
    opes_bias: Any,
    cv_fn: Callable[[torch.Tensor], torch.Tensor],
    lambda_t: float,
    h_j: float,
    sigma: float,
    step_idx: int,
) -> torch.Tensor:
    """Return the OPES controller's Brownian-increment mean ``u_j``."""
    if coords.ndim not in (2, 3):
        raise ValueError(f"coords expected (N,3) or (B,N,3); got {tuple(coords.shape)}")
    sync_steer_kernel_bank(opes_bias)
    _v, grad_coords = opes_bias.evaluate_with_grad(coords, cv_fn)
    grad_b = -grad_coords / float(getattr(opes_bias, "kbt", 1.0))
    if grad_b.ndim == 2:
        grad_b = grad_b.unsqueeze(0)
        score = coords.unsqueeze(0) if coords.ndim == 2 else coords
    else:
        score = coords if coords.ndim == 3 else coords.unsqueeze(0)
    score = torch.zeros_like(score)
    tilt = OPESSteerTilt(grad_b=grad_b, lambda_t=float(lambda_t))
    shift = tilt.drift_shift(
        x=score,
        mu_base=score,
        score=score,
        h=float(h_j),
        sigma=float(sigma),
        step_index=int(step_idx),
        n_steps=1,
    )
    if coords.ndim == 2 and shift.ndim == 3 and shift.shape[0] == 1:
        return shift.squeeze(0)
    return shift


def default_steer_cv_names(bias_cv_names: Sequence[str]) -> tuple[str, ...]:
    """Leading bias CVs that can provide ``grad_x V``."""
    blocked = set(cv_names_require_differentiable_for_fkc(list(bias_cv_names)))
    return tuple(name for name in bias_cv_names if name not in blocked)


def dedicated_steer_cv_names(
    *,
    opes_steer_lambda: float,
    steer_cv_names: Sequence[str],
    bias_cv_names: Sequence[str],
) -> tuple[str, ...] | None:
    if float(opes_steer_lambda) <= 0.0:
        return None
    names = tuple(steer_cv_names) if steer_cv_names else tuple(bias_cv_names)
    if not names:
        raise ValueError("opes_steer_lambda > 0 requires at least one differentiable steer CV")
    return names


def make_steer_cv_fn(
    geom_cv_fn: Callable[[torch.Tensor], torch.Tensor],
    frozen_tail: torch.Tensor,
    *,
    target_ndim: int | None = None,
) -> Callable[[torch.Tensor], torch.Tensor]:
    def _cv(coords: torch.Tensor) -> torch.Tensor:
        geom = geom_cv_fn(coords)
        if geom.ndim == 0:
            geom = geom.reshape(1)
        geom_dim = int(geom.shape[-1])
        n_pad = 1 if target_ndim is None else int(target_ndim) - geom_dim
        if n_pad <= 0:
            return geom
        tail = frozen_tail.detach().to(device=geom.device, dtype=geom.dtype)
        if geom.ndim == 1:
            extra = tail.reshape(()).expand(n_pad)
            return torch.cat([geom, extra], dim=0)
        if tail.ndim == 0 or tail.numel() == 1:
            extra = tail.reshape(1).expand(int(geom.shape[0]), n_pad)
        else:
            extra = tail.reshape(-1, 1).expand(int(geom.shape[0]), n_pad)
        return torch.cat([geom, extra], dim=-1)

    return _cv


def validate_steer_cv_names(cv_names: Sequence[str]) -> None:
    bad = cv_names_require_differentiable_for_fkc(list(cv_names))
    if bad:
        raise ValueError(f"CV(s) not FKC-differentiable for steer: {bad}")


def opes_steer_log_rn(
    path: TPSPath,
    opes_bias: Any,
    steer_cv_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    lambda_t: float,
    shoot_index: int = 0,
    noise_scale: float = 1.0,
) -> torch.Tensor:
    """Exact suffix ``Lambda = sum log p(dW)/q_u(dW)`` on stored latents.

    ``step_eps`` is now the realised increment itself, including the guide mean
    ``u_j``.  ``u_j`` is recomputed from the prefix state and live committed
    bias, so no coordinate-space Heun transition density or Jacobian appears.
    """
    batch = int(path.trajectory.shape[1])
    zero = path.trajectory.new_zeros((batch,), dtype=torch.float64)
    if float(lambda_t) <= 0.0:
        return zero.reshape(()) if batch == 1 else zero
    if path.step_eps is None:
        raise ValueError("opes_steer_log_rn requires path.step_eps")
    k = max(0, int(shoot_index))
    total = zero.clone()
    for j in range(k, path.n_steps):
        h_j = _step_variance(path.sigmas, j, noise_scale=float(noise_scale))
        if h_j <= 1e-30:
            continue
        x_j = path.trajectory[j]
        u_j = _steer_shift(
            coords=x_j,
            opes_bias=opes_bias,
            cv_fn=steer_cv_fn,
            lambda_t=float(lambda_t),
            h_j=h_j,
            sigma=float(path.sigmas[j]),
            step_idx=j,
        )
        if u_j.ndim == 2:
            u_j = u_j.unsqueeze(0)
        dW_j = path.step_eps[j]
        total = total + log_rn_increment(u_j, dW_j, h_j).to(dtype=torch.float64)
    return total.reshape(()) if batch == 1 else total
