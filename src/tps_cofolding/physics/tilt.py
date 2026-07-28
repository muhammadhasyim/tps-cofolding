"""Unified Level-C drift-tilt / Radon--Nikodym primitives.

Every Level-C perturbation (score tempering, FKC/OPES steering, ConforMix
twist) is a drift shift ``a_j`` on a shared Gaussian reverse-SDE kernel:

    K_j = N(mu_j, h_j I),   tilde K_j = N(mu_j + a_j, h_j I)

    Delta log w_j = log(dK_j / d tilde K_j)(x_{j+1})
                  = -(a_j · r_j) / h_j + ||a_j||^2 / (2 h_j)

with residual ``r_j = x_{j+1} - mu_j``.

Composition rule: for ``a_j = sum_m a_j^{(m)}`` evaluate the formula on the
*sum*. Adding per-component weights silently drops the cross term
``a_j^{(1)} · a_j^{(2)} / h_j``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch

__all__ = [
    "CompositeTilt",
    "DriftTilt",
    "OPESSteerTilt",
    "RMSDTwistTilt",
    "ScoreTemperingTilt",
    "log_rn_increment",
    "log_rn_increment_from_lq",
    "score_tempering_log_weight_from_stats",
]


def log_rn_increment(
    a: torch.Tensor,
    r: torch.Tensor,
    h: float | torch.Tensor,
) -> torch.Tensor:
    """Per-particle ``log(dK / d tilde K)`` for drift shift ``a``.

    Parameters
    ----------
    a :
        Drift shift ``(B, N, 3)`` (or broadcastable to ``r``).
    r :
        Residual ``x_{j+1} - mu_j``, shape ``(B, N, 3)``.
    h :
        Step variance ``h_j > 0`` (scalar or broadcastable).

    Returns
    -------
    Tensor
        Shape ``(B,)`` log Radon--Nikodym increment.
    """
    h_t = torch.as_tensor(h, dtype=r.dtype, device=r.device)
    h_safe = torch.clamp(h_t, min=1e-12)
    linear = (a * r).sum(dim=(-2, -1)) / h_safe
    quadratic = (a * a).sum(dim=(-2, -1)) / h_safe
    return -linear + 0.5 * quadratic


def log_rn_increment_from_lq(
    linear: torch.Tensor,
    quadratic: torch.Tensor,
    *,
    scale: float = 1.0,
) -> torch.Tensor:
    """Evaluate RN increment from stored ``(L, Q)`` stats with scale ``s``.

    When ``a = s * d`` and ``L = (r·d)/h``, ``Q = (d·d)/h``:

        Delta log w = -s L + 0.5 s^2 Q
    """
    s = float(scale)
    return -s * linear + 0.5 * s * s * quadratic


def score_tempering_log_weight_from_stats(
    linear: torch.Tensor | None,
    quadratic: torch.Tensor | None,
    score_scale: float,
) -> float:
    """``log W_gamma = sum_k [-(gamma-1)L_k + 0.5(gamma-1)^2 Q_k]``.

    Thin wrapper around :func:`log_rn_increment_from_lq` for bit-compatible
    score-tempering path weights (``a_j = (gamma-1) d_j``).
    """
    delta = float(score_scale) - 1.0
    if abs(delta) < 1e-15:
        return 0.0
    if linear is None or quadratic is None:
        raise RuntimeError(
            f"score-tempering stats required for score_scale={score_scale}; got None",
        )
    value = log_rn_increment_from_lq(linear, quadratic, scale=delta)
    return float(value.sum().detach().cpu().item())


@runtime_checkable
class DriftTilt(Protocol):
    """Protocol for a Level-C drift shift provider."""

    name: str

    def drift_shift(
        self,
        *,
        x: torch.Tensor,
        mu_base: torch.Tensor,
        score: torch.Tensor,
        h: float,
        sigma: float,
        step_index: int,
        n_steps: int,
    ) -> torch.Tensor:
        """Return drift shift ``a`` with shape matching ``x`` / ``mu_base``."""
        ...


@dataclass(frozen=True)
class ScoreTemperingTilt:
    """Score tempering: ``a = (gamma - 1) * c(sigma) * h * score``."""

    score_scale: float
    schedule_c: float = 1.0
    name: str = "score_tempering"

    def drift_shift(
        self,
        *,
        x: torch.Tensor,
        mu_base: torch.Tensor,
        score: torch.Tensor,
        h: float,
        sigma: float,
        step_index: int,
        n_steps: int,
    ) -> torch.Tensor:
        del x, mu_base, sigma, step_index, n_steps
        delta = float(self.score_scale) - 1.0
        if abs(delta) < 1e-15:
            return torch.zeros_like(score)
        d = float(self.schedule_c) * float(h) * score
        return delta * d


@dataclass(frozen=True)
class OPESSteerTilt:
    """FKC/OPES steering: ``a = 0.5 * h * lambda * grad_b`` with ``b = -V/kBT``."""

    grad_b: torch.Tensor
    lambda_t: float = 1.0
    name: str = "opes_steer"

    def drift_shift(
        self,
        *,
        x: torch.Tensor,
        mu_base: torch.Tensor,
        score: torch.Tensor,
        h: float,
        sigma: float,
        step_index: int,
        n_steps: int,
    ) -> torch.Tensor:
        del x, mu_base, sigma, step_index, n_steps
        return (
            0.5
            * float(h)
            * float(self.lambda_t)
            * self.grad_b.to(dtype=score.dtype, device=score.device)
        )


@dataclass
class RMSDTwistTilt:
    """ConforMix-style RMSD twist: ``a = h * grad_{x} log y(x0_hat)``.

    ``grad_log_y`` is the already-backpropagated Jacobian-vector product
    ``(J_{x} x0_hat)^T grad_{x0} log y`` evaluated at the current noisy state.
    """

    grad_log_y: torch.Tensor
    name: str = "rmsd_twist"

    def drift_shift(
        self,
        *,
        x: torch.Tensor,
        mu_base: torch.Tensor,
        score: torch.Tensor,
        h: float,
        sigma: float,
        step_index: int,
        n_steps: int,
    ) -> torch.Tensor:
        del x, mu_base, score, sigma, step_index, n_steps
        return float(h) * self.grad_log_y


@dataclass(frozen=True)
class CompositeTilt:
    """Sum component drifts before evaluating the RN weight (preserves cross terms)."""

    components: tuple[DriftTilt, ...]
    name: str = "composite"

    def drift_shift(
        self,
        *,
        x: torch.Tensor,
        mu_base: torch.Tensor,
        score: torch.Tensor,
        h: float,
        sigma: float,
        step_index: int,
        n_steps: int,
    ) -> torch.Tensor:
        if not self.components:
            return torch.zeros_like(score)
        total = None
        for comp in self.components:
            a = comp.drift_shift(
                x=x,
                mu_base=mu_base,
                score=score,
                h=h,
                sigma=sigma,
                step_index=step_index,
                n_steps=n_steps,
            )
            total = a if total is None else total + a
        assert total is not None
        return total

    def log_weight(
        self,
        *,
        x: torch.Tensor,
        mu_base: torch.Tensor,
        score: torch.Tensor,
        r: torch.Tensor,
        h: float,
        sigma: float,
        step_index: int,
        n_steps: int,
    ) -> torch.Tensor:
        """RN increment for the *summed* drift (not sum of component weights)."""
        a = self.drift_shift(
            x=x,
            mu_base=mu_base,
            score=score,
            h=h,
            sigma=sigma,
            step_index=step_index,
            n_steps=n_steps,
        )
        return log_rn_increment(a, r, h)
