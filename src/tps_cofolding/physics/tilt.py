"""Unified Level-C drift-tilt / Radon--Nikodym primitives.

Every Level-C perturbation (score tempering, FKC/OPES steering, ConforMix
twist) is a drift shift ``a_j`` on a shared Gaussian reverse-SDE kernel:

    K_j = N(mu_j, h_j I),   tilde K_j = N(mu_j + a_j, c^2 h_j I)

At fixed variance (``c = 1``) the log Radon--Nikodym increment is

    Delta log w_j = log(dK_j / d tilde K_j)(x_{j+1})
                  = -(a_j · r_j) / h_j + ||a_j||^2 / (2 h_j)

with residual ``r_j = x_{j+1} - mu_j``.

Composition rule: for ``a_j = sum_m a_j^{(m)}`` evaluate the formula on the
*sum*. Adding per-component weights silently drops the cross term
``a_j^{(1)} · a_j^{(2)} / h_j``.

Joint (gamma, c) tempering
--------------------------
The fluctuation--dissipation-consistent family scales the diffusion by ``c^2``
and the target exponent by ``gamma`` together, which fixes the drift multiplier
at ``c^2 gamma``. Relative to the base kernel that is a mean shift of
``s d_j`` with

    s = c^2 gamma - 1

so the tempered noise draw is ``eta_j ~ N(s d_j, c^2 h_j I)``. Its exact log
Radon--Nikodym increment against the base ``N(0, h_j I)`` is

    log W_j = D_j log c
            + ||eta_j - s d_j||^2 / (2 c^2 h_j)
            - ||eta_j||^2 / (2 h_j)

which expands, in terms of statistics of the *realised* ``eta_j``, into

    log W_j = D_j log c
            + 0.5 (c^-2 - 1) E_j
            - (s / c^2) L_j
            + (s^2 / (2 c^2)) Q_j

    E_j = ||eta_j||^2 / h_j
    L_j = (eta_j · d_j) / h_j
    Q_j = (d_j · d_j) / h_j
    D_j = degrees of freedom (3 * n_real)

Because ``E_j, L_j, Q_j, D_j`` depend only on the frozen ``(eta_j, d_j, h_j)``
a stored path is rescorable at *any* ``(gamma, c)``, which is what makes
cross-``c`` replica exchange well defined. Two special cases recover the older
primitives exactly:

* ``c = 1``           -> ``-(gamma-1) L_j + 0.5 (gamma-1)^2 Q_j`` (score tempering)
* ``gamma = 1 / c^2`` -> ``D_j log c + 0.5 (1 - c^2) ||Z_j||^2`` (pure temperature
  tempering, i.e. ``T -> tau T`` with ``tau = c^2``; the drift is unchanged)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
import torch

__all__ = [
    "CompositeTilt",
    "DriftTilt",
    "OPESSteerTilt",
    "PathStatSums",
    "RMSDTwistTilt",
    "ScoreTemperingTilt",
    "as_scale_tensor",
    "drift_shift_scale",
    "joint_tempering_log_weight_from_stats",
    "joint_tempering_log_weight_from_sum_tensors",
    "joint_tempering_log_weight_from_sums",
    "joint_tempering_log_weight_from_sums_batch",
    "log_rn_increment",
    "log_rn_increment_from_lq",
    "log_rn_increment_joint",
    "score_tempering_log_weight_from_stats",
]

Scale = float | torch.Tensor


def as_scale_tensor(
    value: Scale,
    *,
    batch: int,
    like: torch.Tensor,
) -> torch.Tensor:
    """Broadcast a scalar or ``(B,)`` scale onto ``like``'s batch and dtype."""
    if isinstance(value, torch.Tensor):
        t = value.to(device=like.device, dtype=like.dtype).reshape(-1)
        if t.numel() == 1:
            return t.expand(int(batch))
        if int(t.numel()) != int(batch):
            raise ValueError(
                f"scale tensor has {int(t.numel())} entries; expected 1 or {int(batch)}",
            )
        return t
    return torch.full((int(batch),), float(value), device=like.device, dtype=like.dtype)

# Below this, a scale is treated as exactly unity / a shift as exactly zero so
# the tempered branches stay bit-identical to the untempered ones.
_SCALE_TOL = 1e-15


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


def drift_shift_scale(
    *,
    score_scale: Scale,
    noise_scale: Scale,
) -> float | torch.Tensor:
    """Drift-shift multiplier ``s = c^2 gamma - 1`` of the joint family.

    Parameters
    ----------
    score_scale :
        Target exponent ``gamma`` (``p -> p^gamma``); dimensionless.
        A ``(B,)`` tensor yields a ``(B,)`` shift.
    noise_scale :
        Noise standard-deviation multiplier ``c`` (diffusion scales as
        ``c^2``); dimensionless and strictly positive.

    Returns
    -------
    float or Tensor
        ``s`` such that the tempered mean shift is ``s * d_j``. Zero on the
        fluctuation--dissipation ladder ``gamma = 1 / c^2``, and ``gamma - 1``
        at fixed variance ``c = 1``.
    """
    if isinstance(score_scale, torch.Tensor) or isinstance(noise_scale, torch.Tensor):
        ref = score_scale if isinstance(score_scale, torch.Tensor) else noise_scale
        assert isinstance(ref, torch.Tensor)
        batch = int(ref.reshape(-1).numel()) if ref.numel() > 1 else 1
        if isinstance(score_scale, torch.Tensor) and int(score_scale.reshape(-1).numel()) > 1:
            batch = int(score_scale.reshape(-1).numel())
        if isinstance(noise_scale, torch.Tensor) and int(noise_scale.reshape(-1).numel()) > 1:
            batch = int(noise_scale.reshape(-1).numel())
        gamma = as_scale_tensor(score_scale, batch=batch, like=ref)
        c = as_scale_tensor(noise_scale, batch=batch, like=ref)
        return c * c * gamma - 1.0
    c = float(noise_scale)
    return c * c * float(score_scale) - 1.0


def _joint_log_weight_terms(
    eps_quadratic: torch.Tensor,
    linear: torch.Tensor,
    quadratic: torch.Tensor,
    dof: torch.Tensor,
    *,
    shift: float,
    noise_scale: float,
) -> torch.Tensor:
    """Evaluate the joint increment from already-reduced per-step statistics."""
    c = float(noise_scale)
    inv_c2 = 1.0 / (c * c)
    s = float(shift)
    return (
        dof * math.log(c)
        + 0.5 * (inv_c2 - 1.0) * eps_quadratic
        - (s * inv_c2) * linear
        + (0.5 * s * s * inv_c2) * quadratic
    )


def log_rn_increment_joint(
    eps: torch.Tensor,
    d: torch.Tensor,
    h: float | torch.Tensor,
    *,
    score_scale: float,
    noise_scale: float,
    dof: float | torch.Tensor,
) -> torch.Tensor:
    """Per-particle ``log(dp_1 / dp_{gamma,c})(eps)`` for the joint family.

    Base law ``N(0, h I)``, tempered law ``N(s d, c^2 h I)`` with
    ``s = c^2 gamma - 1``. This evaluates the increment directly from the
    tensors and is the reference implementation for
    :func:`joint_tempering_log_weight_from_stats`.

    Parameters
    ----------
    eps :
        Realised noise draw ``(B, N, 3)``, already masked to real atoms.
    d :
        Drift-tilt direction ``d_j = c(sigma) h_j score_j``, same shape.
    h :
        Base step variance ``h_j > 0``.
    score_scale, noise_scale :
        ``gamma`` and ``c``; see :func:`drift_shift_scale`.
    dof :
        Degrees of freedom ``D_j`` (``3 * n_real``), scalar or ``(B,)``.

    Returns
    -------
    Tensor
        Shape ``(B,)`` log Radon--Nikodym increment.
    """
    h_t = torch.as_tensor(h, dtype=eps.dtype, device=eps.device)
    h_safe = torch.clamp(h_t, min=1e-12)
    eps_quadratic = (eps * eps).sum(dim=(-2, -1)) / h_safe
    linear = (eps * d).sum(dim=(-2, -1)) / h_safe
    quadratic = (d * d).sum(dim=(-2, -1)) / h_safe
    dof_t = torch.as_tensor(dof, dtype=eps.dtype, device=eps.device)
    return _joint_log_weight_terms(
        eps_quadratic,
        linear,
        quadratic,
        dof_t,
        shift=drift_shift_scale(score_scale=score_scale, noise_scale=noise_scale),
        noise_scale=noise_scale,
    )


def joint_tempering_log_weight_from_stats(
    eps_quadratic: torch.Tensor | None,
    linear: torch.Tensor | None,
    quadratic: torch.Tensor | None,
    dof: torch.Tensor | None,
    *,
    score_scale: float = 1.0,
    noise_scale: float = 1.0,
) -> float:
    """``log W(gamma, c) = sum_j log(dp_1 / dp_{gamma,c})(eta_j)`` from stats.

    Sums the per-step increment over a whole path. ``c = 1`` delegates to
    :func:`score_tempering_log_weight_from_stats` so score-tempering ladders
    keep bit-identical weights and their ``None``-stats fast path at
    ``gamma == 1``.

    Parameters
    ----------
    eps_quadratic :
        Per-step ``E_j = ||eta_j||^2 / h_j``. Required unless ``c == 1``.
    linear, quadratic :
        Per-step ``L_j`` and ``Q_j``. Required unless the drift shift
        ``s = c^2 gamma - 1`` vanishes, which it does on the whole
        fluctuation--dissipation ladder.
    dof :
        Per-step ``D_j = 3 n_real``. Required unless ``c == 1``.
    score_scale, noise_scale :
        ``gamma`` and ``c``; see :func:`drift_shift_scale`.
    """
    c = float(noise_scale)
    if abs(c - 1.0) < _SCALE_TOL:
        return score_tempering_log_weight_from_stats(linear, quadratic, score_scale)
    if not math.isfinite(c) or c <= 0.0:
        raise ValueError(f"noise_scale must be finite and positive; got {noise_scale}")
    if eps_quadratic is None:
        raise RuntimeError(
            f"joint tempering at noise_scale={c} requires per-step "
            "step_eps_quadratic; got None (path predates joint tempering stats)",
        )
    if dof is None:
        raise RuntimeError(
            f"joint tempering at noise_scale={c} requires per-step "
            "step_noise_dof; got None (path predates joint tempering stats)",
        )
    shift = drift_shift_scale(score_scale=score_scale, noise_scale=noise_scale)
    if abs(shift) < _SCALE_TOL:
        # Pure temperature tempering: the drift is unchanged, so (L, Q) drop out
        # of the weight and need not have been recorded.
        linear = torch.zeros_like(eps_quadratic)
        quadratic = torch.zeros_like(eps_quadratic)
    elif linear is None or quadratic is None:
        raise RuntimeError(
            "score-tempering stats required for drift shift "
            f"s={shift} (score_scale={score_scale}, noise_scale={c}); got None",
        )
    value = _joint_log_weight_terms(
        eps_quadratic,
        linear,
        quadratic,
        dof,
        shift=shift,
        noise_scale=c,
    )
    return float(value.sum().detach().cpu().item())


@dataclass(frozen=True)
class PathStatSums:
    """Path-summed joint-tempering statistics ``(E, L, Q, D)``.

    Attributes
    ----------
    eps_quadratic :
        ``E = sum_j ||eta_j||^2 / h_j``; dimensionless.
    linear :
        ``L = sum_j (eta_j . d_j) / h_j``; dimensionless.
    quadratic :
        ``Q = sum_j (d_j . d_j) / h_j``; dimensionless and non-negative.
    noise_dof :
        ``D = sum_j 3 n_real``; total stochastic degrees of freedom on the path.

    Notes
    -----
    These four numbers are *sufficient* to rescore a path at any joint
    tempering pair, because the per-step increment is linear in each of them.
    A sampler therefore need not retain per-step arrays to support later
    multi-state reweighting; see
    :func:`joint_tempering_log_weight_from_sums`.
    """

    eps_quadratic: float
    linear: float
    quadratic: float
    noise_dof: float


def joint_tempering_log_weight_from_sums(
    sums: PathStatSums,
    *,
    score_scale: float = 1.0,
    noise_scale: float = 1.0,
) -> float:
    """``log W(gamma, c)`` from path sums rather than per-step arrays.

    Equal to :func:`joint_tempering_log_weight_from_stats` on the same path to
    floating-point round-off, since summation over steps commutes with a
    per-step increment that is linear in ``(E, L, Q, D)``.

    Parameters
    ----------
    sums :
        Path-summed statistics; see :class:`PathStatSums`.
    score_scale, noise_scale :
        ``gamma`` and ``c``; see :func:`drift_shift_scale`.

    Returns
    -------
    float
        ``log(dP_1 / dP_{gamma,c})`` for the whole path, in nats.
    """
    one = torch.tensor([1.0], dtype=torch.float64)
    return joint_tempering_log_weight_from_stats(
        one * float(sums.eps_quadratic),
        one * float(sums.linear),
        one * float(sums.quadratic),
        one * float(sums.noise_dof),
        score_scale=score_scale,
        noise_scale=noise_scale,
    )


def joint_tempering_log_weight_from_sums_batch(
    eps_quadratic: np.ndarray,
    linear: np.ndarray,
    quadratic: np.ndarray,
    noise_dof: np.ndarray,
    *,
    score_scale: float = 1.0,
    noise_scale: float = 1.0,
) -> np.ndarray:
    """Vectorised :func:`joint_tempering_log_weight_from_sums` over ``(N,)`` paths.

    Same special cases as the scalar function, so each entry equals it to
    floating-point round-off: ``c = 1`` is plain score tempering (``E`` and
    ``D`` drop out) and a vanishing drift shift drops ``L`` and ``Q``. One rung
    costs a handful of array operations instead of ``N`` torch round trips,
    which matters because MBAR rescored every sample at every rung one at a
    time.
    """
    c = float(noise_scale)
    eps_quadratic = np.asarray(eps_quadratic, dtype=np.float64)
    linear = np.asarray(linear, dtype=np.float64)
    quadratic = np.asarray(quadratic, dtype=np.float64)
    noise_dof = np.asarray(noise_dof, dtype=np.float64)
    if abs(c - 1.0) < _SCALE_TOL:
        c = 1.0
    elif not math.isfinite(c) or c <= 0.0:
        raise ValueError(f"noise_scale must be finite and positive; got {noise_scale}")
    shift = float(drift_shift_scale(score_scale=score_scale, noise_scale=c))
    if c == 1.0:
        # Score tempering: E and D carry no weight at c = 1.
        eps_quadratic = np.zeros_like(linear)
        noise_dof = np.zeros_like(linear)
    if abs(shift) < _SCALE_TOL:
        linear = np.zeros_like(eps_quadratic)
        quadratic = np.zeros_like(eps_quadratic)
    return np.asarray(
        _joint_log_weight_terms(
            eps_quadratic,
            linear,
            quadratic,
            noise_dof,
            shift=shift,
            noise_scale=c,
        ),
        dtype=np.float64,
    )


def joint_tempering_log_weight_from_sum_tensors(
    eps_quadratic: torch.Tensor,
    linear: torch.Tensor,
    quadratic: torch.Tensor,
    noise_dof: torch.Tensor,
    *,
    score_scale: torch.Tensor,
    noise_scale: torch.Tensor,
) -> torch.Tensor:
    """Closed-form ``log W(γ, c)`` on stacked path sums.

    ``log W = D log c + ½(c⁻²−1)E − s c⁻² L + ½ s² c⁻² Q`` with
    ``s = c²γ − 1``. At ``c = 1`` this is ``-(γ−1)L + ½(γ−1)² Q``.
    """
    gamma = score_scale.to(dtype=torch.float64)
    c = noise_scale.to(dtype=torch.float64)
    s = c * c * gamma - 1.0
    inv_c2 = 1.0 / (c * c)
    return (
        noise_dof.to(dtype=torch.float64) * torch.log(c)
        + 0.5 * (inv_c2 - 1.0) * eps_quadratic.to(dtype=torch.float64)
        - (s * inv_c2) * linear.to(dtype=torch.float64)
        + 0.5 * (s * s * inv_c2) * quadratic.to(dtype=torch.float64)
    )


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
