"""Terminal backward-Euler CV proposal plus controlled latent-noise suffix MH.

The MCMC state is extended by the last CV look-ahead ``s_dagger``.  During a
CV-BE move we propose ``s_star``, regenerate one guided suffix with
``dW ~ N(u, Q)``, and score the exact latent proposal ratios on the realised
stored increments.  The deterministic stochastic-Heun map remains the same
``F0`` for guided and unguided kernels.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from typing import Any

import torch

from tps_cofolding.backends.boltz.reactivity import check_reactive_sigma
from tps_cofolding.evaluation.tps.doob_bridge import (
    local_feedback_log_rn,
    local_feedback_noise_mean,
    make_local_feedback_guide_fn,
)
from tps_cofolding.evaluation.tps.fkc_steer import sync_steer_kernel_bank
from tps_cofolding.evaluation.tps.kernel import TPSForwardKernel, TPSPath
from tps_cofolding.evaluation.tps.terminal_langevin import (
    BackwardEulerCvKernel,
    state_fes_force,
)

__all__ = [
    "sum_guide_log_w",
    "terminal_be_doob_step",
    "terminal_be_log_accept",
]

_AUX_ATTR = "_terminal_be_s_dagger"


def terminal_be_log_accept(
    *,
    log_q_rev: torch.Tensor,
    log_q_fwd: torch.Tensor,
    log_rn_rev: torch.Tensor,
    log_rn_fwd: torch.Tensor,
    bias_accept_factor: torch.Tensor | None = None,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Joint-state MH ratio for ``(xi,s_dagger) -> (xi*,s*)``.

    ``log_rn_fwd`` and ``log_rn_rev`` are exact latent
    ``sum log p(dW)/q_u(dW)`` values.  There is no coordinate-space Heun
    Girsanov term and no ghost reverse trajectory.
    """
    log_a = log_q_rev - log_q_fwd + log_rn_fwd - log_rn_rev
    if bias_accept_factor is not None:
        factor = bias_accept_factor.to(dtype=log_a.dtype, device=log_a.device)
        log_v = torch.where(
            factor > 0,
            factor.log(),
            torch.full_like(log_a, float("-inf")),
        )
        log_a = log_a + log_v
    if valid is not None:
        log_a = torch.where(
            valid.to(device=log_a.device),
            log_a,
            torch.full_like(log_a, float("-inf")),
        )
    return log_a


def sum_guide_log_w(path: TPSPath) -> torch.Tensor:
    """Sum exact per-step latent ``log p/q_u`` stored on the path."""
    batch = int(path.trajectory.shape[1])
    device = path.trajectory.device
    weights = path.step_tilt_logw
    if weights is None:
        return torch.zeros(batch, dtype=torch.float64, device=device)
    stacked = weights.to(dtype=torch.float64, device=device)
    if stacked.ndim == 1:
        return stacked.sum().expand(batch)
    return stacked.sum(dim=0)


def _leading_cv(
    cv_fn: Callable[[torch.Tensor], torch.Tensor],
    coords: torch.Tensor,
    ndim: int,
) -> torch.Tensor:
    values = cv_fn(coords)
    if values.dim() == 1:
        values = values.unsqueeze(0)
    return values[:, : int(ndim)]


def _bias_accept_factor(
    opes_bias: Any,
    s_old: torch.Tensor,
    s_new: torch.Tensor,
) -> torch.Tensor:
    batch = int(s_old.shape[0])
    ones = torch.ones(batch, dtype=s_old.dtype, device=s_old.device)
    if opes_bias is None:
        return ones
    batch_fn = getattr(opes_bias, "compute_acceptance_factor_batch", None)
    if batch_fn is not None:
        return batch_fn(s_old, s_new).to(dtype=s_old.dtype, device=s_old.device)
    factor_fn = getattr(opes_bias, "compute_acceptance_factor", None)
    if factor_fn is None:
        return ones
    rows = [factor_fn(s_old[i], s_new[i]).reshape(()) for i in range(batch)]
    return torch.stack(rows).to(dtype=s_old.dtype, device=s_old.device)


def _path_feedback_rn(
    path: TPSPath,
    target: torch.Tensor,
    cv_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    start_step: int,
    noise_scale: float,
    tau_min: float,
    period: torch.Tensor | None,
) -> torch.Tensor:
    """Score stored ``dW`` under the local-feedback latent proposal."""
    batch = int(path.trajectory.shape[1])
    device = path.trajectory.device
    out = torch.zeros(batch, dtype=torch.float64, device=device)
    if path.step_eps is None:
        return out
    sigmas = path.sigmas
    sigma_l2 = float(sigmas[-1] ** 2)
    for j in range(max(0, int(start_step)), path.n_steps):
        q_base = float(sigmas[j] ** 2 - sigmas[j + 1] ** 2)
        if q_base <= 1e-30:
            continue
        tau_m = float(sigmas[j] ** 2 - sigma_l2)
        x_j = path.trajectory[j]
        target_j = target.to(device=x_j.device, dtype=x_j.dtype)
        if int(target_j.shape[0]) == 1 and batch > 1:
            target_j = target_j.expand(batch, -1)
        u_j = local_feedback_noise_mean(
            x_j,
            target_j,
            cv_fn,
            q_m=q_base,
            tau_m=tau_m,
            tau_min=float(tau_min),
            period=period,
        )
        q_eff = float(noise_scale) ** 2 * q_base
        out = out + local_feedback_log_rn(
            u_j,
            path.step_eps[j],
            q_eff,
        ).to(dtype=torch.float64, device=device)
    return out


def _runtime_aux(path: TPSPath, fallback: torch.Tensor) -> torch.Tensor:
    aux = getattr(path, _AUX_ATTR, None)
    if aux is None:
        return fallback.detach().clone()
    return torch.as_tensor(aux, device=fallback.device, dtype=fallback.dtype).reshape_as(fallback)


def _attach_runtime_aux(path: TPSPath, aux: torch.Tensor) -> None:
    # TPSPath is frozen so the algorithm cannot accidentally mutate its
    # physical tensors.  This runtime-only auxiliary is deliberately outside
    # that immutable tensor contract; checkpoint schema support can promote it
    # to a declared field later without changing the MH algebra.
    object.__setattr__(path, _AUX_ATTR, aux.detach().clone())


def terminal_be_doob_step(
    kernel: TPSForwardKernel,
    current_path: TPSPath,
    *,
    cv_fn: Callable[[torch.Tensor], torch.Tensor],
    opes_bias: Any | None,
    dt: float,
    rng: random.Random | None = None,
    shoot_index: int | None = None,
    shoot_min_frac: float = 0.0,
    shoot_index_config: Any | None = None,
    noise_scale: float = 1.0,
    score_scale: float = 1.0,
    tau_min: float = 1e-8,
    period: torch.Tensor | None = None,
    path_mh_log_ratio_fn: Callable[[TPSPath, TPSPath, int], float] | None = None,
    basin_fn: Callable[[torch.Tensor], bool] | None = None,
    reactivity_fn: Callable[[list[float]], bool] | None = None,
    eta: torch.Tensor | None = None,
    valid_override: torch.Tensor | None = None,
    uniforms: torch.Tensor | None = None,
) -> tuple[TPSPath, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Propose ``s*`` then regenerate one controlled-noise suffix.

    ``path_mh_log_ratio_fn`` is intentionally ignored: the newly sampled
    Brownian increments are already accounted for by the exact latent RN.
    """
    del path_mh_log_ratio_fn
    from tps_cofolding.evaluation.tps.loop import (  # noqa: PLC0415
        _sample_shoot_index,
        _sigmas_list,
        _splice_path,
    )

    batch = int(current_path.trajectory.shape[1])
    device = current_path.trajectory.device
    ndim = int(getattr(opes_bias, "ndim", 2) or 2)
    if ndim != 2:
        ndim = 2
    s = _leading_cv(cv_fn, current_path.terminal, ndim)
    s_aux_old = _runtime_aux(current_path, s)
    if opes_bias is not None:
        sync_steer_kernel_bank(opes_bias)

    def _g_fn(cv: torch.Tensor) -> torch.Tensor:
        if opes_bias is None:
            return torch.zeros_like(cv)
        return state_fes_force(opes_bias, cv, period=period)

    if eta is None:
        eta = torch.randn(batch, ndim, device=device, dtype=s.dtype)
    be = BackwardEulerCvKernel()
    s_star, log_q_fwd, converged = be.propose_and_log_q(
        s, _g_fn, float(dt), eta, period=period,
    )
    valid = converged.clone()
    if valid_override is not None:
        valid = valid & valid_override.to(device=valid.device)

    n_steps = current_path.n_steps
    if shoot_index is None:
        host_rng = rng if rng is not None else random.Random()
        if n_steps <= 1:
            k = max(n_steps, 0)
        else:
            k = _sample_shoot_index(
                n_steps,
                host_rng,
                shoot_min_frac=shoot_min_frac,
                sigmas=current_path.sigmas,
                config=shoot_index_config,
            )
    else:
        k = int(shoot_index)

    guide = make_local_feedback_guide_fn(
        s_star,
        cv_fn,
        current_path.sigmas,
        tau_min=float(tau_min),
        period=period,
    )
    suffix = kernel.generate_suffix(
        current_path.trajectory[k],
        start_step=k,
        noise_scale=float(noise_scale),
        score_scale=float(score_scale),
        guide_fn=guide,
    )
    candidate = _splice_path(current_path, suffix, k)
    s_actual = _leading_cv(cv_fn, candidate.terminal, ndim)

    # Joint auxiliary reverse density: return to the old look-ahead, not to the
    # realised old terminal unless that was the stored auxiliary.
    log_q_rev = be.log_q(
        s_aux_old,
        s_actual,
        _g_fn,
        float(dt),
        period=period,
    )
    log_rn_fwd = sum_guide_log_w(suffix)
    log_rn_rev = _path_feedback_rn(
        current_path,
        s_aux_old,
        cv_fn,
        start_step=k,
        noise_scale=float(noise_scale),
        tau_min=float(tau_min),
        period=period,
    )

    bias_factor = _bias_accept_factor(opes_bias, s, s_actual)
    if reactivity_fn is not None:
        reactive = bool(reactivity_fn(_sigmas_list(candidate)))
    else:
        reactive = check_reactive_sigma(_sigmas_list(candidate), 2.0, 1e6, 0.0, 0.5)
    if not reactive:
        valid = torch.zeros_like(valid)
    if basin_fn is not None and not bool(basin_fn(candidate.terminal)):
        valid = torch.zeros_like(valid)

    log_a = terminal_be_log_accept(
        log_q_rev=log_q_rev.to(dtype=torch.float64, device=device),
        log_q_fwd=log_q_fwd.to(dtype=torch.float64, device=device),
        log_rn_rev=log_rn_rev.to(dtype=torch.float64, device=device),
        log_rn_fwd=log_rn_fwd.to(dtype=torch.float64, device=device),
        bias_accept_factor=bias_factor.to(dtype=torch.float64, device=device),
        valid=valid,
    )
    if uniforms is None:
        uniforms = torch.rand(batch, dtype=torch.float64, device=device)
    uniforms = uniforms.to(dtype=torch.float64, device=device).reshape(batch)
    accepted = (log_a >= 0) | (torch.log(uniforms.clamp(min=1e-300)) < log_a)

    # Current production CV-BE uses B=1.  Retain row-wise MH for tests, but only
    # attach one auxiliary object when all rows share the candidate path object.
    from tps_cofolding.evaluation.tps.terminal_mala import _mix_paths as _mix  # type: ignore
    committed = _mix(current_path, candidate, accepted)
    if bool(accepted.all()):
        _attach_runtime_aux(committed, s_star)
    elif not bool(accepted.any()):
        _attach_runtime_aux(committed, s_aux_old)
    return committed, accepted, log_a, s_actual


def _mix_paths(current: TPSPath, candidate: TPSPath, accepted: torch.Tensor) -> TPSPath:
    """Row-wise path mixture preserving all standard TPSPath tensor channels."""
    mask = accepted.to(device=current.trajectory.device).reshape(1, -1, 1, 1)
    traj = torch.where(mask, candidate.trajectory, current.trajectory)

    def _mix_tensor(cur: torch.Tensor | None, cand: torch.Tensor | None, batch_dim: int):
        if cur is None and cand is None:
            return None
        if cur is None:
            return cand
        if cand is None:
            return cur
        shape = [1] * cur.ndim
        shape[batch_dim] = int(accepted.numel())
        return torch.where(accepted.reshape(shape), cand, cur)

    return TPSPath(
        trajectory=traj,
        sigmas=candidate.sigmas if bool(accepted.any()) else current.sigmas,
        step_eps=_mix_tensor(current.step_eps, candidate.step_eps, 1),
        step_noise_var=candidate.step_noise_var if candidate.step_noise_var is not None else current.step_noise_var,
        step_rot=_mix_tensor(current.step_rot, candidate.step_rot, 1),
        step_trans=_mix_tensor(current.step_trans, candidate.step_trans, 1),
        step_aug_identity=current.step_aug_identity and candidate.step_aug_identity,
        step_logw=_mix_tensor(current.step_logw, candidate.step_logw, 1) if (current.step_logw is not None and current.step_logw.ndim == 2) else (candidate.step_logw if bool(accepted.all()) else current.step_logw),
        step_score_linear=_mix_tensor(current.step_score_linear, candidate.step_score_linear, 1) if (current.step_score_linear is not None and current.step_score_linear.ndim == 2) else (candidate.step_score_linear if bool(accepted.all()) else current.step_score_linear),
        step_score_quadratic=_mix_tensor(current.step_score_quadratic, candidate.step_score_quadratic, 1) if (current.step_score_quadratic is not None and current.step_score_quadratic.ndim == 2) else (candidate.step_score_quadratic if bool(accepted.all()) else current.step_score_quadratic),
        step_eps_quadratic=_mix_tensor(current.step_eps_quadratic, candidate.step_eps_quadratic, 1) if (current.step_eps_quadratic is not None and current.step_eps_quadratic.ndim == 2) else (candidate.step_eps_quadratic if bool(accepted.all()) else current.step_eps_quadratic),
        step_noise_dof=_mix_tensor(current.step_noise_dof, candidate.step_noise_dof, 1) if (current.step_noise_dof is not None and current.step_noise_dof.ndim == 2) else (candidate.step_noise_dof if bool(accepted.all()) else current.step_noise_dof),
        step_tilt_logw=_mix_tensor(current.step_tilt_logw, candidate.step_tilt_logw, 1) if (current.step_tilt_logw is not None and current.step_tilt_logw.ndim == 2) else (candidate.step_tilt_logw if bool(accepted.all()) else current.step_tilt_logw),
    )
