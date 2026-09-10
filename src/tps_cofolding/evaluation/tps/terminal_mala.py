"""Terminal backward-Euler proposal plus min-energy guided suffix MH."""

from __future__ import annotations

import random
from collections.abc import Callable
from typing import Any

import torch

from tps_cofolding.backends.boltz.reactivity import check_reactive_sigma
from tps_cofolding.evaluation.tps.doob_bridge import make_local_feedback_guide_fn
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


def terminal_be_log_accept(
    *,
    delta_log_p_rev: torch.Tensor,
    log_q_rev: torch.Tensor,
    log_q_fwd: torch.Tensor,
    log_w_guide_rev: torch.Tensor,
    log_w_guide_fwd: torch.Tensor,
    bias_accept_factor: torch.Tensor | None = None,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Batched ``log A`` for the terminal-BE + local-feedback move."""
    log_a = (
        delta_log_p_rev
        + log_q_rev
        - log_q_fwd
        + log_w_guide_rev
        - log_w_guide_fwd
    )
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
    """Sum Mode-G Girsanov increments stored on ``path.step_tilt_logw``."""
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


def _slice_path_rows(path: TPSPath, start: int, end: int) -> TPSPath:
    def _row(tensor: torch.Tensor | None, batch_dim: int) -> torch.Tensor | None:
        if tensor is None:
            return None
        if tensor.ndim <= batch_dim:
            return tensor
        return tensor.narrow(batch_dim, start, end - start)

    tilt = path.step_tilt_logw
    if tilt is not None and tilt.ndim == 2:
        tilt = _row(tilt, 1)
    return TPSPath(
        trajectory=_row(path.trajectory, 1),
        sigmas=path.sigmas,
        step_eps=_row(path.step_eps, 1),
        step_noise_var=path.step_noise_var,
        step_rot=_row(path.step_rot, 1),
        step_trans=_row(path.step_trans, 1),
        step_aug_identity=path.step_aug_identity,
        step_logw=_row(path.step_logw, 1) if path.step_logw is not None and path.step_logw.ndim > 1 else path.step_logw,
        step_score_linear=_row(path.step_score_linear, 1)
        if path.step_score_linear is not None and path.step_score_linear.ndim > 1
        else path.step_score_linear,
        step_score_quadratic=_row(path.step_score_quadratic, 1)
        if path.step_score_quadratic is not None and path.step_score_quadratic.ndim > 1
        else path.step_score_quadratic,
        step_eps_quadratic=_row(path.step_eps_quadratic, 1)
        if path.step_eps_quadratic is not None and path.step_eps_quadratic.ndim > 1
        else path.step_eps_quadratic,
        step_noise_dof=_row(path.step_noise_dof, 1)
        if path.step_noise_dof is not None and path.step_noise_dof.ndim > 1
        else path.step_noise_dof,
        step_tilt_logw=tilt,
    )


def _mix_paths(current: TPSPath, candidate: TPSPath, accepted: torch.Tensor) -> TPSPath:
    mask = accepted.to(device=current.trajectory.device).reshape(1, -1, 1, 1)
    traj = torch.where(mask, candidate.trajectory, current.trajectory)
    tilt = None
    if current.step_tilt_logw is not None or candidate.step_tilt_logw is not None:
        # Circular import of splice helpers is avoided: keep the candidate
        # tilt only on accepted walkers when both sides store a batch axis.
        cand_t = candidate.step_tilt_logw
        cur_t = current.step_tilt_logw
        if cand_t is not None and cand_t.ndim == 2:
            if cur_t is None or cur_t.ndim != 2:
                cur_t = torch.zeros_like(cand_t)
            tilt = torch.where(accepted.reshape(1, -1), cand_t, cur_t)
        else:
            tilt = cand_t if bool(accepted.all()) else cur_t
    return TPSPath(
        trajectory=traj,
        sigmas=candidate.sigmas if bool(accepted.any()) else current.sigmas,
        step_eps=candidate.step_eps if candidate.step_eps is not None else current.step_eps,
        step_noise_var=(
            candidate.step_noise_var
            if candidate.step_noise_var is not None
            else current.step_noise_var
        ),
        step_rot=current.step_rot,
        step_trans=current.step_trans,
        step_aug_identity=current.step_aug_identity and candidate.step_aug_identity,
        step_logw=candidate.step_logw if candidate.step_logw is not None else current.step_logw,
        step_score_linear=candidate.step_score_linear,
        step_score_quadratic=candidate.step_score_quadratic,
        step_eps_quadratic=candidate.step_eps_quadratic,
        step_noise_dof=candidate.step_noise_dof,
        step_tilt_logw=tilt,
    )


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


def _delta_log_p_rev(
    current_path: TPSPath,
    candidate: TPSPath,
    shoot_k: int,
    path_mh_log_ratio_fn: Callable[[TPSPath, TPSPath, int], float] | None,
    score_scale: float,
    noise_scale: float,
) -> torch.Tensor:
    batch = int(candidate.trajectory.shape[1])
    device = candidate.trajectory.device
    if path_mh_log_ratio_fn is not None:
        value = float(path_mh_log_ratio_fn(current_path, candidate, shoot_k))
        return torch.full((batch,), value, dtype=torch.float64, device=device)
    if current_path.has_joint_tempering_stats or candidate.has_joint_tempering_stats:
        new_w = candidate.joint_tempering_log_weight(
            score_scale=float(score_scale),
            noise_scale=float(noise_scale),
        )
        old_w = current_path.joint_tempering_log_weight(
            score_scale=float(score_scale),
            noise_scale=float(noise_scale),
        )
        return torch.full((batch,), float(new_w - old_w), dtype=torch.float64, device=device)
    return torch.zeros(batch, dtype=torch.float64, device=device)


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
    """Propose ``s*``, realize it with local feedback, return MH-mixed path.

    Returns
    -------
    committed :
        Walker-mixed path (accepted rows from the candidate).
    accepted :
        Boolean mask ``(B,)``.
    log_a :
        Metropolis log-acceptance ``(B,)``.
    s_actual :
        Realized leading CVs of the candidate, ``(B, 2)``.
    """
    # Deferred: loop owns splice / shoot-index; importing at module level cycles.
    from tps_cofolding.evaluation.tps.loop import (  # noqa: PLC0415
        _sample_shoot_index,
        _sigmas_list,
        _splice_path,
    )

    batch = int(current_path.trajectory.shape[1])
    device = current_path.trajectory.device
    ndim = int(getattr(opes_bias, "ndim", 2) or 2)
    s = _leading_cv(cv_fn, current_path.terminal, ndim)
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
    log_q_rev = be.log_q(s, s_star, _g_fn, float(dt), period=period)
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

    x_k = current_path.trajectory[k]
    x_pair = torch.cat([x_k, x_k], dim=0)
    s_pair = torch.cat([s_star, s], dim=0)
    guide = make_local_feedback_guide_fn(
        s_pair,
        cv_fn,
        current_path.sigmas,
        tau_min=float(tau_min),
        period=period,
    )
    suffix_kwargs: dict[str, Any] = {
        "noise_scale": float(noise_scale),
        "score_scale": float(score_scale),
        "guide_fn": guide,
    }
    pair_path = kernel.generate_suffix(x_pair, start_step=k, **suffix_kwargs)
    suffix_fwd = _slice_path_rows(pair_path, 0, batch)
    suffix_rev = _slice_path_rows(pair_path, batch, 2 * batch)
    candidate = _splice_path(current_path, suffix_fwd, k)

    s_actual = _leading_cv(cv_fn, candidate.terminal, ndim)
    log_w_fwd = sum_guide_log_w(suffix_fwd)
    log_w_rev = sum_guide_log_w(suffix_rev)
    bias_factor = _bias_accept_factor(opes_bias, s, s_actual)
    delta = _delta_log_p_rev(
        current_path,
        candidate,
        k,
        path_mh_log_ratio_fn,
        float(score_scale),
        float(noise_scale),
    )
    if reactivity_fn is not None:
        reactive = bool(reactivity_fn(_sigmas_list(candidate)))
    else:
        reactive = check_reactive_sigma(_sigmas_list(candidate), 2.0, 1e6, 0.0, 0.5)
    if not reactive:
        valid = torch.zeros_like(valid)
    if basin_fn is not None and not bool(basin_fn(candidate.terminal)):
        valid = torch.zeros_like(valid)

    log_a = terminal_be_log_accept(
        delta_log_p_rev=delta.to(dtype=torch.float64, device=device),
        log_q_rev=log_q_rev.to(dtype=torch.float64),
        log_q_fwd=log_q_fwd.to(dtype=torch.float64),
        log_w_guide_rev=log_w_rev.to(dtype=torch.float64, device=device),
        log_w_guide_fwd=log_w_fwd.to(dtype=torch.float64, device=device),
        bias_accept_factor=bias_factor.to(dtype=torch.float64),
        valid=valid,
    )
    if uniforms is None:
        uniforms = torch.rand(batch, dtype=torch.float64, device=device)
    uniforms = uniforms.to(dtype=torch.float64, device=device).reshape(batch)
    accepted = (log_a >= 0) | (torch.log(uniforms.clamp(min=1e-300)) < log_a)
    committed = _mix_paths(current_path, candidate, accepted)
    return committed, accepted, log_a, s_actual
