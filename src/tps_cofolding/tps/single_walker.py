"""Single-walker and intra-replica batched TPS move engines.

Paper: Eqs. (6)-(9) [eq:main-pcn, eq:main-proposal, eq:main-mh-ratio, eq:main-accept];
SI Alg. S2 [alg:tps]; SI Alg. S4 [alg:tps-opes].
"""

from __future__ import annotations

from collections.abc import Callable
import json
import logging
from pathlib import Path
import random
import time
from typing import Any

import torch

from tps_cofolding.cvs.batch import _cv_batch
from tps_cofolding.enhanced.base import CVValue, EnhancedSamplingBias
from tps_cofolding.enhanced.tempering.distribution import drift_shift_scale
from tps_cofolding.enhanced.unwrap import (
    as_composite_kernel_expanded_bias,
    as_expanded_score_pt_bias,
)
from tps_cofolding.tps.metropolis import (
    _metropolis_accept_from_factor,
    _metropolis_mask,
    _walker_accept_factors,
)
from tps_cofolding.tps.path import TPSForwardKernel, TPSPath, _path_stat_sums
from tps_cofolding.tps.shoot_index import ShootIndexConfig, _sample_local_move, _sample_shoot_index
from tps_cofolding.tps.splicing import (
    _sigmas_list,
    _sigmas_list_from_tensor,
    _splice_path,
    _splice_sigmas_list,
)

logger = logging.getLogger(__name__)

__all__ = [
    "_terminal_clash_count",
    "run_tps",
    "run_tps_walkers",
    "tps_step",
]


def _record_step_diag(
    step_diag: dict[str, Any] | None,
    *,
    reject_reason: str,
    clash_count: int | None = None,
) -> None:
    if step_diag is None:
        return
    step_diag["reject_reason"] = reject_reason
    if clash_count is not None:
        step_diag["clash_count"] = int(clash_count)


def _terminal_clash_count(terminal: torch.Tensor) -> int:
    from tps_cofolding.cvs.contacts import clash_count

    frame = terminal.detach()
    if frame.ndim == 3 and frame.shape[0] == 1:
        frame = frame.squeeze(0)
    shim = type("_CoordShim", (), {})()
    shim.coordinates = frame.cpu().numpy()
    return int(clash_count(shim).reshape(()).item())


def _cv_is_finite(cv: CVValue | None) -> bool:
    if cv is None:
        return True
    if isinstance(cv, torch.Tensor):
        return bool(torch.isfinite(cv).all())
    return bool(torch.isfinite(torch.as_tensor(cv, dtype=torch.float64)).all())


def _cv_as_float_list(cv: CVValue) -> list[float]:
    if isinstance(cv, torch.Tensor):
        return [float(v) for v in cv.detach().reshape(-1).tolist()]
    if isinstance(cv, (list, tuple)):
        return [float(v) for v in cv]
    return [float(cv)]


def _leading_cv_for_bias(cv: CVValue, leading_ndim: int | None) -> CVValue:
    """Return the leading CV prefix consumed by OPES bias evaluation and deposition."""
    if leading_ndim is None:
        return cv
    n_lead = int(leading_ndim)
    if isinstance(cv, torch.Tensor):
        flat = cv.detach().reshape(-1)
        return cv if flat.numel() <= n_lead else flat[:n_lead]
    if isinstance(cv, (list, tuple)):
        return cv if len(cv) <= n_lead else tuple(cv[:n_lead])
    return cv


def _propose_single_walker_candidate(
    kernel: TPSForwardKernel,
    current_path: TPSPath,
    *,
    reshuffle: bool,
    pcn: bool,
    pcn_config: Any | None,
    shoot_index: int | None,
    shoot_min_frac: float,
    shoot_index_config: ShootIndexConfig | None,
    current_sigmas: list[float] | None,
    noise_scale: float,
    score_scale: float,
    rng: random.Random,
) -> tuple[TPSPath, list[float]]:
    """Propose a candidate trajectory by full regeneration or suffix shooting (Eqs. (6)-(7))."""
    if reshuffle:
        if pcn:
            raise ValueError("pcn=True is incompatible with reshuffle=True")
        candidate = kernel.generate_path(
            batch_size=current_path.terminal.shape[0],
            noise_scale=float(noise_scale),
            score_scale=float(score_scale),
        )
        return candidate, _sigmas_list(candidate)

    from tps_cofolding.tps.replay import af3_core_of, af3_replay_for_path
    from tps_cofolding.tps.shooting import (
        AUGMENTATION_KEEP,
        AUGMENTATION_PCN,
        AUGMENTATION_REDRAW,
        PCNConfig,
        pcn_refresh_initial,
        pcn_refresh_suffix,
        replica_base_draws,
        resolve_kernel_initial_sigma,
        try_resolve_kernel_initial_sigma,
    )

    L = current_path.n_steps
    if shoot_index is None:
        k = (
            L
            if L <= 1
            else _sample_shoot_index(
                L,
                rng,
                shoot_min_frac=shoot_min_frac,
                sigmas=current_path.sigmas,
                config=shoot_index_config,
                noise_var=current_path.step_noise_var,
            )
        )
    else:
        k = int(shoot_index)

    x_k = current_path.trajectory[k]  # [1, N_atom, 3]
    cfg = pcn_config if pcn_config is not None else PCNConfig()
    if pcn and current_path.step_eps is not None and current_path.step_noise_var is not None:
        if cfg.full_seed:
            k = 0
            x_k = pcn_refresh_initial(
                current_path.trajectory[0],
                float(cfg.rho),
                resolve_kernel_initial_sigma(kernel),
                rng=rng,
            )
        elif k == 0 and cfg.should_refresh_initial_at_zero:
            sigma_init = try_resolve_kernel_initial_sigma(kernel)
            if sigma_init is not None:
                x_k = pcn_refresh_initial(
                    current_path.trajectory[0], float(cfg.rho), sigma_init, rng=rng,
                )
    elif not pcn and k == 0 and pcn_config is not None and cfg.should_refresh_initial_at_zero:
        sigma_init = try_resolve_kernel_initial_sigma(kernel)
        if sigma_init is not None:
            x_k = pcn_refresh_initial(current_path.trajectory[0], 0.0, sigma_init, rng=rng)

    aug_mode = cfg.augmentation if (pcn or pcn_config is not None) else AUGMENTATION_KEEP
    if not pcn and aug_mode == AUGMENTATION_PCN:
        aug_mode = AUGMENTATION_REDRAW

    replay = af3_replay_for_path(
        kernel,
        current_path,
        k,
        score_scale=float(score_scale),
        noise_scale=float(noise_scale),
        augmentation=aug_mode,
        rho=float(cfg.rho),
        rng=rng,
    )
    step_eps_override = None
    if pcn:
        if current_path.step_eps is None or current_path.step_noise_var is None:
            logger.warning(
                "shooting move requested but path lacks step_eps; falling back to a plain shoot",
            )
        else:
            step_rot_old = None
            step_rot_new = None
            if (
                aug_mode == AUGMENTATION_PCN
                and "step_aug_override" in replay
                and current_path.step_rot is not None
                and not current_path.step_aug_identity
            ):
                step_rot_old = [current_path.step_rot[i] for i in range(k, L)]
                step_rot_new = [entry[0] for entry in replay["step_aug_override"]]
            core = af3_core_of(kernel)
            core_mask = (
                core._mask_terms(current_path.step_eps.device, current_path.step_eps.dtype)[0]
                if core is not None and hasattr(core, "_mask_terms")
                else None
            )
            # Eq. (6) & Eq. (16): holder-frame re-standardization + correlated noise rotation
            step_eps_override = pcn_refresh_suffix(
                replica_base_draws(
                    current_path,
                    shift=drift_shift_scale(
                        score_scale=float(score_scale),
                        noise_scale=float(noise_scale),
                    ),
                    noise_scale=float(noise_scale),
                    atom_mask=core_mask,
                ),
                current_path.step_noise_var,
                float(cfg.rho),
                shoot_index=k,
                step_rot_old=step_rot_old,
                step_rot_new=step_rot_new,
                rng=rng,
            )

    suffix_kwargs: dict[str, Any] = {
        "noise_scale": float(noise_scale),
        "score_scale": float(score_scale),
    }
    if step_eps_override is not None:
        suffix_kwargs["step_eps_override"] = step_eps_override
    suffix_kwargs.update(replay)
    suffix = kernel.generate_suffix(x_k, start_step=k, **suffix_kwargs)
    candidate = _splice_path(current_path, suffix, k)
    cand_sigmas = (
        _splice_sigmas_list(current_sigmas, _sigmas_list(suffix), k)
        if current_sigmas is not None
        else _sigmas_list(candidate)
    )
    return candidate, cand_sigmas


def _evaluate_single_walker_acceptance(
    current_path: TPSPath,
    candidate: TPSPath,
    *,
    use_bias: bool,
    opes_bias: EnhancedSamplingBias | None,
    expanded: Any | None,
    composite: Any | None,
    aux_stack: tuple[EnhancedSamplingBias, ...],
    cv_fn: Callable[[torch.Tensor], torch.Tensor] | None,
    cv_old: CVValue | None,
    needs_full_cv: bool,
    leading_ndim: int | None,
    step_diag: dict[str, Any] | None,
    rng: random.Random,
) -> tuple[bool, float, CVValue | None]:
    """Evaluate terminal finiteness and Metropolis acceptance ratio (Paper: Eqs. (8)-(9))."""
    cand_finite = bool(torch.isfinite(candidate.terminal).all())
    clash_new = (
        _terminal_clash_count(candidate.terminal)
        if (step_diag is not None and cand_finite)
        else None
    )
    if not cand_finite:
        _record_step_diag(step_diag, reject_reason="nonfinite", clash_count=clash_new)
        return False, float("-inf"), None
    if not use_bias:
        _record_step_diag(step_diag, reject_reason="accept", clash_count=clash_new)
        return True, 0.0, None

    cv_new = cv_fn(candidate.terminal) if cv_fn is not None else None
    if isinstance(cv_new, torch.Tensor):
        from tps_cofolding.enhanced.unwrap import active_cv_finite_mask

        primary_b = [b for b in (opes_bias, composite, expanded) if b is not None]
        is_fin = bool(
            active_cv_finite_mask(
                cv_new,
                leading_ndim=leading_ndim,
                biases=primary_b,
                auxiliary_biases=aux_stack,
            ).all()
        )
    else:
        is_fin = _cv_is_finite(cv_new)
    if not is_fin:
        _record_step_diag(step_diag, reject_reason="nonfinite_cv", clash_count=clash_new)
        return False, float("-inf"), cv_new

    if expanded is not None and composite is None:
        opes_factor = expanded.compute_acceptance_factor_from_path_sums(
            _path_stat_sums(current_path),
            _path_stat_sums(candidate),
        )
    elif composite is not None:
        opes_factor = composite.compute_acceptance_factor(
            _leading_cv_for_bias(cv_old, leading_ndim),
            _leading_cv_for_bias(cv_new, leading_ndim),
            sums_old=_path_stat_sums(current_path),
            sums_new=_path_stat_sums(candidate),
        )
    elif opes_bias is not None:
        old_cv = cv_old if needs_full_cv else _leading_cv_for_bias(cv_old, leading_ndim)
        new_cv = cv_new if needs_full_cv else _leading_cv_for_bias(cv_new, leading_ndim)
        # Eq. (9): exp(V(s_L) - V(s'_L)) (dimensionless reduced potential difference)
        opes_factor = opes_bias.compute_acceptance_factor(old_cv, new_cv)
    else:
        opes_factor = torch.ones((), dtype=torch.float64)
    for aux in aux_stack:
        opes_factor = opes_factor * aux.compute_acceptance_factor(cv_old, cv_new)
    accepted, log_ratio = _metropolis_accept_from_factor(opes_factor, rng)
    _record_step_diag(
        step_diag,
        reject_reason="accept" if accepted else "metropolis",
        clash_count=clash_new,
    )
    return accepted, log_ratio, cv_new


def _deposit_single_walker_committed(
    result: TPSPath,
    committed_cv: CVValue | None,
    *,
    mc_step: int,
    opes_bias: EnhancedSamplingBias | None,
    expanded: Any | None,
    composite: Any | None,
    aux_stack: tuple[EnhancedSamplingBias, ...],
    leading_ndim: int | None,
) -> None:
    """Deposit the committed state at proposal tick ``mc_step`` (SI Alg. S4 [alg:tps-opes])."""
    if expanded is not None and composite is None:
        expanded.update_from_path_sums(_path_stat_sums(result), mc_step)
    elif composite is not None:
        composite.update(
            _leading_cv_for_bias(committed_cv, leading_ndim),
            mc_step,
            sums_committed=_path_stat_sums(result),
        )
    elif opes_bias is not None:
        opes_bias.update(_leading_cv_for_bias(committed_cv, leading_ndim), mc_step)
    for aux in aux_stack:
        aux.update(committed_cv, mc_step)


def tps_step(
    kernel: TPSForwardKernel,
    current_path: TPSPath,
    opes_bias: EnhancedSamplingBias | None,
    cv_fn: Callable[[torch.Tensor], torch.Tensor] | None,
    *,
    shoot_index: int | None = None,
    shoot_min_frac: float = 0.0,
    shoot_index_config: ShootIndexConfig | None = None,
    mc_step: int = 0,
    cv_committed: CVValue | None = None,
    rng: random.Random | None = None,
    current_sigmas: list[float] | None = None,
    sigmas_cache: list[list[float] | None] | None = None,
    pre_opes_update_callback: Callable[[TPSPath], None] | None = None,
    auxiliary_biases: tuple[EnhancedSamplingBias, ...] | None = None,
    leading_ndim: int | None = None,
    aux_cv_names: tuple[str, ...] = (),
    step_diag: dict[str, Any] | None = None,
    reshuffle: bool = False,
    pcn: bool = False,
    pcn_config: Any | None = None,
    deposit_bias: bool = True,
    noise_scale: float = 1.0,
    score_scale: float = 1.0,
) -> tuple[TPSPath, bool, float, CVValue | None]:
    """Execute one single-walker TPS proposal, Metropolis check, and step-locked OPES deposit.

    Paper: Eqs. (6)-(9) [eq:main-pcn, eq:main-proposal, eq:main-mh-ratio, eq:main-accept];
    SI Alg. S2 [alg:tps]; SI Alg. S4 [alg:tps-opes].
    """
    del aux_cv_names
    from tps_cofolding.enhanced.unwrap import _has_static_funnel_walls

    rng = rng or random.Random()
    expanded = as_expanded_score_pt_bias(opes_bias) if opes_bias is not None else None
    composite = as_composite_kernel_expanded_bias(opes_bias) if opes_bias is not None else None
    aux_stack = tuple(auxiliary_biases or ())
    use_bias = (
        opes_bias is not None
        and (cv_fn is not None or (expanded is not None and composite is None) or composite is not None)
    ) or (bool(aux_stack) and cv_fn is not None)
    needs_full_cv = (
        (_has_static_funnel_walls(opes_bias) if opes_bias is not None else False)
        or bool(aux_stack)
    )

    cv_old: CVValue | None = cv_committed
    if use_bias and cv_fn is not None and cv_old is None:
        cv_old = cv_fn(current_path.terminal)
    elif use_bias and needs_full_cv and cv_old is not None and cv_fn is not None:
        flat = (
            cv_old.reshape(-1)
            if isinstance(cv_old, torch.Tensor)
            else torch.as_tensor(cv_old).reshape(-1)
        )
        if int(flat.numel()) <= int(leading_ndim or 0):
            cv_old = cv_fn(current_path.terminal)

    candidate, candidate_sigmas = _propose_single_walker_candidate(
        kernel,
        current_path,
        reshuffle=reshuffle,
        pcn=pcn,
        pcn_config=pcn_config,
        shoot_index=shoot_index,
        shoot_min_frac=shoot_min_frac,
        shoot_index_config=shoot_index_config,
        current_sigmas=current_sigmas,
        noise_scale=noise_scale,
        score_scale=score_scale,
        rng=rng,
    )
    accepted, log_ratio, cv_new = _evaluate_single_walker_acceptance(
        current_path,
        candidate,
        use_bias=use_bias,
        opes_bias=opes_bias,
        expanded=expanded,
        composite=composite,
        aux_stack=aux_stack,
        cv_fn=cv_fn,
        cv_old=cv_old,
        needs_full_cv=needs_full_cv,
        leading_ndim=leading_ndim,
        step_diag=step_diag,
        rng=rng,
    )

    result = candidate if accepted else current_path
    committed_cv = (cv_new if accepted else cv_old) if use_bias else None

    if step_diag is not None and use_bias and committed_cv is not None and hasattr(opes_bias, "evaluate"):
        from tps_cofolding.enhanced.unwrap import evaluate_bias_kbt

        eval_cv = committed_cv if needs_full_cv else _leading_cv_for_bias(committed_cv, leading_ndim)
        step_diag["pre_deposit_bias_kbt"] = float(
            evaluate_bias_kbt(opes_bias, eval_cv, mc_step=mc_step),
        )

    if accepted and pre_opes_update_callback is not None:
        pre_opes_update_callback(result)
    if use_bias and deposit_bias:
        _deposit_single_walker_committed(
            result,
            committed_cv,
            mc_step=mc_step,
            opes_bias=opes_bias,
            expanded=expanded,
            composite=composite,
            aux_stack=aux_stack,
            leading_ndim=leading_ndim,
        )
    if sigmas_cache is not None:
        sigmas_cache[0] = candidate_sigmas if accepted else current_sigmas
    return result, accepted, log_ratio, committed_cv


def _init_walker_path(kernel: TPSForwardKernel, batch_size: int, n_rounds: int) -> TPSPath:
    logger.info(
        "TPS init path: generating full path (batch=%d, n_sde_steps=%s, n_mc_rounds=%d)",
        batch_size,
        getattr(kernel, "n_steps", None),
        int(n_rounds),
    )
    t0 = time.perf_counter()
    path = kernel.generate_path(batch_size=batch_size)
    logger.info(
        "TPS init path done in %.1f s (%d frames, %d walkers)",
        time.perf_counter() - t0,
        int(path.trajectory.shape[0]),
        batch_size,
    )
    return path


def _emit_step_record(
    entry: dict[str, Any],
    *,
    mc_step: int,
    stats: list[dict[str, Any]],
    step_callback: Callable[[int, dict[str, Any]], None] | None,
    log_fh: Any | None,
) -> None:
    stats.append(entry)
    if step_callback is not None:
        step_callback(mc_step, entry)
    if log_fh is not None:
        log_fh.write(json.dumps(entry) + "\n")
        log_fh.flush()


def run_tps(
    kernel: TPSForwardKernel,
    init_path: TPSPath | None = None,
    n_rounds: int = 1,
    *,
    opes_bias: EnhancedSamplingBias | None = None,
    cv_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    reshuffle_prob: float = 0.20,
    pcn_prob: float = 0.0,
    pcn_config: Any | None = None,
    shoot_min_frac: float = 0.0,
    shoot_index_config: ShootIndexConfig | None = None,
    log_path: Path | None = None,
    step_callback: Callable[[int, dict[str, Any]], None] | None = None,
    terminal_callback: Callable[[int, torch.Tensor, bool], None] | None = None,
    mc_step_start: int = 0,
    seed: int | None = None,
    rng: random.Random | None = None,
) -> tuple[TPSPath, EnhancedSamplingBias | None, list[dict[str, Any]]]:
    """Run single-walker TPS (+ optional OPES) for ``n_rounds`` MC steps (SI Alg. S2 / Alg. S4)."""
    current_path = init_path if init_path is not None else _init_walker_path(kernel, 1, n_rounds)
    stats: list[dict[str, Any]] = []
    log_fh = open(log_path, "a") if log_path is not None else None
    use_bias = opes_bias is not None and cv_fn is not None
    cv_committed: CVValue | None = cv_fn(current_path.terminal) if cv_fn is not None else None
    rng = rng if rng is not None else random.Random(seed)
    sigmas_cache: list[list[float] | None] = [_sigmas_list(current_path)]

    try:
        for mc_step in range(mc_step_start + 1, mc_step_start + n_rounds + 1):
            step_t0 = time.perf_counter()
            move = _sample_local_move(rng, reshuffle_prob=reshuffle_prob, pcn_prob=pcn_prob)
            do_reshuffle = move == "reshuffle"
            do_pcn = move == "pcn"
            step_diag: dict[str, Any] = {}

            def _pre_update(path: TPSPath) -> None:
                if terminal_callback is not None:
                    terminal_callback(mc_step, path.terminal, True)

            current_path, accepted, log_ratio, tps_cv = tps_step(
                kernel,
                current_path,
                opes_bias,
                cv_fn,
                shoot_min_frac=shoot_min_frac,
                shoot_index_config=shoot_index_config,
                mc_step=mc_step,
                cv_committed=cv_committed if use_bias else None,
                rng=rng,
                current_sigmas=sigmas_cache[0],
                sigmas_cache=sigmas_cache,
                pre_opes_update_callback=_pre_update,
                step_diag=step_diag,
                reshuffle=do_reshuffle,
                pcn=do_pcn,
                pcn_config=pcn_config,
            )
            if use_bias:
                cv_committed = tps_cv
            elif cv_fn is not None and accepted:
                cv_committed = cv_fn(current_path.terminal)

            elapsed_s = time.perf_counter() - step_t0
            entry: dict[str, Any] = {
                "step": mc_step,
                "accepted": accepted,
                "move": move,
                "log_ratio": log_ratio,
                "elapsed_s": round(elapsed_s, 3),
            }
            for key in ("reject_reason", "clash_count"):
                if key in step_diag:
                    entry[key] = step_diag[key]
            if cv_committed is not None:
                entry["cv"] = _cv_as_float_list(cv_committed)
                if "pre_deposit_bias_kbt" in step_diag:
                    entry["bias_kbt"] = float(step_diag["pre_deposit_bias_kbt"])
                elif opes_bias is None:
                    entry["bias_kbt"] = 0.0
            if opes_bias is not None:
                entry["n_kernels"] = int(getattr(opes_bias, "n_kernels", 0))
            if mc_step <= 3 or mc_step % 10 == 0 or accepted:
                logger.info(
                    "TPS MC step %d: move=%s accepted=%s elapsed=%.1fs log_ratio=%.3f",
                    mc_step, move, accepted, elapsed_s, log_ratio,
                )
            _emit_step_record(
                entry, mc_step=mc_step, stats=stats, step_callback=step_callback, log_fh=log_fh,
            )
    finally:
        if log_fh is not None:
            log_fh.close()
    return current_path, opes_bias, stats


def _propose_single_column_for_walker(
    kernel: TPSForwardKernel,
    walker_path: TPSPath,
    *,
    k: int,
    do_pcn: bool,
    cfg: Any,
    aug_mode: str,
    rng: random.Random,
) -> TPSPath:
    """Propose and splice one single-walker path at shoot index ``k`` preserving all fields."""
    from tps_cofolding.tps.replay import af3_core_uses_identity_augmentation, af3_replay_for_path
    from tps_cofolding.tps.shooting import (
        AUGMENTATION_PCN,
        pcn_refresh_initial,
        pcn_refresh_suffix,
        resolve_kernel_initial_sigma,
        try_resolve_kernel_initial_sigma,
    )
    from tps_cofolding.tps.splicing import _splice_path

    current_traj = walker_path.trajectory
    current_step_eps = walker_path.step_eps
    current_step_noise_var = walker_path.step_noise_var
    current_step_rot = walker_path.step_rot
    L = int(current_traj.shape[0]) - 1
    x_k = current_traj[k]
    suffix_kwargs: dict[str, Any] = {}
    if do_pcn and current_step_eps is not None and current_step_noise_var is not None:
        if cfg.full_seed:
            k = 0
            x_k = pcn_refresh_initial(
                current_traj[0], float(cfg.rho), resolve_kernel_initial_sigma(kernel), rng=rng,
            )
        elif k == 0 and cfg.should_refresh_initial_at_zero:
            sigma_init = try_resolve_kernel_initial_sigma(kernel)
            if sigma_init is not None:
                x_k = pcn_refresh_initial(current_traj[0], float(cfg.rho), sigma_init, rng=rng)
    elif not do_pcn and k == 0 and cfg.should_refresh_initial_at_zero:
        sigma_init = try_resolve_kernel_initial_sigma(kernel)
        if sigma_init is not None:
            x_k = pcn_refresh_initial(current_traj[0], 0.0, sigma_init, rng=rng)

    replay = af3_replay_for_path(
        kernel, walker_path, k, augmentation=aug_mode, rho=float(cfg.rho), rng=rng,
    )
    if do_pcn and current_step_eps is not None and current_step_noise_var is not None:
        step_rot_old = None
        step_rot_new = None
        if (
            aug_mode == AUGMENTATION_PCN
            and "step_aug_override" in replay
            and current_step_rot is not None
            and not walker_path.step_aug_identity
            and not af3_core_uses_identity_augmentation(kernel)
        ):
            step_rot_old = [current_step_rot[i] for i in range(k, L)]
            step_rot_new = [entry[0] for entry in replay["step_aug_override"]]
        suffix_kwargs["step_eps_override"] = pcn_refresh_suffix(
            current_step_eps,
            current_step_noise_var,
            float(cfg.rho),
            shoot_index=k,
            step_rot_old=step_rot_old,
            step_rot_new=step_rot_new,
            rng=rng,
        )
    suffix_kwargs.update(replay)
    suffix = kernel.generate_suffix(x_k, start_step=k, **suffix_kwargs)
    return _splice_path(walker_path, suffix, k)


def _propose_multi_walker_batch(
    kernel: TPSForwardKernel,
    state_path: TPSPath,
    *,
    n_walkers: int,
    do_reshuffle: bool,
    do_pcn: bool,
    pcn_config: Any | None,
    shoot_min_frac: float,
    shoot_index_config: ShootIndexConfig | None,
    rng: random.Random,
) -> tuple[TPSPath, list[float], torch.Tensor | None]:
    """Propose ``R`` candidate trajectories, honoring ``independent_shoot_index`` and preserving all path fields."""
    if do_reshuffle:
        candidate = kernel.generate_path(batch_size=n_walkers)
        return candidate, _sigmas_list(candidate), state_path.step_quat

    from dataclasses import replace
    from tps_cofolding.diffusion.augmentation import sample_quat_gaussian_from_rotation
    from tps_cofolding.tps.replay import af3_core_uses_identity_augmentation, af3_replay_for_path
    from tps_cofolding.tps.shooting import (
        AUGMENTATION_KEEP,
        AUGMENTATION_PCN,
        AUGMENTATION_REDRAW,
        PCNConfig,
        pcn_refresh_initial,
        pcn_refresh_suffix,
        resolve_kernel_initial_sigma,
        try_resolve_kernel_initial_sigma,
    )
    from tps_cofolding.tps.splicing import (
        _splice_path,
        batched_suffix_for_replica,
        concat_paths_along_batch,
    )

    cfg = pcn_config if pcn_config is not None else PCNConfig()
    aug_mode = cfg.augmentation if (do_pcn or pcn_config is not None) else AUGMENTATION_KEEP
    if not do_pcn and aug_mode == AUGMENTATION_PCN:
        aug_mode = AUGMENTATION_REDRAW

    lifted_quat = state_path.step_quat
    if (
        aug_mode == AUGMENTATION_PCN
        and lifted_quat is None
        and state_path.step_rot is not None
        and not state_path.step_aug_identity
        and not af3_core_uses_identity_augmentation(kernel)
    ):
        lifted_quat = sample_quat_gaussian_from_rotation(
            state_path.step_rot, rng=rng,
        ).to(dtype=state_path.step_rot.dtype)
        state_path = replace(state_path, step_quat=lifted_quat)

    current_traj = state_path.trajectory
    current_step_eps = state_path.step_eps
    current_step_noise_var = state_path.step_noise_var
    current_step_rot = state_path.step_rot
    current_step_aug_identity = state_path.step_aug_identity

    L = int(current_traj.shape[0]) - 1
    indep = bool(
        shoot_index_config is not None
        and shoot_index_config.independent_shoot_index
        and n_walkers > 1
        and not (do_pcn and cfg.full_seed)
    )
    if indep:
        k_list = [
            (
                _sample_shoot_index(
                    L,
                    rng,
                    shoot_min_frac=shoot_min_frac,
                    sigmas=state_path.sigmas,
                    config=shoot_index_config,
                    noise_var=current_step_noise_var,
                )
                if L > 1
                else max(L, 0)
            )
            for _ in range(n_walkers)
        ]
        if len(set(k_list)) > 1:
            cols = [
                _propose_single_column_for_walker(
                    kernel,
                    batched_suffix_for_replica(state_path, w),
                    k=k_list[w],
                    do_pcn=do_pcn,
                    cfg=cfg if (do_pcn or pcn_config is not None) else replace(cfg, refresh_initial_at_zero=False),
                    aug_mode=aug_mode,
                    rng=rng,
                )
                for w in range(n_walkers)
            ]
            cand_path = concat_paths_along_batch(cols)
            return cand_path, _sigmas_list_from_tensor(cand_path.sigmas), lifted_quat
        k = k_list[0]
    else:
        k = (
            _sample_shoot_index(
                L,
                rng,
                shoot_min_frac=shoot_min_frac,
                sigmas=state_path.sigmas,
                config=shoot_index_config,
                noise_var=current_step_noise_var,
            )
            if L > 1
            else max(L, 0)
        )
    x_k = current_traj[k]  # [R, N_atom, 3]
    suffix_kwargs: dict[str, Any] = {}
    if do_pcn and current_step_eps is not None and current_step_noise_var is not None:
        if cfg.full_seed:
            k = 0
            x_k = pcn_refresh_initial(
                current_traj[0], float(cfg.rho), resolve_kernel_initial_sigma(kernel), rng=rng,
            )
        elif k == 0 and cfg.should_refresh_initial_at_zero:
            sigma_init = try_resolve_kernel_initial_sigma(kernel)
            if sigma_init is not None:
                x_k = pcn_refresh_initial(current_traj[0], float(cfg.rho), sigma_init, rng=rng)
    elif not do_pcn and k == 0 and pcn_config is not None and cfg.should_refresh_initial_at_zero:
        sigma_init = try_resolve_kernel_initial_sigma(kernel)
        if sigma_init is not None:
            x_k = pcn_refresh_initial(current_traj[0], 0.0, sigma_init, rng=rng)

    replay = af3_replay_for_path(
        kernel, state_path, k, augmentation=aug_mode, rho=float(cfg.rho), rng=rng,
    )
    if do_pcn and current_step_eps is not None and current_step_noise_var is not None:
        step_rot_old = None
        step_rot_new = None
        if (
            aug_mode == AUGMENTATION_PCN
            and "step_aug_override" in replay
            and current_step_rot is not None
            and not current_step_aug_identity
            and not af3_core_uses_identity_augmentation(kernel)
        ):
            step_rot_old = [current_step_rot[i] for i in range(k, L)]
            step_rot_new = [entry[0] for entry in replay["step_aug_override"]]
        suffix_kwargs["step_eps_override"] = pcn_refresh_suffix(
            current_step_eps,
            current_step_noise_var,
            float(cfg.rho),
            shoot_index=k,
            step_rot_old=step_rot_old,
            step_rot_new=step_rot_new,
            rng=rng,
        )
    suffix_kwargs.update(replay)
    suffix = kernel.generate_suffix(x_k, start_step=k, **suffix_kwargs)
    cand_path = _splice_path(state_path, suffix, k)
    return cand_path, _sigmas_list_from_tensor(cand_path.sigmas), lifted_quat


def _merge_accepted_walker_paths(
    current: TPSPath,
    candidate: TPSPath,
    cand_sigmas_list: list[float],
    mask_t: torch.Tensor,
    *,
    rng: random.Random,
) -> TPSPath:
    """Select accepted walker columns from ``candidate`` into ``current`` along dim 1 preserving all fields."""
    del cand_sigmas_list, rng
    from tps_cofolding.tps.splicing import batched_suffix_for_replica, concat_paths_along_batch

    R = int(current.trajectory.shape[1])
    accepted = [bool(v) for v in mask_t.detach().cpu().tolist()]
    if all(accepted):
        return candidate
    if not any(accepted):
        return current
    cols = [
        batched_suffix_for_replica(candidate if accepted[w] else current, w)
        for w in range(R)
    ]
    return concat_paths_along_batch(cols)


def run_tps_walkers(
    kernel: TPSForwardKernel,
    n_walkers: int,
    init_path: TPSPath | None = None,
    n_rounds: int = 1,
    *,
    opes_bias: EnhancedSamplingBias | None = None,
    cv_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    reshuffle_prob: float = 0.20,
    pcn_prob: float = 0.0,
    pcn_config: Any | None = None,
    shoot_min_frac: float = 0.0,
    shoot_index_config: ShootIndexConfig | None = None,
    log_path: Path | None = None,
    step_callback: Callable[[int, dict[str, Any]], None] | None = None,
    terminal_callback: Callable[[int, torch.Tensor, bool], None] | None = None,
    mc_step_start: int = 0,
    seed: int | None = None,
    rng: random.Random | None = None,
) -> tuple[TPSPath, EnhancedSamplingBias | None, list[dict[str, Any]]]:
    """Run multiple-walker TPS+OPES with ``R = n_walkers`` batched chains (SI Alg. S4)."""
    R = int(n_walkers)
    if R < 1:
        raise ValueError(f"n_walkers must be >= 1, got {R}")
    use_bias = opes_bias is not None and cv_fn is not None
    if use_bias and getattr(opes_bias, "compute_acceptance_factor_batch", None) is None:
        raise RuntimeError(
            "n_walkers>1 requires the torch OPES bias engine "
            "(set bias.engine: torch); the configured bias does not support "
            "batched multi-walker acceptance/deposition.",
        )

    rng = rng if rng is not None else random.Random(seed)
    state_path = init_path if init_path is not None else _init_walker_path(kernel, R, n_rounds)
    if state_path.trajectory.shape[1] != R:
        raise ValueError(f"init_path walker dim {state_path.trajectory.shape[1]} != n_walkers {R}")

    cv_committed: torch.Tensor | None = None
    if use_bias and cv_fn is not None:
        cv_committed = _cv_batch(cv_fn, state_path.terminal)  # [R, D_cv]
        if hasattr(opes_bias, "update_batch"):
            opes_bias.num_walkers = R  # type: ignore[union-attr]

    stats: list[dict[str, Any]] = []
    log_fh = open(log_path, "a") if log_path is not None else None

    try:
        for mc_step in range(mc_step_start + 1, mc_step_start + n_rounds + 1):
            step_t0 = time.perf_counter()
            move = _sample_local_move(rng, reshuffle_prob=reshuffle_prob, pcn_prob=pcn_prob)
            cand_path, cand_sigmas_list, lifted_quat = _propose_multi_walker_batch(
                kernel,
                state_path,
                n_walkers=R,
                do_reshuffle=(move == "reshuffle"),
                do_pcn=(move == "pcn"),
                pcn_config=pcn_config,
                shoot_min_frac=shoot_min_frac,
                shoot_index_config=shoot_index_config,
                rng=rng,
            )
            if lifted_quat is not None and state_path.step_quat is None:
                from dataclasses import replace as _replace_path

                state_path = _replace_path(state_path, step_quat=lifted_quat)

            cand_terminals = cand_path.terminal  # [R, N_atom, 3]
            finite_term = torch.isfinite(cand_terminals.reshape(R, -1)).all(dim=1)
            cv_new: torch.Tensor | None = None
            if use_bias and cv_fn is not None and opes_bias is not None and cv_committed is not None:
                from tps_cofolding.enhanced.unwrap import active_cv_finite_mask

                cv_new = _cv_batch(cv_fn, cand_terminals)  # [R, D_cv]
                finite_cv = active_cv_finite_mask(cv_new, biases=[opes_bias])
                factors = _walker_accept_factors(opes_bias, cv_committed, cv_new)
                factors = torch.where(finite_term & finite_cv, factors, torch.zeros_like(factors))
                metro, log_ratio_t = _metropolis_mask(factors, rng)
                accepted_mask = metro.tolist()
                log_ratios = log_ratio_t.detach().tolist()
            elif not bool(finite_term.all()):
                accepted_mask = finite_term.tolist()
                log_ratios = [0.0 if ok else float("-inf") for ok in accepted_mask]
            else:
                accepted_mask = [True] * R
                log_ratios = [0.0] * R

            mask_t = torch.tensor(accepted_mask, device=state_path.device, dtype=torch.bool)
            if bool(mask_t.any()):
                state_path = _merge_accepted_walker_paths(
                    state_path, cand_path, cand_sigmas_list, mask_t, rng=rng,
                )
                if use_bias and cv_new is not None and cv_committed is not None:
                    cv_committed = torch.where(mask_t.view(R, 1), cv_new, cv_committed)

            if use_bias and opes_bias is not None and cv_committed is not None:
                opes_bias.update_batch(cv_committed, mc_step)  # type: ignore[attr-defined]

            n_accepted = int(sum(1 for a in accepted_mask if a))
            if terminal_callback is not None and n_accepted > 0:
                terminals_now = state_path.terminal
                for i in range(R):
                    if accepted_mask[i]:
                        terminal_callback(mc_step, terminals_now[i : i + 1], True)

            finite_lr = [lr for lr in log_ratios if lr != float("-inf")]
            mean_log_ratio = float(sum(finite_lr) / len(finite_lr)) if finite_lr else float("-inf")
            elapsed_s = time.perf_counter() - step_t0
            entry: dict[str, Any] = {
                "step": mc_step,
                "accepted": bool(n_accepted > 0),
                "move": move,
                "log_ratio": mean_log_ratio,
                "elapsed_s": round(elapsed_s, 3),
                "n_walkers": R,
                "n_accepted_walkers": n_accepted,
                "accepted_mask": [bool(a) for a in accepted_mask],
                "log_ratios": [float(lr) for lr in log_ratios],
            }
            if opes_bias is not None:
                entry["n_kernels"] = int(getattr(opes_bias, "n_kernels", 0))
            if mc_step <= 3 or mc_step % 10 == 0 or n_accepted > 0:
                logger.info(
                    "TPS MC step %d: move=%s accepted=%d/%d elapsed=%.1fs log_ratio=%.3f",
                    mc_step, move, n_accepted, R, elapsed_s, mean_log_ratio,
                )
            _emit_step_record(
                entry, mc_step=mc_step, stats=stats, step_callback=step_callback, log_fh=log_fh,
            )
    finally:
        if log_fh is not None:
            log_fh.close()
    return state_path, opes_bias, stats
