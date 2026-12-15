"""Moves on one path at a time: plain shoot, shooting move, independent generation, OPES deposit."""

from __future__ import annotations

import logging
import json
import random
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
import torch

from tps_cofolding.tps.path import TPSForwardKernel, TPSPath
from tps_cofolding.enhanced.base import CVValue, EnhancedSamplingBias
from tps_cofolding.enhanced.unwrap import as_composite_kernel_expanded_bias, as_expanded_score_pt_bias
from tps_cofolding.enhanced.tempering.distribution import drift_shift_scale
from tps_cofolding.tps.splicing import _sigmas_list, _sigmas_list_from_tensor, _splice_path, _splice_sigmas_list
from tps_cofolding.tps.path import _path_stat_sums
from tps_cofolding.tps.shoot_index import ShootIndexConfig, _sample_local_move, _sample_shoot_index
from tps_cofolding.tps.metropolis import _metropolis_accept_from_factor, _metropolis_mask, _walker_accept_factors
from tps_cofolding.cvs.batch import _cv_batch

logger = logging.getLogger(__name__)

__all__ = [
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
    """Return the leading CV prefix used by OPES bias deposition/acceptance."""
    if leading_ndim is None:
        return cv
    n_lead = int(leading_ndim)
    if isinstance(cv, torch.Tensor):
        flat = cv.detach().reshape(-1)
        if flat.numel() <= n_lead:
            return cv
        return flat[:n_lead]
    if isinstance(cv, (list, tuple)):
        if len(cv) <= n_lead:
            return cv
        return tuple(cv[:n_lead])
    return cv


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
    """One forward-shooting (or reshuffle) TPS step with optional bias tilt.

    kMC semantics: ``mc_step`` is one proposal-move time tick regardless of
    whether the move is accepted. If a bias + ``cv_fn`` are given,
    ``opes_bias.update(...)`` is called exactly once per call, on the
    *committed* CV (the new state if accepted, the held old state if
    rejected), so the bias's step/PACE counter advances in lockstep with
    proposal-move time. Pass the
    previous call's returned ``cv_committed`` back in as ``cv_committed`` to
    avoid recomputing ``cv_fn`` on the held (unchanged) state when rejecting.

    When ``reshuffle=True``, regenerates a full independence path instead of
    forward-shooting from a random index.

    When ``opes_bias`` is a :class:`~tps_cofolding.enhanced.composite.expanded_ladder.TorchOPESExpandedScorePT`
    (score-ladder OPES-Expanded), acceptance and deposition use the path's
    ``(E, L, Q, D)`` statistics (``current_path.stat_sums()`` /
    ``candidate.stat_sums()``) instead of ``cv_fn``, which -- if still given
    -- is only used to keep returning a CV for callers that log/dump it.
    """
    L = current_path.n_steps
    rng = rng or random.Random()

    expanded = as_expanded_score_pt_bias(opes_bias) if opes_bias is not None else None
    composite = as_composite_kernel_expanded_bias(opes_bias) if opes_bias is not None else None
    aux_stack = tuple(auxiliary_biases or ())
    use_bias = (
        opes_bias is not None
        and (cv_fn is not None or (expanded is not None and composite is None) or composite is not None)
    ) or (bool(aux_stack) and cv_fn is not None)
    from tps_cofolding.enhanced.unwrap import _has_static_funnel_walls

    needs_full_cv = (
        (_has_static_funnel_walls(opes_bias) if opes_bias is not None else False)
        or bool(aux_stack)
    )
    cv_old: CVValue | None = cv_committed
    if use_bias and cv_fn is not None and cv_old is None:
        cv_old = cv_fn(current_path.terminal)
    elif use_bias and needs_full_cv and cv_old is not None:
        flat = (
            cv_old.reshape(-1)
            if isinstance(cv_old, torch.Tensor)
            else torch.as_tensor(cv_old).reshape(-1)
        )
        if int(flat.numel()) <= int(leading_ndim or 0):
            cv_old = cv_fn(current_path.terminal)

    def _deposit_held(cv_value: CVValue | None) -> None:
        """Deposit the *held* (unchanged) current_path on an early reject."""
        if not (use_bias and deposit_bias):
            return
        if expanded is not None and composite is None:
            expanded.update_from_path_sums(_path_stat_sums(current_path), mc_step)
        elif composite is not None:
            composite.update(
                _leading_cv_for_bias(cv_value, leading_ndim),
                mc_step,
                sums_committed=_path_stat_sums(current_path),
            )
        elif opes_bias is not None:
            opes_bias.update(_leading_cv_for_bias(cv_value, leading_ndim), mc_step)
        for aux in aux_stack:
            aux.update(cv_value, mc_step)

    shoot_k = 0

    if reshuffle:
        if pcn:
            raise ValueError("pcn=True is incompatible with reshuffle=True")
        candidate = kernel.generate_path(
            batch_size=current_path.terminal.shape[0],
            noise_scale=float(noise_scale),
            score_scale=float(score_scale),
        )
        candidate_sigmas = _sigmas_list(candidate)
        shoot_k = 0
    else:
        if shoot_index is None:
            if L == 0:
                k = 0
            elif L == 1:
                k = 1
            else:
                k = _sample_shoot_index(
                    L,
                    rng,
                    shoot_min_frac=shoot_min_frac,
                    sigmas=current_path.sigmas,
                    config=shoot_index_config,
                    noise_var=current_path.step_noise_var,
                )
        else:
            k = int(shoot_index)
        shoot_k = k

        x_k = current_path.trajectory[k]
        step_eps_override = None
        from tps_cofolding.tps.replay import af3_replay_for_path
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

        cfg = pcn_config if pcn_config is not None else PCNConfig()
        if pcn and current_path.step_eps is not None and current_path.step_noise_var is not None:
            if cfg.full_seed:
                k = 0
                shoot_k = 0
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
                        current_path.trajectory[0],
                        float(cfg.rho),
                        sigma_init,
                        rng=rng,
                    )
        elif not pcn and k == 0 and pcn_config is not None and cfg.should_refresh_initial_at_zero:
            sigma_init = try_resolve_kernel_initial_sigma(kernel)
            if sigma_init is not None:
                x_k = pcn_refresh_initial(
                    current_path.trajectory[0],
                    0.0,
                    sigma_init,
                    rng=rng,
                )

        aug_mode = cfg.augmentation if pcn else (
            cfg.augmentation if pcn_config is not None else AUGMENTATION_KEEP
        )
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
                # The path may have been drawn on another replica; refresh
                # its noise as this replica sees it (co-rotating with R_old -> R_new in pcn aug mode).
                from tps_cofolding.tps.replay import af3_core_of

                core = af3_core_of(kernel)
                core_mask = (
                    core._mask_terms(current_path.step_eps.device, current_path.step_eps.dtype)[0]
                    if core is not None and hasattr(core, "_mask_terms")
                    else None
                )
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
        if current_sigmas is not None:
            candidate_sigmas = _splice_sigmas_list(current_sigmas, _sigmas_list(suffix), k)
        else:
            candidate_sigmas = _sigmas_list(candidate)

    log_ratio = 0.0
    cv_new = None
    cand_finite = bool(torch.isfinite(candidate.terminal).all())
    reject_reason: str | None = None
    clash_new = (
        _terminal_clash_count(candidate.terminal)
        if (step_diag is not None and cand_finite)
        else None
    )
    if not cand_finite:
        accepted = False
        log_ratio = float("-inf")
        reject_reason = "nonfinite"
    elif use_bias:
        if cv_fn is not None:
            cv_new = cv_fn(candidate.terminal)
        if not _cv_is_finite(cv_new):
            accepted = False
            log_ratio = float("-inf")
            reject_reason = "nonfinite_cv"
        else:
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
                opes_factor = opes_bias.compute_acceptance_factor(old_cv, new_cv)
            else:
                opes_factor = torch.ones((), dtype=torch.float64)
            for aux in aux_stack:
                opes_factor = opes_factor * aux.compute_acceptance_factor(cv_old, cv_new)
            accepted, log_ratio = _metropolis_accept_from_factor(opes_factor, rng)
    else:
        accepted = True

    _record_step_diag(
        step_diag,
        reject_reason=reject_reason or ("accept" if accepted else "metropolis"),
        clash_count=clash_new,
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

    if sigmas_cache is not None:
        sigmas_cache[0] = candidate_sigmas if accepted else current_sigmas
    return result, accepted, log_ratio, committed_cv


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
    """Run TPS+OPES for ``n_rounds`` MC steps."""
    if init_path is None:
        n_kernel_steps = getattr(kernel, "n_steps", None)
        logger.info(
            "TPS init path: generating full path (batch=1, n_sde_steps=%s, n_mc_rounds=%d)",
            n_kernel_steps,
            int(n_rounds),
        )
        init_t0 = time.perf_counter()
        init_path = kernel.generate_path(batch_size=1)
        logger.info(
            "TPS init path done in %.1f s (%d frames)",
            time.perf_counter() - init_t0,
            int(init_path.trajectory.shape[0]),
        )

    current_path = init_path
    stats: list[dict[str, Any]] = []
    log_fh = open(log_path, "a") if log_path is not None else None

    use_bias = opes_bias is not None and cv_fn is not None
    # Cache of the committed chain's CV on CPU/GPU (whichever device cv_fn
    # returns) so a rejected move can re-deposit the *held* state into the
    # bias without recomputing cv_fn (kMC tick: the bias still advances even
    # though the chain didn't move) -- see loop.py perf-syncs notes.
    cv_committed: CVValue | None = cv_fn(current_path.terminal) if cv_fn is not None else None
    rng = rng if rng is not None else random.Random(seed)
    sigmas_cache: list[list[float] | None] = [_sigmas_list(current_path)]

    try:
        for mc_step in range(mc_step_start + 1, mc_step_start + n_rounds + 1):
            step_t0 = time.perf_counter()
            move = _sample_local_move(
                rng,
                reshuffle_prob=reshuffle_prob,
                pcn_prob=pcn_prob,
            )
            do_reshuffle = move == "reshuffle"
            do_pcn = move == "pcn"
            accepted = False
            log_ratio = 0.0

            if do_reshuffle:
                move = "reshuffle"
                step_diag: dict[str, Any] = {}
                candidate = kernel.generate_path(batch_size=current_path.terminal.shape[0])
                candidate_sigmas = _sigmas_list(candidate)
                cand_finite = bool(torch.isfinite(candidate.terminal).all())
                cv_new: CVValue | None = None
                if not cand_finite:
                    accepted = False
                    log_ratio = float("-inf")
                    _record_step_diag(step_diag, reject_reason="nonfinite")
                elif use_bias:
                    cv_new = cv_fn(candidate.terminal)
                    if not _cv_is_finite(cv_new):
                        accepted = False
                        log_ratio = float("-inf")
                        _record_step_diag(
                            step_diag,
                            reject_reason="nonfinite_cv",
                            clash_count=_terminal_clash_count(candidate.terminal),
                        )
                    else:
                        opes_factor = opes_bias.compute_acceptance_factor(cv_committed, cv_new)
                        accepted, log_ratio = _metropolis_accept_from_factor(opes_factor, rng)
                        _record_step_diag(
                            step_diag,
                            reject_reason="accept" if accepted else "metropolis",
                            clash_count=_terminal_clash_count(candidate.terminal),
                        )
                else:
                    accepted = True
                    log_ratio = 0.0
                    if cv_fn is not None:
                        cv_new = cv_fn(candidate.terminal)
                    _record_step_diag(
                        step_diag,
                        reject_reason="accept",
                        clash_count=_terminal_clash_count(candidate.terminal),
                    )
                if accepted:
                    current_path = candidate
                    sigmas_cache[0] = candidate_sigmas
                    if not use_bias and cv_fn is not None:
                        cv_committed = cv_new
                    if terminal_callback is not None:
                        terminal_callback(mc_step, current_path.terminal, True)

                if use_bias:
                    cv_committed = cv_new if accepted else cv_committed
                    if cv_committed is not None and hasattr(opes_bias, "evaluate"):
                        from tps_cofolding.enhanced.unwrap import evaluate_bias_kbt

                        step_diag["pre_deposit_bias_kbt"] = float(
                            evaluate_bias_kbt(opes_bias, cv_committed, mc_step=mc_step),
                        )
                    opes_bias.update(cv_committed, mc_step)
            else:
                step_diag = {}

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
            if step_diag:
                for key in (
                    "reject_reason",
                    "clash_count",
                ):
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
            stats.append(entry)

            if mc_step <= 3 or mc_step % 10 == 0 or accepted:
                logger.info(
                    "TPS MC step %d: move=%s accepted=%s elapsed=%.1fs log_ratio=%.3f",
                    mc_step,
                    move,
                    accepted,
                    elapsed_s,
                    log_ratio,
                )

            if step_callback is not None:
                step_callback(mc_step, entry)
            if log_fh is not None:
                log_fh.write(json.dumps(entry) + "\n")
                log_fh.flush()
    finally:
        if log_fh is not None:
            log_fh.close()

    return current_path, opes_bias, stats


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
    """Run TPS+OPES with ``R = n_walkers`` independent chains batched per step.

    All R walkers share one shoot index per step so a single batched Boltz
    rollout advances every chain (raising GPU occupancy and samples/step), but
    accept/reject and OPES deposition are per-walker (multiple-walkers OPES).
    """
    R = int(n_walkers)
    if R < 1:
        raise ValueError(f"n_walkers must be >= 1, got {R}")
    use_bias = opes_bias is not None and cv_fn is not None
    if use_bias and getattr(opes_bias, "compute_acceptance_factor_batch", None) is None:
        raise RuntimeError(
            "n_walkers>1 requires the torch OPES bias engine "
            "(set bias.engine: torch); the configured bias does not support "
            "batched multi-walker acceptance/deposition."
        )

    rng = rng if rng is not None else random.Random(seed)

    if init_path is None:
        n_kernel_steps = getattr(kernel, "n_steps", None)
        logger.info(
            "TPS init path (multi-walker): batch=%d, n_sde_steps=%s, n_mc_rounds=%d",
            R,
            n_kernel_steps,
            int(n_rounds),
        )
        init_t0 = time.perf_counter()
        init_path = kernel.generate_path(batch_size=R)
        logger.info(
            "TPS init path done in %.1f s (%d frames, %d walkers)",
            time.perf_counter() - init_t0,
            int(init_path.trajectory.shape[0]),
            R,
        )

    current_traj = init_path.trajectory  # (L+1, R, N, 3)
    if current_traj.shape[1] != R:
        raise ValueError(
            f"init_path walker dim {current_traj.shape[1]} != n_walkers {R}",
        )
    current_sigmas = init_path.sigmas
    current_step_eps = init_path.step_eps
    current_step_noise_var = init_path.step_noise_var
    current_step_rot = init_path.step_rot
    current_step_trans = init_path.step_trans
    current_step_quat = init_path.step_quat
    current_step_aug_identity = init_path.step_aug_identity

    cv_committed: torch.Tensor | None = None
    if use_bias:
        cv_committed = _cv_batch(cv_fn, current_traj[-1])  # (R, D)
        if hasattr(opes_bias, "update_batch"):
            opes_bias.num_walkers = R

    stats: list[dict[str, Any]] = []
    log_fh = open(log_path, "a") if log_path is not None else None

    try:
        for mc_step in range(mc_step_start + 1, mc_step_start + n_rounds + 1):
            step_t0 = time.perf_counter()
            move = _sample_local_move(
                rng,
                reshuffle_prob=reshuffle_prob,
                pcn_prob=pcn_prob,
            )
            do_reshuffle = move == "reshuffle"
            do_pcn = move == "pcn"

            if do_reshuffle:
                candidate = kernel.generate_path(batch_size=R)
                cand_traj = candidate.trajectory
                cand_sigmas_list = _sigmas_list(candidate)
                cand_step_eps = candidate.step_eps
                cand_step_noise_var = candidate.step_noise_var
                cand_step_rot = candidate.step_rot
                cand_step_trans = candidate.step_trans
                cand_step_quat = candidate.step_quat
                cand_step_aug_identity = candidate.step_aug_identity
            else:
                from tps_cofolding.diffusion.augmentation import sample_quat_gaussian_from_rotation
                from tps_cofolding.tps.replay import af3_replay_for_path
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

                L = int(current_traj.shape[0]) - 1
                k = (
                    _sample_shoot_index(
                        L,
                        rng,
                        shoot_min_frac=shoot_min_frac,
                        sigmas=current_sigmas,
                        config=shoot_index_config,
                        noise_var=current_step_noise_var,
                    )
                    if L > 1
                    else max(L, 0)
                )
                x_k = current_traj[k]  # (R, N, 3)
                suffix_kwargs: dict[str, Any] = {}
                cfg = pcn_config if pcn_config is not None else PCNConfig()
                if (
                    do_pcn
                    and current_step_eps is not None
                    and current_step_noise_var is not None
                ):
                    if cfg.full_seed:
                        k = 0
                        x_k = pcn_refresh_initial(
                            current_traj[0],
                            float(cfg.rho),
                            resolve_kernel_initial_sigma(kernel),
                            rng=rng,
                        )
                    elif k == 0 and cfg.should_refresh_initial_at_zero:
                        sigma_init = try_resolve_kernel_initial_sigma(kernel)
                        if sigma_init is not None:
                            x_k = pcn_refresh_initial(
                                current_traj[0],
                                float(cfg.rho),
                                sigma_init,
                                rng=rng,
                            )
                elif not do_pcn and k == 0 and pcn_config is not None and cfg.should_refresh_initial_at_zero:
                    sigma_init = try_resolve_kernel_initial_sigma(kernel)
                    if sigma_init is not None:
                        x_k = pcn_refresh_initial(
                            current_traj[0],
                            0.0,
                            sigma_init,
                            rng=rng,
                        )

                aug_mode = cfg.augmentation if do_pcn else (
                    cfg.augmentation if pcn_config is not None else AUGMENTATION_KEEP
                )
                if not do_pcn and aug_mode == AUGMENTATION_PCN:
                    aug_mode = AUGMENTATION_REDRAW

                batch_path = TPSPath(
                    trajectory=current_traj,
                    sigmas=current_sigmas,
                    step_eps=current_step_eps,
                    step_noise_var=current_step_noise_var,
                    step_rot=current_step_rot,
                    step_trans=current_step_trans,
                    step_quat=current_step_quat,
                    step_aug_identity=current_step_aug_identity,
                )
                replay = af3_replay_for_path(
                    kernel,
                    batch_path,
                    k,
                    augmentation=aug_mode,
                    rho=float(cfg.rho),
                    rng=rng,
                )
                if (
                    do_pcn
                    and current_step_eps is not None
                    and current_step_noise_var is not None
                ):
                    step_rot_old = None
                    step_rot_new = None
                    if (
                        aug_mode == AUGMENTATION_PCN
                        and "step_aug_override" in replay
                        and current_step_rot is not None
                        and not current_step_aug_identity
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
                cand_traj = torch.cat([current_traj[:k], suffix.trajectory], dim=0)
                cand_sigmas_list = _splice_sigmas_list(
                    _sigmas_list_from_tensor(current_sigmas),
                    _sigmas_list(suffix),
                    k,
                )
                if suffix.step_eps is not None and current_step_eps is not None:
                    cand_step_eps = torch.cat(
                        [current_step_eps[:k], suffix.step_eps],
                        dim=0,
                    )
                else:
                    cand_step_eps = suffix.step_eps
                if suffix.step_noise_var is not None and current_step_noise_var is not None:
                    cand_step_noise_var = torch.cat(
                        [current_step_noise_var[:k], suffix.step_noise_var],
                        dim=0,
                    )
                elif suffix.step_noise_var is not None:
                    cand_step_noise_var = suffix.step_noise_var
                else:
                    cand_step_noise_var = current_step_noise_var
                cand_step_aug_identity = current_step_aug_identity and suffix.step_aug_identity
                if suffix.step_rot is not None and current_step_rot is not None:
                    cand_step_rot = torch.cat([current_step_rot[:k], suffix.step_rot], dim=0)
                    assert suffix.step_trans is not None and current_step_trans is not None
                    cand_step_trans = torch.cat([current_step_trans[:k], suffix.step_trans], dim=0)
                else:
                    cand_step_rot = suffix.step_rot
                    cand_step_trans = suffix.step_trans
                if (
                    suffix.step_quat is not None
                    and current_step_quat is None
                    and current_step_rot is not None
                    and not current_step_aug_identity
                ):
                    current_step_quat = sample_quat_gaussian_from_rotation(
                        current_step_rot, rng=rng,
                    ).to(dtype=current_step_rot.dtype)
                if k == 0 and suffix.step_quat is not None:
                    cand_step_quat = suffix.step_quat
                elif suffix.step_quat is not None and current_step_quat is not None:
                    cand_step_quat = torch.cat([current_step_quat[:k], suffix.step_quat], dim=0)
                else:
                    cand_step_quat = None

            accepted_mask = [False] * R
            log_ratios = [float("-inf")] * R
            cand_terminals = cand_traj[-1]  # (R, N, 3)
            finite_term = torch.isfinite(cand_terminals.reshape(R, -1)).all(dim=1)

            if use_bias:
                cv_new = _cv_batch(cv_fn, cand_terminals)  # (R, D)
                finite_cv = torch.isfinite(cv_new.reshape(R, -1)).all(dim=1)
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

            mask_t = torch.tensor(
                accepted_mask, device=current_traj.device, dtype=torch.bool,
            )
            if bool(mask_t.any()):
                current_traj = torch.where(
                    mask_t.view(1, R, 1, 1), cand_traj, current_traj,
                )
                current_sigmas = torch.as_tensor(
                    cand_sigmas_list,
                    device=current_sigmas.device,
                    dtype=current_sigmas.dtype,
                )
                if cand_step_eps is not None and current_step_eps is not None:
                    current_step_eps = torch.where(
                        mask_t.view(1, R, 1, 1),
                        cand_step_eps,
                        current_step_eps,
                    )
                elif cand_step_eps is not None:
                    current_step_eps = cand_step_eps
                if cand_step_noise_var is not None:
                    current_step_noise_var = cand_step_noise_var
                current_step_aug_identity = current_step_aug_identity and cand_step_aug_identity
                if cand_step_rot is not None and current_step_rot is not None:
                    current_step_rot = torch.where(
                        mask_t.view(1, R, 1, 1), cand_step_rot, current_step_rot,
                    )
                    assert cand_step_trans is not None and current_step_trans is not None
                    current_step_trans = torch.where(
                        mask_t.view(1, R, 1, 1), cand_step_trans, current_step_trans,
                    )
                elif cand_step_rot is not None:
                    current_step_rot = cand_step_rot
                    current_step_trans = cand_step_trans
                if (
                    cand_step_quat is not None
                    and current_step_quat is None
                    and current_step_rot is not None
                    and not current_step_aug_identity
                ):
                    from tps_cofolding.diffusion.augmentation import sample_quat_gaussian_from_rotation

                    current_step_quat = sample_quat_gaussian_from_rotation(
                        current_step_rot, rng=rng,
                    ).to(dtype=current_step_rot.dtype)
                if cand_step_quat is not None and current_step_quat is not None:
                    current_step_quat = torch.where(
                        mask_t.view(1, R, 1), cand_step_quat, current_step_quat,
                    )
                elif cand_step_quat is not None:
                    current_step_quat = cand_step_quat
                if use_bias:
                    cv_committed = torch.where(mask_t.view(R, 1), cv_new, cv_committed)

            if use_bias:
                opes_bias.update_batch(cv_committed, mc_step)

            n_accepted = int(sum(1 for a in accepted_mask if a))
            if terminal_callback is not None and n_accepted > 0:
                terminals_now = current_traj[-1]
                for i in range(R):
                    if accepted_mask[i]:
                        terminal_callback(
                            mc_step, terminals_now[i : i + 1], True,
                        )

            finite_lr = [lr for lr in log_ratios if lr != float("-inf")]
            mean_log_ratio = (
                float(sum(finite_lr) / len(finite_lr)) if finite_lr else float("-inf")
            )
            elapsed_s = time.perf_counter() - step_t0
            entry: dict[str, Any] = {
                "step": mc_step,
                "accepted": bool(n_accepted > 0),
                "move": move,
                "log_ratio": mean_log_ratio,
                "elapsed_s": round(elapsed_s, 3),
                "n_walkers": R,
                "n_accepted_walkers": n_accepted,
            }
            if opes_bias is not None:
                entry["n_kernels"] = int(getattr(opes_bias, "n_kernels", 0))
            stats.append(entry)

            if mc_step <= 3 or mc_step % 10 == 0 or n_accepted > 0:
                logger.info(
                    "TPS MC step %d: move=%s accepted=%d/%d elapsed=%.1fs log_ratio=%.3f",
                    mc_step,
                    move,
                    n_accepted,
                    R,
                    elapsed_s,
                    mean_log_ratio,
                )

            if step_callback is not None:
                step_callback(mc_step, entry)
            if log_fh is not None:
                log_fh.write(json.dumps(entry) + "\n")
                log_fh.flush()
    finally:
        if log_fh is not None:
            log_fh.close()

    final_path = TPSPath(
        trajectory=current_traj,
        sigmas=current_sigmas,
        step_eps=current_step_eps,
        step_noise_var=current_step_noise_var,
        step_rot=current_step_rot,
        step_trans=current_step_trans,
        step_quat=current_step_quat,
        step_aug_identity=current_step_aug_identity,
    )
    return final_path, opes_bias, stats
