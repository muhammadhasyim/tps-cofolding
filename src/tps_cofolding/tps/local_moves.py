"""The batched shooting moves over all slots, their bookkeeping."""

from __future__ import annotations

import logging
import os
import random
from collections.abc import Callable, Sequence
from typing import Any
import torch

from tps_cofolding.tps.path import TPSForwardKernel, TPSPath
from tps_cofolding.tps.shoot_index import ShootIndexConfig, _sample_shoot_index
from tps_cofolding.cvs.batch import _cv_batch
from tps_cofolding.tps.metropolis import _metropolis_mask
from tps_cofolding.tps.splicing import _sigmas_list, _splice_path, _splice_sigmas_list, batched_suffix_for_replica
from tps_cofolding.tps.phase_timing import record_host_read
from tps_cofolding.enhanced.base import CVValue, EnhancedSamplingBias
from tps_cofolding.enhanced.unwrap import as_expanded_score_pt_bias
from tps_cofolding.enhanced.tempering.distribution import drift_shift_scale
from tps_cofolding.enhanced.unwrap import _bias_uses_full_cv, _leading_cv_for_bias
from tps_cofolding.tps.state import RunState, ReplicaState
from tps_cofolding.tps.metropolis import _local_move_accept_factors
from tps_cofolding.tps.generation import _generate_path_chunked, _generate_suffix_chunked, _replica_scale_tensors
from tps_cofolding.enhanced.opes.deposit import (
    _deposit_shared_from_state,
    _journal_and_update_single,
    batched_deposit_slots,
)

logger = logging.getLogger(__name__)

__all__ = [
    "can_batch_cross_replica_shoots",
]


def _shooting_bias_for_replica(
    _replica: ReplicaState,
    explore_bias: EnhancedSamplingBias | None,
) -> EnhancedSamplingBias | None:
    return explore_bias


def can_batch_cross_replica_shoots(
    state: RunState,
    *,
    n_walkers_per_replica: int = 1,
    reshuffle_prob: float = 0.0,
    move_kind: str | None = None,
) -> bool:
    """True when one round can use a single batched ``generate_suffix``.

    Requires walker dim 1 and at least two replicas with matching path
    lengths and identical noise scales. Auxiliary MultiCV biases are
    CV-space only and do not block batching. Score-scale ladders are
    allowed: ``generate_suffix`` receives a per-row ``γ`` vector.

    ``reshuffle_prob`` is accepted for API compatibility but ignored here:
    callers decide per-round whether to reshuffle (which skips batching) vs
    shoot (which may still batch). A nonzero YAML reshuffle rate must not
    disable cross-replica batching on every shoot round.

    ``move_kind`` gates the score-PT expanded bias (``opes_expanded_score_pt``)
    specifically: its acceptance is available in a batched, vectorized form
    (:meth:`~tps_cofolding.enhanced.composite.expanded_ladder.TorchOPESExpandedScorePT.compute_acceptance_factor_from_path_sums_batch`)
    that :func:`_shoot_replicas_cross_batched` uses for ``move_kind in
    ("shoot", "reshuffle")``. The shooting move (``_pcn_replicas_cross_batched``)
    has not been extended to route acceptance through path sums, so any other
    ``move_kind`` (including the ``None`` default used by the DDP dist-shoot
    check) stays on the conservative per-replica ``tps_step`` fallback. A
    per-group (non-shared) expanded ladder -- each replica its own bias instance
    -- never batches: batching would need to average acceptance against the
    wrong replica's ``DeltaF``.
    """
    del reshuffle_prob  # eligibility is structural; reshuffle is per-round
    if int(n_walkers_per_replica) != 1:
        return False
    replicas = state.replicas
    if len(replicas) < 2:
        return False
    expanded_biases = [as_expanded_score_pt_bias(rep.explore_bias) for rep in replicas]
    if any(b is not None for b in expanded_biases):
        if move_kind not in ("shoot", "reshuffle"):
            return False
        first = expanded_biases[0]
        if first is None or not all(b is first for b in expanded_biases):
            return False
    noise_scales = {float(rep.config.noise_scale) for rep in replicas}
    if len(noise_scales) != 1:
        return False
    L0 = replicas[0].path.n_steps
    for replica in replicas:
        if replica.path.trajectory.shape[1] != 1:
            return False
        if replica.path.n_steps != L0:
            return False
    return True


_BATCHED_REPLICA_SHOOT_LOGGED = False


def _batched_pcn_step_eps_overrides(
    replicas: Sequence[ReplicaState],
    *,
    shoot_index: int,
    pcn_config: Any,
    rng: random.Random,
) -> list[torch.Tensor]:
    """Per-suffix-step batched ``step_eps`` overrides for the cross-replica shooting move.

    Each replica's stored noise is first re-standardized against the replica that
    holds it now -- the replica the batched suffix is about to be drawn on -- so a
    path that arrived by a swap is refreshed in its holder's latents.
    """
    from tps_cofolding.tps.shooting import PCNConfig, pcn_refresh_step, replica_base_draws

    cfg = pcn_config if pcn_config is not None else PCNConfig()
    L = replicas[0].path.n_steps
    if any(
        rep.path.step_eps is None or rep.path.step_noise_var is None
        for rep in replicas
    ):
        raise ValueError("the batched shooting move requires step_eps on every replica path")
    k = int(shoot_index)
    held = [
        replica_base_draws(
            rep.path,
            shift=drift_shift_scale(
                score_scale=rep.config.tempering_params[0],
                noise_scale=rep.config.tempering_params[1],
            ),
            noise_scale=rep.config.tempering_params[1],
            start_step=k,
        )
        for rep in replicas
    ]
    overrides: list[torch.Tensor] = []
    for m in range(k, L):
        q_stack = torch.stack(
            [rep.path.step_noise_var[m] for rep in replicas],  # type: ignore[index]
        )
        record_host_read("pcn.q", 1)
        q_list = [float(v) for v in q_stack.detach().reshape(-1).cpu().tolist()]
        rows: list[torch.Tensor] = []
        for idx in range(len(replicas)):
            rows.append(
                pcn_refresh_step(
                    held[idx][m - k],
                    float(cfg.rho),
                    q_list[idx],
                    rng=rng,
                ),
            )
        overrides.append(torch.cat(rows, dim=0))
    return overrides


def _pcn_replicas_cross_batched(
    state: RunState,
    *,
    mc_step: int,
    kernel: TPSForwardKernel,
    cv_fn: Callable[[torch.Tensor], CVValue],
    rng: random.Random,
    leading_ndim: int | None,
    shoot_min_frac: float = 0.0,
    shoot_index_config: ShootIndexConfig | None = None,
    pcn_config: Any | None = None,
    deposit_bias: bool = True,
) -> None:
    """The shooting move of every replica: shared shoot index and one batched suffix."""
    replicas = state.replicas
    r = len(replicas)
    batched_slots = batched_deposit_slots(replicas)
    device = replicas[0].path.trajectory.device
    score_scale, noise_scale = _replica_scale_tensors(
        [rep.config for rep in replicas], device=device,
    )
    from tps_cofolding.tps.shooting import PCNConfig, pcn_refresh_initial, resolve_kernel_initial_sigma

    L = replicas[0].path.n_steps
    cfg = pcn_config if pcn_config is not None else PCNConfig()
    if bool(getattr(cfg, "full_seed", False)):
        k = 0
        sigma_init = resolve_kernel_initial_sigma(kernel)
        x_k = torch.cat(
            [
                pcn_refresh_initial(
                    rep.path.trajectory[0],
                    float(cfg.rho),
                    sigma_init,
                    rng=rng,
                )
                for rep in replicas
            ],
            dim=0,
        )
    else:
        k = (
            _sample_shoot_index(
                L,
                rng,
                shoot_min_frac=shoot_min_frac,
                sigmas=replicas[0].path.sigmas,
                config=shoot_index_config,
                noise_var=replicas[0].path.step_noise_var,
            )
            if L > 1
            else max(L, 0)
        )
        x_k = torch.cat([rep.path.trajectory[k] for rep in replicas], dim=0)
    score_scale = score_scale.to(device=x_k.device)
    noise_scale = noise_scale.to(device=x_k.device)
    step_eps_override = _batched_pcn_step_eps_overrides(
        replicas,
        shoot_index=k,
        pcn_config=pcn_config,
        rng=rng,
    )
    _raw_seed = os.environ.get("TPS_MASTER_SEED", "").strip()
    _master_seed = int(_raw_seed) if _raw_seed else None
    shooting_biases = [
        _shooting_bias_for_replica(rep, rep.explore_bias) for rep in replicas
    ]
    cv_old_list: list[torch.Tensor] = []
    for rep, bias in zip(replicas, shooting_biases, strict=True):
        if bias is None:
            cv_old_list.append(torch.zeros(1, device=x_k.device, dtype=torch.float64))
            continue
        needs_full = _bias_uses_full_cv(bias)
        if rep.cv_committed is None:
            rep.cv_committed = cv_fn(rep.path.terminal)
        elif needs_full:
            flat = rep.cv_committed.reshape(-1) if isinstance(
                rep.cv_committed, torch.Tensor,
            ) else torch.as_tensor(rep.cv_committed).reshape(-1)
            if int(flat.numel()) <= int(leading_ndim or 0):
                rep.cv_committed = cv_fn(rep.path.terminal)
        cv_t = rep.cv_committed
        if not isinstance(cv_t, torch.Tensor):
            cv_t = torch.as_tensor(cv_t, dtype=torch.float64, device=x_k.device)
        cv_old_list.append(cv_t.reshape(-1).to(device=x_k.device, dtype=torch.float64))
    cv_old = torch.stack(cv_old_list, dim=0)
    from tps_cofolding.tps.replay import af3_replay_for_replicas

    suffix = _generate_suffix_chunked(
        kernel,
        x_k,
        start_step=k,
        score_scale=score_scale,
        noise_scale=noise_scale,
        mc_step=mc_step,
        master_seed=_master_seed,
        step_eps_override=step_eps_override,
        replay=af3_replay_for_replicas(
            kernel, [rep.path for rep in replicas], k,
            score_scale=score_scale, noise_scale=noise_scale,
            keep_augmentation=(pcn_config is None or getattr(pcn_config, "augmentation", "keep") == "keep"),
        ),
    )
    suffix_sigmas = _sigmas_list(suffix)
    prefix_sigmas = _sigmas_list(replicas[0].path)
    candidate_sigmas = _splice_sigmas_list(prefix_sigmas, suffix_sigmas, k)
    if suffix.trajectory.shape[1] != r:
        raise RuntimeError(
            f"batched shooting-move generate_suffix returned walker dim "
            f"{suffix.trajectory.shape[1]} != n_replicas {r}",
        )

    candidates: list[TPSPath] = []
    for r_idx, rep in enumerate(replicas):
        suffix_i = batched_suffix_for_replica(suffix, r_idx)
        candidates.append(_splice_path(rep.path, suffix_i, k))

    cand_terminals = torch.cat([c.terminal for c in candidates], dim=0)
    any_bias = any(b is not None for b in shooting_biases)
    accepted_mask = [True] * r
    log_ratios = [0.0] * r
    cv_new: torch.Tensor | None = None
    if any_bias:
        cv_new = _cv_batch(cv_fn, cand_terminals)
        factors = _local_move_accept_factors(
            shooting_biases,
            replicas,
            candidates,
            cv_old,
            cv_new,
            leading_ndim=leading_ndim,
        )
        metro, log_ratio_t = _metropolis_mask(factors, rng)
        accepted_t = metro
        record_host_read("shoot.metropolis", 2)
        accepted_mask = accepted_t.tolist()
        log_ratios = log_ratio_t.detach().tolist()

    for r_idx, rep in enumerate(replicas):
        accepted = bool(accepted_mask[r_idx])
        bias = shooting_biases[r_idx]
        if accepted:
            rep.path = candidates[r_idx]
            if bias is not None and cv_new is not None:
                rep.cv_committed = cv_new[r_idx]
        if deposit_bias and bias is not None and r_idx not in batched_slots:
            committed = rep.cv_committed
            if committed is None:
                committed = cv_old[r_idx]
            cv_dep = (
                _leading_cv_for_bias(committed, leading_ndim=leading_ndim)
                if isinstance(committed, torch.Tensor)
                else committed
            )
            _journal_and_update_single(
                state.deposit_journal,
                replica=rep,
                slot=r_idx,
                bias=bias,
                cv=cv_dep,
                mc_step=mc_step,
                leading_ndim=leading_ndim,
                multithermal_journal=state.multithermal_journal,
            )
        _record_shoot_event(
            state,
            mc_step=mc_step,
            replica_idx=r_idx,
            accepted=accepted,
            log_ratio=float(log_ratios[r_idx]),
            move="pcn",
        )
    if deposit_bias and batched_slots:
        _deposit_shared_from_state(
            state,
            mc_step=mc_step,
            leading_ndim=leading_ndim,
        )


def _shoot_replicas_cross_batched(
    state: RunState,
    *,
    mc_step: int,
    kernel: TPSForwardKernel,
    cv_fn: Callable[[torch.Tensor], CVValue],
    rng: random.Random,
    leading_ndim: int | None,
    shoot_min_frac: float = 0.0,
    shoot_index_config: ShootIndexConfig | None = None,
    reshuffle: bool = False,
    deposit_bias: bool = True,
    pcn_config: Any | None = None,
) -> None:
    """One shared shoot index ``k``; one batched suffix (or full path) for all replicas."""
    global _BATCHED_REPLICA_SHOOT_LOGGED
    replicas = state.replicas
    r = len(replicas)
    batched_slots = batched_deposit_slots(replicas)
    move = "reshuffle" if reshuffle else "shoot"
    if not _BATCHED_REPLICA_SHOOT_LOGGED:
        logger.info(
            "Batching cross-replica %s (n_replicas=%d%s)",
            "generate_path" if reshuffle else "generate_suffix",
            r,
            "" if reshuffle else ", shared shoot index",
        )
        _BATCHED_REPLICA_SHOOT_LOGGED = True
    device = replicas[0].path.trajectory.device
    score_scale, noise_scale = _replica_scale_tensors(
        [rep.config for rep in replicas], device=device,
    )
    _raw_seed = os.environ.get("TPS_MASTER_SEED", "").strip()
    _master_seed = int(_raw_seed) if _raw_seed else None
    shooting_biases = [
        _shooting_bias_for_replica(rep, rep.explore_bias) for rep in replicas
    ]
    if reshuffle:
        k = 0
        suffix = _generate_path_chunked(
            kernel,
            batch_size=r,
            score_scale=score_scale,
            noise_scale=noise_scale,
            mc_step=mc_step,
            master_seed=_master_seed,
        )
        candidate_sigmas = _sigmas_list(suffix)
        x_k = replicas[0].path.terminal
    else:
        L = replicas[0].path.n_steps
        k = (
            _sample_shoot_index(
                L,
                rng,
                shoot_min_frac=shoot_min_frac,
                sigmas=replicas[0].path.sigmas,
                config=shoot_index_config,
                noise_var=replicas[0].path.step_noise_var,
            )
            if L > 1
            else max(L, 0)
        )
        x_k = torch.cat([rep.path.trajectory[k] for rep in replicas], dim=0)  # (R, N, 3)
        score_scale = score_scale.to(device=x_k.device)
        noise_scale = noise_scale.to(device=x_k.device)
        from tps_cofolding.tps.replay import af3_replay_for_replicas

        suffix = _generate_suffix_chunked(
            kernel,
            x_k,
            start_step=k,
            score_scale=score_scale,
            noise_scale=noise_scale,
            mc_step=mc_step,
            master_seed=_master_seed,
            replay=af3_replay_for_replicas(
                kernel, [rep.path for rep in replicas], k,
                score_scale=score_scale, noise_scale=noise_scale,
                keep_augmentation=(pcn_config is None or getattr(pcn_config, "augmentation", "keep") == "keep"),
            ),
        )
        suffix_sigmas = _sigmas_list(suffix)
        prefix_sigmas = _sigmas_list(replicas[0].path)
        candidate_sigmas = _splice_sigmas_list(prefix_sigmas, suffix_sigmas, k)
    if suffix.trajectory.shape[1] != r:
        raise RuntimeError(
            f"batched generate_{'path' if reshuffle else 'suffix'} returned walker dim "
            f"{suffix.trajectory.shape[1]} != n_replicas {r}",
        )

    cv_old_list: list[torch.Tensor] = []
    for rep, bias in zip(replicas, shooting_biases, strict=True):
        if bias is None:
            cv_old_list.append(torch.zeros(1, device=x_k.device, dtype=torch.float64))
            continue
        needs_full = _bias_uses_full_cv(bias)
        if rep.cv_committed is None:
            rep.cv_committed = cv_fn(rep.path.terminal)
        elif needs_full:
            flat = rep.cv_committed.reshape(-1) if isinstance(
                rep.cv_committed, torch.Tensor,
            ) else torch.as_tensor(rep.cv_committed).reshape(-1)
            if int(flat.numel()) <= int(leading_ndim or 0):
                rep.cv_committed = cv_fn(rep.path.terminal)
        cv_t = rep.cv_committed
        if not isinstance(cv_t, torch.Tensor):
            cv_t = torch.as_tensor(cv_t, dtype=torch.float64, device=x_k.device)
        cv_old_list.append(cv_t.reshape(-1).to(device=x_k.device, dtype=torch.float64))
    cv_old = torch.stack(cv_old_list, dim=0)

    candidates: list[TPSPath] = []
    for r_idx, rep in enumerate(replicas):
        suffix_i = batched_suffix_for_replica(suffix, r_idx)
        if reshuffle:
            candidates.append(suffix_i)
        else:
            candidates.append(_splice_path(rep.path, suffix_i, k))

    cand_terminals = torch.cat([c.terminal for c in candidates], dim=0)  # (R, N, 3)
    any_bias = any(b is not None for b in shooting_biases)
    accepted_mask = [True] * r
    log_ratios = [0.0] * r
    cv_new: torch.Tensor | None = None
    if any_bias:
        cv_new = _cv_batch(cv_fn, cand_terminals)
        factors = _local_move_accept_factors(
            shooting_biases,
            replicas,
            candidates,
            cv_old,
            cv_new,
            leading_ndim=leading_ndim,
        )
        metro, log_ratio_t = _metropolis_mask(factors, rng)
        accepted_t = metro
        # Two reads for the whole ladder, independent of replica count.
        record_host_read("shoot.metropolis", 2)
        accepted_mask = accepted_t.tolist()
        log_ratios = log_ratio_t.detach().tolist()

    for r_idx, rep in enumerate(replicas):
        accepted = bool(accepted_mask[r_idx])
        bias = shooting_biases[r_idx]
        if accepted:
            rep.path = candidates[r_idx]
            if bias is not None and cv_new is not None:
                rep.cv_committed = cv_new[r_idx]
        if deposit_bias and bias is not None and r_idx not in batched_slots:
            committed = rep.cv_committed
            if committed is None:
                committed = cv_old[r_idx]
            cv_dep = (
                _leading_cv_for_bias(committed, leading_ndim=leading_ndim)
                if isinstance(committed, torch.Tensor)
                else committed
            )
            _journal_and_update_single(
                state.deposit_journal,
                replica=rep,
                slot=r_idx,
                bias=bias,
                cv=cv_dep,
                mc_step=mc_step,
                leading_ndim=leading_ndim,
                multithermal_journal=state.multithermal_journal,
            )
        _record_shoot_event(
            state,
            mc_step=mc_step,
            replica_idx=r_idx,
            accepted=accepted,
            log_ratio=float(log_ratios[r_idx]),
            move=move,
        )
    if deposit_bias and batched_slots:
        _deposit_shared_from_state(
            state,
            mc_step=mc_step,
            leading_ndim=leading_ndim,
        )


def _adapt_pcn_rho(
    state: RunState,
    *,
    move: str,
    accepted: bool,
    log_ratio: float | None,
) -> None:
    """Robbins–Monro update after a shooting-move Metropolis outcome, once OPES is frozen."""
    from tps_cofolding.enhanced.opes.occupancy_freeze import current_update_until
    from tps_cofolding.tps.shooting import is_pcn_move

    controller = getattr(state, "pcn_rho_controller", None)
    if controller is None or not is_pcn_move(move):
        return
    frozen = current_update_until([rep.explore_bias for rep in state.replicas]) is not None
    delta_v = None if log_ratio is None else -float(log_ratio)
    controller.observe(accepted, frozen=frozen, delta_v=delta_v)


def _live_pcn_config(state: RunState, pcn_config: Any) -> Any:
    """Copy the controller's current ``rho`` onto the frozen config."""
    from tps_cofolding.tps.shooting import PCNConfig

    cfg = pcn_config if pcn_config is not None else PCNConfig()
    controller = getattr(state, "pcn_rho_controller", None)
    if controller is None:
        return cfg
    return PCNConfig(rho=float(controller.rho), full_seed=bool(getattr(cfg, "full_seed", False)))


def _record_shoot_event(
    state: RunState,
    *,
    mc_step: int,
    replica_idx: int,
    accepted: bool,
    log_ratio: float | None,
    n_walkers: int = 1,
    move: str = "shoot",
) -> None:
    progress = state.progress
    progress.n_shoot += 1
    if accepted:
        progress.n_shoot_accepted += 1
    per_rep = progress.per_replica[replica_idx]
    per_rep["n_shoot"] += 1
    if accepted:
        per_rep["n_shoot_accepted"] += 1
    if state.event_stats is not None:
        event: dict[str, Any] = {
            "step": mc_step,
            "replica": replica_idx,
            "accepted": accepted,
            "move": str(move),
        }
        if log_ratio is not None:
            event["log_ratio"] = log_ratio
        if n_walkers != 1:
            event["n_walkers"] = n_walkers
        state.event_stats.append(event)
    _adapt_pcn_rho(state, move=str(move), accepted=accepted, log_ratio=log_ratio)
