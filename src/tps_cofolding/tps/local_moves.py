"""Cross-replica batched local moves (correlated shooting, plain shooting, regeneration).

Paper: Eqs. (6)-(9) [eq:main-pcn, eq:main-proposal, eq:main-mh-ratio, eq:main-accept];
SI Alg. S4 [alg:tps-opes]; SI Alg. S6 [alg:replica-exchange].
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import dataclasses
import logging
import os
import random
from typing import Any

import torch

from tps_cofolding.cvs.batch import _cv_batch
from tps_cofolding.enhanced.base import CVValue, EnhancedSamplingBias
from tps_cofolding.enhanced.opes.deposit import (
    _deposit_shared_from_state,
    _journal_and_update_single,
    batched_deposit_slots,
)
from tps_cofolding.enhanced.unwrap import (
    _bias_uses_full_cv,
    _leading_cv_for_bias,
    as_expanded_score_pt_bias,
)
from tps_cofolding.tps.generation import (
    _generate_path_chunked,
    _generate_suffix_chunked,
    _replica_scale_tensors,
)
from tps_cofolding.tps.metropolis import _local_move_accept_factors, _metropolis_mask
from tps_cofolding.tps.path import TPSForwardKernel, TPSPath
from tps_cofolding.tps.phase_timing import record_host_read
from tps_cofolding.tps.ragged_shoot import (
    _batched_pcn_step_eps_overrides,
    _generate_suffixes_ragged,
    _ragged_pcn_overrides,
    _ragged_prefix_velocities,
)
from tps_cofolding.tps.shoot_index import ShootIndexConfig, _sample_shoot_index
from tps_cofolding.tps.splicing import _splice_path, batched_suffix_for_replica
from tps_cofolding.tps.state import ReplicaState, RunState

logger = logging.getLogger(__name__)

__all__ = [
    "_batched_pcn_step_eps_overrides",
    "_deposit_auxiliary_biases",
    "_generate_suffixes_ragged",
    "_live_pcn_config",
    "_pcn_replicas_cross_batched",
    "_ragged_pcn_overrides",
    "_ragged_prefix_velocities",
    "_record_shoot_event",
    "_shoot_replicas_cross_batched",
    "_shooting_bias_for_replica",
    "can_batch_cross_replica_shoots",
]

_BATCHED_REPLICA_SHOOT_LOGGED = False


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
    """Return True when one round can execute a single cross-replica batched rollout."""
    del reshuffle_prob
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


def _core_atom_mask(
    kernel: TPSForwardKernel,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    """Real-atom mask ``[1, N_atom]`` or ``[B, N_atom]`` from an Algorithm 18 core."""
    from tps_cofolding.tps.replay import af3_core_of

    core = af3_core_of(kernel)
    if core is None or not hasattr(core, "_mask_terms"):
        return None
    mask, _mask_3, _count = core._mask_terms(device, dtype)
    return mask


def _prepare_batched_cv_old(
    replicas: Sequence[ReplicaState],
    shooting_biases: Sequence[EnhancedSamplingBias | None],
    cv_fn: Callable[[torch.Tensor], CVValue],
    *,
    leading_ndim: int | None,
    device: torch.device,
) -> torch.Tensor:
    """Assemble ``[R, D_cv]`` committed CVs across replicas, refreshing full CVs for walls/aux."""
    raw_rows: list[torch.Tensor | None] = []
    width = 1
    for rep, bias in zip(replicas, shooting_biases, strict=True):
        has_aux = bool(rep.auxiliary_biases)
        if bias is None and not has_aux:
            raw_rows.append(None)
            continue
        needs_full = (bias is not None and _bias_uses_full_cv(bias)) or has_aux
        if rep.cv_committed is None:
            rep.cv_committed = cv_fn(rep.path.terminal)
        elif needs_full:
            flat = (
                rep.cv_committed.reshape(-1)
                if isinstance(rep.cv_committed, torch.Tensor)
                else torch.as_tensor(rep.cv_committed).reshape(-1)
            )
            if int(flat.numel()) <= int(leading_ndim or 0):
                rep.cv_committed = cv_fn(rep.path.terminal)
        cv_t = rep.cv_committed
        if not isinstance(cv_t, torch.Tensor):
            cv_t = torch.as_tensor(cv_t, dtype=torch.float64, device=device)
        row = cv_t.reshape(-1).to(device=device, dtype=torch.float64)
        width = max(width, int(row.numel()))
        raw_rows.append(row)
    return torch.stack(
        [
            row if row is not None else torch.zeros(width, device=device, dtype=torch.float64)
            for row in raw_rows
        ],
        dim=0,
    )  # [R, D_cv]


def _deposit_auxiliary_biases(
    replicas: Sequence[ReplicaState],
    *,
    cv_fallback: torch.Tensor | None,
    mc_step: int,
) -> None:
    """Update per-replica ``auxiliary_biases``, batching shared multi-walker instances."""
    if not any(bool(rep.auxiliary_biases) for rep in replicas):
        return
    groups: dict[int, tuple[Any, list[torch.Tensor], list[int]]] = {}
    for r_idx, rep in enumerate(replicas):
        if not rep.auxiliary_biases:
            continue
        committed = rep.cv_committed
        if committed is None and cv_fallback is not None:
            committed = cv_fallback[r_idx]
        if committed is None:
            continue
        row = (
            committed.reshape(-1)
            if isinstance(committed, torch.Tensor)
            else torch.as_tensor(committed, dtype=torch.float64).reshape(-1)
        )
        for aux in rep.auxiliary_biases:
            entry = groups.get(id(aux))
            if entry is None:
                groups[id(aux)] = (aux, [row], [int(rep.walker_idx)])
            else:
                entry[1].append(row)
                entry[2].append(int(rep.walker_idx))
    for aux, rows, walker_ids in groups.values():
        ub = getattr(aux, "update_batch", None)
        if len(rows) > 1 and callable(ub):
            dev = rows[0].device
            stacked = torch.stack([r.to(device=dev, dtype=torch.float64) for r in rows], dim=0)
            ub(stacked, mc_step, walker_ids=walker_ids)
        else:
            for r in rows:
                aux.update(r, mc_step)


def _draw_walker_shoot_starts(
    replicas: Sequence[ReplicaState],
    *,
    kernel: TPSForwardKernel,
    rng: random.Random,
    shoot_min_frac: float,
    shoot_index_config: ShootIndexConfig | None,
    refresh_initial_at_zero: bool,
    x0_refresh_rho: float,
) -> tuple[list[int], list[torch.Tensor]]:
    """Sample independent shooting indices ``k_r`` (Eq. (7)) and optional ``x_0`` refresh (Eq. (6))."""
    from tps_cofolding.tps.shooting import pcn_refresh_initial, try_resolve_kernel_initial_sigma

    L = replicas[0].path.n_steps
    sigmas_host = (
        replicas[0].path.sigmas.detach().cpu().tolist()
        if replicas[0].path.sigmas is not None
        else None
    )
    nv_host = (
        replicas[0].path.step_noise_var.detach().cpu().tolist()
        if replicas[0].path.step_noise_var is not None
        else None
    )
    k_list = [
        (
            _sample_shoot_index(
                L,
                rng,
                shoot_min_frac=shoot_min_frac,
                sigmas=sigmas_host,
                config=shoot_index_config,
                noise_var=nv_host,
            )
            if L > 1
            else max(L, 0)
        )
        for _ in replicas
    ]
    zero_ids = [idx for idx, k_i in enumerate(k_list) if k_i == 0]
    sigma_init = (
        try_resolve_kernel_initial_sigma(kernel)
        if refresh_initial_at_zero and zero_ids
        else None
    )
    x_starts: list[torch.Tensor] = [
        rep.path.trajectory[k_i] for rep, k_i in zip(replicas, k_list, strict=True)
    ]
    if zero_ids and sigma_init is not None:
        x0_batch = torch.cat([replicas[i].path.trajectory[0] for i in zero_ids], dim=0)  # [B_zero, N_atom, 3]
        x0_refreshed = pcn_refresh_initial(x0_batch, float(x0_refresh_rho), sigma_init, rng=rng)
        for local_i, global_i in enumerate(zero_ids):
            x_starts[global_i] = x0_refreshed[local_i : local_i + 1]
    return k_list, x_starts


def _accept_commit_and_deposit_batch(
    state: RunState,
    *,
    candidates: Sequence[TPSPath],
    shooting_biases: Sequence[EnhancedSamplingBias | None],
    cv_fn: Callable[[torch.Tensor], CVValue],
    cv_old: torch.Tensor,
    batched_slots: frozenset[int],
    rng: random.Random,
    mc_step: int,
    leading_ndim: int | None,
    deposit_bias: bool,
    move: str,
) -> None:
    """Metropolis test (Eq. (9)), path/CV commitment, and OPES deposition (SI Alg. S4 / Alg. S6)."""
    replicas = state.replicas
    r = len(replicas)
    cand_terminals = torch.cat([c.terminal for c in candidates], dim=0)  # [R, N_atom, 3]
    finite_term = torch.isfinite(cand_terminals.reshape(r, -1)).all(dim=1)
    any_bias = any(b is not None for b in shooting_biases) or any(
        bool(rep.auxiliary_biases) for rep in replicas
    )
    accepted_mask = [True] * r
    log_ratios = [0.0] * r
    cv_new: torch.Tensor | None = None
    if any_bias:
        from tps_cofolding.enhanced.unwrap import active_cv_finite_mask

        cv_new = _cv_batch(cv_fn, cand_terminals)  # [R, D_cv]
        all_aux = [aux for rep in replicas for aux in rep.auxiliary_biases]
        finite_cv = active_cv_finite_mask(
            cv_new,
            leading_ndim=leading_ndim,
            biases=shooting_biases,
            auxiliary_biases=all_aux,
        )
        # Eq. (9): a(Omega, Omega') = min(1, exp(V(s_L) - V(s'_L)))  [R]
        factors = _local_move_accept_factors(
            shooting_biases,
            replicas,
            candidates,
            cv_old,
            cv_new,
            leading_ndim=leading_ndim,
        )
        factors = torch.where(finite_term & finite_cv, factors, torch.zeros_like(factors))
        accepted_t, log_ratio_t = _metropolis_mask(factors, rng)
        record_host_read("shoot.metropolis", 2)
        accepted_mask = accepted_t.tolist()
        log_ratios = log_ratio_t.detach().tolist()
    elif not bool(finite_term.all()):
        accepted_mask = finite_term.tolist()
        log_ratios = [0.0 if ok else float("-inf") for ok in accepted_mask]

    for r_idx, rep in enumerate(replicas):
        accepted = bool(accepted_mask[r_idx])
        bias = shooting_biases[r_idx]
        if accepted:
            rep.path = candidates[r_idx]
            rep.cv_committed = cv_new[r_idx] if cv_new is not None else None
        if deposit_bias and bias is not None and r_idx not in batched_slots:
            committed = rep.cv_committed if rep.cv_committed is not None else cv_old[r_idx]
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
        _deposit_shared_from_state(state, mc_step=mc_step, leading_ndim=leading_ndim)
    if deposit_bias:
        _deposit_auxiliary_biases(replicas, cv_fallback=cv_old, mc_step=mc_step)


def _master_seed_from_env() -> int | None:
    raw_seed = os.environ.get("TPS_MASTER_SEED", "").strip()
    return int(raw_seed) if raw_seed else None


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
    """Correlated shooting move batched across all replicas (Paper: Eqs. (6)-(9))."""
    from tps_cofolding.tps.replay import af3_core_uses_identity_augmentation, af3_replay_for_replicas
    from tps_cofolding.tps.shooting import (
        AUGMENTATION_PCN,
        PCNConfig,
        pcn_refresh_initial,
        resolve_kernel_initial_sigma,
        try_resolve_kernel_initial_sigma,
    )

    replicas = state.replicas
    r = len(replicas)
    L = replicas[0].path.n_steps
    batched_slots = batched_deposit_slots(replicas)
    device = replicas[0].path.trajectory.device
    score_scale, noise_scale = _replica_scale_tensors(
        [rep.config for rep in replicas], device=device,
    )
    cfg = pcn_config if pcn_config is not None else PCNConfig()
    independent_k = (
        shoot_index_config is not None
        and bool(getattr(shoot_index_config, "independent_shoot_index", False))
        and not bool(getattr(cfg, "full_seed", False))
    )
    master_seed = _master_seed_from_env()
    shooting_biases = [_shooting_bias_for_replica(rep, rep.explore_bias) for rep in replicas]
    aug_mode = str(getattr(cfg, "augmentation", AUGMENTATION_PCN)).lower()

    if independent_k:
        k_list, x_starts = _draw_walker_shoot_starts(
            replicas,
            kernel=kernel,
            rng=rng,
            shoot_min_frac=shoot_min_frac,
            shoot_index_config=shoot_index_config,
            refresh_initial_at_zero=bool(getattr(cfg, "should_refresh_initial_at_zero", False)),
            x0_refresh_rho=float(cfg.rho),
        )
        target_dev = x_starts[0].device
        score_scale = score_scale.to(device=target_dev)
        noise_scale = noise_scale.to(device=target_dev)
        packed_overrides = _ragged_pcn_overrides(
            replicas,
            start_steps=k_list,
            pcn_config=cfg,
            aug_mode=aug_mode,
            rng=rng,
            atom_mask=_core_atom_mask(kernel, device=target_dev, dtype=x_starts[0].dtype),
            identity_augmentation=af3_core_uses_identity_augmentation(kernel),
        )
        prefix_vels = _ragged_prefix_velocities(
            kernel, replicas, k_list, score_scale=score_scale, noise_scale=noise_scale,
        )
        cv_old = _prepare_batched_cv_old(
            replicas, shooting_biases, cv_fn, leading_ndim=leading_ndim, device=target_dev,
        )
        suffixes: list[Any] = list(
            _generate_suffixes_ragged(
                kernel,
                x_starts,
                k_list,
                end_step=L,
                score_scale=score_scale,
                noise_scale=noise_scale,
                mc_step=mc_step,
                master_seed=master_seed,
                packed_overrides=packed_overrides,
                prefix_velocities=prefix_vels,
            )
        )
        del packed_overrides, prefix_vels
        candidates = []
        for r_idx, rep in enumerate(replicas):
            candidates.append(_splice_path(rep.path, suffixes[r_idx], k_list[r_idx]))
            suffixes[r_idx] = None
        del suffixes
    else:
        if bool(getattr(cfg, "full_seed", False)):
            k = 0
            sigma_init = resolve_kernel_initial_sigma(kernel)
            x_k = pcn_refresh_initial(
                torch.cat([rep.path.trajectory[0] for rep in replicas], dim=0),
                float(cfg.rho),
                sigma_init,
                rng=rng,
            )  # [R, N_atom, 3]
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
            sigma_init = (
                try_resolve_kernel_initial_sigma(kernel)
                if k == 0 and bool(getattr(cfg, "should_refresh_initial_at_zero", False))
                else None
            )
            if sigma_init is not None:
                x_k = pcn_refresh_initial(
                    torch.cat([rep.path.trajectory[0] for rep in replicas], dim=0),
                    float(cfg.rho),
                    sigma_init,
                    rng=rng,
                )
            else:
                x_k = torch.cat([rep.path.trajectory[k] for rep in replicas], dim=0)  # [R, N_atom, 3]
        score_scale = score_scale.to(device=x_k.device)
        noise_scale = noise_scale.to(device=x_k.device)
        replay = af3_replay_for_replicas(
            kernel,
            [rep.path for rep in replicas],
            k,
            score_scale=score_scale,
            noise_scale=noise_scale,
            augmentation=aug_mode,
            rho=float(cfg.rho),
            rng=rng,
        )
        step_rot_new = (
            [entry[0] for entry in replay["step_aug_override"]]
            if aug_mode == AUGMENTATION_PCN and "step_aug_override" in replay
            else None
        )
        step_eps_override = _batched_pcn_step_eps_overrides(
            replicas,
            shoot_index=k,
            pcn_config=cfg,
            rng=rng,
            step_rot_new=step_rot_new,
            atom_mask=_core_atom_mask(kernel, device=x_k.device, dtype=x_k.dtype),
        )
        cv_old = _prepare_batched_cv_old(
            replicas, shooting_biases, cv_fn, leading_ndim=leading_ndim, device=x_k.device,
        )
        suffix = _generate_suffix_chunked(
            kernel,
            x_k,
            start_step=k,
            score_scale=score_scale,
            noise_scale=noise_scale,
            mc_step=mc_step,
            master_seed=master_seed,
            step_eps_override=step_eps_override,
            replay=replay,
        )
        if suffix.trajectory.shape[1] != r:
            raise RuntimeError(
                f"batched shooting-move generate_suffix returned walker dim "
                f"{suffix.trajectory.shape[1]} != n_replicas {r}",
            )
        candidates = [
            _splice_path(rep.path, batched_suffix_for_replica(suffix, r_idx), k)
            for r_idx, rep in enumerate(replicas)
        ]

    _accept_commit_and_deposit_batch(
        state,
        candidates=candidates,
        shooting_biases=shooting_biases,
        cv_fn=cv_fn,
        cv_old=cv_old,
        batched_slots=batched_slots,
        rng=rng,
        mc_step=mc_step,
        leading_ndim=leading_ndim,
        deposit_bias=deposit_bias,
        move="pcn",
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
    """Plain suffix shooting (``rho = 0``) or full path regeneration across all replicas."""
    global _BATCHED_REPLICA_SHOOT_LOGGED
    from tps_cofolding.tps.replay import af3_core_uses_identity_augmentation, af3_replay_for_replicas
    from tps_cofolding.tps.shooting import (
        AUGMENTATION_KEEP,
        AUGMENTATION_PCN,
        AUGMENTATION_REDRAW,
        pcn_refresh_initial,
        try_resolve_kernel_initial_sigma,
    )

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
    master_seed = _master_seed_from_env()
    shooting_biases = [_shooting_bias_for_replica(rep, rep.explore_bias) for rep in replicas]
    raw_aug = (
        AUGMENTATION_KEEP
        if pcn_config is None
        else str(getattr(pcn_config, "augmentation", AUGMENTATION_KEEP)).lower()
    )
    shoot_aug_mode = AUGMENTATION_REDRAW if raw_aug == AUGMENTATION_PCN else raw_aug
    independent_k = (
        not reshuffle
        and shoot_index_config is not None
        and bool(getattr(shoot_index_config, "independent_shoot_index", False))
    )

    if reshuffle:
        # Eq. (4): draw independent full paths under mu_0 (or tempered replica prior)
        suffix = _generate_path_chunked(
            kernel,
            batch_size=r,
            score_scale=score_scale,
            noise_scale=noise_scale,
            mc_step=mc_step,
            master_seed=master_seed,
        )
        if suffix.trajectory.shape[1] != r:
            raise RuntimeError(
                f"batched generate_path returned walker dim "
                f"{suffix.trajectory.shape[1]} != n_replicas {r}",
            )
        target_dev = replicas[0].path.terminal.device
        candidates = [batched_suffix_for_replica(suffix, r_idx) for r_idx in range(r)]
    elif independent_k:
        L = replicas[0].path.n_steps
        refresh_x0 = pcn_config is not None and bool(
            getattr(pcn_config, "should_refresh_initial_at_zero", False),
        )
        k_list, x_starts = _draw_walker_shoot_starts(
            replicas,
            kernel=kernel,
            rng=rng,
            shoot_min_frac=shoot_min_frac,
            shoot_index_config=shoot_index_config,
            refresh_initial_at_zero=refresh_x0,
            x0_refresh_rho=0.0,
        )
        target_dev = x_starts[0].device
        score_scale = score_scale.to(device=target_dev)
        noise_scale = noise_scale.to(device=target_dev)
        aug_overrides: list[list[Any] | None] | None = None
        if (
            shoot_aug_mode == AUGMENTATION_KEEP
            and not af3_core_uses_identity_augmentation(kernel)
            and all(rep.path.step_rot is not None and not rep.path.step_aug_identity for rep in replicas)
        ):
            aug_overrides = [
                [
                    (
                        rep.path.step_rot[s],  # type: ignore[index]
                        rep.path.step_trans[s],  # type: ignore[index]
                        *((rep.path.step_quat[s],) if rep.path.step_quat is not None else ()),
                    )
                    for s in range(k_i, L)
                ]
                for rep, k_i in zip(replicas, k_list, strict=True)
            ]
        prefix_vels = _ragged_prefix_velocities(
            kernel, replicas, k_list, score_scale=score_scale, noise_scale=noise_scale,
        )
        suffixes_sh: list[Any] = list(
            _generate_suffixes_ragged(
                kernel,
                x_starts,
                k_list,
                end_step=L,
                score_scale=score_scale,
                noise_scale=noise_scale,
                mc_step=mc_step,
                master_seed=master_seed,
                aug_overrides=aug_overrides,
                prefix_velocities=prefix_vels,
            )
        )
        del aug_overrides, prefix_vels
        candidates = []
        for r_idx, rep in enumerate(replicas):
            candidates.append(_splice_path(rep.path, suffixes_sh[r_idx], k_list[r_idx]))
            suffixes_sh[r_idx] = None
        del suffixes_sh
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
        sigma_init = (
            try_resolve_kernel_initial_sigma(kernel)
            if k == 0
            and pcn_config is not None
            and bool(getattr(pcn_config, "should_refresh_initial_at_zero", False))
            else None
        )
        if sigma_init is not None:
            x_k = torch.cat(
                [pcn_refresh_initial(rep.path.trajectory[0], 0.0, sigma_init, rng=rng) for rep in replicas],
                dim=0,
            )
        else:
            x_k = torch.cat([rep.path.trajectory[k] for rep in replicas], dim=0)  # [R, N_atom, 3]
        target_dev = x_k.device
        score_scale = score_scale.to(device=target_dev)
        noise_scale = noise_scale.to(device=target_dev)
        suffix = _generate_suffix_chunked(
            kernel,
            x_k,
            start_step=k,
            score_scale=score_scale,
            noise_scale=noise_scale,
            mc_step=mc_step,
            master_seed=master_seed,
            replay=af3_replay_for_replicas(
                kernel,
                [rep.path for rep in replicas],
                k,
                score_scale=score_scale,
                noise_scale=noise_scale,
                augmentation=shoot_aug_mode,
            ),
        )
        if suffix.trajectory.shape[1] != r:
            raise RuntimeError(
                f"batched generate_suffix returned walker dim "
                f"{suffix.trajectory.shape[1]} != n_replicas {r}",
            )
        candidates = [
            _splice_path(rep.path, batched_suffix_for_replica(suffix, r_idx), k)
            for r_idx, rep in enumerate(replicas)
        ]

    cv_old = _prepare_batched_cv_old(
        replicas, shooting_biases, cv_fn, leading_ndim=leading_ndim, device=target_dev,
    )
    _accept_commit_and_deposit_batch(
        state,
        candidates=candidates,
        shooting_biases=shooting_biases,
        cv_fn=cv_fn,
        cv_old=cv_old,
        batched_slots=batched_slots,
        rng=rng,
        mc_step=mc_step,
        leading_ndim=leading_ndim,
        deposit_bias=deposit_bias,
        move=move,
    )


def _adapt_pcn_rho(
    state: RunState,
    *,
    move: str,
    accepted: bool,
    log_ratio: float | None,
) -> None:
    """Robbins-Monro update of correlation ``rho`` after a shooting outcome once OPES is frozen."""
    from tps_cofolding.enhanced.opes.occupancy_freeze import current_update_until
    from tps_cofolding.tps.shooting import is_pcn_move

    controller = getattr(state, "pcn_rho_controller", None)
    if controller is None or not is_pcn_move(move):
        return
    frozen = current_update_until([rep.explore_bias for rep in state.replicas]) is not None
    delta_v = None if log_ratio is None else -float(log_ratio)
    controller.observe(accepted, frozen=frozen, delta_v=delta_v)


def _live_pcn_config(state: RunState, pcn_config: Any) -> Any:
    """Copy the Robbins-Monro controller's live ``rho`` onto the frozen shooting config."""
    from tps_cofolding.tps.shooting import PCNConfig

    cfg = pcn_config if pcn_config is not None else PCNConfig()
    controller = getattr(state, "pcn_rho_controller", None)
    if controller is None:
        return cfg
    return dataclasses.replace(cfg, rho=float(controller.rho))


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
