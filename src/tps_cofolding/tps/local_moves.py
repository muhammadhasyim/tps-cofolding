"""The batched shooting moves over all slots, their bookkeeping."""

from __future__ import annotations

import dataclasses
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
from tps_cofolding.tps.splicing import _splice_path, batched_suffix_for_replica
from tps_cofolding.tps.phase_timing import record_host_read
from tps_cofolding.enhanced.base import CVValue, EnhancedSamplingBias
from tps_cofolding.enhanced.unwrap import as_expanded_score_pt_bias
from tps_cofolding.enhanced.tempering.distribution import drift_shift_scale
from tps_cofolding.enhanced.unwrap import _bias_uses_full_cv, _leading_cv_for_bias
from tps_cofolding.tps.state import RunState, ReplicaState
from tps_cofolding.tps.metropolis import _local_move_accept_factors
from tps_cofolding.tps.generation import (
    _generate_path_chunked,
    _generate_suffix_chunked,
    _replica_scale_tensors,
    cross_replica_shoot_batch_cap,
)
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


def _core_atom_mask(
    kernel: TPSForwardKernel,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    """Real-atom mask ``(1, N)`` or ``(B, N)`` from an Algorithm 18 core, else ``None``."""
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
    """Build ``(R, D)`` ``cv_old`` across replicas, refreshing full CVs for walls/aux biases."""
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
    )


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
        if isinstance(committed, torch.Tensor):
            row = committed.reshape(-1)
        else:
            row = torch.as_tensor(committed, dtype=torch.float64).reshape(-1)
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


def _batched_pcn_step_eps_overrides(
    replicas: Sequence[ReplicaState],
    *,
    shoot_index: int,
    pcn_config: Any,
    rng: random.Random,
    step_rot_new: list[torch.Tensor] | None = None,
    atom_mask: torch.Tensor | None = None,
) -> list[torch.Tensor]:
    """Per-suffix-step batched ``step_eps`` overrides for the cross-replica shooting move.

    Each replica's stored noise is first re-standardized against the replica that
    holds it now -- the replica the batched suffix is about to be drawn on -- so a
    path that arrived by a swap is refreshed in its holder's latents. When
    ``step_rot_new`` is supplied (under ``augmentation: pcn``), each noisy step's
    base draw is co-rotated from ``R_old`` into ``R_new`` before mixing.
    """
    from tps_cofolding.tps.shooting import (
        PCNConfig,
        pcn_refresh_step,
        pcn_refresh_step_with_rotation,
        replica_base_draws,
    )

    cfg = pcn_config if pcn_config is not None else PCNConfig()
    L = replicas[0].path.n_steps
    if any(
        rep.path.step_eps is None or rep.path.step_noise_var is None
        for rep in replicas
    ):
        raise ValueError("the batched shooting move requires step_eps on every replica path")
    k = int(shoot_index)
    n_suff = L - k
    if n_suff <= 0:
        return []
    held = [
        replica_base_draws(
            rep.path,
            shift=drift_shift_scale(
                score_scale=rep.config.tempering_params[0],
                noise_scale=rep.config.tempering_params[1],
            ),
            noise_scale=rep.config.tempering_params[1],
            start_step=k,
            atom_mask=atom_mask,
        )
        for rep in replicas
    ]
    q_mat = torch.stack(
        [rep.path.step_noise_var[k:L].reshape(n_suff) for rep in replicas], dim=1,  # type: ignore[index]
    )
    record_host_read("pcn.q", 1)
    co_rotate = (
        step_rot_new is not None
        and all(rep.path.step_rot is not None and not rep.path.step_aug_identity for rep in replicas)
    )
    if co_rotate:
        assert step_rot_new is not None
        held_all = torch.cat(held, dim=1).contiguous()
        q_col0 = q_mat[:, 0].detach().cpu().tolist()
        uniform_q = bool((q_mat == q_mat[:, :1]).all().item())
        rot_old_all = torch.cat(
            [rep.path.step_rot[k:L] for rep in replicas], dim=1,  # type: ignore[index]
        ).contiguous()
        gen = torch.Generator(device=held_all.device)
        gen.manual_seed(int(rng.getrandbits(63)))
        rho_f = float(cfg.rho)
        overrides: list[torch.Tensor] = []
        for offset in range(n_suff):
            q_step: float | torch.Tensor = float(q_col0[offset]) if uniform_q else q_mat[offset]
            overrides.append(
                pcn_refresh_step_with_rotation(
                    held_all[offset],
                    rho_f,
                    q_step,
                    rot_old=rot_old_all[offset],
                    rot_new=step_rot_new[offset],
                    generator=gen,
                ),
            )
        return overrides

    q_rows = q_mat.detach().cpu().tolist()
    overrides = []
    for offset in range(n_suff):
        q_list = q_rows[offset]
        rows: list[torch.Tensor] = []
        for idx in range(len(replicas)):
            rows.append(
                pcn_refresh_step(
                    held[idx][offset],
                    float(cfg.rho),
                    float(q_list[idx]),
                    rng=rng,
                ),
            )
        overrides.append(torch.cat(rows, dim=0))
    return overrides


def _generate_suffixes_ragged(
    kernel: TPSForwardKernel,
    x_starts: Sequence[torch.Tensor],
    start_steps: Sequence[int],
    *,
    end_step: int,
    score_scale: torch.Tensor,
    noise_scale: torch.Tensor,
    mc_step: int | None = None,
    master_seed: int | None = None,
    eps_overrides: Sequence[Sequence[torch.Tensor] | None] | None = None,
    aug_overrides: Sequence[Sequence[Any] | None] | None = None,
    packed_overrides: Any | None = None,
    prefix_velocities: Sequence[torch.Tensor | None] | None = None,
) -> list[TPSPath]:
    """Generate per-walker suffixes with independent ``start_steps[r]``.

    On Algorithm 18 cores (without an atom-permutation wrapper), batches all
    active walkers ``start_steps[r] <= s`` at each step ``s`` into a single GPU
    denoiser call via :func:`af3_segment_ragged`. On other kernels, groups
    walkers sharing the same ``k_r`` and calls :func:`_generate_suffix_chunked`.
    """
    from tps_cofolding.diffusion.segment import af3_segment_ragged
    from tps_cofolding.tps.replay import af3_core_of

    n = len(x_starts)
    if n == 0:
        return []
    core = af3_core_of(kernel)
    if core is not None and not hasattr(kernel, "permutation"):
        inner = getattr(kernel, "inner", kernel)
        ensure = getattr(inner, "_ensure_schedule", None)
        if callable(ensure):
            ensure()
        sched_power = float(getattr(inner, "_schedule_power", 0.0))
        return af3_segment_ragged(
            core,
            x_starts,
            start_steps,
            end_step,
            noise_scale=noise_scale,
            score_scale=score_scale,
            schedule_power=sched_power,
            eps_overrides=eps_overrides,
            aug_overrides=aug_overrides,
            packed_overrides=packed_overrides,
            prefix_velocities=prefix_velocities,
            batch_cap=cross_replica_shoot_batch_cap(),
        )

    sorted_pos: dict[int, int] | None = None
    if packed_overrides is not None:
        sorted_pos = {orig_r: j for j, orig_r in enumerate(packed_overrides.order)}
    groups: dict[int, list[int]] = {}
    for idx, k_r in enumerate(start_steps):
        groups.setdefault(int(k_r), []).append(idx)
    out: list[TPSPath | None] = [None] * n
    for k_r, member_ids in groups.items():
        idx_t = torch.tensor(member_ids, device=x_starts[0].device, dtype=torch.long)
        x_grp = torch.cat([x_starts[i] for i in member_ids], dim=0)
        g_grp = score_scale.index_select(0, idx_t)
        c_grp = noise_scale.index_select(0, idx_t)
        n_suff = int(end_step) - k_r
        eps_grp: list[torch.Tensor] | None = None
        if packed_overrides is not None and packed_overrides.eps is not None and sorted_pos is not None:
            pos_t = torch.tensor(
                [sorted_pos[i] for i in member_ids], device=packed_overrides.eps.device, dtype=torch.long,
            )
            off = k_r - packed_overrides.k_min
            eps_slice = packed_overrides.eps[off : off + n_suff].index_select(1, pos_t)
            eps_grp = [eps_slice[j] for j in range(n_suff)]
        elif eps_overrides is not None and all(eps_overrides[i] is not None for i in member_ids):
            eps_grp = [
                torch.cat([eps_overrides[i][j] for i in member_ids], dim=0)  # type: ignore[index]
                for j in range(n_suff)
            ]
        replay_grp: dict[str, Any] = {}
        if packed_overrides is not None and packed_overrides.rot is not None and sorted_pos is not None:
            pos_t = torch.tensor(
                [sorted_pos[i] for i in member_ids], device=packed_overrides.rot.device, dtype=torch.long,
            )
            off = k_r - packed_overrides.k_min
            rot_slice = packed_overrides.rot[off : off + n_suff].index_select(1, pos_t)
            trans_slice = packed_overrides.trans[off : off + n_suff].index_select(1, pos_t)
            if packed_overrides.quat is not None:
                quat_slice = packed_overrides.quat[off : off + n_suff].index_select(1, pos_t)
                replay_grp["step_aug_override"] = [
                    (rot_slice[j], trans_slice[j], quat_slice[j]) for j in range(n_suff)
                ]
            else:
                replay_grp["step_aug_override"] = [
                    (rot_slice[j], trans_slice[j]) for j in range(n_suff)
                ]
        elif aug_overrides is not None and all(aug_overrides[i] is not None for i in member_ids):
            replay_grp["step_aug_override"] = [
                tuple(
                    torch.cat([aug_overrides[i][j][slot] for i in member_ids], dim=0)  # type: ignore[index]
                    for slot in range(len(aug_overrides[member_ids[0]][j]))  # type: ignore[index]
                )
                for j in range(n_suff)
            ]
        if prefix_velocities is not None and all(prefix_velocities[i] is not None for i in member_ids):
            replay_grp["prefix_velocity"] = torch.cat(
                [prefix_velocities[i] for i in member_ids], dim=0,  # type: ignore[misc]
            )
        suff_grp = _generate_suffix_chunked(
            kernel,
            x_grp,
            start_step=k_r,
            score_scale=g_grp,
            noise_scale=c_grp,
            mc_step=mc_step,
            master_seed=master_seed,
            step_eps_override=eps_grp,
            replay=replay_grp or None,
        )
        for local_i, global_i in enumerate(member_ids):
            out[global_i] = batched_suffix_for_replica(suff_grp, local_i)
    return [p for p in out if p is not None]


def _ragged_pcn_overrides(
    replicas: Sequence[ReplicaState],
    *,
    start_steps: Sequence[int],
    pcn_config: Any,
    aug_mode: str,
    rng: random.Random,
    atom_mask: torch.Tensor | None = None,
    identity_augmentation: bool = False,
) -> Any:
    """Contiguous L2-cache-friendly GPU pCN overrides for independent ``start_steps``.

    Sorts walkers once by ascending ``start_steps`` so active walkers at every
    step ``s`` occupy a zero-copy contiguous prefix ``[:n_active]``. Small SE(3)
    tensors ``(n_span, W, 3, 3)`` are refreshed in one batched GPU call; large
    ``(n_span, W, N, 3)`` noise tensors are refreshed step-by-step in-place on
    the contiguous ``[:n_active]`` prefix using a single shared ``torch.Generator``.
    """
    from tps_cofolding.diffusion.augmentation import sample_quat_gaussian_from_rotation
    from tps_cofolding.diffusion.segment import PackedRaggedOverrides
    from tps_cofolding.tps.shooting import (
        AUGMENTATION_KEEP,
        AUGMENTATION_PCN,
        PCNConfig,
        pcn_refresh_se3_step,
        pcn_refresh_step,
        pcn_refresh_step_with_rotation,
    )

    cfg = pcn_config if pcn_config is not None else PCNConfig()
    r = len(replicas)
    L = replicas[0].path.n_steps
    if any(rep.path.step_eps is None or rep.path.step_noise_var is None for rep in replicas):
        raise ValueError("ragged pCN requires step_eps on every replica path")

    starts = [int(k) for k in start_steps]
    order = tuple(sorted(range(r), key=starts.__getitem__))
    starts_sorted = [starts[idx] for idx in order]
    k_min = starts_sorted[0]
    n_span = L - k_min

    ref_eps = replicas[order[0]].path.step_eps
    assert ref_eps is not None
    device, dtype = ref_eps.device, ref_eps.dtype

    if n_span <= 0:
        return PackedRaggedOverrides(order=order, k_min=k_min)

    gen = torch.Generator(device=device)
    gen.manual_seed(int(rng.getrandbits(63)))

    q_mat = torch.stack(
        [replicas[idx].path.step_noise_var[k_min:L].reshape(n_span) for idx in order], dim=1,  # type: ignore[index]
    )
    record_host_read("pcn.q", 1)
    q_col0 = q_mat[:, 0].detach().cpu().tolist()
    uniform_q_across_walkers = bool((q_mat == q_mat[:, :1]).all().item())

    has_stored_aug = not identity_augmentation and all(
        rep.path.step_rot is not None and not rep.path.step_aug_identity for rep in replicas
    )
    rho_f = float(cfg.rho)
    rot_old_all: torch.Tensor | None = None
    rot_buf: torch.Tensor | None = None
    trans_buf: torch.Tensor | None = None
    quat_buf: torch.Tensor | None = None

    if has_stored_aug and aug_mode == AUGMENTATION_PCN:
        rot_old_all = torch.cat(
            [replicas[idx].path.step_rot[k_min:L] for idx in order], dim=1,  # type: ignore[index]
        ).contiguous()
        trans_all = torch.cat(
            [replicas[idx].path.step_trans[k_min:L] for idx in order], dim=1,  # type: ignore[index]
        ).contiguous()
        all_have_quat = all(replicas[idx].path.step_quat is not None for idx in order)
        any_have_quat = any(replicas[idx].path.step_quat is not None for idx in order)
        if all_have_quat:
            quat_all: torch.Tensor | None = torch.cat(
                [replicas[idx].path.step_quat[k_min:L] for idx in order], dim=1,  # type: ignore[index]
            ).contiguous()
        elif any_have_quat:
            quat_all = torch.cat(
                [
                    replicas[idx].path.step_quat[k_min:L]  # type: ignore[index]
                    if replicas[idx].path.step_quat is not None
                    else sample_quat_gaussian_from_rotation(replicas[idx].path.step_rot[k_min:L], generator=gen)  # type: ignore[index]
                    for idx in order
                ],
                dim=1,
            ).contiguous()
        else:
            quat_all = None
        rot_buf, trans_buf, quat_buf = pcn_refresh_se3_step(
            rot_old_all, trans_all, rho_f, quat=quat_all, generator=gen,
        )
    elif has_stored_aug and aug_mode == AUGMENTATION_KEEP:
        rot_buf = torch.cat(
            [replicas[idx].path.step_rot[k_min:L] for idx in order], dim=1,  # type: ignore[index]
        ).contiguous()
        trans_buf = torch.cat(
            [replicas[idx].path.step_trans[k_min:L] for idx in order], dim=1,  # type: ignore[index]
        ).contiguous()
        if all(replicas[idx].path.step_quat is not None for idx in order):
            quat_buf = torch.cat(
                [replicas[idx].path.step_quat[k_min:L] for idx in order], dim=1,  # type: ignore[index]
            ).contiguous()

    eps_buf = torch.cat(
        [replicas[idx].path.step_eps[k_min:L] for idx in order], dim=1,  # type: ignore[index]
    ).contiguous()

    has_any_tilt = any(replicas[idx].path.step_tilt_dir is not None for idx in order)
    s_now: torch.Tensor | None = None
    c_now: torch.Tensor | None = None
    if has_any_tilt:
        s_now = torch.tensor(
            [
                drift_shift_scale(
                    score_scale=replicas[idx].config.tempering_params[0],
                    noise_scale=replicas[idx].config.tempering_params[1],
                )
                for idx in order
            ],
            device=device,
            dtype=torch.float64,
        ).view(r, 1, 1)
        c_now = torch.tensor(
            [float(replicas[idx].config.tempering_params[1]) for idx in order],
            device=device,
            dtype=torch.float64,
        ).view(r, 1, 1)

    n_active = 0
    for step_off, s in enumerate(range(k_min, L)):
        while n_active < r and starts_sorted[n_active] <= s:
            n_active += 1
        if n_active == 0:
            continue
        eps_s = eps_buf[step_off, :n_active]
        if has_any_tilt:
            assert s_now is not None and c_now is not None
            active_order = order[:n_active]
            if any(replicas[idx].path.step_tilt_dir is not None for idx in active_order):
                dir_s = torch.cat(
                    [
                        replicas[idx].path.step_tilt_dir[s]  # type: ignore[index]
                        if replicas[idx].path.step_tilt_dir is not None
                        else torch.zeros_like(eps_s[j : j + 1])
                        for j, idx in enumerate(active_order)
                    ],
                    dim=0,
                ).to(device=device, dtype=torch.float64)
                nan_s = torch.tensor(float("nan"), device=device, dtype=torch.float64)
                s_b = torch.stack(
                    [
                        replicas[idx].path.step_tilt_shift[s].reshape(()).to(device=device, dtype=torch.float64)  # type: ignore[index]
                        if replicas[idx].path.step_tilt_dir is not None
                        else nan_s
                        for idx in active_order
                    ],
                ).view(n_active, 1, 1)
                c_b = torch.stack(
                    [
                        replicas[idx].path.step_noise_scale[s].reshape(()).to(device=device, dtype=torch.float64)  # type: ignore[index]
                        if replicas[idx].path.step_tilt_dir is not None
                        else nan_s
                        for idx in active_order
                    ],
                ).view(n_active, 1, 1)
                known = torch.isfinite(s_b) & torch.isfinite(c_b)
                if atom_mask is not None:
                    m_b = atom_mask.to(device=device) > 0
                    if m_b.ndim == 1:
                        m_b = m_b.view(1, -1, 1)
                    elif m_b.ndim == 2:
                        m_b = m_b.unsqueeze(-1)
                    known = known & m_b
                conv = (
                    torch.nan_to_num(c_b) * eps_s.to(dtype=torch.float64)
                    + (torch.nan_to_num(s_b) - s_now[:n_active]) * dir_s
                ) / c_now[:n_active]
                eps_s = torch.where(known, conv, eps_s.to(dtype=torch.float64)).to(dtype=dtype)

        q_s: float | torch.Tensor = float(q_col0[step_off]) if uniform_q_across_walkers else q_mat[step_off, :n_active]
        if rot_old_all is not None and rot_buf is not None:
            eps_buf[step_off, :n_active] = pcn_refresh_step_with_rotation(
                eps_s,
                rho_f,
                q_s,
                rot_old=rot_old_all[step_off, :n_active],
                rot_new=rot_buf[step_off, :n_active],
                generator=gen,
            )
        else:
            eps_buf[step_off, :n_active] = pcn_refresh_step(
                eps_s,
                rho_f,
                q_s,
                generator=gen,
            )

    return PackedRaggedOverrides(
        order=order,
        k_min=k_min,
        eps=eps_buf,
        rot=rot_buf,
        trans=trans_buf,
        quat=quat_buf,
    )


def _ragged_prefix_velocities(
    kernel: TPSForwardKernel,
    replicas: Sequence[ReplicaState],
    start_steps: Sequence[int],
    *,
    score_scale: torch.Tensor,
    noise_scale: torch.Tensor,
) -> list[torch.Tensor | None] | None:
    """Batched extraction of ``u_{k_r - 1}`` for walkers with ``0 < k_r < L``."""
    from tps_cofolding.diffusion.segment import af3_gate_value
    from tps_cofolding.tps.replay import _velocity_needed, af3_core_of

    core = af3_core_of(kernel)
    if core is None or not replicas:
        return None
    if not _velocity_needed(core, score_scale, noise_scale):
        return None
    L = replicas[0].path.n_steps
    pos_ids = [idx for idx, k_i in enumerate(start_steps) if 0 < int(k_i) < L]
    if not pos_ids:
        return None

    inner = getattr(kernel, "inner", kernel)
    ensure = getattr(inner, "_ensure_schedule", None)
    if callable(ensure):
        ensure()
    sched_power = float(getattr(inner, "_schedule_power", 0.0))

    if all(replicas[i].path.step_tilt_dir is not None for i in pos_ids):
        d_rows = torch.cat(
            [replicas[i].path.step_tilt_dir[int(start_steps[i])] for i in pos_ids], dim=0,  # type: ignore[index]
        )
        if bool(torch.isfinite(d_rows).all()):
            factors = torch.tensor(
                [
                    float(af3_gate_value(core, core.schedule[int(start_steps[i])].sigma_tm, schedule_power=sched_power))
                    * float(core.schedule[int(start_steps[i])].noise_var)
                    for i in pos_ids
                ],
                device=d_rows.device,
                dtype=d_rows.dtype,
            ).view(-1, 1, 1)
            safe_f = torch.where(factors > 0.0, factors, torch.ones_like(factors))
            u_rot = torch.where(factors > 0.0, d_rows / safe_f, torch.zeros_like(d_rows))
            if all(
                replicas[i].path.step_rot is not None and not replicas[i].path.step_aug_identity
                for i in pos_ids
            ):
                rots = torch.cat(
                    [replicas[i].path.step_rot[int(start_steps[i])] for i in pos_ids], dim=0,  # type: ignore[index]
                ).to(device=u_rot.device, dtype=u_rot.dtype)
                u_all = torch.bmm(u_rot, rots.transpose(-1, -2))
            else:
                u_all = u_rot
            out: list[torch.Tensor | None] = [None] * len(replicas)
            for local_i, global_i in enumerate(pos_ids):
                out[global_i] = u_all[local_i : local_i + 1]
            return out

    from tps_cofolding.diffusion.segment import af3_prefix_velocity, record_only

    out_fb: list[torch.Tensor | None] = [None] * len(replicas)
    for idx in pos_ids:
        rep = replicas[idx]
        g_i, c_i = float(rep.config.tempering_params[0]), float(rep.config.tempering_params[1])
        strict = rep.path.step_tilt_dir is not None or record_only(core, c_i, g_i)
        out_fb[idx] = af3_prefix_velocity(core, rep.path, int(start_steps[idx]), strict=strict)
    return out_fb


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
    """The shooting move of every replica: shared or independent shoot indices and batched suffixes."""
    replicas = state.replicas
    r = len(replicas)
    batched_slots = batched_deposit_slots(replicas)
    device = replicas[0].path.trajectory.device
    score_scale, noise_scale = _replica_scale_tensors(
        [rep.config for rep in replicas], device=device,
    )
    from tps_cofolding.tps.replay import af3_replay_for_replicas
    from tps_cofolding.tps.shooting import (
        AUGMENTATION_PCN,
        PCNConfig,
        pcn_refresh_initial,
        resolve_kernel_initial_sigma,
        try_resolve_kernel_initial_sigma,
    )

    L = replicas[0].path.n_steps
    cfg = pcn_config if pcn_config is not None else PCNConfig()
    independent_k = (
        shoot_index_config is not None
        and bool(getattr(shoot_index_config, "independent_shoot_index", False))
        and not bool(getattr(cfg, "full_seed", False))
    )
    _raw_seed = os.environ.get("TPS_MASTER_SEED", "").strip()
    _master_seed = int(_raw_seed) if _raw_seed else None
    shooting_biases = [
        _shooting_bias_for_replica(rep, rep.explore_bias) for rep in replicas
    ]
    aug_mode = str(getattr(cfg, "augmentation", AUGMENTATION_PCN)).lower()

    if independent_k:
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
            if bool(getattr(cfg, "should_refresh_initial_at_zero", False)) and zero_ids
            else None
        )
        x_starts: list[torch.Tensor] = [
            rep.path.trajectory[k_i] for rep, k_i in zip(replicas, k_list, strict=True)
        ]
        if zero_ids and sigma_init is not None:
            x0_batch = torch.cat([replicas[i].path.trajectory[0] for i in zero_ids], dim=0)
            x0_refreshed = pcn_refresh_initial(x0_batch, float(cfg.rho), sigma_init, rng=rng)
            for local_i, global_i in enumerate(zero_ids):
                x_starts[global_i] = x0_refreshed[local_i : local_i + 1]
        score_scale = score_scale.to(device=x_starts[0].device)
        noise_scale = noise_scale.to(device=x_starts[0].device)
        from tps_cofolding.tps.replay import af3_core_uses_identity_augmentation

        packed_overrides = _ragged_pcn_overrides(
            replicas,
            start_steps=k_list,
            pcn_config=cfg,
            aug_mode=aug_mode,
            rng=rng,
            atom_mask=_core_atom_mask(kernel, device=x_starts[0].device, dtype=x_starts[0].dtype),
            identity_augmentation=af3_core_uses_identity_augmentation(kernel),
        )
        prefix_vels = _ragged_prefix_velocities(
            kernel,
            replicas,
            k_list,
            score_scale=score_scale,
            noise_scale=noise_scale,
        )
        cv_old = _prepare_batched_cv_old(
            replicas,
            shooting_biases,
            cv_fn,
            leading_ndim=leading_ndim,
            device=x_starts[0].device,
        )
        suffixes = _generate_suffixes_ragged(
            kernel,
            x_starts,
            k_list,
            end_step=L,
            score_scale=score_scale,
            noise_scale=noise_scale,
            mc_step=mc_step,
            master_seed=_master_seed,
            packed_overrides=packed_overrides,
            prefix_velocities=prefix_vels,
        )
        candidates: list[TPSPath] = [
            _splice_path(rep.path, suffixes[r_idx], k_list[r_idx])
            for r_idx, rep in enumerate(replicas)
        ]
    else:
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
            if k == 0 and bool(getattr(cfg, "should_refresh_initial_at_zero", False)):
                sigma_init = try_resolve_kernel_initial_sigma(kernel)
                if sigma_init is not None:
                    x_k = pcn_refresh_initial(
                        torch.cat([rep.path.trajectory[0] for rep in replicas], dim=0),
                        float(cfg.rho),
                        sigma_init,
                        rng=rng,
                    )
                else:
                    x_k = torch.cat([rep.path.trajectory[k] for rep in replicas], dim=0)
            else:
                x_k = torch.cat([rep.path.trajectory[k] for rep in replicas], dim=0)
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
            replicas,
            shooting_biases,
            cv_fn,
            leading_ndim=leading_ndim,
            device=x_k.device,
        )
        suffix = _generate_suffix_chunked(
            kernel,
            x_k,
            start_step=k,
            score_scale=score_scale,
            noise_scale=noise_scale,
            mc_step=mc_step,
            master_seed=_master_seed,
            step_eps_override=step_eps_override,
            replay=replay,
        )
        if suffix.trajectory.shape[1] != r:
            raise RuntimeError(
                f"batched shooting-move generate_suffix returned walker dim "
                f"{suffix.trajectory.shape[1]} != n_replicas {r}",
            )

        candidates = []
        for r_idx, rep in enumerate(replicas):
            suffix_i = batched_suffix_for_replica(suffix, r_idx)
            candidates.append(_splice_path(rep.path, suffix_i, k))

    cand_terminals = torch.cat([c.terminal for c in candidates], dim=0)
    finite_term = torch.isfinite(cand_terminals.reshape(r, -1)).all(dim=1)
    any_bias = any(b is not None for b in shooting_biases) or any(
        bool(rep.auxiliary_biases) for rep in replicas
    )
    accepted_mask = [True] * r
    log_ratios = [0.0] * r
    cv_new: torch.Tensor | None = None
    if any_bias:
        cv_new = _cv_batch(cv_fn, cand_terminals)
        finite_cv = torch.isfinite(cv_new.reshape(r, -1)).all(dim=1)
        factors = _local_move_accept_factors(
            shooting_biases,
            replicas,
            candidates,
            cv_old,
            cv_new,
            leading_ndim=leading_ndim,
        )
        factors = torch.where(finite_term & finite_cv, factors, torch.zeros_like(factors))
        metro, log_ratio_t = _metropolis_mask(factors, rng)
        accepted_t = metro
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
    if deposit_bias:
        _deposit_auxiliary_biases(replicas, cv_fallback=cv_old, mc_step=mc_step)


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
    from tps_cofolding.tps.shooting import (
        AUGMENTATION_KEEP,
        AUGMENTATION_PCN,
        AUGMENTATION_REDRAW,
        pcn_refresh_initial,
        try_resolve_kernel_initial_sigma,
    )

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
    candidates: list[TPSPath] = []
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
        if suffix.trajectory.shape[1] != r:
            raise RuntimeError(
                f"batched generate_path returned walker dim "
                f"{suffix.trajectory.shape[1]} != n_replicas {r}",
            )
        x_k = replicas[0].path.terminal
        for r_idx in range(r):
            candidates.append(batched_suffix_for_replica(suffix, r_idx))
    elif independent_k:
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
            if pcn_config is not None
            and bool(getattr(pcn_config, "should_refresh_initial_at_zero", False))
            and zero_ids
            else None
        )
        x_starts: list[torch.Tensor] = [
            rep.path.trajectory[k_i] for rep, k_i in zip(replicas, k_list, strict=True)
        ]
        if zero_ids and sigma_init is not None:
            x0_batch = torch.cat([replicas[i].path.trajectory[0] for i in zero_ids], dim=0)
            x0_refreshed = pcn_refresh_initial(x0_batch, 0.0, sigma_init, rng=rng)
            for local_i, global_i in enumerate(zero_ids):
                x_starts[global_i] = x0_refreshed[local_i : local_i + 1]
        x_k = x_starts[0]
        score_scale = score_scale.to(device=x_k.device)
        noise_scale = noise_scale.to(device=x_k.device)
        from tps_cofolding.tps.replay import af3_core_uses_identity_augmentation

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
            kernel,
            replicas,
            k_list,
            score_scale=score_scale,
            noise_scale=noise_scale,
        )
        suffixes = _generate_suffixes_ragged(
            kernel,
            x_starts,
            k_list,
            end_step=L,
            score_scale=score_scale,
            noise_scale=noise_scale,
            mc_step=mc_step,
            master_seed=_master_seed,
            aug_overrides=aug_overrides,
            prefix_velocities=prefix_vels,
        )
        candidates = [
            _splice_path(rep.path, suffixes[r_idx], k_list[r_idx])
            for r_idx, rep in enumerate(replicas)
        ]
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
        if (
            k == 0
            and pcn_config is not None
            and bool(getattr(pcn_config, "should_refresh_initial_at_zero", False))
        ):
            sigma_init = try_resolve_kernel_initial_sigma(kernel)
            if sigma_init is not None:
                x_k = torch.cat(
                    [
                        pcn_refresh_initial(rep.path.trajectory[0], 0.0, sigma_init, rng=rng)
                        for rep in replicas
                    ],
                    dim=0,
                )
            else:
                x_k = torch.cat([rep.path.trajectory[k] for rep in replicas], dim=0)
        else:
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
        for r_idx, rep in enumerate(replicas):
            suffix_i = batched_suffix_for_replica(suffix, r_idx)
            candidates.append(_splice_path(rep.path, suffix_i, k))

    cv_old = _prepare_batched_cv_old(
        replicas,
        shooting_biases,
        cv_fn,
        leading_ndim=leading_ndim,
        device=x_k.device,
    )

    cand_terminals = torch.cat([c.terminal for c in candidates], dim=0)  # (R, N, 3)
    finite_term = torch.isfinite(cand_terminals.reshape(r, -1)).all(dim=1)
    any_bias = any(b is not None for b in shooting_biases) or any(
        bool(rep.auxiliary_biases) for rep in replicas
    )
    accepted_mask = [True] * r
    log_ratios = [0.0] * r
    cv_new: torch.Tensor | None = None
    if any_bias:
        cv_new = _cv_batch(cv_fn, cand_terminals)
        finite_cv = torch.isfinite(cv_new.reshape(r, -1)).all(dim=1)
        factors = _local_move_accept_factors(
            shooting_biases,
            replicas,
            candidates,
            cv_old,
            cv_new,
            leading_ndim=leading_ndim,
        )
        factors = torch.where(finite_term & finite_cv, factors, torch.zeros_like(factors))
        metro, log_ratio_t = _metropolis_mask(factors, rng)
        accepted_t = metro
        # Two reads for the whole ladder, independent of replica count.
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
    if deposit_bias:
        _deposit_auxiliary_biases(replicas, cv_fallback=cv_old, mc_step=mc_step)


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
