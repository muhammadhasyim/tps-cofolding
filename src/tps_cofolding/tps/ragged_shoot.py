"""Ragged and batched suffix overrides for cross-replica shooting moves.

Paper: Eq. (6) [eq:main-pcn]; Eq. (14) [eq:main-tempering];Eq. (16) [eq:main-replica-target].
Handles step-major contiguous packing of walker suffixes with independent
shooting indices ``k_r`` so active walkers at diffusion step ``s`` occupy a
zero-copy contiguous prefix ``[:n_active]`` on the GPU.
"""

from __future__ import annotations

from collections.abc import Sequence
import random
from typing import Any

import torch

from tps_cofolding.enhanced.tempering.distribution import drift_shift_scale
from tps_cofolding.tps.generation import _generate_suffix_chunked, cross_replica_shoot_batch_cap
from tps_cofolding.tps.path import TPSForwardKernel, TPSPath
from tps_cofolding.tps.phase_timing import record_host_read
from tps_cofolding.tps.splicing import batched_suffix_for_replica
from tps_cofolding.tps.state import ReplicaState

__all__ = [
    "_batched_pcn_step_eps_overrides",
    "_generate_suffixes_ragged",
    "_ragged_pcn_overrides",
    "_ragged_prefix_velocities",
]


def _batched_pcn_step_eps_overrides(
    replicas: Sequence[ReplicaState],
    *,
    shoot_index: int,
    pcn_config: Any,
    rng: random.Random,
    step_rot_new: list[torch.Tensor] | None = None,
    atom_mask: torch.Tensor | None = None,
) -> list[torch.Tensor]:
    """Build per-suffix-step batched ``step_eps`` overrides at shared shoot index ``k``.

    Paper: Eq. (6) [eq:main-pcn] and Eq. (16) [eq:main-replica-target].
    Re-standardizes each replica's stored noise into the holder replica's latent
    frame before applying the correlated Gaussian rotation:
    ``xi'_j = rho * xi_j + sqrt(1 - rho^2) * z_j`` for ``j >= k``.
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
        )  # [n_suff, 1, N_atom, 3]
        for rep in replicas
    ]
    q_mat = torch.stack(
        [rep.path.step_noise_var[k:L].reshape(n_suff) for rep in replicas], dim=1,  # type: ignore[index]
    )  # [n_suff, R]
    record_host_read("pcn.q", 1)
    co_rotate = (
        step_rot_new is not None
        and all(rep.path.step_rot is not None and not rep.path.step_aug_identity for rep in replicas)
    )
    if co_rotate:
        assert step_rot_new is not None
        held_all = torch.cat(held, dim=1).contiguous()  # [n_suff, R, N_atom, 3]
        q_col0 = q_mat[:, 0].detach().cpu().tolist()
        uniform_q = bool((q_mat == q_mat[:, :1]).all().item())
        rot_old_all = torch.cat(
            [rep.path.step_rot[k:L] for rep in replicas], dim=1,  # type: ignore[index]
        ).contiguous()  # [n_suff, R, 3, 3]
        gen = torch.Generator(device=held_all.device)
        gen.manual_seed(int(rng.getrandbits(63)))
        rho_f = float(cfg.rho)
        overrides: list[torch.Tensor] = []
        for offset in range(n_suff):
            q_step: float | torch.Tensor = float(q_col0[offset]) if uniform_q else q_mat[offset]
            # Eq. (6): co-rotated correlated noise refresh [R, N_atom, 3]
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
            # Eq. (6): xi'_j = rho * xi_j + sqrt(1 - rho^2) * z_j  [1, N_atom, 3]
            rows.append(
                pcn_refresh_step(
                    held[idx][offset],
                    float(cfg.rho),
                    float(q_list[idx]),
                    rng=rng,
                ),
            )
        overrides.append(torch.cat(rows, dim=0))  # [R, N_atom, 3]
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
    """Generate per-walker suffixes from independent shooting indices ``start_steps[r]``.

    Paper: Eq. (2) [eq:main-step]; Eq. (7) [eq:main-proposal]; SI Alg. S1 [alg:iid-sampling].
    On Algorithm 18 cores, batches all active walkers ``start_steps[r] <= s`` at
    each diffusion step ``s`` into a single GPU denoiser call via
    :func:`af3_segment_ragged`.
    """
    from tps_cofolding.diffusion.segment import af3_segment_ragged
    from tps_cofolding.tps.replay import af3_core_of

    n = len(x_starts)
    if n == 0:
        return []
    core = af3_core_of(kernel)
    if core is not None and not hasattr(kernel, "permutation"):
        import os
        from tps_cofolding.diffusion.segment import PackedRaggedOverrides

        inner = getattr(kernel, "inner", kernel)
        ensure = getattr(inner, "_ensure_schedule", None)
        if callable(ensure):
            ensure()
        sched_power = float(getattr(inner, "_schedule_power", 0.0))
        cap = cross_replica_shoot_batch_cap()
        raw_sub = os.environ.get("TPS_RAGGED_SUBBATCH_SIZE", "").strip()
        if raw_sub:
            sub_cap = max(1, int(raw_sub))
        elif cap is not None and int(cap) > 0 and n > int(cap):
            sub_cap = int(cap)
        elif x_starts[0].is_cuda and n >= 96:
            # Two sorted quantile sub-batches skip ~40% of second-half kernel launches
            # and halve scratch VRAM while keeping each sub-batch >= 48 walkers.
            sub_cap = (n + 1) // 2
        else:
            sub_cap = n

        if sub_cap < n and eps_overrides is None and aug_overrides is None:
            order = (
                packed_overrides.order
                if packed_overrides is not None
                else tuple(sorted(range(n), key=start_steps.__getitem__))
            )
            full_results: list[Any] = [None] * n
            for c0 in range(0, n, sub_cap):
                c1 = min(c0 + sub_cap, n)
                sub_order = order[c0:c1]
                m = len(sub_order)
                sub_idx_t = torch.tensor(sub_order, device=x_starts[0].device, dtype=torch.long)
                sub_starts = [int(start_steps[r]) for r in sub_order]
                sub_packed: PackedRaggedOverrides | None = None
                if packed_overrides is not None:
                    k_min_sub = sub_starts[0]
                    off_sub = k_min_sub - packed_overrides.k_min
                    sub_packed = PackedRaggedOverrides(
                        order=tuple(range(m)),
                        k_min=k_min_sub,
                        eps=(
                            packed_overrides.eps[off_sub:, c0:c1]
                            if packed_overrides.eps is not None
                            else None
                        ),
                        rot=(
                            packed_overrides.rot[off_sub:, c0:c1]
                            if packed_overrides.rot is not None
                            else None
                        ),
                        trans=(
                            packed_overrides.trans[off_sub:, c0:c1]
                            if packed_overrides.trans is not None
                            else None
                        ),
                        quat=(
                            packed_overrides.quat[off_sub:, c0:c1]
                            if packed_overrides.quat is not None
                            else None
                        ),
                    )
                sub_res = af3_segment_ragged(
                    core,
                    [x_starts[r] for r in sub_order],
                    sub_starts,
                    end_step,
                    noise_scale=noise_scale.index_select(0, sub_idx_t),
                    score_scale=score_scale.index_select(0, sub_idx_t),
                    schedule_power=sched_power,
                    packed_overrides=sub_packed,
                    prefix_velocities=(
                        [prefix_velocities[r] for r in sub_order]
                        if prefix_velocities is not None
                        else None
                    ),
                    batch_cap=cap,
                )
                for local_j, orig_r in enumerate(sub_order):
                    full_results[orig_r] = sub_res[local_j]
            return full_results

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
            batch_cap=cap,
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
        x_grp = torch.cat([x_starts[i] for i in member_ids], dim=0)  # [B_grp, N_atom, 3]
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
    """Build contiguous GPU shooting-noise overrides for independent ``start_steps``.

    Paper: Eq. (6) [eq:main-pcn]; Eq. (16) [eq:main-replica-target].
    Sorts walkers once by ascending ``start_steps`` so active walkers at step ``s``
    occupy a contiguous prefix ``[:n_active]``. SE(3) frames ``[n_span, W, 3, 3]``
    are refreshed in one batched GPU call; coordinate noise ``[n_span, W, N_atom, 3]``
    is refreshed in-place on ``[:n_active]`` using a single ``torch.Generator``.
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
    )  # [n_span, W]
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
        ).contiguous()  # [n_span, W, 3, 3]
        trans_all = torch.cat(
            [replicas[idx].path.step_trans[k_min:L] for idx in order], dim=1,  # type: ignore[index]
        ).contiguous()  # [n_span, W, 1, 3]
        all_have_quat = all(replicas[idx].path.step_quat is not None for idx in order)
        any_have_quat = any(replicas[idx].path.step_quat is not None for idx in order)
        if all_have_quat:
            quat_all: torch.Tensor | None = torch.cat(
                [replicas[idx].path.step_quat[k_min:L] for idx in order], dim=1,  # type: ignore[index]
            ).contiguous()  # [n_span, W, 4]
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
    ).contiguous()  # [n_span, W, N_atom, 3]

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
        ).view(r, 1, 1)  # [W, 1, 1]
        c_now = torch.tensor(
            [float(replicas[idx].config.tempering_params[1]) for idx in order],
            device=device,
            dtype=torch.float64,
        ).view(r, 1, 1)  # [W, 1, 1]

    n_active = 0
    for step_off, s in enumerate(range(k_min, L)):
        while n_active < r and starts_sorted[n_active] <= s:
            n_active += 1
        if n_active == 0:
            continue
        eps_s = eps_buf[step_off, :n_active]  # [n_active, N_atom, 3]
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
                # Eq. (16): re-standardize stored draw into holder replica frame
                conv = (
                    torch.nan_to_num(c_b) * eps_s.to(dtype=torch.float64)
                    + (torch.nan_to_num(s_b) - s_now[:n_active]) * dir_s
                ) / c_now[:n_active]
                eps_s = torch.where(known, conv, eps_s.to(dtype=torch.float64)).to(dtype=dtype)

        q_s: float | torch.Tensor = (
            float(q_col0[step_off]) if uniform_q_across_walkers else q_mat[step_off, :n_active]
        )
        if rot_old_all is not None and rot_buf is not None:
            # Eq. (6): co-rotated correlated noise refresh [n_active, N_atom, 3]
            eps_buf[step_off, :n_active] = pcn_refresh_step_with_rotation(
                eps_s,
                rho_f,
                q_s,
                rot_old=rot_old_all[step_off, :n_active],
                rot_new=rot_buf[step_off, :n_active],
                generator=gen,
            )
        else:
            # Eq. (6): xi'_j = rho * xi_j + sqrt(1 - rho^2) * z_j  [n_active, N_atom, 3]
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
    """Extract prefix velocities ``u_{k_r - 1}`` for walkers with ``0 < k_r < L``.

    Paper: Eq. (2) [eq:main-step] and Eq. (14) [eq:main-tempering]
    (``d_j = nu_j * u_{j-1} R_j``).
    """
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
        )  # [B_pos, N_atom, 3]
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
                ).to(device=u_rot.device, dtype=u_rot.dtype)  # [B_pos, 3, 3]
                u_all = torch.bmm(u_rot, rots.transpose(-1, -2))  # [B_pos, N_atom, 3]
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
