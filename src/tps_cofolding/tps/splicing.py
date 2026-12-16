"""Splicing a regenerated suffix onto a stored path prefix; batch slicing and joining.

Paper: Eq. (7) [eq:main-proposal]; SI Alg. S2 [alg:tps].
"""

from __future__ import annotations

import torch

from tps_cofolding.tps.path import TPSPath

__all__ = [
    "batched_suffix_for_replica",
    "concat_paths_along_batch",
]


def batched_suffix_for_replica(suffix: TPSPath, replica_idx: int) -> TPSPath:
    """Slice a batched ``generate_suffix`` path to one walker/replica."""
    r = int(replica_idx)

    def _slice_batch_dim(t: torch.Tensor | None, *, batch_dim: int) -> torch.Tensor | None:
        if t is None:
            return None
        if int(t.shape[batch_dim]) <= 1:
            return t
        sl = [slice(None)] * t.ndim
        sl[batch_dim] = slice(r, r + 1)
        return t[tuple(sl)].contiguous()

    tilt = suffix.step_tilt_logw
    if tilt is not None and tilt.ndim == 2 and int(tilt.shape[1]) > 1:
        tilt = tilt[:, r : r + 1].contiguous()

    def _slice_stat(t: torch.Tensor | None) -> torch.Tensor | None:
        if t is None:
            return None
        if t.ndim == 1:
            return t
        return t[:, r].contiguous()

    return TPSPath(
        trajectory=suffix.trajectory[:, r : r + 1].contiguous(),
        sigmas=suffix.sigmas,
        step_eps=_slice_batch_dim(suffix.step_eps, batch_dim=1),
        step_noise_var=suffix.step_noise_var,
        step_rot=_slice_batch_dim(suffix.step_rot, batch_dim=1),
        step_trans=_slice_batch_dim(suffix.step_trans, batch_dim=1),
        step_quat=_slice_batch_dim(suffix.step_quat, batch_dim=1),
        step_aug_identity=suffix.step_aug_identity,
        step_logw=_slice_stat(suffix.step_logw),
        step_score_linear=_slice_stat(suffix.step_score_linear),
        step_score_quadratic=_slice_stat(suffix.step_score_quadratic),
        step_eps_quadratic=_slice_stat(suffix.step_eps_quadratic),
        step_noise_dof=_slice_stat(suffix.step_noise_dof),
        step_tilt_logw=tilt,
        step_tilt_dir=_slice_batch_dim(suffix.step_tilt_dir, batch_dim=1),
        step_tilt_shift=_slice_stat(suffix.step_tilt_shift),
        step_noise_scale=_slice_stat(suffix.step_noise_scale),
        step_shell_quadratic=_slice_stat(suffix.step_shell_quadratic),
        step_virial=_slice_stat(suffix.step_virial),
    )


def concat_paths_along_batch(paths: list[TPSPath]) -> TPSPath:
    """Concatenate ``generate_suffix`` chunks along the walker/replica axis."""
    if not paths:
        raise ValueError("concat_paths_along_batch requires at least one path")
    if len(paths) == 1:
        return paths[0]
    n_steps = paths[0].n_steps
    aug_identity = paths[0].step_aug_identity
    for path in paths[1:]:
        if path.n_steps != n_steps:
            raise ValueError(f"path length mismatch: {path.n_steps} != {n_steps}")
        if not torch.equal(path.sigmas, paths[0].sigmas):
            raise ValueError("sigmas must match when concatenating path chunks")
        if path.step_aug_identity != aug_identity:
            raise ValueError(
                "cannot concatenate chunks with and without an implicit "
                "identity SE(3) augmentation",
            )

    def _cat_batch_dim(
        tensors: list[torch.Tensor | None],
        *,
        batch_dim: int,
    ) -> torch.Tensor | None:
        if all(t is None for t in tensors):
            return None
        if any(t is None for t in tensors):
            raise ValueError("optional tensor presence must match across chunks")
        return torch.cat(list(tensors), dim=batch_dim)

    def _cat_stat(
        tensors: list[torch.Tensor | None],
        batches: list[int],
    ) -> torch.Tensor | None:
        if all(t is None for t in tensors):
            return None
        if any(t is None for t in tensors):
            raise ValueError("stat presence must match across chunks")
        rows: list[torch.Tensor] = []
        for tensor, batch in zip(tensors, batches, strict=True):
            assert tensor is not None
            if tensor.ndim == 1:
                row = tensor.unsqueeze(1)
                if batch > 1:
                    row = row.expand(-1, batch).contiguous()
                rows.append(row)
            else:
                rows.append(tensor)
        stacked = torch.cat(rows, dim=1)
        if int(stacked.shape[1]) == 1:
            return stacked.reshape(-1)
        return stacked.contiguous()

    batches = [int(path.trajectory.shape[1]) for path in paths]
    return TPSPath(
        trajectory=torch.cat([path.trajectory for path in paths], dim=1),
        sigmas=paths[0].sigmas,
        step_eps=_cat_batch_dim([path.step_eps for path in paths], batch_dim=1),
        step_noise_var=paths[0].step_noise_var,
        step_rot=_cat_batch_dim([path.step_rot for path in paths], batch_dim=1),
        step_trans=_cat_batch_dim([path.step_trans for path in paths], batch_dim=1),
        step_quat=_cat_batch_dim([path.step_quat for path in paths], batch_dim=1),
        step_aug_identity=aug_identity,
        step_logw=_cat_stat([path.step_logw for path in paths], batches),
        step_score_linear=_cat_stat([path.step_score_linear for path in paths], batches),
        step_score_quadratic=_cat_stat(
            [path.step_score_quadratic for path in paths], batches,
        ),
        step_eps_quadratic=_cat_stat(
            [path.step_eps_quadratic for path in paths], batches,
        ),
        step_noise_dof=_cat_stat([path.step_noise_dof for path in paths], batches),
        step_tilt_logw=_cat_stat([path.step_tilt_logw for path in paths], batches),
        step_tilt_dir=_cat_batch_dim([path.step_tilt_dir for path in paths], batch_dim=1),
        step_tilt_shift=_cat_stat([path.step_tilt_shift for path in paths], batches),
        step_noise_scale=_cat_stat([path.step_noise_scale for path in paths], batches),
        step_shell_quadratic=_cat_stat(
            [path.step_shell_quadratic for path in paths], batches,
        ),
        step_virial=_cat_stat([path.step_virial for path in paths], batches),
    )


def _sigmas_list(path: TPSPath) -> list[float]:
    return [float(s) for s in path.sigmas.detach().cpu().tolist()]


def _sigmas_list_from_tensor(sigmas: torch.Tensor) -> list[float]:
    return [float(s) for s in sigmas.detach().cpu().tolist()]


def _splice_sigmas_list(prefix: list[float], suffix: list[float], shoot_index: int) -> list[float]:
    """Build candidate sigma ladder on CPU without transferring the full path."""
    return prefix[: int(shoot_index)] + suffix


def _align_step_stat_pair(
    pref: torch.Tensor,
    suff: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Match ``(L,)`` per-step statistics with ``(L, B)`` pair-suffix slices."""
    if pref.ndim == suff.ndim:
        return pref, suff
    if pref.ndim == 1 and suff.ndim == 2:
        return pref.unsqueeze(-1).expand(-1, int(suff.shape[-1])), suff
    if pref.ndim == 2 and suff.ndim == 1:
        return pref, suff.unsqueeze(-1).expand(-1, int(pref.shape[-1]))
    raise ValueError(
        f"step stat rank mismatch: {tuple(pref.shape)} vs {tuple(suff.shape)}"
    )


def _cat_step_stats(pref: torch.Tensor, suff: torch.Tensor) -> torch.Tensor:
    pref, suff = _align_step_stat_pair(pref, suff)
    stacked = torch.cat([pref, suff], dim=0)
    if stacked.ndim == 2 and int(stacked.shape[1]) == 1:
        return stacked.reshape(-1)
    return stacked


def _zeros_step_stat(
    n: int,
    like: torch.Tensor | None,
    *,
    device: torch.device,
) -> torch.Tensor:
    if like is not None and like.ndim == 2:
        return torch.zeros(n, int(like.shape[1]), dtype=torch.float64, device=device)
    return torch.zeros(n, dtype=torch.float64, device=device)


def _unknown_step_stat(
    n: int,
    like: torch.Tensor | None,
    *,
    device: torch.device,
) -> torch.Tensor:
    """NaN per-step tags: the replica that drew these steps was not recorded."""
    return torch.full_like(_zeros_step_stat(n, like, device=device), float("nan"))


def _splice_optional_stat(
    pref: torch.Tensor | None,
    suff: torch.Tensor | None,
    k: int,
    n_suff: int,
    *,
    device: torch.device,
) -> torch.Tensor | None:
    """Splice a per-step statistic; a side that lacks it contributes NaN."""
    if pref is None and suff is None:
        return None
    if pref is None:
        pref = _unknown_step_stat(k, suff, device=device)
    else:
        pref = pref[:k].to(device=device, dtype=torch.float64)
    if suff is None:
        suff = _unknown_step_stat(n_suff, pref, device=device)
    else:
        suff = suff.to(device=device, dtype=torch.float64)
    return _cat_step_stats(pref, suff)


def _splice_tilt_fields(
    prefix: TPSPath,
    suffix: TPSPath,
    k: int,
    *,
    frame: torch.Tensor,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Splice ``(step_tilt_dir, step_tilt_shift, step_noise_scale)``.

    A side that carries no tilt fields (an older path, or a move that does not
    record them) contributes steps of unknown replica, which re-standardization
    then leaves as stored.
    """
    if prefix.step_tilt_dir is None and suffix.step_tilt_dir is None:
        return None, None, None
    device = frame.device
    n_suff = max(0, int(suffix.trajectory.shape[0]) - 1)
    pref_shift = prefix.step_tilt_shift
    suff_shift = suffix.step_tilt_shift
    if prefix.step_tilt_dir is None:
        pref_dir = frame.new_zeros((k, *frame.shape))
        pref_shift = _unknown_step_stat(k, suff_shift, device=device)
        pref_noise = _unknown_step_stat(k, suff_shift, device=device)
    else:
        assert pref_shift is not None and prefix.step_noise_scale is not None
        pref_dir = prefix.step_tilt_dir[:k].to(device=device, dtype=frame.dtype)
        pref_shift = pref_shift[:k].to(device=device, dtype=torch.float64)
        pref_noise = prefix.step_noise_scale[:k].to(device=device, dtype=torch.float64)
    if suffix.step_tilt_dir is None:
        suff_dir = frame.new_zeros((n_suff, *frame.shape))
        suff_shift = _unknown_step_stat(n_suff, pref_shift, device=device)
        suff_noise = _unknown_step_stat(n_suff, pref_shift, device=device)
    else:
        assert suff_shift is not None and suffix.step_noise_scale is not None
        suff_dir = suffix.step_tilt_dir.to(device=device, dtype=frame.dtype)
        suff_shift = suff_shift.to(device=device, dtype=torch.float64)
        suff_noise = suffix.step_noise_scale.to(device=device, dtype=torch.float64)
    return (
        torch.cat([pref_dir, suff_dir], dim=0),
        _cat_step_stats(pref_shift, suff_shift),
        _cat_step_stats(pref_noise, suff_noise),
    )


def _splice_path(prefix: TPSPath, suffix: TPSPath, shoot_index: int) -> TPSPath:
    """Splice ``prefix[:shoot_index]`` and ``suffix`` into a full ``[L+1, B, N_atom, 3]`` path.

    Paper: Eq. (7) [eq:main-proposal]; SI Alg. S2 [alg:tps].
    """
    k = int(shoot_index)
    device = prefix.trajectory.device
    trajectory = torch.cat(
        [prefix.trajectory[:k], suffix.trajectory.to(device=device)],
        dim=0,
    )  # [L+1, B, N_atom, 3]
    sigmas = torch.cat(
        [prefix.sigmas[:k].to(device=device), suffix.sigmas.to(device=device)],
        dim=0,
    )
    step_eps = None
    step_noise_var = None
    step_rot = None
    step_trans = None
    step_quat = None
    if prefix.step_eps is not None and suffix.step_eps is not None:
        # Prefix contributes steps 0..k-1; suffix contributes its own steps.
        step_eps = torch.cat(
            [prefix.step_eps[:k].to(device=device), suffix.step_eps.to(device=device)],
            dim=0,
        )
        assert prefix.step_noise_var is not None and suffix.step_noise_var is not None
        step_noise_var = torch.cat(
            [
                prefix.step_noise_var[:k].to(device=device),
                suffix.step_noise_var.to(device=device),
            ],
            dim=0,
        )
    step_aug_identity = prefix.step_aug_identity and suffix.step_aug_identity
    if not step_aug_identity:
        prefix_rot, prefix_trans = prefix.rotations(), prefix.translations()
        suffix_rot, suffix_trans = suffix.rotations(), suffix.translations()
        if prefix_rot is not None and suffix_rot is not None:
            assert prefix_trans is not None and suffix_trans is not None
            step_rot = torch.cat(
                [prefix_rot[:k].to(device=device), suffix_rot.to(device=device)],
                dim=0,
            )
            step_trans = torch.cat(
                [prefix_trans[:k].to(device=device), suffix_trans.to(device=device)],
                dim=0,
            )
        if k == 0 and suffix.step_quat is not None:
            step_quat = suffix.step_quat.to(device=device)
        elif prefix.step_quat is not None and suffix.step_quat is not None:
            step_quat = torch.cat(
                [prefix.step_quat[:k].to(device=device), suffix.step_quat.to(device=device)],
                dim=0,
            )
    step_logw = None
    if prefix.step_logw is not None or suffix.step_logw is not None:
        # Either side may omit step_logw (e.g. checkpointed prefix + non-tempering
        # suffix). Fill missing halves with zeros so the spliced path stays
        # well-formed; only steps that actually recorded a weight contribute.
        # Suffix step_logw length matches n_steps = n_frames - 1 of the suffix.
        pref = prefix.step_logw
        suff = suffix.step_logw
        n_suff_steps = max(0, int(suffix.trajectory.shape[0]) - 1)
        if pref is None:
            pref = _zeros_step_stat(k, suff, device=device)
        else:
            pref = pref[:k].to(device=device, dtype=torch.float64)
        if suff is None:
            suff = _zeros_step_stat(n_suff_steps, pref, device=device)
        else:
            suff = suff.to(device=device, dtype=torch.float64)
        step_logw = _cat_step_stats(pref, suff)
    step_score_linear = None
    step_score_quadratic = None
    if prefix.has_score_tempering_stats or suffix.has_score_tempering_stats:
        n_pref_stats = k
        pref_l = prefix.step_score_linear
        pref_q = prefix.step_score_quadratic
        suff_l = suffix.step_score_linear
        suff_q = suffix.step_score_quadratic
        n_suff_steps = max(0, int(suffix.trajectory.shape[0]) - 1)
        if pref_l is None:
            pref_l = _zeros_step_stat(n_pref_stats, suff_l, device=device)
            pref_q = _zeros_step_stat(n_pref_stats, suff_q, device=device)
        else:
            pref_l = pref_l[:n_pref_stats].to(device=device, dtype=torch.float64)
            pref_q = pref_q[:n_pref_stats].to(device=device, dtype=torch.float64)  # type: ignore[union-attr]
        # Suffix steps with zero churn noise omit (L_k, Q_k) in Heun paths; zero-fill
        # so spliced paths stay rescorable (same pattern as step_logw above).
        if suff_l is None:
            suff_l = _zeros_step_stat(n_suff_steps, pref_l, device=device)
            suff_q = _zeros_step_stat(n_suff_steps, pref_q, device=device)
        else:
            suff_l = suff_l.to(device=device, dtype=torch.float64)
            suff_q = suff_q.to(device=device, dtype=torch.float64)  # type: ignore[union-attr]
        step_score_linear = _cat_step_stats(pref_l, suff_l)
        step_score_quadratic = _cat_step_stats(pref_q, suff_q)
    step_eps_quadratic = None
    step_noise_dof = None
    if prefix.has_joint_tempering_stats or suffix.has_joint_tempering_stats:
        # Same zero-fill contract as (L_k, Q_k): a side that recorded nothing
        # had no churn on those steps, so its E_k and D_k are genuinely zero.
        n_suff_steps = max(0, int(suffix.trajectory.shape[0]) - 1)
        pref_e = prefix.step_eps_quadratic
        pref_d = prefix.step_noise_dof
        suff_e = suffix.step_eps_quadratic
        suff_d = suffix.step_noise_dof
        if pref_e is None:
            pref_e = _zeros_step_stat(k, suff_e, device=device)
            pref_d = _zeros_step_stat(k, suff_d, device=device)
        else:
            pref_e = pref_e[:k].to(device=device, dtype=torch.float64)
            pref_d = pref_d[:k].to(device=device, dtype=torch.float64)  # type: ignore[union-attr]
        if suff_e is None:
            suff_e = _zeros_step_stat(n_suff_steps, pref_e, device=device)
            suff_d = _zeros_step_stat(n_suff_steps, pref_d, device=device)
        else:
            suff_e = suff_e.to(device=device, dtype=torch.float64)
            suff_d = suff_d.to(device=device, dtype=torch.float64)  # type: ignore[union-attr]
        step_eps_quadratic = _cat_step_stats(pref_e, suff_e)
        step_noise_dof = _cat_step_stats(pref_d, suff_d)
    step_tilt_logw = None
    if prefix.step_tilt_logw is not None or suffix.step_tilt_logw is not None:
        n_suff_steps = max(0, int(suffix.trajectory.shape[0]) - 1)
        pref_t = prefix.step_tilt_logw
        suff_t = suffix.step_tilt_logw
        if pref_t is None:
            pref_t = _zeros_step_stat(k, suff_t, device=device)
        else:
            pref_t = pref_t[:k].to(device=device, dtype=torch.float64)
        if suff_t is None:
            suff_t = _zeros_step_stat(n_suff_steps, pref_t, device=device)
        else:
            suff_t = suff_t.to(device=device, dtype=torch.float64)
        step_tilt_logw = _cat_step_stats(pref_t, suff_t)
    step_tilt_dir, step_tilt_shift, step_noise_scale = _splice_tilt_fields(
        prefix, suffix, k, frame=trajectory[0],
    )
    n_suff_all = max(0, int(suffix.trajectory.shape[0]) - 1)
    step_shell_quadratic = _splice_optional_stat(
        prefix.step_shell_quadratic, suffix.step_shell_quadratic, k, n_suff_all,
        device=device,
    )
    step_virial = _splice_optional_stat(
        prefix.step_virial, suffix.step_virial, k, n_suff_all, device=device,
    )
    return TPSPath(
        trajectory=trajectory,
        sigmas=sigmas,
        step_eps=step_eps,
        step_noise_var=step_noise_var,
        step_rot=step_rot,
        step_trans=step_trans,
        step_quat=step_quat,
        step_aug_identity=step_aug_identity,
        step_logw=step_logw,
        step_score_linear=step_score_linear,
        step_score_quadratic=step_score_quadratic,
        step_eps_quadratic=step_eps_quadratic,
        step_noise_dof=step_noise_dof,
        step_tilt_logw=step_tilt_logw,
        step_tilt_dir=step_tilt_dir,
        step_tilt_shift=step_tilt_shift,
        step_noise_scale=step_noise_scale,
        step_shell_quadratic=step_shell_quadratic,
        step_virial=step_virial,
    )
