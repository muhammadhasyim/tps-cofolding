"""Replay inputs for an Algorithm 18 suffix: stored augmentations and the prefix velocity.

A suffix regenerated from step ``k`` of a stored path (a plain shoot or a shooting move)
needs two things the noise alone does not carry: the SE(3) augmentation of
every step it replays, so that a shooting move at ``rho = 1`` reproduces the
path, and the velocity of step ``k-1`` when the ladder tilts along
``prefix_velocity``. Both come from the path prefix; this module collects them
in the keyword form ``generate_suffix`` takes and returns ``{}`` for kernels
that are not Algorithm 18.
"""

from __future__ import annotations

import random
from types import SimpleNamespace
from typing import Any, Sequence

import torch

from tps_cofolding.tps.path import TPSPath

__all__ = ["af3_core_of", "af3_core_uses_identity_augmentation", "af3_replay_for_path", "af3_replay_for_replicas", "slice_replay"]


def af3_core_of(kernel: Any) -> Any | None:
    """The Algorithm 18 core behind ``kernel`` (through layout wrappers), else ``None``."""
    from tps_cofolding.diffusion.params import AF3_SOLVERS
    from tps_cofolding.backends.kernel import AF3Kernel

    seen: set[int] = set()
    inner = kernel
    while hasattr(inner, "inner") and id(inner) not in seen:
        seen.add(id(inner))
        nxt = getattr(inner, "inner", None)
        if nxt is None:
            break
        inner = nxt
    core = getattr(inner, "core", None)
    if core is None:
        core = getattr(inner, "_core", None)
    if core is None:
        return None
    if isinstance(inner, AF3Kernel):
        return core
    if getattr(core, "sampling_solver", None) in AF3_SOLVERS:
        return core
    return None


def af3_core_uses_identity_augmentation(kernel: Any) -> bool:
    """True when ``kernel`` wraps an Algorithm 18 core with ``augmentation == "identity"``."""
    from tps_cofolding.diffusion.params import AUGMENTATION_IDENTITY

    core = af3_core_of(kernel)
    if core is None:
        return False
    params = getattr(core, "af3_params", None)
    return getattr(params, "augmentation", None) == AUGMENTATION_IDENTITY


def _velocity_needed(core: Any, score_scale: Any, noise_scale: Any) -> bool:
    from tps_cofolding.diffusion.segment import TILT_DIRECTION_PREFIX_VELOCITY, af3_direction_for_core, record_only

    if af3_direction_for_core(core) != TILT_DIRECTION_PREFIX_VELOCITY:
        return False
    if bool(getattr(core, "record_tilt_direction", False)) or bool(getattr(core, "always_direction", True)):
        return True
    return not record_only(core, noise_scale, score_scale)


def _prefix_view(paths: Sequence[TPSPath], k: int) -> Any:
    """The two frames and the step fields of ``k-1`` of several paths, batched along walkers."""
    cat = lambda field: torch.cat([getattr(p, field)[k - 1 : k + 1] for p in paths], dim=1)  # noqa: E731
    first = paths[0]
    view = SimpleNamespace(
        trajectory=torch.cat([p.trajectory[k - 1 : k + 1] for p in paths], dim=1),
        step_aug_identity=all(p.step_aug_identity for p in paths),
        step_rot=None,
        step_trans=None,
        step_eps=None,
        step_tilt_dir=None,
        step_tilt_shift=None,
        step_noise_scale=None,
    )
    # index k-1 of the view is 0
    if not view.step_aug_identity and all(p.step_rot is not None for p in paths):
        view.step_rot = torch.cat([p.step_rot[k - 1 : k] for p in paths], dim=1)
        view.step_trans = torch.cat([p.step_trans[k - 1 : k] for p in paths], dim=1)
    if all(p.step_eps is not None for p in paths):
        view.step_eps = torch.cat([p.step_eps[k - 1 : k] for p in paths], dim=1)
    if all(p.step_tilt_dir is not None for p in paths):
        view.step_tilt_dir = torch.cat([p.step_tilt_dir[k - 1 : k] for p in paths], dim=1)
        view.step_tilt_shift = torch.cat([_stat_row(p.step_tilt_shift, p, k - 1) for p in paths], dim=1)
        view.step_noise_scale = torch.cat([_stat_row(p.step_noise_scale, p, k - 1) for p in paths], dim=1)
    del first
    return view


def _stat_row(stat: torch.Tensor, path: TPSPath, i: int) -> torch.Tensor:
    """Step ``i`` of a per-step statistic as ``(1, W)``; one-walker paths store it as ``(L,)``."""
    walkers = int(path.trajectory.shape[1])
    row = stat[i]
    if row.ndim == 0:
        row = row.reshape(1).expand(walkers)
    return row.reshape(1, walkers)


def af3_replay_for_replicas(
    kernel: Any,
    paths: Sequence[TPSPath],
    k: int,
    *,
    score_scale: Any = 1.0,
    noise_scale: Any = 1.0,
    keep_augmentation: bool = True,
    augmentation: str | None = None,
    rho: float = 1.0,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    """``generate_suffix`` keywords for a batched suffix of ``paths`` from step ``k``.

    ``augmentation`` may be ``"keep"``, ``"redraw"``, or ``"pcn"`` (when
    omitted, ``keep_augmentation`` selects ``"keep"`` vs ``"redraw"``). In
    ``"pcn"`` mode, each suffix step's quaternion Gaussian and translation are
    refreshed at correlation ``rho``, returning 3-tuples ``(rot, trans, quat)``
    in ``step_aug_override``.
    """
    core = af3_core_of(kernel)
    if core is None or not paths:
        return {}
    k = int(k)
    n_steps = int(paths[0].trajectory.shape[0]) - 1
    aug_mode = (
        str(augmentation).strip().lower()
        if augmentation is not None
        else ("keep" if keep_augmentation else "redraw")
    )
    out: dict[str, Any] = {}
    has_stored_aug = (
        k < n_steps
        and not af3_core_uses_identity_augmentation(kernel)
        and all(p.step_rot is not None and not p.step_aug_identity for p in paths)
    )
    if has_stored_aug and aug_mode == "keep":
        out["step_aug_override"] = [
            (
                torch.cat([p.step_rot[i] for p in paths], dim=0),
                torch.cat([p.step_trans[i] for p in paths], dim=0),
                *(
                    (torch.cat([p.step_quat[i] for p in paths], dim=0),)
                    if all(p.step_quat is not None for p in paths)
                    else ()
                ),
            )
            for i in range(k, n_steps)
        ]
    elif has_stored_aug and aug_mode == "pcn":
        from tps_cofolding.diffusion.augmentation import sample_quat_gaussian_from_rotation
        from tps_cofolding.tps.shooting import pcn_refresh_se3_step

        n_suff = n_steps - k
        rot_all = torch.cat([p.step_rot[k:n_steps] for p in paths], dim=1)  # type: ignore[index]
        trans_all = torch.cat([p.step_trans[k:n_steps] for p in paths], dim=1)  # type: ignore[index]
        all_have_quat = all(p.step_quat is not None for p in paths)
        any_have_quat = any(p.step_quat is not None for p in paths)
        if all_have_quat:
            quat_all: torch.Tensor | None = torch.cat([p.step_quat[k:n_steps] for p in paths], dim=1)  # type: ignore[index]
        elif any_have_quat:
            quat_all = torch.cat(
                [
                    p.step_quat[k:n_steps]
                    if p.step_quat is not None
                    else sample_quat_gaussian_from_rotation(p.step_rot[k:n_steps], rng=rng)  # type: ignore[index]
                    for p in paths
                ],
                dim=1,
            )
        else:
            quat_all = None
        rot_new, trans_new, quat_new = pcn_refresh_se3_step(
            rot_all, trans_all, float(rho), quat=quat_all, rng=rng,
        )
        out["step_aug_override"] = [(rot_new[i], trans_new[i], quat_new[i]) for i in range(n_suff)]
    if k > 0 and k < n_steps and _velocity_needed(core, score_scale, noise_scale):
        from tps_cofolding.diffusion.segment import af3_prefix_velocity

        seen_inner: set[int] = set()
        inner = kernel
        while hasattr(inner, "inner") and id(inner) not in seen_inner:
            seen_inner.add(id(inner))
            nxt = getattr(inner, "inner", None)
            if nxt is None:
                break
            inner = nxt
        ensure = getattr(inner, "_ensure_schedule", None)
        if callable(ensure):
            ensure()
        stored = _velocity_from_stored_direction(
            core, paths, k, schedule_power=float(getattr(inner, "_schedule_power", 0.0)),
        )
        if stored is not None:
            out["prefix_velocity"] = stored
            return out
        view = _prefix_view(paths, k)
        from tps_cofolding.diffusion.segment import record_only

        # Without tilt fields a path drawn on a shifted replica cannot be replayed
        # exactly (noise_frame: stored); only then is the check skipped.
        strict = view.step_tilt_dir is not None or record_only(core, noise_scale, score_scale)
        velocity = af3_prefix_velocity(core, view, 1, schedule_step=k - 1, strict=strict)
        if velocity is not None:
            out["prefix_velocity"] = velocity
    return out


def _velocity_from_stored_direction(
    core: Any, paths: Sequence[TPSPath], k: int, *, schedule_power: float,
) -> torch.Tensor | None:
    """``u_{k-1}`` on the real atoms, read off the recorded ``d_k`` of step ``k``.

    ``d_k = gate_k tau_k^2 (u_{k-1} R_k) mask``, so with the stored rotation
    ``u_{k-1} mask = (d_k / (gate_k tau_k^2)) R_k^T``: the very direction the
    step was drawn with, without a denoiser call and without asking the
    denoiser to reproduce itself (on the GPU the compiled bf16 network does
    not, to the 1e-4 of the coordinates the recomputation checks). A step
    whose gate or noise is zero has ``d_k = 0`` and uses no velocity; zeros are
    returned for it. ``None`` when a path did not record its directions.
    """
    from tps_cofolding.diffusion.segment import af3_gate_value

    if any(p.step_tilt_dir is None for p in paths):
        return None
    sch = core.schedule[k]
    gate = af3_gate_value(core, sch.sigma_tm, schedule_power=schedule_power)
    factor = float(gate) * float(sch.noise_var)
    d_k = torch.cat([p.step_tilt_dir[k] for p in paths], dim=0)
    if not torch.isfinite(d_k).all():
        return None
    if factor <= 0.0:
        return torch.zeros_like(d_k)
    u_rot = d_k / factor
    if all(p.step_rot is not None and not p.step_aug_identity for p in paths):
        rot = torch.cat([p.step_rot[k] for p in paths], dim=0).to(device=u_rot.device, dtype=u_rot.dtype)
        return torch.bmm(u_rot, rot.transpose(-1, -2))
    return u_rot


def af3_replay_for_path(
    kernel: Any,
    path: TPSPath,
    k: int,
    *,
    score_scale: Any = 1.0,
    noise_scale: Any = 1.0,
    keep_augmentation: bool = True,
    augmentation: str | None = None,
    rho: float = 1.0,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    """``generate_suffix`` keywords for a suffix of one (possibly batched) path."""
    return af3_replay_for_replicas(
        kernel,
        [path],
        k,
        score_scale=score_scale,
        noise_scale=noise_scale,
        keep_augmentation=keep_augmentation,
        augmentation=augmentation,
        rho=rho,
        rng=rng,
    )


def slice_replay(replay: dict[str, Any] | None, start: int, end: int) -> dict[str, Any]:
    """Rows ``start:end`` of batched replay inputs (chunked or sharded suffixes)."""
    if not replay:
        return {}
    out: dict[str, Any] = {}
    aug = replay.get("step_aug_override")
    if aug is not None:
        out["step_aug_override"] = [
            tuple(part[start:end] for part in entry)
            for entry in aug
        ]
    vel = replay.get("prefix_velocity")
    if vel is not None:
        out["prefix_velocity"] = vel[start:end]
    return out
