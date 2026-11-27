"""A range of Algorithm 18 steps on any core that can denoise; what a model core must expose.

A core exposes ``schedule`` (list of :class:`StepSchedule`), ``af3_params``,
``_mask_terms(device, dtype)``, ``_call_denoiser(x, sigma, batch_size=)`` and the
tempering attributes ``tempering_gate``, ``tempering_direction`` and
``record_tilt_direction``. The Boltz-2 core does.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

import torch

from tps_cofolding.diffusion.augmentation import (
    apply_se3,
    centre_and_augment,
    identity_augmentation,
    sample_se3_augmentation,
    weighted_rigid_align,
)
from tps_cofolding.diffusion.params import AUGMENTATION_IDENTITY, AF3Params, StepSchedule
from tps_cofolding.diffusion.step import (
    TILT_DIRECTION_PRE_NOISE_SCORE,
    TILT_DIRECTION_PREFIX_VELOCITY,
    af3_step,
    normalize_af3_direction,
)
from tps_cofolding.enhanced.tempering.distribution import Scale, as_scale_tensor, drift_shift_scale


class AF3Core(Protocol):
    schedule: list[StepSchedule]
    af3_params: AF3Params
    tempering_gate: Any | None
    tempering_direction: str
    record_tilt_direction: bool

    def _mask_terms(self, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...

    def _call_denoiser(self, x: torch.Tensor, sigma: Any, *, batch_size: int) -> torch.Tensor: ...


def af3_gate_value(core: AF3Core, sigma: float, *, schedule_power: float = 0.0) -> float:
    """Tempering gate at ``sigma``: the configured band, else the legacy ramp.

    With ``schedule_power`` 0 the ramp is 1 on every step but the first
    (``sigma_max``), which is the Algorithm 18 default: the sampler has its own
    noise floor in the deterministic tail, so nothing else is needed.
    """
    from tps_cofolding.enhanced.tempering.gate import tempering_gate_value

    schedule = core.schedule
    return float(
        tempering_gate_value(
            float(sigma),
            gate=getattr(core, "tempering_gate", None),
            sigma_max=float(schedule[0].sigma_tm),
            sigma_min=float(schedule[-1].sigma_t),
            power=float(schedule_power),
        ),
    )


def af3_direction_for_core(core: AF3Core) -> str:
    """The core's direction in Algorithm 18 terms; ``drift`` is the pre-noise score."""
    raw = getattr(core, "tempering_direction", None)
    if raw is None or str(raw).lower() == "drift":
        return TILT_DIRECTION_PRE_NOISE_SCORE
    return normalize_af3_direction(raw)


def _needs_direction(core: AF3Core, noise_scale: Scale, score_scale: Scale) -> bool:
    """Whether this segment must build ``d_k`` and record ``L``, ``Q``.

    A path is rescored at every replica it may be swapped to, so the direction
    is needed whenever *any* replica of the ladder shifts along it, not only the
    replica drawing the path: ``core.always_direction`` (default True) says so.
    Builders clear it for ladders where no replica shifts, which saves the extra
    denoiser call of the ``pre_noise_score`` direction.
    """
    if bool(getattr(core, "record_tilt_direction", False)):
        return True
    if bool(getattr(core, "always_direction", True)):
        return True
    like = torch.zeros(1, dtype=torch.float64)
    batch = max(
        int(noise_scale.numel()) if isinstance(noise_scale, torch.Tensor) else 1,
        int(score_scale.numel()) if isinstance(score_scale, torch.Tensor) else 1,
    )
    c_t = as_scale_tensor(noise_scale, batch=batch, like=like)
    g_t = as_scale_tensor(score_scale, batch=batch, like=like)
    return bool((drift_shift_scale(score_scale=g_t, noise_scale=c_t).abs() > 1e-15).any())


def af3_segment(
    core: AF3Core,
    atom_coords: torch.Tensor,
    start_step: int,
    end_step: int,
    *,
    noise_scale: Scale = 1.0,
    score_scale: Scale = 1.0,
    schedule_power: float = 0.0,
    eps_overrides: Sequence[torch.Tensor | None] | None = None,
    aug_overrides: Sequence[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
    prefix_velocity: torch.Tensor | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[dict[str, Any]]]:
    """Steps ``start_step .. end_step - 1``; returns ``(traj, eps, rot, trans, meta)`` like the Boltz core.

    ``prefix_velocity`` is ``u_{start-1}`` in the frame of ``atom_coords`` (see
    :func:`af3_prefix_velocity`); it is required when the first step is
    tempered along ``prefix_velocity`` with a non-zero shift and ``start_step > 0``.
    """
    n_steps = int(end_step) - int(start_step)
    if n_steps < 0:
        raise ValueError(f"end_step {end_step} < start_step {start_step}")
    if eps_overrides is not None and len(eps_overrides) != n_steps:
        raise ValueError(f"eps_overrides length {len(eps_overrides)} != segment length {n_steps}")
    if aug_overrides is not None and len(aug_overrides) != n_steps:
        raise ValueError(f"aug_overrides length {len(aug_overrides)} != segment length {n_steps}")
    params: AF3Params = core.af3_params
    direction = af3_direction_for_core(core)
    record_tilt = bool(getattr(core, "record_tilt_direction", False))
    need_direction = _needs_direction(core, noise_scale, score_scale)
    x = atom_coords
    b = int(x.shape[0])
    mask, mask_3, count = core._mask_terms(x.device, x.dtype)
    if mask.shape[0] == 1 and b > 1:
        mask = mask.expand(b, -1)
        mask_3 = mask.unsqueeze(-1)
    denoise = lambda state, sigma: core._call_denoiser(state, sigma, batch_size=int(state.shape[0]))  # noqa: E731

    traj_buf = atom_coords.new_empty((n_steps + 1, *atom_coords.shape))
    traj_buf[0] = atom_coords
    eps_buf = atom_coords.new_empty((n_steps, *atom_coords.shape)) if n_steps else None
    r_buf = atom_coords.new_empty((n_steps, b, 3, 3)) if n_steps else None
    t_buf = atom_coords.new_empty((n_steps, b, 1, 3)) if n_steps else None
    meta_list: list[dict[str, Any]] = []
    velocity = prefix_velocity
    if (
        n_steps
        and int(start_step) > 0
        and velocity is None
        and need_direction
        and direction == TILT_DIRECTION_PREFIX_VELOCITY
        and core.schedule[int(start_step)].noise_var > 0.0
        and not record_only(core, noise_scale, score_scale)
    ):
        raise ValueError(
            "a tempered suffix along prefix_velocity needs the velocity of the step "
            "before it; pass prefix_velocity (see af3_prefix_velocity)",
        )
    for i, s in enumerate(range(int(start_step), int(end_step))):
        sch = core.schedule[s]
        aug = aug_overrides[i] if aug_overrides is not None else None
        if aug is not None:
            rot, trans = aug
            rot = rot.to(device=x.device, dtype=x.dtype)
            trans = trans.to(device=x.device, dtype=x.dtype)
        elif params.augmentation == AUGMENTATION_IDENTITY:
            rot, trans = identity_augmentation(b, device=x.device, dtype=x.dtype)
        else:
            rot, trans = sample_se3_augmentation(b, device=x.device, dtype=x.dtype)
        eps = eps_overrides[i] if eps_overrides is not None else None
        if eps is not None:
            eps = eps.to(device=x.device, dtype=x.dtype)
        out = af3_step(
            x,
            sch,
            params=params,
            denoise=denoise,
            mask=mask,
            mask_3=mask_3,
            count=count,
            rotation=rot,
            translation=trans,
            base_eps=eps,
            noise_scale=noise_scale,
            score_scale=score_scale,
            gate=af3_gate_value(core, sch.sigma_tm, schedule_power=schedule_power),
            direction=direction,
            prev_velocity=velocity,
            need_direction=need_direction,
            record_tilt=record_tilt,
        )
        x = out.x_next
        velocity = out.velocity
        traj_buf[i + 1] = x
        eps_buf[i] = out.base_eps
        r_buf[i] = rot
        t_buf[i] = trans
        meta_list.append(out.meta)
    traj = [traj_buf[i] for i in range(n_steps + 1)]
    eps_list = [eps_buf[i] for i in range(n_steps)] if eps_buf is not None else []
    r_list = [r_buf[i] for i in range(n_steps)] if r_buf is not None else []
    t_list = [t_buf[i] for i in range(n_steps)] if t_buf is not None else []
    return traj, eps_list, r_list, t_list, meta_list


def record_only(core: AF3Core, noise_scale: Scale, score_scale: Scale) -> bool:
    """True when a direction is wanted for the record but no replica shifts along it."""
    like = torch.zeros(1, dtype=torch.float64)
    batch = max(
        int(noise_scale.numel()) if isinstance(noise_scale, torch.Tensor) else 1,
        int(score_scale.numel()) if isinstance(score_scale, torch.Tensor) else 1,
    )
    c_t = as_scale_tensor(noise_scale, batch=batch, like=like)
    g_t = as_scale_tensor(score_scale, batch=batch, like=like)
    return not bool((drift_shift_scale(score_scale=g_t, noise_scale=c_t).abs() > 1e-15).any())


def af3_prefix_velocity(core: AF3Core, path: Any, k: int, *, schedule_step: int | None = None, strict: bool = True) -> torch.Tensor | None:
    """``u_{k-1} = (D_{k-1} - x_hat_{k-1}) / t_hat_{k-1}^2`` rebuilt from a stored path.

    One denoiser call. Returns ``None`` for ``k == 0`` (no previous step).
    The stored draw is re-applied on the replica the path was drawn with, using
    the tilt fields when present; the reconstructed ``x_k`` is checked against
    ``path.trajectory[k]`` so a non-reproducible denoiser is caught here.
    ``schedule_step`` names the schedule index of step ``k-1`` when ``path`` is
    a window that does not start at step 0. ``strict=False`` skips the check:
    a path without tilt fields (``noise_frame: stored``) drawn on a shifted
    replica cannot be replayed exactly, and that frame is inexact by design.
    """
    k = int(k)
    if k <= 0:
        return None
    sch = core.schedule[k - 1 if schedule_step is None else int(schedule_step)]
    x_prev = path.trajectory[k - 1]
    b = int(x_prev.shape[0])
    mask, mask_3, count = core._mask_terms(x_prev.device, x_prev.dtype)
    if mask.shape[0] == 1 and b > 1:
        mask = mask.expand(b, -1)
        mask_3 = mask.unsqueeze(-1)
    if path.step_aug_identity or path.step_rot is None:
        rot, trans = identity_augmentation(b, device=x_prev.device, dtype=x_prev.dtype)
    else:
        rot = path.step_rot[k - 1].to(device=x_prev.device, dtype=x_prev.dtype)
        trans = path.step_trans[k - 1].to(device=x_prev.device, dtype=x_prev.dtype)
    x, _centre = centre_and_augment(x_prev, rot, trans, mask_3=mask_3, count=count)
    eps = path.step_eps[k - 1].to(device=x.device, dtype=x.dtype) if path.step_eps is not None else torch.zeros_like(x)
    actual = eps
    if path.step_tilt_dir is not None and path.step_noise_scale is not None:
        c_row = path.step_noise_scale[k - 1].reshape(-1)
        s_row = path.step_tilt_shift[k - 1].reshape(-1)
        if c_row.numel() == 1 and b > 1:
            c_row = c_row.expand(b)
            s_row = s_row.expand(b)
        known = torch.isfinite(c_row)
        if bool(known.any()):
            c_b = torch.where(known, c_row, torch.ones_like(c_row)).to(device=x.device, dtype=x.dtype).view(-1, 1, 1)
            s_b = torch.where(known, s_row, torch.zeros_like(s_row)).to(device=x.device, dtype=x.dtype).view(-1, 1, 1)
            actual = eps + (c_b - 1.0) * mask_3 * eps + s_b * path.step_tilt_dir[k - 1].to(device=x.device, dtype=x.dtype)
    x_noisy = x + actual
    denoised = core._call_denoiser(x_noisy, sch.t_hat, batch_size=b)
    params: AF3Params = core.af3_params
    if params.align_to_denoised:
        x_noisy = weighted_rigid_align(x_noisy.float(), denoised.float(), mask.float(), mask.float()).to(denoised)
    sig = torch.tensor(float(sch.t_hat), device=x.device, dtype=x.dtype).reshape(()).clamp(min=1e-12)
    residual = x_noisy - denoised
    x_k = x_noisy + float(params.eta) * (sch.sigma_t - float(sch.t_hat)) * (residual / sig)
    stored = path.trajectory[k].to(device=x_k.device, dtype=x_k.dtype)
    # The Euler step can contract x_hat by orders of magnitude, so float32
    # rounding is relative to x_hat, not to the stored frame.
    scale = float(max(stored.abs().max().clamp(min=1.0), x_noisy.abs().max()))
    if strict and not torch.allclose(x_k, stored, atol=1e-4 * scale, rtol=0.0):
        raise RuntimeError(
            f"prefix velocity at step {k}: the replayed step {k - 1} does not land on the "
            "stored coordinates; the denoiser is not reproducible or the path fields are stale",
        )
    return -residual / (sig * sig)


__all__ = ["AF3Core", "af3_direction_for_core", "af3_gate_value", "af3_prefix_velocity", "af3_segment", "apply_se3"]
