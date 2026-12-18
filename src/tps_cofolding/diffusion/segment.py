"""Multi-step and ragged Algorithm 18 rollout segments on any denoiser core.

Paper: Eq. (1) [eq:main-generator], Eq. (2) [eq:main-step], Eq. (14) [eq:main-tempering];
SI Alg. S1 [alg:iid-sampling], SI Alg. S5 [alg:score-temper].

A core exposes ``schedule`` (list of :class:`StepSchedule`), ``af3_params``,
``_mask_terms(device, dtype)``, ``_call_denoiser(x, sigma, batch_size=)``, and the
tempering attributes ``tempering_gate``, ``tempering_direction``, and
``record_tilt_direction``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import torch

from tps_cofolding.diffusion.augmentation import (
    apply_se3,
    centre_and_augment,
    identity_augmentation,
    sample_se3_augmentation_with_quat,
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
    aug_overrides: Sequence[
        tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        | None
    ] | None = None,
    prefix_velocity: torch.Tensor | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[dict[str, Any]]]:
    """Integrate steps ``start_step .. end_step - 1`` starting from ``atom_coords`` (``[B, N_atom, 3]``).

    Paper: Eq. (1) [eq:main-generator], Eq. (2) [eq:main-step], Eq. (14) [eq:main-tempering];
    SI Alg. S1 [alg:iid-sampling], SI Alg. S5 [alg:score-temper].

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
        quat: torch.Tensor | None = None
        if aug is not None:
            if len(aug) == 3:
                rot, trans, quat = aug  # type: ignore[misc]
                quat = quat.to(device=x.device, dtype=x.dtype)
            else:
                rot, trans = aug  # type: ignore[misc]
            rot = rot.to(device=x.device, dtype=x.dtype)
            trans = trans.to(device=x.device, dtype=x.dtype)
        elif params.augmentation == AUGMENTATION_IDENTITY:
            rot, trans = identity_augmentation(b, device=x.device, dtype=x.dtype)
        else:
            rot, trans, quat = sample_se3_augmentation_with_quat(b, device=x.device, dtype=x.dtype)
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
        if quat is not None:
            out.meta["aug_quat"] = quat.detach()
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


@torch.inference_mode()
def af3_prefix_velocity(core: AF3Core, path: Any, k: int, *, schedule_step: int | None = None, strict: bool = True) -> torch.Tensor | None:
    """Reconstruct prefix score direction ``u_{k-1} = (D_{k-1} - x_hat_{k-1}) / t_hat_{k-1}^2`` (``[B, N_atom, 3]``).

    Paper: Eq. (2) [eq:main-step], Eq. (14) [eq:main-tempering]; SI Alg. S5 [alg:score-temper].

    Costs one denoiser call and returns ``None`` for ``k == 0`` (no previous step).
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


@dataclass(frozen=True)
class PackedRaggedOverrides:
    """Contiguous step-major override buffers in sorted-walker order.

    ``order`` maps sorted position ``j`` to original walker index ``order[j]``
    with non-decreasing ``start_steps[order[j]]``. All step tensors have leading
    shape ``(end_step - k_min, n_walkers, ...)`` so active walkers at step ``s``
    occupy the contiguous prefix ``[s - k_min, :n_active]``.
    """

    order: tuple[int, ...]
    k_min: int
    eps: torch.Tensor | None = None
    rot: torch.Tensor | None = None
    trans: torch.Tensor | None = None
    quat: torch.Tensor | None = None


def _write_step_stat(
    buf: torch.Tensor,
    step_off: int,
    c0: int,
    c1: int,
    val: Any,
) -> None:
    """Write a scalar or ``(b,)`` stat into ``buf[step_off, c0:c1]``."""
    if c1 <= c0:
        return
    if isinstance(val, torch.Tensor):
        v = val.detach().to(device=buf.device, dtype=buf.dtype).reshape(-1)
        buf[step_off, c0:c1] = v
    else:
        buf[step_off, c0:c1].fill_(float(val))


def _pack_list_overrides(
    order: tuple[int, ...],
    starts_sorted: Sequence[int],
    k_min: int,
    end: int,
    *,
    n_atoms: int,
    device: torch.device,
    dtype: torch.dtype,
    eps_overrides: Sequence[Sequence[torch.Tensor | None] | None] | None,
    aug_overrides: Sequence[
        Sequence[
            tuple[torch.Tensor, torch.Tensor]
            | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            | None
        ]
        | None
    ]
    | None,
) -> PackedRaggedOverrides | None:
    """Pack per-walker override lists into contiguous sorted-walker buffers."""
    if eps_overrides is None and aug_overrides is None:
        return None
    w = len(order)
    n_span = end - k_min
    eps_buf: torch.Tensor | None = None
    if eps_overrides is not None and all(
        eps_overrides[r] is not None and all(e is not None for e in eps_overrides[r])  # type: ignore[union-attr]
        for r in order
    ):
        eps_buf = torch.zeros((n_span, w, n_atoms, 3), device=device, dtype=dtype)
        for j, r in enumerate(order):
            seq = eps_overrides[r]
            if seq:
                off = starts_sorted[j] - k_min
                eps_buf[off:, j] = torch.cat(list(seq), dim=0).to(device=device, dtype=dtype)  # type: ignore[arg-type]
    rot_buf: torch.Tensor | None = None
    trans_buf: torch.Tensor | None = None
    quat_buf: torch.Tensor | None = None
    if aug_overrides is not None and all(
        aug_overrides[r] is not None and all(a is not None for a in aug_overrides[r])  # type: ignore[union-attr]
        for r in order
    ):
        rot_buf = torch.zeros((n_span, w, 3, 3), device=device, dtype=dtype)
        trans_buf = torch.zeros((n_span, w, 1, 3), device=device, dtype=dtype)
        has_quat = all(
            len(a) == 3  # type: ignore[arg-type]
            for r in order
            for a in (aug_overrides[r] or ())
        )
        if has_quat:
            quat_buf = torch.zeros((n_span, w, 4), device=device, dtype=dtype)
        for j, r in enumerate(order):
            seq = aug_overrides[r]
            if seq:
                off = starts_sorted[j] - k_min
                rot_buf[off:, j] = torch.cat([a[0] for a in seq], dim=0).to(device=device, dtype=dtype)  # type: ignore[index]
                trans_buf[off:, j] = torch.cat([a[1] for a in seq], dim=0).to(device=device, dtype=dtype)  # type: ignore[index]
                if quat_buf is not None:
                    quat_buf[off:, j] = torch.cat([a[2] for a in seq], dim=0).to(device=device, dtype=dtype)  # type: ignore[index]
    return PackedRaggedOverrides(
        order=order,
        k_min=k_min,
        eps=eps_buf,
        rot=rot_buf,
        trans=trans_buf,
        quat=quat_buf,
    )


@torch.inference_mode()
def af3_segment_ragged(
    core: AF3Core,
    x_starts: Sequence[torch.Tensor],
    start_steps: Sequence[int],
    end_step: int,
    *,
    noise_scale: torch.Tensor,
    score_scale: torch.Tensor,
    schedule_power: float = 0.0,
    eps_overrides: Sequence[Sequence[torch.Tensor | None] | None] | None = None,
    aug_overrides: Sequence[
        Sequence[
            tuple[torch.Tensor, torch.Tensor]
            | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            | None
        ]
        | None
    ]
    | None = None,
    packed_overrides: PackedRaggedOverrides | None = None,
    prefix_velocities: Sequence[torch.Tensor | None] | None = None,
    batch_cap: int | None = None,
) -> list[Any]:
    """Run Algorithm 18 suffixes with independent per-walker ``start_steps[r]`` in one batched rollout.

    Paper: Eq. (1) [eq:main-generator], Eq. (2) [eq:main-step], Eq. (7) [eq:main-proposal],
    Eq. (14) [eq:main-tempering]; SI Alg. S5 [alg:score-temper].
    """
    from tps_cofolding.tps.path import TPSPath

    n_walkers = len(x_starts)
    if n_walkers == 0:
        return []
    if len(start_steps) != n_walkers:
        raise ValueError(f"start_steps length {len(start_steps)} != n_walkers {n_walkers}")
    end = int(end_step)
    starts = [int(k) for k in start_steps]
    for r, k in enumerate(starts):
        if k < 0 or k > end:
            raise ValueError(f"walker {r}: start_step={k} out of range [0, {end}]")

    if packed_overrides is not None:
        order = packed_overrides.order
        if len(order) != n_walkers:
            raise ValueError(f"packed_overrides.order length {len(order)} != n_walkers {n_walkers}")
    else:
        order = tuple(sorted(range(n_walkers), key=starts.__getitem__))
    starts_sorted = [starts[r] for r in order]
    k_min = starts_sorted[0]
    n_span = end - k_min

    params: AF3Params = core.af3_params
    direction = af3_direction_for_core(core)
    record_tilt = bool(getattr(core, "record_tilt_direction", False))
    need_direction = _needs_direction(core, noise_scale, score_scale)
    ref = x_starts[0]
    device, dtype = ref.device, ref.dtype
    n_atoms = int(ref.shape[1])
    mask_1, mask_3_1, count_1 = core._mask_terms(device, dtype)
    denoise = lambda state, sigma: core._call_denoiser(state, sigma, batch_size=int(state.shape[0]))  # noqa: E731

    order_t = torch.tensor(order, device=device, dtype=torch.long)
    c_sorted = noise_scale.to(device=device).index_select(0, order_t)
    g_sorted = score_scale.to(device=device).index_select(0, order_t)
    x_cur = torch.cat([x_starts[r] for r in order], dim=0).to(device=device, dtype=dtype).contiguous()
    vel_cur = torch.zeros_like(x_cur)
    has_vel = [False] * n_walkers
    if prefix_velocities is not None:
        for j, r in enumerate(order):
            pv = prefix_velocities[r]
            if pv is not None:
                vel_cur[j : j + 1] = pv.to(device=device, dtype=dtype)
                has_vel[j] = True

    if packed_overrides is None and (eps_overrides is not None or aug_overrides is not None):
        packed_overrides = _pack_list_overrides(
            order,
            starts_sorted,
            k_min,
            end,
            n_atoms=n_atoms,
            device=device,
            dtype=dtype,
            eps_overrides=eps_overrides,
            aug_overrides=aug_overrides,
        )

    packed_eps = (
        packed_overrides.eps.to(device=device, dtype=dtype)
        if packed_overrides is not None and packed_overrides.eps is not None
        else None
    )
    packed_rot = (
        packed_overrides.rot.to(device=device, dtype=dtype)
        if packed_overrides is not None and packed_overrides.rot is not None
        else None
    )
    packed_trans = (
        packed_overrides.trans.to(device=device, dtype=dtype)
        if packed_overrides is not None and packed_overrides.trans is not None
        else None
    )
    packed_quat = (
        packed_overrides.quat.to(device=device, dtype=dtype)
        if packed_overrides is not None and packed_overrides.quat is not None
        else None
    )

    traj_buf = torch.empty((n_span + 1, n_walkers, n_atoms, 3), device=device, dtype=dtype)
    for j in range(n_walkers):
        traj_buf[starts_sorted[j] - k_min, j] = x_cur[j]

    eps_buf = torch.empty((n_span, n_walkers, n_atoms, 3), device=device, dtype=dtype)
    rot_buf = torch.empty((n_span, n_walkers, 3, 3), device=device, dtype=dtype)
    trans_buf = torch.empty((n_span, n_walkers, 1, 3), device=device, dtype=dtype)
    quat_buf: torch.Tensor | None = None
    walker_all_quat = [True] * n_walkers

    logw_buf = torch.zeros((n_span, n_walkers), device=device, dtype=torch.float64)
    score_lin_buf = torch.zeros((n_span, n_walkers), device=device, dtype=torch.float64)
    score_quad_buf = torch.zeros((n_span, n_walkers), device=device, dtype=torch.float64)
    eps_quad_buf = torch.zeros((n_span, n_walkers), device=device, dtype=torch.float64)
    noise_dof_buf = torch.zeros((n_span, n_walkers), device=device, dtype=torch.float64)
    shell_quad_buf = torch.full((n_span, n_walkers), float("nan"), device=device, dtype=torch.float64)
    virial_buf = torch.full((n_span, n_walkers), float("nan"), device=device, dtype=torch.float64)

    tilt_dir_buf: torch.Tensor | None = None
    tilt_shift_buf: torch.Tensor | None = None
    noise_scale_buf: torch.Tensor | None = None
    walker_has_tilt = [False] * n_walkers

    cap = int(batch_cap) if batch_cap is not None and int(batch_cap) > 0 else n_walkers
    c_vals_host = [float(v) for v in c_sorted.detach().cpu().reshape(-1).tolist()]
    g_vals_host = [float(v) for v in g_sorted.detach().cpu().reshape(-1).tolist()]
    shift_vals_host = [
        float(drift_shift_scale(score_scale=g_v, noise_scale=c_v))
        for c_v, g_v in zip(c_vals_host, g_vals_host, strict=True)
    ]
    n_active = 0

    for step_off, s in enumerate(range(k_min, end)):
        while n_active < n_walkers and starts_sorted[n_active] <= s:
            n_active += 1
        if n_active == 0:
            continue
        sch = core.schedule[s]
        gate = af3_gate_value(core, sch.sigma_tm, schedule_power=schedule_power)
        for c0 in range(0, n_active, cap):
            c1 = min(c0 + cap, n_active)
            b = c1 - c0
            x_chunk = x_cur[c0:c1]
            c_chunk = c_sorted[c0:c1]
            g_chunk = g_sorted[c0:c1]
            mask = mask_1.expand(b, -1) if mask_1.shape[0] == 1 and b > 1 else mask_1
            mask_3 = mask.unsqueeze(-1) if mask_1.shape[0] == 1 and b > 1 else mask_3_1

            if packed_rot is not None and packed_trans is not None:
                rot_chunk = packed_rot[step_off, c0:c1]
                trans_chunk = packed_trans[step_off, c0:c1]
                quat_chunk = packed_quat[step_off, c0:c1] if packed_quat is not None else None
            elif params.augmentation == AUGMENTATION_IDENTITY:
                rot_chunk, trans_chunk = identity_augmentation(b, device=device, dtype=dtype)
                quat_chunk = None
            else:
                rot_chunk, trans_chunk, quat_chunk = sample_se3_augmentation_with_quat(
                    b, device=device, dtype=dtype,
                )

            eps_chunk = packed_eps[step_off, c0:c1] if packed_eps is not None else None

            vel_chunk: torch.Tensor | None = None
            chunk_has_vel = has_vel[c0:c1]
            c_is_one_chunk = all(c_vals_host[idx] == 1.0 for idx in range(c0, c1))
            shift_is_zero_chunk = all(abs(shift_vals_host[idx]) <= 1e-15 for idx in range(c0, c1))
            record_only_chunk = shift_is_zero_chunk
            if any(chunk_has_vel):
                if (
                    s > 0
                    and need_direction
                    and direction == TILT_DIRECTION_PREFIX_VELOCITY
                    and sch.noise_var > 0.0
                    and not record_only_chunk
                    and not all(chunk_has_vel)
                ):
                    raise ValueError(
                        "a tempered suffix along prefix_velocity needs prefix_velocity for every active walker",
                    )
                vel_chunk = vel_cur[c0:c1]
            elif (
                s > 0
                and need_direction
                and direction == TILT_DIRECTION_PREFIX_VELOCITY
                and sch.noise_var > 0.0
                and not record_only_chunk
            ):
                raise ValueError(
                    "a tempered suffix along prefix_velocity needs prefix_velocity for every active walker",
                )

            out = af3_step(
                x_chunk,
                sch,
                params=params,
                denoise=denoise,
                mask=mask,
                mask_3=mask_3,
                count=count_1,
                rotation=rot_chunk,
                translation=trans_chunk,
                base_eps=eps_chunk,
                noise_scale=c_chunk,
                score_scale=g_chunk,
                gate=gate,
                direction=direction,
                prev_velocity=vel_chunk,
                need_direction=need_direction,
                record_tilt=record_tilt,
                c_is_one_hint=c_is_one_chunk,
                shift_is_zero_hint=shift_is_zero_chunk,
            )

            x_cur[c0:c1] = out.x_next
            vel_cur[c0:c1] = out.velocity
            for j in range(c0, c1):
                has_vel[j] = True
            traj_buf[step_off + 1, c0:c1] = out.x_next
            eps_buf[step_off, c0:c1] = out.base_eps
            rot_buf[step_off, c0:c1] = rot_chunk
            trans_buf[step_off, c0:c1] = trans_chunk
            if quat_chunk is not None:
                if quat_buf is None:
                    quat_buf = torch.zeros((n_span, n_walkers, 4), device=device, dtype=dtype)
                quat_buf[step_off, c0:c1] = quat_chunk
            else:
                for j in range(c0, c1):
                    walker_all_quat[j] = False

            meta = out.meta
            _write_step_stat(logw_buf, step_off, c0, c1, meta.get("log_w_k", 0.0))
            _write_step_stat(score_lin_buf, step_off, c0, c1, meta.get("score_linear", 0.0))
            _write_step_stat(score_quad_buf, step_off, c0, c1, meta.get("score_quadratic", 0.0))
            _write_step_stat(eps_quad_buf, step_off, c0, c1, meta.get("eps_quadratic", 0.0))
            _write_step_stat(noise_dof_buf, step_off, c0, c1, meta.get("noise_dof", 0.0))
            _write_step_stat(shell_quad_buf, step_off, c0, c1, meta.get("shell_quadratic", float("nan")))
            _write_step_stat(virial_buf, step_off, c0, c1, meta.get("virial", float("nan")))
            if "tilt_dir" in meta:
                if tilt_dir_buf is None:
                    tilt_dir_buf = torch.zeros((n_span, n_walkers, n_atoms, 3), device=device, dtype=dtype)
                    tilt_shift_buf = torch.full((n_span, n_walkers), float("nan"), device=device, dtype=torch.float64)
                    noise_scale_buf = torch.full((n_span, n_walkers), float("nan"), device=device, dtype=torch.float64)
                tilt_dir_buf[step_off, c0:c1] = meta["tilt_dir"].detach().to(device=device, dtype=dtype)
                assert tilt_shift_buf is not None and noise_scale_buf is not None
                _write_step_stat(tilt_shift_buf, step_off, c0, c1, meta["tilt_shift"])
                _write_step_stat(noise_scale_buf, step_off, c0, c1, meta.get("noise_scale", 1.0))
                for j in range(c0, c1):
                    walker_has_tilt[j] = True

    if n_span > 0:
        sigma_vals = [float(core.schedule[k_min].sigma_tm)] + [
            float(core.schedule[s].sigma_t) for s in range(k_min, end)
        ]
        nv_vals = [float(core.schedule[s].noise_var) for s in range(k_min, end)]
    else:
        s0 = float(core.schedule[k_min].sigma_tm) if 0 <= k_min < len(core.schedule) else 0.0
        sigma_vals = [s0]
        nv_vals = []
    sigmas_full = torch.tensor(sigma_vals, dtype=torch.float32, device=device)
    nv_full = torch.tensor(nv_vals, dtype=torch.float64, device=device)

    results: list[Any] = [None] * n_walkers
    for j, r in enumerate(order):
        off = starts_sorted[j] - k_min
        n_steps_r = end - starts_sorted[j]
        traj_r = traj_buf[off:, j : j + 1].clone()
        sigmas_r = sigmas_full[off:].clone()
        if n_steps_r == 0:
            results[r] = TPSPath(
                trajectory=traj_r,
                sigmas=sigmas_r,
                step_aug_identity=False,
            )
            continue
        has_t = walker_has_tilt[j] and tilt_dir_buf is not None
        assert not has_t or (tilt_shift_buf is not None and noise_scale_buf is not None)
        results[r] = TPSPath(
            trajectory=traj_r,
            sigmas=sigmas_r,
            step_eps=eps_buf[off:, j : j + 1].clone(),
            step_noise_var=nv_full[off:].clone(),
            step_rot=rot_buf[off:, j : j + 1].clone(),
            step_trans=trans_buf[off:, j : j + 1].clone(),
            step_quat=(
                quat_buf[off:, j : j + 1].clone()
                if quat_buf is not None and walker_all_quat[j]
                else None
            ),
            step_aug_identity=False,
            step_logw=logw_buf[off:, j].clone(),
            step_score_linear=score_lin_buf[off:, j].clone(),
            step_score_quadratic=score_quad_buf[off:, j].clone(),
            step_eps_quadratic=eps_quad_buf[off:, j].clone(),
            step_noise_dof=noise_dof_buf[off:, j].clone(),
            step_shell_quadratic=shell_quad_buf[off:, j].clone(),
            step_virial=virial_buf[off:, j].clone(),
            step_tilt_dir=tilt_dir_buf[off:, j : j + 1].clone() if has_t else None,  # type: ignore[index]
            step_tilt_shift=tilt_shift_buf[off:, j].clone() if has_t else None,  # type: ignore[index]
            step_noise_scale=noise_scale_buf[off:, j].clone() if has_t else None,  # type: ignore[index]
        )
    return results


__all__ = [
    "AF3Core",
    "PackedRaggedOverrides",
    "af3_direction_for_core",
    "af3_gate_value",
    "af3_prefix_velocity",
    "af3_segment",
    "af3_segment_ragged",
    "apply_se3",
]
