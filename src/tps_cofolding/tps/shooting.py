"""The shooting move: the noise of the regenerated suffix, partly refreshed.

A single global correlation ``rho`` refreshes the stored standardized noise draws (the sampler inputs)
``step_eps ~ N(0, q_k)``:

    eps' = rho * eps + sqrt(1 - rho^2) * sqrt(q) * xi,   xi ~ N(0, I)

The move is ``mu_0``-reversible (a preconditioned Crank–Nicolson refresh), so Metropolis acceptance is
``min(1, exp(-Delta V))``. Replica scaling ``c`` and guide means are applied
downstream by the kernel; they must not appear in this refresh.

A per-step ``rho_j`` would still be valid MCMC (reversibility holds
coordinatewise). It is omitted because a single ``delta = 1 - rho^2`` is
what the 0.234 optimal-scaling rule targets. To restore a profile later,
fix weights ``w_j`` and set ``delta_j = w_j * delta`` with one adapted
scalar.

Journal rows written by this package use ``move_kind="pcn"``. Completed
runs may still store ``"tube"``; analysis accepts both.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

import torch

from typing import TYPE_CHECKING

from tps_cofolding.tps.path import assert_standardized_base_draw

if TYPE_CHECKING:
    from tps_cofolding.tps.path import TPSPath

__all__ = [
    "AUGMENTATION_KEEP",
    "AUGMENTATION_PCN",
    "AUGMENTATION_REDRAW",
    "NOISE_FRAMES",
    "NOISE_FRAME_HOLDER",
    "NOISE_FRAME_STORED",
    "PCN_AUGMENTATIONS",
    "PCN_MOVE_KIND",
    "PCN_MOVE_KINDS",
    "PCNConfig",
    "PCNRhoController",
    "attach_pcn_controller",
    "is_pcn_move",
    "normalize_noise_frame",
    "pcn_config_from_dict",
    "pcn_refresh_initial",
    "pcn_refresh_se3_step",
    "pcn_refresh_se3_suffix",
    "pcn_refresh_step",
    "pcn_refresh_step_with_rotation",
    "pcn_refresh_suffix",
    "reject_legacy_tube_keys",
    "resolve_kernel_initial_sigma",
    "replica_base_draws",
    "try_resolve_kernel_initial_sigma",
]

#: Frame the stored noise of a path is refreshed in. ``holder``: as the replica
#: that holds the path sees it, which keeps every replica at its own distribution after a
#: swap. ``stored``: as it was stored by the replica that drew it, which is what
#: runs made before the setting existed did.
NOISE_FRAME_HOLDER = "holder"
NOISE_FRAME_STORED = "stored"
NOISE_FRAMES = frozenset({NOISE_FRAME_HOLDER, NOISE_FRAME_STORED})

PCN_MOVE_KIND = "pcn"
LEGACY_PCN_MOVE_KIND = "tube"
PCN_MOVE_KINDS = frozenset({PCN_MOVE_KIND, LEGACY_PCN_MOVE_KIND})

_LEGACY_STUDY_KEYS = {
    "tube_prob": "pcn_prob",
    "tube": "pcn",
}
_LEGACY_PCN_BLOCK_KEYS = {
    "alpha": "rho",
    "schedule": None,
    "K": None,
    "sigma_max": None,
    "sigma_min": None,
    "schedule_power": None,
}


def normalize_noise_frame(value: Any) -> str:
    """Validate ``study.pcn.noise_frame``."""
    name = value.strip().lower() if isinstance(value, str) else None
    if name not in NOISE_FRAMES:
        raise ValueError(
            f"study.pcn.noise_frame must be one of {sorted(NOISE_FRAMES)}; got {value!r}",
        )
    return name


def is_pcn_move(move_kind: str | None) -> bool:
    """True for write-path ``pcn`` and journal-compat ``tube``."""
    return str(move_kind or "") in PCN_MOVE_KINDS


def reject_legacy_tube_keys(study_block: dict | None) -> None:
    """Reject pre-rename study keys; name the replacements."""
    if not study_block:
        return
    hits = [key for key in _LEGACY_STUDY_KEYS if key in study_block]
    if not hits:
        return
    parts = [
        f"{key!r} → study.{_LEGACY_STUDY_KEYS[key]}"
        for key in hits
    ]
    raise ValueError(
        "legacy tube config keys are rejected; use "
        + ", ".join(parts),
    )


#: What a suffix move does with the stored SE(3) augmentation of the steps it
#: replays (Algorithm 18 paths): ``pcn`` (default) refreshes the quaternion
#: Gaussian ``g ~ N(0, I_4)`` and translation ``t ~ N(0, I_3)`` with the same
#: global ``rho`` and co-rotates each noisy step's base draw into the new step
#: frame; ``keep`` reuses the stored rigid motions; ``redraw`` samples a fresh
#: frame per step.
AUGMENTATION_KEEP = "keep"
AUGMENTATION_REDRAW = "redraw"
AUGMENTATION_PCN = "pcn"
PCN_AUGMENTATIONS = frozenset({AUGMENTATION_KEEP, AUGMENTATION_REDRAW, AUGMENTATION_PCN})


@dataclass(frozen=True)
class PCNConfig:
    """Settings of the shooting move: one global correlation ``rho`` of the noise refresh.

    Parameters
    ----------
    rho
        Correlation in ``[0, 1]``. ``1`` is identity; ``0`` is a full redraw.
    full_seed
        If true, refresh ``x_0`` and all ``L`` increments, then regenerate
        from ``start_step=0``. If false, refresh only the suffix from the
        shoot index.
    noise_frame
        ``holder`` or ``stored``; see :data:`NOISE_FRAMES`. The kernel builder
        acts on it by recording, or not, the direction each step was drawn
        against: :func:`replica_base_draws` converts only steps that carry one.
    augmentation
        ``pcn`` (default), ``keep``, or ``redraw``; see :data:`PCN_AUGMENTATIONS`.
    refresh_initial_at_zero
        Controls whether a drawn shoot index ``k == 0`` also refreshes
        ``x_0 ~ N(0, sigma_0^2 I)`` with pCN at the same ``rho``. Defaults to
        ``None`` (auto-enabled when ``augmentation == "pcn"``, disabled under
        ``"keep"`` / ``"redraw"`` to keep historical RNG streams unchanged).
    """

    rho: float = 0.8
    full_seed: bool = False
    noise_frame: str = NOISE_FRAME_HOLDER
    augmentation: str = AUGMENTATION_PCN
    refresh_initial_at_zero: bool | None = None

    @property
    def should_refresh_initial_at_zero(self) -> bool:
        if self.refresh_initial_at_zero is not None:
            return bool(self.refresh_initial_at_zero)
        return self.augmentation == AUGMENTATION_PCN

    def __post_init__(self) -> None:
        if not (0.0 <= float(self.rho) <= 1.0):
            raise ValueError(f"pcn.rho must be in [0, 1]; got {self.rho}")
        normalize_noise_frame(self.noise_frame)
        if self.augmentation not in PCN_AUGMENTATIONS:
            raise ValueError(
                f"pcn.augmentation must be one of {sorted(PCN_AUGMENTATIONS)}; got {self.augmentation!r}",
            )


def pcn_config_from_dict(raw: dict | None) -> PCNConfig | None:
    """Parse ``study.pcn`` from campaign YAML.

    Write-strict: old schedule keys and the ``alpha`` alias are rejected.
    """
    if not raw:
        return None
    unknown_legacy = sorted(set(raw) & set(_LEGACY_PCN_BLOCK_KEYS))
    if unknown_legacy:
        renamed = [
            f"{key!r} → pcn.{_LEGACY_PCN_BLOCK_KEYS[key]}"
            if _LEGACY_PCN_BLOCK_KEYS[key] is not None
            else f"{key!r} (removed; use a single global rho)"
            for key in unknown_legacy
        ]
        raise ValueError(
            "legacy pcn / tube keys are rejected: " + "; ".join(renamed)
            + ". To restore a profile later, set delta_j = w_j * delta "
            "with one adapted scalar.",
        )
    allowed = {"rho", "full_seed", "noise_frame", "augmentation", "refresh_initial_at_zero"}
    extra = sorted(set(raw) - allowed)
    if extra:
        raise ValueError(f"unknown study.pcn keys: {extra}; allowed {sorted(allowed)}")
    return PCNConfig(
        rho=float(raw.get("rho", 0.8)),
        full_seed=bool(raw.get("full_seed", False)),
        noise_frame=(
            normalize_noise_frame(raw["noise_frame"])
            if "noise_frame" in raw
            else NOISE_FRAME_HOLDER
        ),
        augmentation=str(raw.get("augmentation", AUGMENTATION_PCN)).lower(),
        refresh_initial_at_zero=(
            None
            if "refresh_initial_at_zero" not in raw or raw["refresh_initial_at_zero"] is None
            else bool(raw["refresh_initial_at_zero"])
        ),
    )


def _fill_standard_normal(
    tensor: torch.Tensor,
    *,
    rng: random.Random | None = None,
    generator: torch.Generator | None = None,
) -> None:
    if generator is not None:
        tensor.normal_(generator=generator)
        return
    if rng is not None:
        seed = int(rng.getrandbits(63))
        gen = torch.Generator(device=tensor.device)
        gen.manual_seed(seed)
        tensor.normal_(generator=gen)
        return
    tensor.normal_()


def _broadcast_q_std(
    q: float | torch.Tensor,
    like: torch.Tensor,
    work_dtype: torch.dtype,
) -> tuple[float | torch.Tensor, torch.Tensor | None]:
    """Return ``(sqrt(max(q, 0)), positive_mask)`` broadcastable onto ``like``.

    Scalar ``q`` returns ``(math.sqrt(q), None)`` with zero GPU allocation;
    tensor ``q`` reshapes trailing singleton dims to match ``like.ndim``.
    """
    if not isinstance(q, torch.Tensor):
        q_f = float(q)
        return (math.sqrt(q_f) if q_f > 0.0 else 0.0), None
    q_t = q.to(device=like.device, dtype=work_dtype)
    while q_t.ndim < like.ndim:
        q_t = q_t.unsqueeze(-1)
    pos = q_t > 0.0
    return torch.sqrt(torch.clamp(q_t, min=0.0)), pos


def pcn_refresh_step(
    dW: torch.Tensor,
    rho: float,
    q: float | torch.Tensor,
    *,
    rng: random.Random | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Partially refresh one or more standardized noise draws (pCN / AR(1)).

    Parameters
    ----------
    dW
        Stored increment(s) with distribution ``N(0, q I)``.
    rho
        Correlation in ``[0, 1]``.
    q
        Step noise variance from the diffusion schedule (scalar or tensor
        broadcastable onto the leading dimensions of ``dW``).
    """
    assert_standardized_base_draw(dW)
    rho_f = float(max(0.0, min(1.0, rho)))
    if not isinstance(q, torch.Tensor):
        q_f = float(q)
        if q_f <= 0.0:
            return torch.zeros_like(dW)
        if rho_f >= 1.0 - 1e-15:
            return dW.clone()
        out = torch.empty_like(dW)
        _fill_standard_normal(out, rng=rng, generator=generator)
        if rho_f <= 0.0:
            refreshed = math.sqrt(q_f) * out
        else:
            coeff = math.sqrt(max(0.0, 1.0 - rho_f * rho_f))
            refreshed = rho_f * dW + coeff * math.sqrt(q_f) * out
        assert_standardized_base_draw(refreshed)
        return refreshed
    work_dtype = torch.float64 if dW.dtype == torch.float64 else torch.float32
    std_q, pos = _broadcast_q_std(q, dW, work_dtype)
    assert pos is not None
    if rho_f >= 1.0 - 1e-15:
        return torch.where(pos, dW, torch.zeros_like(dW))
    out = torch.empty(dW.shape, device=dW.device, dtype=work_dtype)
    _fill_standard_normal(out, rng=rng, generator=generator)
    if rho_f <= 0.0:
        refreshed_w = std_q * out
    else:
        coeff = math.sqrt(max(0.0, 1.0 - rho_f * rho_f))
        refreshed_w = rho_f * dW.to(dtype=work_dtype) + (coeff * std_q) * out
    refreshed = torch.where(pos, refreshed_w, torch.zeros_like(refreshed_w)).to(dtype=dW.dtype)
    assert_standardized_base_draw(refreshed)
    return refreshed


def pcn_refresh_step_with_rotation(
    dW: torch.Tensor,
    rho: float,
    q: float | torch.Tensor,
    *,
    rot_old: torch.Tensor,
    rot_new: torch.Tensor,
    rng: random.Random | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """pCN refresh of step-frame base draw(s) co-rotated from ``rot_old`` to ``rot_new``.

    Equivalent to refreshing the body-frame draw ``eps_body = dW @ rot_old^T``
    via pCN at correlation ``rho`` and rotating into the new step frame
    ``rot_new``:

        eps' = rho * (dW @ rot_old^T @ rot_new) + sqrt((1 - rho^2) * q) * z.

    Supports scalar or batched tensor ``q`` broadcastable onto the leading
    dimensions of ``dW``. Jointly reversible with quaternion-Gaussian pCN on
    ``rot_old -> rot_new`` under ``N(0, I_4) x N(0, q I)``.
    """
    assert_standardized_base_draw(dW)
    rho_f = float(max(0.0, min(1.0, rho)))
    is_tensor_q = isinstance(q, torch.Tensor)
    if not is_tensor_q and float(q) <= 0.0:
        return torch.zeros_like(dW)
    work_dtype = torch.float64 if dW.dtype == torch.float64 else torch.float32
    std_q, pos = _broadcast_q_std(q, dW, work_dtype)
    r_old = rot_old.to(device=dW.device, dtype=work_dtype)
    r_new = rot_new.to(device=dW.device, dtype=work_dtype)
    rel = torch.matmul(r_old.transpose(-1, -2), r_new)
    if rho_f >= 1.0 - 1e-15:
        if not is_tensor_q and torch.equal(r_old, r_new):
            return dW.clone()
        rotated = torch.matmul(dW.to(dtype=work_dtype), rel)
        if pos is not None:
            rotated = torch.where(pos, rotated, torch.zeros_like(rotated))
        return rotated.to(dtype=dW.dtype)
    out = torch.empty(dW.shape, device=dW.device, dtype=work_dtype)
    _fill_standard_normal(out, rng=rng, generator=generator)
    if rho_f <= 0.0:
        refreshed_w = std_q * out
    else:
        coeff = math.sqrt(max(0.0, 1.0 - rho_f * rho_f))
        rotated = torch.matmul(dW.to(dtype=work_dtype), rel)
        refreshed_w = rho_f * rotated + (coeff * std_q) * out
    if pos is not None:
        refreshed_w = torch.where(pos, refreshed_w, torch.zeros_like(refreshed_w))
    refreshed = refreshed_w.to(dtype=dW.dtype)
    assert_standardized_base_draw(refreshed)
    return refreshed


def pcn_refresh_se3_step(
    rot: torch.Tensor,
    trans: torch.Tensor,
    rho: float,
    *,
    quat: torch.Tensor | None = None,
    s_trans: float = 1.0,
    rng: random.Random | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """pCN refresh of one step's SE(3) augmentation ``(R, t, g)`` at correlation ``rho``.

    Refreshes the unnormalized 4D Gaussian quaternion ``g ~ N(0, I_4)`` and the
    Gaussian translation ``t ~ N(0, s_trans^2 I_3)`` with the same ``rho``:

        g' = rho * g + sqrt(1 - rho^2) * z_g,   R' = R(g' / ||g'||),
        t' = rho * t + sqrt(1 - rho^2) * s_trans * z_t.

    When ``quat`` is omitted (e.g. a legacy path or checkpoint), ``rot`` is
    lifted to an exact conditional Gaussian draw ``g | R ~ N(0, I_4)``.
    """
    from tps_cofolding.diffusion.augmentation import (
        quaternion_gaussian_to_matrix,
        sample_quat_gaussian_from_rotation,
    )

    work_dtype = torch.float64 if rot.dtype == torch.float64 else torch.float32
    rho_f = float(max(0.0, min(1.0, rho)))
    s_t = float(s_trans)
    if quat is None:
        g = sample_quat_gaussian_from_rotation(rot.to(dtype=work_dtype), rng=rng, generator=generator)
    else:
        g = quat.to(device=rot.device, dtype=work_dtype)
    if rho_f >= 1.0 - 1e-15:
        return rot.clone(), trans.clone(), g.to(dtype=rot.dtype).clone()
    t_work = trans.to(device=rot.device, dtype=work_dtype)
    z_g = torch.empty_like(g)
    _fill_standard_normal(z_g, rng=rng, generator=generator)
    z_t = torch.empty_like(t_work)
    _fill_standard_normal(z_t, rng=rng, generator=generator)
    if rho_f <= 0.0:
        g_new = z_g
        trans_new = s_t * z_t
    else:
        coeff = math.sqrt(max(0.0, 1.0 - rho_f * rho_f))
        g_new = rho_f * g + coeff * z_g
        trans_new = rho_f * t_work + coeff * s_t * z_t
    rot_new = quaternion_gaussian_to_matrix(g_new)
    return rot_new.to(dtype=rot.dtype), trans_new.to(dtype=trans.dtype), g_new.to(dtype=rot.dtype)


def pcn_refresh_se3_suffix(
    step_rot: torch.Tensor,
    step_trans: torch.Tensor,
    rho: float,
    *,
    shoot_index: int,
    step_quat: torch.Tensor | None = None,
    s_trans: float = 1.0,
    rng: random.Random | None = None,
    generator: torch.Generator | None = None,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Perturb ``(step_rot, step_trans, step_quat)[shoot_index:]`` in one batched GPU op."""
    n_steps = int(step_rot.shape[0])
    k = int(shoot_index)
    if k < 0 or k > n_steps:
        raise ValueError(f"shoot_index={shoot_index} out of range for L={n_steps}")
    if k == n_steps:
        return []
    q_slice = None if step_quat is None else step_quat[k:]
    rot_new, trans_new, quat_new = pcn_refresh_se3_step(
        step_rot[k:],
        step_trans[k:],
        rho,
        quat=q_slice,
        s_trans=s_trans,
        rng=rng,
        generator=generator,
    )
    return [(rot_new[i], trans_new[i], quat_new[i]) for i in range(n_steps - k)]


def try_resolve_kernel_initial_sigma(kernel: object) -> float | None:
    """Return ``kernel.initial_sigma`` if available, else ``None``."""
    try:
        sigma = resolve_kernel_initial_sigma(kernel)
    except ValueError:
        return None
    return sigma if sigma > 0.0 else None


def resolve_kernel_initial_sigma(kernel: object) -> float:
    """Read ``kernel.initial_sigma``, falling back to the diffusion schedule."""
    sigma = getattr(kernel, "initial_sigma", None)
    if callable(sigma):
        sigma = sigma()
    if sigma is not None:
        return float(sigma)
    core = getattr(kernel, "_core", None) or getattr(kernel, "core", None)
    schedule = getattr(core, "_schedule", None) if core is not None else None
    if schedule:
        from tps_cofolding.diffusion.params import initial_sigma_from_schedule

        return initial_sigma_from_schedule(schedule)
    raise ValueError("a shooting move that refreshes all sampler inputs (study.pcn.full_seed) requires kernel.initial_sigma")


def pcn_refresh_initial(
    x0: torch.Tensor,
    rho: float,
    sigma_init: float,
    *,
    rng: random.Random | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Refresh the initial noise ``x_0 ~ N(0, sigma_init^2 I)``.

    ``x0' = rho * x0 + sqrt(1 - rho^2) * sigma_init * xi``.
    """
    rho_f = float(max(0.0, min(1.0, rho)))
    sig = float(sigma_init)
    if sig <= 0.0:
        raise ValueError(f"initial_sigma must be positive; got {sigma_init}")
    if rho_f >= 1.0 - 1e-15:
        return x0.clone()
    out = torch.empty_like(x0)
    _fill_standard_normal(out, rng=rng, generator=generator)
    if rho_f <= 0.0:
        return sig * out
    coeff = math.sqrt(max(0.0, 1.0 - rho_f * rho_f))
    return rho_f * x0 + coeff * sig * out


def _per_step_scale(
    value: torch.Tensor, like: torch.Tensor,
) -> torch.Tensor:
    """``(L,)`` or ``(L, B)`` per-step scalars broadcast onto ``(L, B, N, 3)``."""
    t = value.to(device=like.device, dtype=torch.float64)
    if t.ndim == 1:
        return t.view(-1, 1, 1, 1)
    return t.view(int(t.shape[0]), int(t.shape[1]), 1, 1)


def _holder_scale(value: float | torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Scalar or ``(B,)`` holder-replica scalar broadcast onto ``(L, B, N, 3)``."""
    if isinstance(value, torch.Tensor):
        t = value.to(device=like.device, dtype=torch.float64).reshape(-1)
        if int(t.numel()) not in (1, int(like.shape[1])):
            raise ValueError(
                f"holder replica has {int(t.numel())} entries; expected 1 or "
                f"{int(like.shape[1])} walkers",
            )
        return t.view(1, -1, 1, 1)
    return torch.tensor(float(value), dtype=torch.float64, device=like.device)


def _broadcast_atom_mask(
    atom_mask: torch.Tensor,
    like: torch.Tensor,
) -> torch.Tensor:
    """Broadcast ``(N,)`` or ``(B, N)`` real-atom mask onto ``(L, B, N, 3)``."""
    m = atom_mask.to(device=like.device) > 0
    if m.ndim == 1:
        return m.view(1, 1, -1, 1)
    if m.ndim == 2:
        return m.unsqueeze(0).unsqueeze(-1)
    if m.ndim == 3:
        return m.unsqueeze(0)
    return m


def replica_base_draws(
    path: "TPSPath",
    *,
    shift: float | torch.Tensor,
    noise_scale: float | torch.Tensor,
    start_step: int = 0,
    atom_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Stored base draws re-standardized against the replica holding ``path``.

    A step drawn on replica ``g`` realised ``s_g d + c_g eps`` on real atoms
    (while padded ghost slots where ``atom_mask == 0`` remained ``1.0 * eps``).
    Seen from the holder replica ``(s_j, c_j)`` the same innovation has base draw

        (c_g eps + (s_g - s_j) d) / c_j

    on real atoms and ``eps`` on padded ghost slots. This is what the shooting
    move refreshes and what replay on the holder replica needs to reproduce the
    path. Steps without a recorded direction, or whose drawing replica is
    unknown, are returned as stored.

    Parameters
    ----------
    path :
        Path carrying ``step_eps`` and, when recorded, the tilt fields.
    shift, noise_scale :
        Drift shift ``s_j`` and noise scale ``c_j`` of the holder replica; scalars
        or one value per walker.
    start_step :
        First step returned, e.g. the shoot index.
    atom_mask :
        Optional ``(N,)`` or ``(B, N)`` mask of real atoms (1/True on real atoms,
        0/False on padded window slots).

    Returns
    -------
    Tensor
        ``(L - start_step, B, N, 3)`` base draws with distribution ``N(0, q_k)`` under
        the holder replica.
    """
    if path.step_eps is None:
        raise ValueError("path has no stored step_eps to re-standardize")
    k = int(start_step)
    eps = path.step_eps[k:]
    if path.step_tilt_dir is None:
        return eps
    assert path.step_tilt_shift is not None and path.step_noise_scale is not None
    direction = path.step_tilt_dir[k:].to(device=eps.device, dtype=torch.float64)
    shift_born = _per_step_scale(path.step_tilt_shift[k:], eps)
    noise_born = _per_step_scale(path.step_noise_scale[k:], eps)
    shift_now = _holder_scale(shift, eps)
    noise_now = _holder_scale(noise_scale, eps)
    known = torch.isfinite(shift_born) & torch.isfinite(noise_born)
    if atom_mask is not None:
        known = known & _broadcast_atom_mask(atom_mask, eps)
    converted = (
        torch.nan_to_num(noise_born) * eps.to(dtype=torch.float64)
        + (torch.nan_to_num(shift_born) - shift_now) * direction
    ) / noise_now
    out = torch.where(known, converted, eps.to(dtype=torch.float64))
    return out.to(dtype=eps.dtype)


rung_base_draws = replica_base_draws  # old name, kept for the tests


def pcn_refresh_suffix(
    step_eps: torch.Tensor,
    step_noise_var: torch.Tensor,
    rho: float,
    *,
    shoot_index: int,
    step_rot_old: list[torch.Tensor] | torch.Tensor | None = None,
    step_rot_new: list[torch.Tensor] | torch.Tensor | None = None,
    rng: random.Random | None = None,
) -> list[torch.Tensor]:
    """Perturb ``step_eps[shoot_index:]`` with a single global ``rho``.

    Reads ``step_noise_var`` once (one host read instead of ``L - k`` syncs).
    When ``step_rot_old`` and ``step_rot_new`` are supplied (length
    ``L - shoot_index``), each noisy step is co-rotated from ``rot_old`` into
    ``rot_new`` before mixing using a shared ``torch.Generator``.
    """
    assert_standardized_base_draw(step_eps)
    n_steps = int(step_eps.shape[0])
    k = int(shoot_index)
    if k < 0 or k >= n_steps:
        raise ValueError(f"shoot_index={shoot_index} out of range for L={n_steps}")
    co_rotate = step_rot_old is not None and step_rot_new is not None
    q_vals = [float(v) for v in step_noise_var[k:n_steps].detach().reshape(-1).cpu().tolist()]
    gen: torch.Generator | None = None
    if co_rotate and rng is not None:
        gen = torch.Generator(device=step_eps.device)
        gen.manual_seed(int(rng.getrandbits(63)))
    overrides: list[torch.Tensor] = []
    for offset, m in enumerate(range(k, n_steps)):
        q_m = q_vals[offset]
        if co_rotate:
            assert step_rot_old is not None and step_rot_new is not None
            overrides.append(
                pcn_refresh_step_with_rotation(
                    step_eps[m],
                    rho,
                    q_m,
                    rot_old=step_rot_old[offset],
                    rot_new=step_rot_new[offset],
                    generator=gen,
                ),
            )
        else:
            overrides.append(
                pcn_refresh_step(
                    step_eps[m],
                    rho,
                    q_m,
                    rng=rng,
                ),
            )
    return overrides


@dataclass
class PCNRhoController:
    """Robbins–Monro adaptation of ``delta = 1 - rho^2`` on the logit scale.

    Target acceptance is ``a_star = 0.234``. The update is

        theta <- theta + gamma_t * (hat_a - a_star)
        delta = sigmoid(theta)

    with ``gamma_t = c / t**0.6``. Adaptation starts only after the caller
    reports that the OPES bias has frozen; until then ``rho`` is held fixed
    so diminishing adaptation is preserved.

    Each update is projected onto ``rho in [rho_min, rho_max]``, a finite
    ``theta`` interval. Without it ``theta`` grows without bound whenever the
    target is out of reach (acceptance above 0.234 even at full refresh), and
    with ``gamma_t`` already small it can never come back: the chignolin
    opes_metad controller ended at ``theta = 122`` after 1.36M steps. ``rho =
    0.1`` keeps 1% of the old draw's variance, which is full refresh in
    practice. A restored ``theta`` outside the interval is projected on the
    next update.
    """

    target_accept: float = 0.234
    step_size: float = 1.0
    exponent: float = 0.6
    rho: float = 0.8
    enabled: bool = False
    step: int = 0
    delta_v_values: list[float] = field(default_factory=list)
    rho_min: float = 0.1
    rho_max: float = 0.995

    def __post_init__(self) -> None:
        if not 0.0 < float(self.rho_min) < float(self.rho_max) < 1.0:
            raise ValueError(
                f"need 0 < rho_min < rho_max < 1; got rho_min={self.rho_min}, rho_max={self.rho_max}",
            )
        delta = max(1e-8, min(1.0 - 1e-8, 1.0 - float(self.rho) ** 2))
        self._theta = math.log(delta / (1.0 - delta))

    def _theta_range(self) -> tuple[float, float]:
        """``(theta_lo, theta_hi)`` for ``rho`` in ``[rho_min, rho_max]``, ``delta = 1 - rho^2``."""
        lo = 1.0 - float(self.rho_max) ** 2
        hi = 1.0 - float(self.rho_min) ** 2
        return math.log(lo / (1.0 - lo)), math.log(hi / (1.0 - hi))

    @property
    def delta(self) -> float:
        return 1.0 / (1.0 + math.exp(-self._theta))

    def observe(
        self,
        accepted: bool,
        *,
        frozen: bool,
        delta_v: float | None = None,
    ) -> float:
        """Update from one shooting-move Metropolis outcome; return the current ``rho``."""
        if delta_v is not None and math.isfinite(float(delta_v)):
            self.delta_v_values.append(float(delta_v))
        if not frozen or not self.enabled:
            return float(self.rho)
        self.step += 1
        t = max(1, self.step)
        gamma = float(self.step_size) / (t ** float(self.exponent))
        hat_a = 1.0 if accepted else 0.0
        theta_lo, theta_hi = self._theta_range()
        self._theta = min(theta_hi, max(theta_lo, self._theta + gamma * (hat_a - float(self.target_accept))))
        delta = self.delta
        self.rho = math.sqrt(max(0.0, 1.0 - delta))
        return float(self.rho)

    def state_dict(self) -> dict[str, float | int | bool]:
        return {
            "rho": float(self.rho),
            "delta": float(self.delta),
            "theta": float(self._theta),
            "step": int(self.step),
            "enabled": bool(self.enabled),
            "target_accept": float(self.target_accept),
            "step_size": float(self.step_size),
            "exponent": float(self.exponent),
            "rho_min": float(self.rho_min),
            "rho_max": float(self.rho_max),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.rho = float(state.get("rho", self.rho))
        if "theta" in state:
            self._theta = float(state["theta"])
        else:
            fallback_delta = max(1e-8, min(1.0 - 1e-8, 1.0 - float(self.rho) ** 2))
            self._theta = math.log(fallback_delta / (1.0 - fallback_delta))
        self.step = int(state.get("step", self.step))
        self.enabled = bool(state.get("enabled", self.enabled))
        self.target_accept = float(state.get("target_accept", self.target_accept))
        self.step_size = float(state.get("step_size", self.step_size))
        self.exponent = float(state.get("exponent", self.exponent))
        self.rho_min = float(state.get("rho_min", self.rho_min))
        self.rho_max = float(state.get("rho_max", self.rho_max))


def attach_pcn_controller(state: Any, *, pcn_prob: float, pcn_config: PCNConfig | None) -> None:
    """Give a run state the adaptive correlation of the shooting move, when the run uses the move.

    A state that already carries a controller (one restored from a checkpoint) keeps it.
    """
    if pcn_prob <= 0.0 or state is None:
        return
    if getattr(state, "pcn_rho_controller", None) is not None:
        return
    rho0 = 0.8 if pcn_config is None else float(pcn_config.rho)
    state.pcn_rho_controller = PCNRhoController(rho=rho0, enabled=True)
