"""Shared cofolding-backend capability and sampler-core contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import torch

if TYPE_CHECKING:
    from tps_cofolding.evaluation.tps.kernel import TPSPath

__all__ = [
    "CofoldBackendCapability",
    "SamplerCore",
    "path_from_segment",
    "sigmas_for_segment",
]


@dataclass(frozen=True)
class CofoldBackendCapability:
    """Static metadata describing what a cofolding backend can produce."""

    name: str
    """Backend identifier (e.g. ``boltz2``, ``decaf_boltz1``, ``protenix``)."""

    n_atoms: int
    """Number of atoms per structure in backend coordinate ordering."""

    has_explicit_hydrogens: bool
    """True when terminal coords include explicit H (Boltz-2 all-atom mode)."""

    @property
    def heavy_atom_only(self) -> bool:
        return not self.has_explicit_hydrogens


@runtime_checkable
class SamplerCore(Protocol):
    """Minimal forward-sampling contract shared by Boltz/DeCAF/Protenix cores."""

    @property
    def device(self) -> torch.device:
        ...

    @property
    def num_sampling_steps(self) -> int:
        ...

    def build_schedule(self, num_steps: int | None = None) -> None:
        ...

    def sample_initial_noise(self) -> torch.Tensor:
        """Return ``(B, N, 3)`` coordinates at the highest noise level."""
        ...

    def generate_segment(
        self,
        x_k: torch.Tensor,
        start_step: int,
        end_step: int,
    ) -> tuple[list[torch.Tensor], list[dict[str, Any]]]:
        """Integrate from ``start_step`` to ``end_step`` inclusive.

        Returns
        -------
        traj_frames:
            List of ``(B, N, 3)`` tensors including the starting frame at index 0.
        meta_list:
            Per-step metadata dicts with at least ``sigma_t`` / ``sigma_tm`` keys.
        """
        ...


def sigmas_for_segment(
    schedule: list[Any] | None,
    start_step: int,
    meta_list: list[dict[str, Any]],
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Build a sigma ladder for one ``generate_segment`` call."""
    values: list[float] = []
    if schedule is not None and 0 <= start_step < len(schedule):
        entry = schedule[start_step]
        if isinstance(entry, tuple):
            sigma_tm = entry[0]
        elif hasattr(entry, "sigma_tm"):
            sigma_tm = entry.sigma_tm
        else:
            sigma_tm = float(entry)
        values.append(float(sigma_tm))
    elif meta_list:
        values.append(float(meta_list[0].get("sigma_tm", meta_list[0].get("t_hat", 0.0))))
    else:
        values.append(0.0)
    for meta in meta_list:
        values.append(float(meta.get("sigma_t", meta.get("t_hat", 0.0))))
    return torch.tensor(values, dtype=torch.float32, device=device)


def _stack_meta_stat(
    meta_list: list[dict[str, Any]],
    key: str,
    trajectory: torch.Tensor,
) -> torch.Tensor:
    """Stack per-step meta stats to ``(L,)`` or ``(L, B)``.

    Under cross-replica batched shooting a suffix mixes stochastic steps (whose
    stats are per-row ``(B,)`` tensors) with deterministic steps (``noise_var==0``
    at ``sigma->0``) that record a single scalar. A scalar stat applies to every
    row, so width-1 rows are broadcast to the batch width before stacking rather
    than erroring on the ragged shapes.
    """
    rows: list[torch.Tensor] = []
    width = 1
    for meta in meta_list:
        raw = meta.get(key, 0.0)
        if isinstance(raw, torch.Tensor):
            row = raw.detach().to(device=trajectory.device, dtype=torch.float64).reshape(-1)
        else:
            row = torch.tensor([float(raw)], dtype=torch.float64, device=trajectory.device)
        rows.append(row)
        width = max(width, int(row.shape[0]))
    if width > 1:
        rows = [
            row.expand(width) if int(row.shape[0]) == 1 else row
            for row in rows
        ]
    stacked = torch.stack(rows, dim=0)
    if int(stacked.shape[1]) == 1:
        return stacked.reshape(-1)
    return stacked


def path_from_segment(
    traj_frames: list[torch.Tensor],
    meta_list: list[dict[str, Any]],
    schedule: list[Any] | None,
    start_step: int,
    *,
    eps_list: list[torch.Tensor] | None = None,
    rot_list: list[torch.Tensor] | None = None,
    trans_list: list[torch.Tensor] | None = None,
    quat_list: list[torch.Tensor] | None = None,
    logw_list: list[float] | None = None,
    aug_identity: bool = False,
) -> "TPSPath":
    """Convert sampler-core segment output to :class:`TPSPath`."""
    from tps_cofolding.evaluation.tps.kernel import TPSPath

    trajectory = torch.stack(traj_frames, dim=0)
    sigmas = sigmas_for_segment(
        schedule,
        start_step,
        meta_list,
        device=trajectory.device,
    )
    step_eps = None
    step_noise_var = None
    step_rot = None
    step_trans = None
    step_quat = None
    if eps_list is not None and meta_list:
        if len(eps_list) != len(meta_list):
            raise ValueError(
                f"eps_list length {len(eps_list)} != meta_list length {len(meta_list)}",
            )
        step_eps = torch.stack(eps_list, dim=0)
        step_noise_var = torch.tensor(
            [float(m.get("noise_var", 0.0)) for m in meta_list],
            dtype=torch.float64,
            device=trajectory.device,
        )
    if aug_identity and (rot_list is not None or trans_list is not None):
        raise ValueError(
            "aug_identity=True records an implicit identity augmentation; "
            "pass neither rot_list nor trans_list",
        )
    if rot_list is not None and trans_list is not None:
        if len(rot_list) != len(meta_list) or len(trans_list) != len(meta_list):
            raise ValueError(
                "rot_list/trans_list length must match meta_list "
                f"(got {len(rot_list)}, {len(trans_list)}, {len(meta_list)})",
            )
        step_rot = torch.stack(rot_list, dim=0)
        step_trans = torch.stack(trans_list, dim=0)
        if quat_list is not None:
            if len(quat_list) != len(meta_list):
                raise ValueError(
                    f"quat_list length {len(quat_list)} != meta_list length {len(meta_list)}",
                )
            step_quat = torch.stack(quat_list, dim=0)
        elif meta_list and all("aug_quat" in m for m in meta_list):
            step_quat = torch.stack(
                [m["aug_quat"].detach().to(device=trajectory.device) for m in meta_list],
                dim=0,
            )
    elif rot_list is not None or trans_list is not None:
        raise ValueError("rot_list and trans_list must both be set or both None")
    step_logw = None
    if logw_list is not None:
        if len(logw_list) != len(meta_list):
            raise ValueError(
                f"logw_list length {len(logw_list)} != meta_list length {len(meta_list)}",
            )
        step_logw = torch.tensor(
            [float(v) for v in logw_list],
            dtype=torch.float64,
            device=trajectory.device,
        )
    elif meta_list and any("log_w_k" in m for m in meta_list):
        step_logw = _stack_meta_stat(meta_list, "log_w_k", trajectory)
    step_score_linear = None
    step_score_quadratic = None
    if meta_list and any("score_linear" in m for m in meta_list):
        step_score_linear = _stack_meta_stat(meta_list, "score_linear", trajectory)
        step_score_quadratic = _stack_meta_stat(meta_list, "score_quadratic", trajectory)
    step_eps_quadratic = None
    step_noise_dof = None
    if meta_list and any("eps_quadratic" in m for m in meta_list):
        step_eps_quadratic = _stack_meta_stat(meta_list, "eps_quadratic", trajectory)
        step_noise_dof = _stack_meta_stat(meta_list, "noise_dof", trajectory)
    step_tilt_logw = None
    if meta_list and any("guide_log_rn" in m for m in meta_list):
        step_tilt_logw = _stack_meta_stat(meta_list, "guide_log_rn", trajectory)
    step_shell_quadratic = None
    step_virial = None
    if meta_list and any("shell_quadratic" in m for m in meta_list):
        nan = float("nan")
        filled = [
            {
                "shell_quadratic": m.get("shell_quadratic", nan),
                "virial": m.get("virial", nan),
            }
            for m in meta_list
        ]
        step_shell_quadratic = _stack_meta_stat(filled, "shell_quadratic", trajectory)
        step_virial = _stack_meta_stat(filled, "virial", trajectory)
    step_tilt_dir = None
    step_tilt_shift = None
    step_noise_scale = None
    if meta_list and any("tilt_dir" in m for m in meta_list):
        frame = trajectory[0]
        nan = float("nan")
        # A step that recorded no direction was not drawn against one: its
        # rung is marked unknown so re-standardization leaves it as stored.
        step_tilt_dir = torch.stack(
            [
                m["tilt_dir"].detach().to(device=frame.device, dtype=frame.dtype)
                if "tilt_dir" in m
                else torch.zeros_like(frame)
                for m in meta_list
            ],
            dim=0,
        )
        tagged = [
            {
                "tilt_shift": m["tilt_shift"] if "tilt_dir" in m else nan,
                "noise_scale": m.get("noise_scale", 1.0) if "tilt_dir" in m else nan,
            }
            for m in meta_list
        ]
        step_tilt_shift = _stack_meta_stat(tagged, "tilt_shift", trajectory)
        step_noise_scale = _stack_meta_stat(tagged, "noise_scale", trajectory)
    return TPSPath(
        trajectory=trajectory,
        sigmas=sigmas,
        step_eps=step_eps,
        step_noise_var=step_noise_var,
        step_rot=step_rot,
        step_trans=step_trans,
        step_quat=step_quat,
        step_aug_identity=bool(aug_identity),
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
