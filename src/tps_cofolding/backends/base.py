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


def path_from_segment(
    traj_frames: list[torch.Tensor],
    meta_list: list[dict[str, Any]],
    schedule: list[Any] | None,
    start_step: int,
    *,
    eps_list: list[torch.Tensor] | None = None,
    rot_list: list[torch.Tensor] | None = None,
    trans_list: list[torch.Tensor] | None = None,
    logw_list: list[float] | None = None,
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
    if rot_list is not None and trans_list is not None:
        if len(rot_list) != len(meta_list) or len(trans_list) != len(meta_list):
            raise ValueError(
                "rot_list/trans_list length must match meta_list "
                f"(got {len(rot_list)}, {len(trans_list)}, {len(meta_list)})",
            )
        step_rot = torch.stack(rot_list, dim=0)
        step_trans = torch.stack(trans_list, dim=0)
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
        def _meta_log_w_k(meta: dict[str, Any]) -> float:
            lw = meta.get("log_w_k", 0.0)
            if isinstance(lw, torch.Tensor):
                return float(lw.reshape(-1)[0].detach().cpu().item())
            return float(lw)

        step_logw = torch.tensor(
            [_meta_log_w_k(m) for m in meta_list],
            dtype=torch.float64,
            device=trajectory.device,
        )
    step_score_linear = None
    step_score_quadratic = None
    if meta_list and any("score_linear" in m for m in meta_list):
        step_score_linear = torch.tensor(
            [float(m.get("score_linear", 0.0)) for m in meta_list],
            dtype=torch.float64,
            device=trajectory.device,
        )
        step_score_quadratic = torch.tensor(
            [float(m.get("score_quadratic", 0.0)) for m in meta_list],
            dtype=torch.float64,
            device=trajectory.device,
        )
    step_eps_quadratic = None
    step_noise_dof = None
    if meta_list and any("eps_quadratic" in m for m in meta_list):
        step_eps_quadratic = torch.tensor(
            [float(m.get("eps_quadratic", 0.0)) for m in meta_list],
            dtype=torch.float64,
            device=trajectory.device,
        )
        step_noise_dof = torch.tensor(
            [float(m.get("noise_dof", 0.0)) for m in meta_list],
            dtype=torch.float64,
            device=trajectory.device,
        )
    return TPSPath(
        trajectory=trajectory,
        sigmas=sigmas,
        step_eps=step_eps,
        step_noise_var=step_noise_var,
        step_rot=step_rot,
        step_trans=step_trans,
        step_logw=step_logw,
        step_score_linear=step_score_linear,
        step_score_quadratic=step_score_quadratic,
        step_eps_quadratic=step_eps_quadratic,
        step_noise_dof=step_noise_dof,
    )
