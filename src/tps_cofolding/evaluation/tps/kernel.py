"""Architecture-agnostic TPS path and forward-kernel protocol.

The TPS loop depends only on :class:`TPSForwardKernel`, not on a specific
sampler (Boltz-2 native EDM Heun, ASBS/BMS κ-Heun controller, etc.).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch

__all__ = ["TPSForwardKernel", "TPSPath", "cumulative_log_path_weight"]


def cumulative_log_path_weight(step_logw: torch.Tensor | None) -> float:
    """Sum per-step Girsanov log-weights along a path."""
    if step_logw is None:
        return 0.0
    return float(step_logw.sum().detach().cpu().item())


@dataclass(frozen=True)
class TPSPath:
    """One denoising trajectory with an EDM-style sigma ladder.

    Attributes
    ----------
    trajectory:
        ``(L+1, B, N, 3)`` coordinates from high noise to denoised terminal.
    sigmas:
        ``(L+1,)`` noise levels aligned with ``trajectory`` frames.
    step_eps:
        Optional ``(L, B, N, 3)`` churn noises for pathwise MH (one per step).
    step_noise_var:
        Optional ``(L,)`` per-step churn variances matching ``step_eps``.
    step_rot:
        Optional ``(L, B, 3, 3)`` SE(3) rotations (Haar) per reverse step.
    step_trans:
        Optional ``(L, B, 1, 3)`` SE(3) translations per reverse step.
    step_logw:
        Optional ``(L,)`` per-step score-tempering Girsanov log-weights.
    """

    trajectory: torch.Tensor
    sigmas: torch.Tensor
    step_eps: torch.Tensor | None = None
    step_noise_var: torch.Tensor | None = None
    step_rot: torch.Tensor | None = None
    step_trans: torch.Tensor | None = None
    step_logw: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.trajectory.ndim != 4:
            raise ValueError(
                f"trajectory must be (L+1, B, N, 3), got {tuple(self.trajectory.shape)}"
            )
        if self.sigmas.ndim != 1:
            raise ValueError(f"sigmas must be 1-D, got {tuple(self.sigmas.shape)}")
        expected = self.trajectory.shape[0]
        if int(self.sigmas.shape[0]) != expected:
            raise ValueError(
                f"sigmas length {self.sigmas.shape[0]} != trajectory length {expected}"
            )
        n_steps = expected - 1
        if self.step_eps is not None:
            if self.step_eps.ndim != 4 or int(self.step_eps.shape[0]) != n_steps:
                raise ValueError(
                    f"step_eps must be (L, B, N, 3) with L={n_steps}, "
                    f"got {tuple(self.step_eps.shape)}"
                )
        if self.step_noise_var is not None:
            if self.step_noise_var.ndim != 1 or int(self.step_noise_var.shape[0]) != n_steps:
                raise ValueError(
                    f"step_noise_var must be (L,) with L={n_steps}, "
                    f"got {tuple(self.step_noise_var.shape)}"
                )
        if (self.step_eps is None) ^ (self.step_noise_var is None):
            raise ValueError("step_eps and step_noise_var must both be set or both None")
        if self.step_rot is not None:
            if self.step_rot.ndim != 4 or int(self.step_rot.shape[0]) != n_steps:
                raise ValueError(
                    f"step_rot must be (L, B, 3, 3) with L={n_steps}, "
                    f"got {tuple(self.step_rot.shape)}"
                )
            if tuple(self.step_rot.shape[-2:]) != (3, 3):
                raise ValueError(
                    f"step_rot trailing dims must be (3, 3), got {tuple(self.step_rot.shape)}"
                )
        if self.step_trans is not None:
            if self.step_trans.ndim != 4 or int(self.step_trans.shape[0]) != n_steps:
                raise ValueError(
                    f"step_trans must be (L, B, 1, 3) with L={n_steps}, "
                    f"got {tuple(self.step_trans.shape)}"
                )
        if (self.step_rot is None) ^ (self.step_trans is None):
            raise ValueError("step_rot and step_trans must both be set or both None")
        if self.step_logw is not None:
            if self.step_logw.ndim != 1 or int(self.step_logw.shape[0]) != n_steps:
                raise ValueError(
                    f"step_logw must be (L,) with L={n_steps}, got {tuple(self.step_logw.shape)}",
                )
        # Exact pathwise MH requires the full latent bundle together.
        has_churn = self.step_eps is not None
        has_se3 = self.step_rot is not None
        if has_churn != has_se3 and (has_churn or has_se3):
            # Allow churn-only for backward-compatible tests; exact MH hard-fails later.
            pass

    @property
    def n_steps(self) -> int:
        """Number of integration steps (``L``)."""
        return int(self.trajectory.shape[0]) - 1

    @property
    def terminal(self) -> torch.Tensor:
        """Terminal frame ``(B, N, 3)``."""
        return self.trajectory[-1]

    @property
    def device(self) -> torch.device:
        return self.trajectory.device

    @property
    def log_path_weight(self) -> float:
        """Cumulative Girsanov log-weight for score-tempered paths."""
        return cumulative_log_path_weight(self.step_logw)

    @property
    def has_exact_path_latents(self) -> bool:
        """True when churn + SE(3) latents are present for exact pathwise MH."""
        return (
            self.step_eps is not None
            and self.step_noise_var is not None
            and self.step_rot is not None
            and self.step_trans is not None
        )


@runtime_checkable
class TPSForwardKernel(Protocol):
    """Forward path generator for TPS (Karras-style Heun integrator family)."""

    @property
    def device(self) -> torch.device:
        """Device where trajectories are generated."""
        ...

    def generate_path(self, *, batch_size: int = 1, score_scale: float = 1.0) -> TPSPath:
        """Draw a full path from the model prior (noise -> structure)."""
        ...

    def generate_suffix(
        self,
        x_k: torch.Tensor,
        start_step: int,
        *,
        batch_size: int | None = None,
        score_scale: float = 1.0,
    ) -> TPSPath:
        """Integrate forward from shooting frame ``start_step`` with fresh noise.

        Parameters
        ----------
        x_k:
            ``(B, N, 3)`` coordinates at the shooting point.
        start_step:
            Integer index into the sigma ladder (0-based).
        batch_size:
            Optional batch override when ``x_k`` is ``(N, 3)``.
        """
        ...
