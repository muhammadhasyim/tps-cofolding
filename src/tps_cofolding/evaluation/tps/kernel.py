"""Architecture-agnostic TPS path and forward-kernel protocol.

The TPS loop depends only on :class:`TPSForwardKernel`, not on a specific
sampler (Boltz-2 native EDM Heun, ASBS/BMS κ-Heun controller, etc.).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch

__all__ = ["TPSForwardKernel", "TPSPath"]


@dataclass(frozen=True)
class TPSPath:
    """One denoising trajectory with an EDM-style sigma ladder.

    Attributes
    ----------
    trajectory:
        ``(L+1, B, N, 3)`` coordinates from high noise to denoised terminal.
    sigmas:
        ``(L+1,)`` noise levels aligned with ``trajectory`` frames.
    """

    trajectory: torch.Tensor
    sigmas: torch.Tensor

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


@runtime_checkable
class TPSForwardKernel(Protocol):
    """Forward path generator for TPS (Karras-style Heun integrator family)."""

    @property
    def device(self) -> torch.device:
        """Device where trajectories are generated."""
        ...

    def generate_path(self, *, batch_size: int = 1) -> TPSPath:
        """Draw a full path from the model prior (noise -> structure)."""
        ...

    def generate_suffix(
        self,
        x_k: torch.Tensor,
        start_step: int,
        *,
        batch_size: int | None = None,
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
