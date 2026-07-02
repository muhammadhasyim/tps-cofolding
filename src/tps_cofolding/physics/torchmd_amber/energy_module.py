"""Differentiable TorchMD/Amber energy gradient as an ``nn.Module`` subgraph."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from tps_cofolding.physics.torchmd_amber.teacher import TorchAmberGBTeacher


class TorchAmberGradModule(nn.Module):
    """Return ``nabla_E = grad_x E(x)`` via autograd through native torch Amber+GB.

    The force field parameters are fixed teacher buffers; only input coordinates
    participate in the autograd graph when ``requires_grad=True``.
    """

    def __init__(self, teacher: TorchAmberGBTeacher) -> None:
        super().__init__()
        self._teacher = teacher

    @classmethod
    def from_teacher(cls, teacher: TorchAmberGBTeacher) -> TorchAmberGradModule:
        return cls(teacher)

    def forward(
        self,
        x_hat: torch.Tensor,
        *,
        atom_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute ``grad E(x_hat)`` with shape ``(B, N, 3)``."""
        if x_hat.ndim != 3 or x_hat.shape[-1] != 3:
            raise ValueError(f"x_hat must have shape (B, N, 3), got {tuple(x_hat.shape)}")

        x_req = x_hat if x_hat.requires_grad else x_hat.detach().requires_grad_(True)
        device = x_req.device
        ff = self._teacher._ensure_forcefield(device, training=True)
        x_cast = x_req.to(dtype=ff.dtype)
        energies = ff.total_energy(x_cast)
        grad = torch.autograd.grad(
            energies.sum(),
            x_req,
            create_graph=torch.is_grad_enabled(),
        )[0]
        out = grad.to(dtype=x_hat.dtype, device=x_hat.device)
        if atom_mask is not None:
            out = out * atom_mask.unsqueeze(-1).to(out.dtype)
        return out


__all__ = ["TorchAmberGradModule"]
