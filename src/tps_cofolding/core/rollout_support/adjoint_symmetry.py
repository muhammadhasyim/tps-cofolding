"""SE(3) augmentation for adjoint SDE training."""

from __future__ import annotations

import dataclasses

import torch

from tps_cofolding.core.bridge import subtract_com
from tps_cofolding.utils.einsum import einsum


@dataclasses.dataclass
class AdjointSymmetryConfig:
    """Symmetry options for adjoint SDE rollout and RAM inner loop."""

    se3_augmentation: bool = False

    def enabled(self) -> bool:
        return self.se3_augmentation


def sample_se3_augmentation(
    batch_size: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample random rotation and translation per batch element (Boltz convention)."""
    from boltz.model.modules.utils import compute_random_augmentation

    random_r, random_tr = compute_random_augmentation(
        batch_size, device=device, dtype=dtype,
    )
    if random_tr.dim() == 2:
        random_tr = random_tr.unsqueeze(1)
    return random_r, random_tr


def apply_se3_positions(
    x: torch.Tensor,
    R: torch.Tensor,
    t: torch.Tensor,
    atom_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply per-batch SE(3): center, rotate, translate, re-center."""
    x_c = subtract_com(x, atom_mask)
    x_r = einsum("bmd,bds->bms", x_c, R)
    if t.dim() == 2:
        t = t.unsqueeze(1)
    return subtract_com(x_r + t, atom_mask)


def invert_se3_positions(
    x_aug: torch.Tensor,
    R: torch.Tensor,
    atom_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Map COM-free augmented coordinates back to canonical orientation."""
    x_canon = einsum("bmd,bds->bms", x_aug, R.transpose(-1, -2))
    return subtract_com(x_canon, atom_mask)


def apply_se3_to_forces(
    forces: torch.Tensor,
    R: torch.Tensor,
    atom_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Rotate covariant per-atom force vectors from augmented to canonical frame."""
    out = einsum("bmd,bds->bms", forces, R.transpose(-1, -2))
    if atom_mask is not None:
        out = out * atom_mask.unsqueeze(-1).to(out.dtype)
    return out
