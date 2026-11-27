"""Radius of gyration, shape anisotropy."""

from __future__ import annotations

import torch

from tps_cofolding.cvs.snapshot_coords import _coords_torch

__all__ = [
    "radius_of_gyration",
    "radius_of_gyration_from_coords",
]


def radius_of_gyration(snapshot, atom_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Mass-unweighted :math:`R_g` for the first batch element (Angstrom units).

    Returns a scalar ``torch.Tensor`` on the same device as the snapshot's
    coordinate tensor (no ``.cpu()`` / ``.item()`` conversion).
    """
    x = _coords_torch(snapshot)[0]
    if atom_mask is not None:
        m = atom_mask[0] if atom_mask.dim() > 1 else atom_mask
        sel = m.bool()
        pts = x[sel]
    else:
        pts = x
    c = pts.mean(dim=0)
    return torch.sqrt(((pts - c) ** 2).sum(dim=-1).mean() + 1e-12)


def radius_of_gyration_from_coords(coords: torch.Tensor, atom_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Rg from a ``(B, M, 3)`` or ``(M, 3)`` coordinate tensor (first batch elem).

    Returns a scalar tensor on the same device as *coords*.
    """
    x = coords[0] if coords.dim() == 3 else coords
    if atom_mask is not None:
        m = atom_mask[0] if atom_mask.dim() > 1 else atom_mask
        x = x[m.bool()]
    c = x.mean(dim=0)
    return torch.sqrt(((x - c) ** 2).sum(dim=-1).mean() + 1e-12)
