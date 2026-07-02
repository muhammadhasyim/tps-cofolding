"""Atom-mask batch expansion used by training, inference, and rollouts."""

from __future__ import annotations

import torch


def expand_atom_mask(
    atom_mask: torch.Tensor | None,
    batch_size: int,
) -> torch.Tensor | None:
    """Broadcast *atom_mask* to batch dimension *batch_size*.

    Parameters
    ----------
    atom_mask
        Per-atom mask ``(N,)`` or ``(1, N)`` or ``(B, N)``.
    batch_size
        Target batch size.

    Returns
    -------
    torch.Tensor | None
        Mask with leading dimension *batch_size*, or ``None`` if input is ``None``.
    """
    if atom_mask is None:
        return None
    if atom_mask.dim() == 1:
        return atom_mask.unsqueeze(0).expand(batch_size, -1).contiguous()
    if atom_mask.shape[0] == batch_size:
        return atom_mask
    if atom_mask.shape[0] == 1:
        return atom_mask.expand(batch_size, -1).contiguous()
    raise ValueError(
        f"atom_mask batch dim {atom_mask.shape[0]} incompatible with batch_size {batch_size}"
    )
