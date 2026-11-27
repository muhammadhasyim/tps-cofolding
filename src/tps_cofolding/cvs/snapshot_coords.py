"""Coordinates of a snapshot as a masked tensor."""

from __future__ import annotations

import torch


def _coords_torch(snapshot) -> torch.Tensor:
    if getattr(snapshot, "_tensor_coords_gpu", None) is not None:
        return snapshot._tensor_coords_gpu
    tc = getattr(snapshot, "tensor_coords", None)
    if tc is not None:
        c = tc
        if c.dim() == 2:
            c = c.unsqueeze(0)
        return c
    c = torch.as_tensor(snapshot.coordinates, dtype=torch.float32)
    if c.dim() == 2:
        c = c.unsqueeze(0)
    return c
