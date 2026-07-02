"""Shared O(N^2) pair-tile iteration and distance helpers for torchmd kernels."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

import torch


def iter_pair_tiles(n: int, tile_size: int) -> Iterator[tuple[int, int, int, int]]:
    """Yield ``(i0, i1, j0, j1)`` blocks covering the upper triangle (``i < j``)."""
    for i0 in range(0, n, tile_size):
        i1 = min(i0 + tile_size, n)
        for j0 in range(i0, n, tile_size):
            j1 = min(j0 + tile_size, n)
            yield i0, i1, j0, j1


def iter_all_pair_tiles(n: int, tile_size: int) -> Iterator[tuple[int, int, int, int]]:
    """Yield ``(i0, i1, j0, j1)`` blocks covering all atom pairs."""
    for i0 in range(0, n, tile_size):
        i1 = min(i0 + tile_size, n)
        for j0 in range(0, n, tile_size):
            j1 = min(j0 + tile_size, n)
            yield i0, i1, j0, j1


def pair_distance_tile(
    coords: torch.Tensor,
    i0: int,
    i1: int,
    j0: int,
    j1: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(diff, r, r2)`` for one coordinate tile.

    Parameters
    ----------
    coords : (B, N, 3)
    diff : (B, ti, tj, 3)
    r, r2 : (B, ti, tj)
    """
    ci = coords[:, i0:i1, :]
    cj = coords[:, j0:j1, :]
    diff = ci.unsqueeze(2) - cj.unsqueeze(1)
    r2 = (diff * diff).sum(dim=-1).clamp(min=1e-12)
    r = r2.sqrt()
    return diff, r, r2


def upper_triangle_mask(
    i0: int,
    i1: int,
    j0: int,
    j1: int,
    device: torch.device,
) -> torch.Tensor:
    """Boolean mask ``(ti, tj)`` with ``True`` where global ``i < j``."""
    ii = torch.arange(i0, i1, device=device)
    jj = torch.arange(j0, j1, device=device)
    return ii[:, None] < jj[None, :]


def not_self_pair_mask(
    i0: int,
    i1: int,
    j0: int,
    j1: int,
    device: torch.device,
) -> torch.Tensor:
    """Boolean mask ``(1, ti, tj)`` with ``True`` where global ``i != j``."""
    ii = torch.arange(i0, i1, device=device)
    jj = torch.arange(j0, j1, device=device)
    return (ii[:, None] != jj[None, :]).unsqueeze(0)


@dataclass
class PairTileWorkspace:
    """Optional cache of pair-tile geometry within one force-field evaluation."""

    coords_nm: torch.Tensor
    tile_size: int
    _cache: dict[tuple[int, int, int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = (
        field(default_factory=dict)
    )

    def distance_tile(
        self,
        i0: int,
        i1: int,
        j0: int,
        j1: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (i0, i1, j0, j1)
        if key not in self._cache:
            self._cache[key] = pair_distance_tile(self.coords_nm, i0, i1, j0, j1)
        return self._cache[key]


__all__ = [
    "PairTileWorkspace",
    "iter_all_pair_tiles",
    "iter_pair_tiles",
    "not_self_pair_mask",
    "pair_distance_tile",
    "upper_triangle_mask",
]
