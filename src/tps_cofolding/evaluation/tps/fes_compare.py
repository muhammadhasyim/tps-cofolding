"""Compare 1D reweighted or kernel FES curves on a common CV grid."""

from __future__ import annotations

from typing import Any

import numpy as np


def _aligned_fes_pair(
    left: dict[str, Any],
    right: dict[str, Any],
    *,
    fes_clip: float | None,
    support_mask: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray] | None:
    grid = np.asarray(left["grid_cv"], dtype=float).reshape(-1)
    fes_left = np.asarray(left["fes_kbt"], dtype=float).reshape(-1)
    grid_right = np.asarray(right["grid_cv"], dtype=float).reshape(-1)
    fes_right = np.interp(
        grid,
        grid_right,
        np.asarray(right["fes_kbt"], dtype=float).reshape(-1),
    )
    finite = np.isfinite(fes_left) & np.isfinite(fes_right)
    if grid_right.size >= 2:
        lo = float(np.min(grid_right))
        hi = float(np.max(grid_right))
        finite &= (grid >= lo) & (grid <= hi)
    if fes_clip is not None:
        finite &= (fes_left < float(fes_clip)) & (fes_right < float(fes_clip))
    if support_mask is not None:
        mask = np.asarray(support_mask, dtype=bool).reshape(-1)
        if mask.shape[0] != grid.shape[0]:
            raise ValueError(
                f"support_mask length {mask.shape[0]} != grid length {grid.shape[0]}",
            )
        finite &= mask
    if not np.any(finite):
        return None
    return fes_left[finite], fes_right[finite]


def max_abs_df_on_common_support(
    left: dict[str, Any],
    right: dict[str, Any],
    *,
    fes_clip: float | None = 25.0,
    support_mask: np.ndarray | None = None,
) -> float:
    """Maximum |ΔF/kBT| of ``right`` interpolated onto ``left``'s grid."""
    pair = _aligned_fes_pair(
        left,
        right,
        fes_clip=fes_clip,
        support_mask=support_mask,
    )
    if pair is None:
        return float("nan")
    fes_left, fes_right = pair
    return float(np.max(np.abs(fes_left - fes_right)))


def rmse_on_common_support(
    left: dict[str, Any],
    right: dict[str, Any],
    *,
    fes_clip: float | None = 25.0,
    support_mask: np.ndarray | None = None,
) -> float:
    """Root-mean-square |ΔF/kBT| on the common finite support."""
    pair = _aligned_fes_pair(
        left,
        right,
        fes_clip=fes_clip,
        support_mask=support_mask,
    )
    if pair is None:
        return float("nan")
    fes_left, fes_right = pair
    diff = fes_left - fes_right
    return float(np.sqrt(np.mean(diff * diff)))
