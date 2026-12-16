# SPDX-License-Identifier: MIT
# An independent PyTorch implementation of OPES (Invernizzi & Parrinello, J. Phys. Chem. Lett. 11, 2731 (2020);
# Invernizzi, Piaggi & Parrinello, Phys. Rev. X 10, 041034 (2020); Invernizzi & Parrinello, J. Chem. Theory Comput.
# 18, 3988 (2022)), written to give the numbers of OPES_METAD in PLUMED 2 (src/opes/OPESmetad.cpp, by Michele
# Invernizzi) and to read and write its state files. PLUMED is credited in THIRD_PARTY.md.
"""Truncated-Gaussian KDE evaluation, kernel merging, neighbor lists, and Z_t normalization.

Paper: Eqs. (12)-(13) [eq:main-opes-kde, eq:main-opes]; SI Alg. S3 [alg:opes-deposit].
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import torch

DepositWeightMode = Literal["vanilla", "path_weight", "mbar_live"]
_DEPOSIT_WEIGHT_MODES: frozenset[str] = frozenset({"vanilla", "path_weight", "mbar_live"})

__all__ = [
    "DepositWeightMode",
    "add_kernel_to_bank",
    "apply_min_image",
    "bring_back_in_pbc",
    "compute_zed_exact",
    "delta_norm2",
    "find_mergeable_kernel",
    "grow_kernel_buffers",
    "merge_kernel_at_index",
    "nlist_needs_rebuild",
    "normalize_deposit_weight_mode",
    "raw_kde_batch",
    "raw_kde_single",
    "rebuild_nlist",
]


def normalize_deposit_weight_mode(value: str | None) -> DepositWeightMode:
    """Return a validated deposition weight mode (default ``vanilla``)."""
    mode = str(value or "vanilla").strip().lower()
    if mode not in _DEPOSIT_WEIGHT_MODES:
        raise ValueError(
            f"deposit_weight_mode must be one of {sorted(_DEPOSIT_WEIGHT_MODES)!r}; got {value!r}",
        )
    return mode  # type: ignore[return-value]


def bring_back_in_pbc(center: torch.Tensor, period: torch.Tensor) -> torch.Tensor:
    """Map periodic CV coordinates into the primary cell (PLUMED ``bringBackInPbc``)."""
    period = period.to(device=center.device, dtype=center.dtype)
    return center - period * torch.round(center / period)


def apply_min_image(delta: torch.Tensor, period: torch.Tensor) -> torch.Tensor:
    """Shortest-path displacement for periodic CVs, preserving ``delta`` shape."""
    period = period.to(device=delta.device, dtype=delta.dtype)
    while period.dim() < delta.dim():
        period = period.unsqueeze(0)
    return delta - period * torch.round(delta / period)


def delta_norm2(
    points: torch.Tensor,
    centers: torch.Tensor,
    sigmas: torch.Tensor,
    *,
    period: torch.Tensor | None = None,
) -> torch.Tensor:
    """Squared Mahalanobis distance ``sum_d ((s_d - c_{n,d}) / sigma_{n,d})^2``.

    Paper: Eq. (12) [eq:main-opes-kde].

    Parameters
    ----------
    points
        Evaluation CV points, shape ``[P, D]``.
    centers
        Active kernel centers, shape ``[N, D]``.
    sigmas
        Active kernel bandwidths, shape ``[N, D]``.
    period
        Optional per-dimension period ``[D]`` for minimum-image displacement.

    Returns
    -------
    torch.Tensor
        Squared Mahalanobis distances of shape ``[P, N]``.
    """
    delta_raw = points.unsqueeze(1) - centers.unsqueeze(0)  # [P, N, D]
    if period is not None:
        delta_raw = apply_min_image(delta_raw, period)
    delta = delta_raw / sigmas.unsqueeze(0)  # [P, N, D]
    return (delta * delta).sum(dim=2)  # [P, N]


def raw_kde_single(
    cv: torch.Tensor,
    *,
    centers: torch.Tensor,
    sigmas: torch.Tensor,
    heights: torch.Tensor,
    cutoff2: float,
    cutoff_value: float,
    period: torch.Tensor | None = None,
) -> torch.Tensor:
    """Unnormalized truncated-Gaussian KDE sum at a single point ``cv`` (``[D]``).

    Paper: Eq. (12) [eq:main-opes-kde].
    """
    if int(centers.shape[0]) == 0:
        return torch.zeros((), device=cv.device, dtype=cv.dtype)
    delta_raw = cv.unsqueeze(0) - centers  # [N, D]
    if period is not None:
        delta_raw = apply_min_image(delta_raw, period)
    delta = delta_raw / sigmas  # [N, D]
    norm2 = (delta * delta).sum(dim=1)  # [N]
    mask = norm2 < cutoff2
    # Eq. (12): truncated Gaussian G(s; s_n, sigma_n) = max(0, exp(-0.5 ||delta||^2) - G_cut)  [N]
    gauss = (torch.exp(-0.5 * norm2) - cutoff_value) * mask.to(cv.dtype)
    return (heights * gauss).sum()


def raw_kde_batch(
    grid_cv: torch.Tensor,
    *,
    centers: torch.Tensor,
    sigmas: torch.Tensor,
    heights: torch.Tensor,
    cutoff2: float,
    cutoff_value: float,
    period: torch.Tensor | None = None,
) -> torch.Tensor:
    """Unnormalized truncated-Gaussian KDE sum over a batch ``grid_cv`` (``[P, D]`` -> ``[P]``).

    Paper: Eq. (12) [eq:main-opes-kde].
    """
    if grid_cv.dim() == 1:
        grid_cv = grid_cv.unsqueeze(0)
    if int(centers.shape[0]) == 0:
        return torch.zeros(grid_cv.shape[0], device=grid_cv.device, dtype=grid_cv.dtype)
    norm2 = delta_norm2(grid_cv, centers, sigmas, period=period)  # [P, N]
    mask = norm2 < cutoff2
    # Eq. (12): sum_n h_n G(s; s_n, sigma_n)  [P]
    gauss = (torch.exp(-0.5 * norm2) - cutoff_value) * mask.to(grid_cv.dtype)
    return (gauss * heights.unsqueeze(0)).sum(dim=1)  # [P]


def rebuild_nlist(
    cv: torch.Tensor,
    *,
    centers: torch.Tensor,
    sigmas: torch.Tensor,
    reach2: float,
    period: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Rebuild PLUMED drift-based kernel neighbor list around ``cv`` (``[D]``)."""
    norm2 = delta_norm2(cv.unsqueeze(0), centers, sigmas, period=period).squeeze(0)  # [N]
    mask = norm2 <= reach2
    indices = torch.nonzero(mask, as_tuple=False).view(-1)
    if indices.numel() == 0:
        return None, sigmas[-1] ** 2
    delta_raw = cv.unsqueeze(0) - centers[indices]  # [M, D]
    if period is not None:
        delta_raw = apply_min_image(delta_raw, period)
    dev2 = (delta_raw * delta_raw).mean(dim=0)  # [D]
    fallback = sigmas[indices[-1]] ** 2
    return indices, torch.where(dev2 > 0, dev2, fallback)


def nlist_needs_rebuild(
    cv: torch.Tensor,
    *,
    nlist_center: torch.Tensor,
    nlist_dev2: torch.Tensor,
    drift_scale: float,
    period: torch.Tensor | None = None,
) -> bool:
    """Return True when ``cv`` has drifted past the neighbor-list validity radius."""
    ndim = int(cv.shape[0])
    for dim in range(ndim):
        diff = cv[dim] - nlist_center[dim]
        if period is not None:
            period_i = period[dim]
            diff = diff - period_i * torch.round(diff / period_i)
        if float(diff.item()) ** 2 > drift_scale * float(nlist_dev2[dim].item()):
            return True
    return False


def grow_kernel_buffers(
    *,
    centers: torch.Tensor,
    sigmas: torch.Tensor,
    heights: torch.Tensor,
    n_kernels: int,
    capacity: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Double pre-allocated kernel tensor buffers when ``n_kernels >= capacity``."""
    if n_kernels < capacity:
        return centers, sigmas, heights, capacity
    ndim = int(centers.shape[1])
    new_cap = capacity * 2
    new_c = torch.zeros(new_cap, ndim, device=centers.device, dtype=centers.dtype)
    new_s = torch.ones(new_cap, ndim, device=sigmas.device, dtype=sigmas.dtype)
    new_h = torch.zeros(new_cap, device=heights.device, dtype=heights.dtype)
    new_c[:capacity] = centers
    new_s[:capacity] = sigmas
    new_h[:capacity] = heights
    return new_c, new_s, new_h, new_cap


def find_mergeable_kernel(
    center: torch.Tensor,
    *,
    centers: torch.Tensor,
    sigmas: torch.Tensor,
    threshold2: float,
    period: torch.Tensor | None = None,
    exclude_idx: int | None = None,
) -> int:
    """Return index of closest kernel within ``threshold2`` (or ``-1`` if none).

    Paper: SI Alg. S3 [alg:opes-deposit] (Mahalanobis compression threshold).
    Uses a single D2H transfer via ``min(dim=0)``.
    """
    if int(centers.shape[0]) == 0:
        return -1
    norm2 = delta_norm2(center.unsqueeze(0), centers, sigmas, period=period).squeeze(0)  # [N]
    if exclude_idx is not None:
        norm2[exclude_idx] = float("inf")
    inf_fill = torch.full_like(norm2, float("inf"))
    norm2_masked = torch.where(norm2 < threshold2, norm2, inf_fill)
    min_val_t, min_idx_t = norm2_masked.min(dim=0)
    val, idx = torch.stack([min_val_t, min_idx_t.float()]).cpu().tolist()
    return int(idx) if val < float("inf") else -1


def merge_kernel_at_index(
    idx: int,
    new_center: torch.Tensor,
    new_sigma: torch.Tensor,
    new_height: torch.Tensor | float,
    *,
    centers: torch.Tensor,
    sigmas: torch.Tensor,
    heights: torch.Tensor,
    period: torch.Tensor | None,
    clamp_sigma_fn: Callable[[torch.Tensor], torch.Tensor],
) -> bool:
    """Moment-matching merge of ``(new_center, new_sigma, new_height)`` into ``idx``.

    Paper: SI Alg. S3 [alg:opes-deposit] (PLUMED ``mergeKernels``).
    Returns True when a merge was performed, False if total height was non-positive.
    """
    old_h = heights[idx]
    nh = (
        new_height
        if isinstance(new_height, torch.Tensor)
        else torch.as_tensor(float(new_height), device=old_h.device, dtype=old_h.dtype)
    )
    total_h = old_h + nh
    if total_h.item() <= 0:
        return False

    old_c = centers[idx].clone()  # [D]
    old_s = sigmas[idx].clone()  # [D]
    if period is not None:
        delta = apply_min_image(old_c - new_center, period)
        old_c = new_center + delta

    merged_c = (old_h * old_c + nh * new_center) / total_h  # [D]
    ss_k1 = old_h * (old_s ** 2 + old_c ** 2)
    ss_k2 = nh * (new_sigma ** 2 + new_center ** 2)
    merged_var = (ss_k1 + ss_k2) / total_h - merged_c ** 2
    merged_s = clamp_sigma_fn(torch.sqrt(merged_var.clamp(min=1e-32)))  # [D]
    if period is not None:
        merged_c = bring_back_in_pbc(merged_c, period)

    centers[idx] = merged_c
    sigmas[idx] = merged_s
    heights[idx] = total_h
    return True


def add_kernel_to_bank(
    center: torch.Tensor,
    sigma: torch.Tensor,
    height: float | torch.Tensor,
    *,
    centers: torch.Tensor,
    sigmas: torch.Tensor,
    heights: torch.Tensor,
    n_kernels: int,
    capacity: int,
    threshold2: float,
    recursive_merge: bool,
    period: torch.Tensor | None,
    clamp_sigma_fn: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, int]:
    """Insert or recursively merge a kernel into the pre-allocated buffers.

    Paper: Eq. (12) [eq:main-opes-kde]; SI Alg. S3 [alg:opes-deposit].

    Returns
    -------
    tuple
        ``(centers, sigmas, heights, n_kernels, capacity, merges_added)``.
    """
    h_val = (
        height
        if isinstance(height, torch.Tensor)
        else torch.as_tensor(float(height), device=centers.device, dtype=centers.dtype)
    )
    merge_idx = find_mergeable_kernel(
        center,
        centers=centers[:n_kernels],
        sigmas=sigmas[:n_kernels],
        threshold2=threshold2,
        period=period,
    )
    if merge_idx == -1:
        centers, sigmas, heights, capacity = grow_kernel_buffers(
            centers=centers,
            sigmas=sigmas,
            heights=heights,
            n_kernels=n_kernels,
            capacity=capacity,
        )
        centers[n_kernels] = center
        sigmas[n_kernels] = clamp_sigma_fn(sigma)
        heights[n_kernels] = h_val
        return centers, sigmas, heights, n_kernels + 1, capacity, 0

    merges_added = 0
    if merge_kernel_at_index(
        merge_idx,
        center,
        sigma,
        h_val,
        centers=centers,
        sigmas=sigmas,
        heights=heights,
        period=period,
        clamp_sigma_fn=clamp_sigma_fn,
    ):
        merges_added += 1

    if not recursive_merge:
        return centers, sigmas, heights, n_kernels, capacity, merges_added

    while n_kernels > 1:
        merged_c = centers[merge_idx]
        next_idx = find_mergeable_kernel(
            merged_c,
            centers=centers[:n_kernels],
            sigmas=sigmas[:n_kernels],
            threshold2=threshold2,
            period=period,
            exclude_idx=merge_idx,
        )
        if next_idx == -1:
            break

        taker = min(merge_idx, next_idx)
        giver = max(merge_idx, next_idx)
        giver_c = centers[giver].clone()
        giver_s = sigmas[giver].clone()
        giver_h = heights[giver]
        if merge_kernel_at_index(
            taker,
            giver_c,
            giver_s,
            giver_h,
            centers=centers,
            sigmas=sigmas,
            heights=heights,
            period=period,
            clamp_sigma_fn=clamp_sigma_fn,
        ):
            merges_added += 1

        last = n_kernels - 1
        if giver != last:
            centers[giver] = centers[last]
            sigmas[giver] = sigmas[last]
            heights[giver] = heights[last]
        n_kernels -= 1
        merge_idx = taker

    return centers, sigmas, heights, n_kernels, capacity, merges_added


def compute_zed_exact(
    *,
    centers: torch.Tensor,
    sigmas: torch.Tensor,
    heights: torch.Tensor,
    kde_norm: torch.Tensor,
    cutoff2: float,
    cutoff_value: float,
    period: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact batched O(N^2) kernel-center normalization ``Z_t = (1/N) sum_i p_hat_t(c_i)``.

    Paper: Eq. (13) [eq:main-opes]; SI Alg. S3 [alg:opes-deposit].
    """
    n = int(centers.shape[0])
    if n == 0:
        return torch.ones((), device=centers.device, dtype=centers.dtype)
    c_i = centers.unsqueeze(1)  # [N, 1, D]
    c_j = centers.unsqueeze(0)  # [1, N, D]
    s_j = sigmas.unsqueeze(0)  # [1, N, D]
    delta_raw = c_i - c_j  # [N, N, D]
    if period is not None:
        delta_raw = apply_min_image(delta_raw, period)
    delta = delta_raw / s_j  # [N, N, D]
    norm2 = (delta * delta).sum(dim=2)  # [N, N]
    mask = (norm2 < cutoff2).to(centers.dtype)
    gauss = (torch.exp(-0.5 * norm2) - cutoff_value) * mask  # [N, N]
    prob_at_centers = (gauss * heights.unsqueeze(0)).sum(dim=1)  # [N]
    # Eq. (13): Z_t = (1 / N_kernels) sum_i p_hat_t(s_i)  [scalar]
    return prob_at_centers.sum() / kde_norm / n
