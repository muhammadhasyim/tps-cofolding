"""FES from reweighted COLVAR samples (PLUMED ``FES_from_Reweighting.py``)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch


def _validate_reweight_ndim(
    grid_cv: torch.Tensor | np.ndarray,
    sigma: torch.Tensor | np.ndarray,
) -> int:
    """Return CV dimensionality; raise if ``sigma`` does not match grid width."""
    if isinstance(grid_cv, torch.Tensor):
        ndim = int(grid_cv.shape[-1]) if grid_cv.ndim > 1 else 1
    else:
        grid_arr = np.asarray(grid_cv, dtype=np.float64)
        ndim = int(grid_arr.shape[-1]) if grid_arr.ndim > 1 else 1
    if isinstance(sigma, torch.Tensor):
        sig_len = int(sigma.reshape(-1).numel())
    else:
        sig_len = int(np.asarray(sigma, dtype=np.float64).reshape(-1).size)
    if sig_len != ndim:
        raise ValueError(
            f"sigma length ({sig_len}) must match grid CV dimension ({ndim})",
        )
    return ndim


def _dist_sq_batch(
    grid_cv: torch.Tensor,
    samples: torch.Tensor,
    sigma: torch.Tensor,
    *,
    period: torch.Tensor | None = None,
) -> torch.Tensor:
    """Squared distance ``(P, S)`` with bandwidth ``sigma`` (per dim or scalar)."""
    if sigma.dim() == 0 or sigma.numel() == 1:
        sig = sigma.reshape(1, 1, -1) if sigma.numel() > 1 else sigma
    else:
        sig = sigma.reshape(1, 1, -1)
    delta = (grid_cv.unsqueeze(1) - samples.unsqueeze(0)) / sig
    if period is not None:
        period = period.to(device=grid_cv.device, dtype=grid_cv.dtype)
        ad = delta.abs()
        delta = torch.minimum(ad, period.reshape(1, 1, -1) - ad)
    return (delta * delta).sum(dim=2)


def fes_reweight_grid(
    grid_cv: torch.Tensor,
    sample_cv: torch.Tensor,
    bias_kbt: torch.Tensor,
    sigma: torch.Tensor,
    kbt: float,
    *,
    period: torch.Tensor | None = None,
    mintozero: bool = True,
) -> torch.Tensor:
    """Reweighted FES at grid points, shape ``(P,)`` in energy units.

    PLUMED: ``F = -kBT * logsumexp(bias - 0.5 * dist^2)`` over samples,
    with dimensionless ``bias = V/kBT``.
    """
    if grid_cv.dim() == 1:
        grid_cv = grid_cv.unsqueeze(0)
    if sample_cv.dim() == 1:
        sample_cv = sample_cv.unsqueeze(0)
    _validate_reweight_ndim(grid_cv, sigma)
    bias_kbt = bias_kbt.reshape(-1).to(device=grid_cv.device, dtype=grid_cv.dtype)
    dist2 = _dist_sq_batch(grid_cv, sample_cv, sigma, period=period)
    arg = bias_kbt.unsqueeze(0) - 0.5 * dist2
    fes = -float(kbt) * torch.logsumexp(arg, dim=1)
    if mintozero:
        fes = fes - fes.min()
    return fes


def fes_reweight_grid_kbt(
    grid_cv: torch.Tensor,
    sample_cv: torch.Tensor,
    bias_kbt: torch.Tensor,
    sigma: torch.Tensor,
    *,
    period: torch.Tensor | None = None,
    mintozero: bool = True,
) -> torch.Tensor:
    """Reweighted F/kBT (``kbt=1`` in logsumexp)."""
    if grid_cv.dim() == 1:
        grid_cv = grid_cv.unsqueeze(0)
    if sample_cv.dim() == 1:
        sample_cv = sample_cv.unsqueeze(0)
    _validate_reweight_ndim(grid_cv, sigma)
    bias_kbt = bias_kbt.reshape(-1).to(device=grid_cv.device, dtype=grid_cv.dtype)
    dist2 = _dist_sq_batch(grid_cv, sample_cv, sigma, period=period)
    arg = bias_kbt.unsqueeze(0) - 0.5 * dist2
    fes = -torch.logsumexp(arg, dim=1)
    if mintozero:
        fes = fes - fes.min()
    return fes


def fes_reweight_grid_cpu(
    grid_cv: np.ndarray,
    sample_cv: np.ndarray,
    bias_kbt: np.ndarray,
    sigma: np.ndarray,
    kbt: float,
    *,
    period: np.ndarray | None = None,
    mintozero: bool = True,
) -> np.ndarray:
    """CPU reference for golden tests."""
    grid_cv = np.asarray(grid_cv, dtype=np.float64)
    sample_cv = np.asarray(sample_cv, dtype=np.float64)
    bias_kbt = np.asarray(bias_kbt, dtype=np.float64).reshape(-1)
    sigma = np.asarray(sigma, dtype=np.float64)
    if grid_cv.ndim == 1:
        grid_cv = grid_cv.reshape(1, -1)
    if sample_cv.ndim == 1:
        sample_cv = sample_cv.reshape(1, -1)
    _validate_reweight_ndim(grid_cv, sigma)
    P, S = grid_cv.shape[0], sample_cv.shape[0]
    fes = np.zeros(P, dtype=np.float64)
    for p in range(P):
        dist_x = (grid_cv[p, 0] - sample_cv[:, 0]) / sigma[0]
        if grid_cv.shape[1] > 1:
            dist_y = (grid_cv[p, 1] - sample_cv[:, 1]) / sigma[1]
            if period is not None and len(period) > 1:
                dx = np.abs(dist_x)
                dist_x = np.minimum(dx, period[0] - dx)
                dy = np.abs(dist_y)
                dist_y = np.minimum(dy, period[1] - dy)
            arg = bias_kbt - 0.5 * (dist_x * dist_x + dist_y * dist_y)
        else:
            if period is not None:
                dx = np.abs(dist_x)
                dist_x = np.minimum(dx, period[0] - dx)
            arg = bias_kbt - 0.5 * dist_x * dist_x
        fes[p] = -kbt * np.logaddexp.reduce(arg)
    if mintozero:
        fes -= fes.min()
    return fes


def effective_sample_size(weights: torch.Tensor) -> torch.Tensor:
    """ESS = (sum w)^2 / sum(w^2), 0-dim tensor."""
    w = weights.reshape(-1).to(dtype=torch.float64)
    w_sum = w.sum()
    if w_sum <= 0.0:
        return torch.tensor(float("nan"), dtype=torch.float64)
    return (w_sum ** 2) / (w * w).sum().clamp(min=1e-300)
