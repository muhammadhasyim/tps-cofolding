"""Warning when the explore bias has reached its cap everywhere."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import torch

__all__ = [
    "bias_v_contrast_kbt",
    "resolve_probe_n_bins",
    "warn_if_bias_saturated",
]


def resolve_probe_n_bins(
    *,
    grid_min: np.ndarray | Sequence[float],
    grid_max: np.ndarray | Sequence[float],
    sigma: np.ndarray | Sequence[float] | float | None,
    n_bins_request: int = 36,
    max_bins: int = 512,
) -> int:
    """Choose probe bins so spacing is at most ``sigma/2`` on every axis."""
    lo = np.asarray(grid_min, dtype=np.float64).ravel()
    hi = np.asarray(grid_max, dtype=np.float64).ravel()
    span = np.maximum(hi - lo, 1e-12)
    n_req = max(2, int(n_bins_request))
    if sigma is None:
        return min(n_req, int(max_bins))
    sig = np.asarray(sigma, dtype=np.float64).ravel()
    if sig.size == 1 and span.size > 1:
        sig = np.full(span.size, float(sig[0]), dtype=np.float64)
    n_needed = n_req
    for i in range(min(int(span.size), int(sig.size))):
        s = max(float(sig[i]), 1e-12)
        # spacing = span / (n-1) <= s/2  →  n-1 >= 2*span/s
        n_axis = int(math.ceil(2.0 * float(span[i]) / s)) + 1
        n_needed = max(n_needed, n_axis)
    return int(min(max(2, n_needed), int(max_bins)))


def _probe_grid_bounds(
    bias: Any,
    *,
    grid_min: Sequence[float] | np.ndarray | None = None,
    grid_max: Sequence[float] | np.ndarray | None = None,
    pad_sigma: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Infer a CV probe box for ``bias_v_contrast_kbt``.

    Priority:
    1. Kernel-center bounding box expanded by ``pad_sigma * sigma``
       (preferred: YAML dump boxes often exclude the explored data).
    2. Explicit ``grid_min`` / ``grid_max`` (campaign dump ranges).
    3. ``cv_period`` (periodic CVs, e.g. φ/ψ → ``[-π, π]``).
    4. Fallback: ``[-π, π]`` per dimension (alanine-compatible default).
    """
    ndim = int(getattr(bias, "ndim", 2) or 2)
    ndim = max(1, ndim)

    n_kernels = int(getattr(bias, "n_kernels", 0) or 0)
    centers = getattr(bias, "centers", None)
    sigmas = getattr(bias, "sigmas", None)
    if n_kernels > 0 and centers is not None:
        c = centers[:n_kernels]
        if isinstance(c, torch.Tensor):
            c = c.detach().cpu().numpy()
        c = np.asarray(c, dtype=np.float64)
        if c.ndim == 1:
            c = c.reshape(-1, 1)
        pad = np.zeros(c.shape[1], dtype=np.float64)
        if sigmas is not None:
            s = sigmas[:n_kernels]
            if isinstance(s, torch.Tensor):
                s = s.detach().cpu().numpy()
            s = np.asarray(s, dtype=np.float64)
            if s.ndim == 1:
                s = s.reshape(-1, 1)
            pad = float(pad_sigma) * np.max(s, axis=0)
        lo = c.min(axis=0) - pad
        hi = c.max(axis=0) + pad
        # Degenerate single-kernel / zero-sigma: give a small finite width.
        for i in range(lo.size):
            if hi[i] <= lo[i]:
                mid = 0.5 * (hi[i] + lo[i])
                lo[i] = mid - 0.5
                hi[i] = mid + 0.5
        return lo.astype(np.float64), hi.astype(np.float64)

    if grid_min is not None and grid_max is not None:
        lo = np.asarray(grid_min, dtype=np.float64).ravel()
        hi = np.asarray(grid_max, dtype=np.float64).ravel()
        if lo.size == 1 and ndim > 1:
            lo = np.full(ndim, float(lo[0]), dtype=np.float64)
        if hi.size == 1 and ndim > 1:
            hi = np.full(ndim, float(hi[0]), dtype=np.float64)
        if lo.size != ndim or hi.size != ndim:
            raise ValueError(
                f"grid_min/grid_max must have length {ndim}; got {lo.size}, {hi.size}",
            )
        if np.any(hi <= lo):
            raise ValueError(f"grid_max must exceed grid_min; got lo={lo}, hi={hi}")
        return lo, hi

    cv_period = getattr(bias, "cv_period", None)
    if cv_period is not None:
        if isinstance(cv_period, torch.Tensor):
            period = cv_period.detach().cpu().numpy().astype(np.float64).ravel()
        else:
            period = np.asarray(cv_period, dtype=np.float64).ravel()
        if period.size == 1 and ndim > 1:
            period = np.full(ndim, float(period[0]), dtype=np.float64)
        lo = -0.5 * period
        hi = 0.5 * period
        return lo, hi

    lo = np.full(ndim, -math.pi, dtype=np.float64)
    hi = np.full(ndim, math.pi, dtype=np.float64)
    return lo, hi


def bias_v_contrast_kbt(
    bias: Any,
    *,
    n_bins: int = 36,
    grid_min: Sequence[float] | np.ndarray | None = None,
    grid_max: Sequence[float] | np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Return ``(v_min, v_max, contrast)`` in units of kBT on a CV probe grid.

    The probe box is CV-range-aware (kernel centers / ``cv_period`` / explicit
    bounds). Hardcoding ``[-π, π]`` for every system falsely reports
    ε-saturation for nm/Å CVs whose kernels live far from that box.
    """
    kbt = float(getattr(bias, "kbt", 1.0) or 1.0)
    ndim = int(getattr(bias, "ndim", 2) or 2)
    ndim = max(1, ndim)
    lo, hi = _probe_grid_bounds(bias, grid_min=grid_min, grid_max=grid_max)
    # Probe at most the first two CV dimensions (matches 2-D landscape dumps); for
    # 1-D biases evaluate a single axis.
    probe_ndim = min(2, ndim, int(lo.size))
    sigma_probe: np.ndarray | None = None
    fixed = getattr(bias, "fixed_sigma", None)
    if fixed is not None:
        if isinstance(fixed, torch.Tensor):
            sigma_probe = fixed.detach().cpu().numpy().astype(np.float64).ravel()
        else:
            sigma_probe = np.asarray(fixed, dtype=np.float64).ravel()
    elif int(getattr(bias, "n_kernels", 0) or 0) > 0:
        sigmas = getattr(bias, "sigmas", None)
        if sigmas is not None:
            s = sigmas[: int(bias.n_kernels)]
            if isinstance(s, torch.Tensor):
                s = s.detach().cpu().numpy()
            s = np.asarray(s, dtype=np.float64)
            if s.ndim == 1:
                s = s.reshape(-1, 1)
            sigma_probe = np.max(s, axis=0)
    n_bins_eff = resolve_probe_n_bins(
        grid_min=lo[:probe_ndim],
        grid_max=hi[:probe_ndim],
        sigma=None if sigma_probe is None else sigma_probe[:probe_ndim],
        n_bins_request=int(n_bins),
    )
    axes = [
        np.linspace(float(lo[i]), float(hi[i]), int(n_bins_eff))
        for i in range(probe_ndim)
    ]
    vals: list[float] = []
    if probe_ndim == 1:
        for x0 in axes[0]:
            cv_vals = [float(x0)] + [0.0] * (ndim - 1)
            cv = torch.tensor(cv_vals[:ndim], dtype=torch.float64)
            v = bias.evaluate(cv)
            if isinstance(v, torch.Tensor):
                vals.append(float(v.detach().cpu().reshape(-1)[0].item()) / kbt)
            else:
                vals.append(float(v) / kbt)
    else:
        for x1 in axes[1]:
            for x0 in axes[0]:
                cv_vals = [float(x0), float(x1)] + [0.0] * (ndim - 2)
                cv = torch.tensor(cv_vals[:ndim], dtype=torch.float64)
                v = bias.evaluate(cv)
                if isinstance(v, torch.Tensor):
                    vals.append(float(v.detach().cpu().reshape(-1)[0].item()) / kbt)
                else:
                    vals.append(float(v) / kbt)
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0 or not np.isfinite(arr).any():
        return float("nan"), float("nan"), float("nan")
    finite = arr[np.isfinite(arr)]
    v_min = float(np.min(finite))
    v_max = float(np.max(finite))
    return v_min, v_max, float(v_max - v_min)


def warn_if_bias_saturated(
    contrast_kbt: float,
    *,
    threshold_kbt: float = 1.0,
) -> str | None:
    """Return a warning string if explore bias contrast is below ``threshold_kbt``."""
    if contrast_kbt < float(threshold_kbt):
        return (
            f"OPES bias ε-saturation: V contrast={contrast_kbt:.3f} kBT "
            f"< {threshold_kbt:.3f} kBT — explore drive is effectively dead"
        )
    return None


