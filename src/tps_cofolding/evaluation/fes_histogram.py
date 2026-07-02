"""Weighted histogram estimators for 1-D and 2-D free energy surfaces.

For unbiased equilibrium samples, the relative free energy along collective
variable(s) s is estimated as F(s) = -kBT ln P(s), shifted so min(F) = 0.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "compute_fes_1d",
    "compute_fes_2d",
]


def compute_fes_1d(
    values: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    n_bins: int = 60,
    kbt: float = 1.0,
    value_min: float | None = None,
    value_max: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(bin_centres, fes)`` for a 1-D CV sample."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError("values must be non-empty")
    finite = np.isfinite(arr)
    if not finite.any():
        raise ValueError("values must contain at least one finite sample")
    w = np.ones(arr.size, dtype=np.float64) if weights is None else np.asarray(
        weights, dtype=np.float64
    ).ravel()
    if w.shape != arr.shape:
        raise ValueError("weights must match values shape")

    arr = arr[finite]
    w = w[finite]

    lo = value_min if value_min is not None else float(arr.min())
    hi = value_max if value_max is not None else float(arr.max())
    if lo >= hi:
        raise ValueError(f"CV range is degenerate: value_min={lo}, value_max={hi}")

    edges = np.linspace(lo, hi, n_bins + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    hist, _ = np.histogram(arr, bins=edges, weights=w)
    return centres, _hist_to_fes(hist, kbt)


def compute_fes_2d(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    n_bins_x: int = 60,
    n_bins_y: int = 60,
    kbt: float = 1.0,
    x_min: float | None = None,
    x_max: float | None = None,
    y_min: float | None = None,
    y_max: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(x_centres, y_centres, fes_2d)`` with shape ``(n_bins_y, n_bins_x)``."""
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    if x_arr.size == 0 or y_arr.size == 0:
        raise ValueError("x and y must be non-empty")
    if x_arr.shape != y_arr.shape:
        raise ValueError("x and y must have the same shape")
    finite = np.isfinite(x_arr) & np.isfinite(y_arr)
    if not finite.any():
        raise ValueError("x and y must contain at least one jointly finite sample")
    w = np.ones(x_arr.size, dtype=np.float64) if weights is None else np.asarray(
        weights, dtype=np.float64
    ).ravel()
    if w.shape != x_arr.shape:
        raise ValueError("weights must match x/y shape")

    x_arr = x_arr[finite]
    y_arr = y_arr[finite]
    w = w[finite]

    x_lo = x_min if x_min is not None else float(x_arr.min())
    x_hi = x_max if x_max is not None else float(x_arr.max())
    y_lo = y_min if y_min is not None else float(y_arr.min())
    y_hi = y_max if y_max is not None else float(y_arr.max())
    if x_lo >= x_hi or y_lo >= y_hi:
        raise ValueError("2-D CV ranges are degenerate")

    x_edges = np.linspace(x_lo, x_hi, n_bins_x + 1)
    y_edges = np.linspace(y_lo, y_hi, n_bins_y + 1)
    x_centres = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centres = 0.5 * (y_edges[:-1] + y_edges[1:])
    hist, _, _ = np.histogram2d(x_arr, y_arr, bins=[x_edges, y_edges], weights=w)
    # histogram2d returns (nx, ny); transpose to (ny, nx) for imshow convention
    fes = _hist_to_fes(hist.T, kbt)
    return x_centres, y_centres, fes


def _hist_to_fes(hist: np.ndarray, kbt: float) -> np.ndarray:
    rho = np.asarray(hist, dtype=np.float64)
    rho_max = float(rho.max()) if rho.size else 0.0
    if rho_max <= 0.0:
        return np.full_like(rho, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(rho > 0.0, -kbt * np.log(rho / rho_max), np.nan)
