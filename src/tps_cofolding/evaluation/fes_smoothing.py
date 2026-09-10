"""Kernel-density and Gaussian-process smooth free energy surface estimators.

Complements :mod:`fes_histogram` for sparse unbiased MD samples by evaluating
``F(s) = -kBT ln p(s)`` from KDE or GPR-smoothed density estimates.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Literal

import numpy as np
from scipy import ndimage
from scipy.stats import gaussian_kde

from tps_cofolding.evaluation.fes_histogram import compute_fes_1d, compute_fes_2d

FesMethod = Literal["histogram", "kde", "gpr"]
GprStdMask = float | Literal["median"]

__all__ = [
    "FesMethod",
    "GprStdMask",
    "MultiMethodFesBundle",
    "compute_fes_1d_gpr",
    "compute_fes_1d_kde",
    "compute_fes_2d_gpr",
    "compute_fes_2d_kde",
    "compute_multimethod_fes",
    "plot_fes_comparison",
    "resolve_gpr_std_threshold",
    "save_multimethod_npz_fields",
]

_DEFAULT_METHODS: tuple[FesMethod, ...] = ("histogram", "kde", "gpr")
DEFAULT_KDE_DENSITY_FLOOR = 1e-3
DEFAULT_GPR_STD_MASK_KBT = 3.0
DEFAULT_KDE_2D_BW_SCALE = 0.5
DEFAULT_GPR_SUPPORT_CLOSE_ITERATIONS = 1
_DEFAULT_GPR_SUPPORT_CLOSE_ITERATIONS = DEFAULT_GPR_SUPPORT_CLOSE_ITERATIONS
_DEFAULT_KDE_DENSITY_FLOOR = DEFAULT_KDE_DENSITY_FLOOR
_DEFAULT_GPR_STD_MASK_KBT = DEFAULT_GPR_STD_MASK_KBT
_DEFAULT_KDE_2D_BW_SCALE = DEFAULT_KDE_2D_BW_SCALE


@dataclasses.dataclass(frozen=True)
class MultiMethodFesBundle:
    """FES surfaces from one or more estimation methods on a shared grid."""

    x_centres: np.ndarray
    y_centres: np.ndarray
    fes_2d: np.ndarray
    fes_x: np.ndarray
    fes_y: np.ndarray
    fes_2d_kde: np.ndarray | None = None
    fes_x_kde: np.ndarray | None = None
    fes_y_kde: np.ndarray | None = None
    fes_2d_gpr: np.ndarray | None = None
    fes_x_gpr: np.ndarray | None = None
    fes_y_gpr: np.ndarray | None = None
    fes_2d_gpr_std: np.ndarray | None = None
    fes_x_gpr_std: np.ndarray | None = None
    fes_y_gpr_std: np.ndarray | None = None
    methods: tuple[FesMethod, ...] = _DEFAULT_METHODS


def _validate_1d(values: np.ndarray, weights: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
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
    return arr[finite], w[finite]


def _validate_2d(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    return x_arr[finite], y_arr[finite], w[finite]


def _grid_1d(
    arr: np.ndarray,
    *,
    n_bins: int,
    value_min: float | None,
    value_max: float | None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    lo = value_min if value_min is not None else float(arr.min())
    hi = value_max if value_max is not None else float(arr.max())
    if lo >= hi:
        raise ValueError(f"CV range is degenerate: value_min={lo}, value_max={hi}")
    edges = np.linspace(lo, hi, n_bins + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    return edges, centres, lo, hi


def _grid_2d(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    *,
    n_bins_x: int,
    n_bins_y: int,
    x_min: float | None,
    x_max: float | None,
    y_min: float | None,
    y_max: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float, float]:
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
    return x_edges, y_edges, x_centres, y_centres, x_lo, x_hi, y_lo, y_hi


def _density_to_fes(density: np.ndarray, kbt: float) -> np.ndarray:
    rho = np.asarray(density, dtype=np.float64)
    rho = np.maximum(rho, np.finfo(float).tiny)
    with np.errstate(divide="ignore", invalid="ignore"):
        fes = -kbt * np.log(rho / float(rho.max()))
    return np.where(np.isfinite(fes), fes, np.nan)


def _shift_min_zero(values: np.ndarray) -> np.ndarray:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return values
    return values - float(finite.min())


def _resolve_bw_factor(bw_method: str | float) -> float | str:
    if isinstance(bw_method, str):
        if bw_method not in {"scott", "silverman"}:
            raise ValueError(f"unsupported bw_method: {bw_method!r}")
        return bw_method
    if bw_method <= 0.0:
        raise ValueError("bw_method scale must be positive")
    return float(bw_method)


def _weighted_std(values: np.ndarray, weights: np.ndarray) -> float:
    """Weighted standard deviation for KDE bandwidth scaling."""
    w = np.asarray(weights, dtype=np.float64).ravel()
    arr = np.asarray(values, dtype=np.float64).ravel()
    total = float(w.sum())
    if total <= 0.0:
        raise ValueError("weights must sum to a positive value")
    w_norm = w / total
    mean = float(np.sum(w_norm * arr))
    var = float(np.sum(w_norm * (arr - mean) ** 2))
    return float(np.sqrt(max(var, 0.0)))


def _kde_1d_bandwidth(
    arr: np.ndarray,
    weights: np.ndarray,
    *,
    bw_method: str | float,
) -> float:
    """Scott/Silverman bandwidth for one CV dimension."""
    resolved = _resolve_bw_factor(bw_method)
    kde = gaussian_kde(arr, weights=weights, bw_method=resolved)
    std = _weighted_std(arr, weights)
    return float(kde.factor * std)


def _eval_diagonal_kde_2d(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    x_centres: np.ndarray,
    y_centres: np.ndarray,
    *,
    hx: float,
    hy: float,
    weights: np.ndarray,
) -> np.ndarray:
    """Joint KDE with per-axis bandwidths (matches 1-D marginal smoothing)."""
    if hx <= 0.0 or hy <= 0.0:
        raise ValueError("KDE bandwidths must be positive")
    weight_sum = float(weights.sum())
    if weight_sum <= 0.0:
        raise ValueError("weights must sum to a positive value")

    inv2hx2 = 1.0 / (2.0 * hx * hx)
    inv2hy2 = 1.0 / (2.0 * hy * hy)
    norm = 1.0 / (2.0 * np.pi * hx * hy * weight_sum)
    density = np.zeros((y_centres.size, x_centres.size), dtype=np.float64)
    for idx, (x_i, y_i) in enumerate(zip(x_arr, y_arr)):
        wx = np.exp(-((x_centres - x_i) ** 2) * inv2hx2)
        wy = np.exp(-((y_centres - y_i) ** 2) * inv2hy2)
        density += weights[idx] * np.outer(wy, wx)
    return density * norm


def _apply_density_floor_mask(
    fes: np.ndarray,
    density: np.ndarray,
    *,
    floor_frac: float,
) -> np.ndarray:
    """Mask FES where estimated density falls below ``floor_frac * max(density)``."""
    if floor_frac <= 0.0:
        return fes
    rho_max = float(np.max(density))
    if rho_max <= 0.0:
        return np.full_like(fes, np.nan)
    masked = np.array(fes, copy=True)
    masked[density < floor_frac * rho_max] = np.nan
    return masked


def resolve_gpr_std_threshold(
    std: np.ndarray,
    std_mask_kbt: GprStdMask,
    *,
    kbt: float = 1.0,
) -> float:
    """Absolute posterior-std cutoff in the same units as ``std``.

    ``"median"`` tracks this fit: keep cells at or below the median
    predicted sigma_F. A non-positive numeric value disables the std cut
    (return +inf).
    """
    if isinstance(std_mask_kbt, str):
        if std_mask_kbt != "median":
            raise ValueError(f"unsupported GPR std mask {std_mask_kbt!r}")
        finite = np.asarray(std, dtype=np.float64)
        finite = finite[np.isfinite(finite)]
        if finite.size == 0:
            return float("inf")
        return float(np.median(finite))
    threshold = float(std_mask_kbt)
    if threshold <= 0.0:
        return float("inf")
    return threshold * float(kbt)


def _apply_gpr_uncertainty_mask(
    fes: np.ndarray,
    std: np.ndarray,
    *,
    kbt: float,
    std_mask_kbt: float,
) -> np.ndarray:
    """Mask GPR FES where posterior std exceeds ``std_mask_kbt * kBT``."""
    if std_mask_kbt <= 0.0:
        return fes
    threshold = std_mask_kbt * kbt
    masked = np.array(fes, copy=True)
    masked[std > threshold] = np.nan
    return masked


def _apply_histogram_support_mask(fes: np.ndarray, hist: np.ndarray) -> np.ndarray:
    """Mask FES on histogram bins with zero sample count (GPR extrapolation)."""
    masked = np.array(fes, copy=True)
    masked[hist <= 0.0] = np.nan
    return masked


def _bin_spacing(centres: np.ndarray) -> float:
    if centres.size < 2:
        return 1.0
    return float(centres[1] - centres[0])


def _distance_to_occupied_bins_1d(centres: np.ndarray, hist: np.ndarray) -> np.ndarray:
    """Physical CV distance from each grid point to the nearest occupied histogram bin."""
    occupied = hist > 0.0
    return ndimage.distance_transform_edt(~occupied, sampling=_bin_spacing(centres))


def _distance_to_occupied_bins_2d(
    x_centres: np.ndarray,
    y_centres: np.ndarray,
    hist: np.ndarray,
) -> np.ndarray:
    """Physical CV distance from each grid point to the nearest occupied histogram bin."""
    occupied = hist > 0.0
    dy = _bin_spacing(y_centres)
    dx = _bin_spacing(x_centres)
    return ndimage.distance_transform_edt(~occupied, sampling=[dy, dx])


def _connected_component_around_min(valid: np.ndarray, fes: np.ndarray) -> np.ndarray:
    """Keep the valid connected component that contains the lowest FES among valid cells."""
    if not np.any(valid):
        return np.zeros_like(valid, dtype=bool)
    fes_valid = np.where(valid, fes, np.inf)
    min_idx = np.unravel_index(np.argmin(fes_valid), fes.shape)
    if valid.ndim == 1:
        structure = np.ones(3, dtype=bool)
    else:
        structure = np.ones((3, 3), dtype=bool)
    labeled, _ = ndimage.label(valid, structure=structure)
    label_at_min = labeled[min_idx]
    if label_at_min == 0:
        return np.zeros_like(valid, dtype=bool)
    return labeled == label_at_min


def _build_gpr_isocontour_valid_mask(
    fes: np.ndarray,
    std: np.ndarray,
    hist: np.ndarray,
    *,
    kbt: float,
    std_mask_kbt: GprStdMask,
    dist_margin_scale: float,
    centres: np.ndarray | None = None,
    x_centres: np.ndarray | None = None,
    y_centres: np.ndarray | None = None,
) -> np.ndarray:
    """Smooth validity mask from std and distance isocontours around the FES minimum."""
    threshold = resolve_gpr_std_threshold(std, std_mask_kbt, kbt=kbt)
    std_valid = std <= threshold

    if fes.ndim == 1:
        if centres is None:
            raise ValueError("centres required for 1-D GPR masking")
        dist = _distance_to_occupied_bins_1d(centres, hist)
        margin = dist_margin_scale * _bin_spacing(centres)
    elif fes.ndim == 2:
        if x_centres is None or y_centres is None:
            raise ValueError("x_centres and y_centres required for 2-D GPR masking")
        dist = _distance_to_occupied_bins_2d(x_centres, y_centres, hist)
        margin = dist_margin_scale * max(_bin_spacing(x_centres), _bin_spacing(y_centres))
    else:
        raise ValueError(f"expected 1-D or 2-D FES, got shape {fes.shape}")

    if margin <= 0.0:
        dist_valid = np.ones_like(dist, dtype=bool)
    else:
        dist_valid = dist <= margin

    valid = std_valid & dist_valid
    return _connected_component_around_min(valid, fes)


def _apply_gpr_isocontour_mask(
    fes: np.ndarray,
    std: np.ndarray,
    hist: np.ndarray,
    *,
    kbt: float,
    std_mask_kbt: GprStdMask,
    dist_margin_scale: float,
    centres: np.ndarray | None = None,
    x_centres: np.ndarray | None = None,
    y_centres: np.ndarray | None = None,
) -> np.ndarray:
    """Mask GPR using smooth std/distance isocontours, preserving FES level sets inside."""
    valid = _build_gpr_isocontour_valid_mask(
        fes,
        std,
        hist,
        kbt=kbt,
        std_mask_kbt=std_mask_kbt,
        dist_margin_scale=dist_margin_scale,
        centres=centres,
        x_centres=x_centres,
        y_centres=y_centres,
    )
    masked = np.array(fes, copy=True)
    masked[~valid] = np.nan
    return masked


def _gpr_length_scale_bounds(span: float) -> tuple[float, float]:
    """Anisotropic RBF bounds as fractions of one CV span."""
    if span <= 0.0:
        raise ValueError("CV span must be positive")
    return 0.02 * span, 0.35 * span


def compute_fes_1d_kde(
    values: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    n_bins: int = 60,
    kbt: float = 1.0,
    bw_method: str | float = "scott",
    value_min: float | None = None,
    value_max: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(bin_centres, fes)`` from a 1-D Gaussian KDE."""
    arr, w = _validate_1d(values, weights)
    _, centres, _, _ = _grid_1d(arr, n_bins=n_bins, value_min=value_min, value_max=value_max)
    kde = gaussian_kde(arr, weights=w, bw_method=bw_method)
    density = kde(centres)
    return centres, _density_to_fes(density, kbt)


def compute_fes_2d_kde(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    n_bins_x: int = 60,
    n_bins_y: int = 60,
    kbt: float = 1.0,
    bw_method: str | float = "scott",
    kde_2d_bw_scale: float = _DEFAULT_KDE_2D_BW_SCALE,
    density_floor: float = _DEFAULT_KDE_DENSITY_FLOOR,
    x_min: float | None = None,
    x_max: float | None = None,
    y_min: float | None = None,
    y_max: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(x_centres, y_centres, fes_2d)`` from a 2-D diagonal Gaussian KDE."""
    x_arr, y_arr, w = _validate_2d(x, y, weights)
    _, _, x_centres, y_centres, _, _, _, _ = _grid_2d(
        x_arr,
        y_arr,
        n_bins_x=n_bins_x,
        n_bins_y=n_bins_y,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
    )
    hx = _kde_1d_bandwidth(x_arr, w, bw_method=bw_method) * kde_2d_bw_scale
    hy = _kde_1d_bandwidth(y_arr, w, bw_method=bw_method) * kde_2d_bw_scale
    density = _eval_diagonal_kde_2d(
        x_arr,
        y_arr,
        x_centres,
        y_centres,
        hx=hx,
        hy=hy,
        weights=w,
    )
    fes = _density_to_fes(density, kbt)
    fes = _apply_density_floor_mask(fes, density, floor_frac=density_floor)
    return x_centres, y_centres, fes


def _fit_gpr_1d(
    centres: np.ndarray,
    hist: np.ndarray,
    *,
    kbt: float,
) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, RBF

    occupied = hist > 0.0
    if occupied.sum() < 2:
        zeros = np.zeros_like(centres)
        return zeros, np.full_like(centres, np.inf)

    x_train = centres[occupied].reshape(-1, 1)
    counts = hist[occupied]
    y_train = -kbt * np.log(counts / float(counts.max()))
    alpha = (kbt * kbt) / counts

    span = float(centres[-1] - centres[0])
    ls_bounds = _gpr_length_scale_bounds(span)
    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(
        length_scale=0.1 * span,
        length_scale_bounds=ls_bounds,
    )
    gpr = GaussianProcessRegressor(
        kernel=kernel,
        alpha=alpha,
        normalize_y=False,
        n_restarts_optimizer=3,
        random_state=0,
    )
    gpr.fit(x_train, y_train)
    mean, std = gpr.predict(centres.reshape(-1, 1), return_std=True)
    return _shift_min_zero(mean), std


def _fit_gpr_2d(
    x_centres: np.ndarray,
    y_centres: np.ndarray,
    hist: np.ndarray,
    *,
    kbt: float,
) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, RBF

    occupied = hist > 0.0
    if occupied.sum() < 2:
        zeros = np.zeros_like(hist)
        return zeros, np.full_like(hist, np.inf)

    yy_idx, xx_idx = np.where(occupied)
    x_train = np.column_stack([x_centres[xx_idx], y_centres[yy_idx]])
    counts = hist[occupied]
    y_train = -kbt * np.log(counts / float(counts.max()))
    alpha = (kbt * kbt) / counts

    x_span = float(x_centres[-1] - x_centres[0])
    y_span = float(y_centres[-1] - y_centres[0])
    x_bounds = _gpr_length_scale_bounds(x_span)
    y_bounds = _gpr_length_scale_bounds(y_span)
    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(
        length_scale=[0.1 * x_span, 0.1 * y_span],
        length_scale_bounds=[x_bounds, y_bounds],
    )
    gpr = GaussianProcessRegressor(
        kernel=kernel,
        alpha=alpha,
        normalize_y=False,
        n_restarts_optimizer=3,
        random_state=0,
    )
    gpr.fit(x_train, y_train)

    xx, yy = np.meshgrid(x_centres, y_centres)
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    mean, std = gpr.predict(grid, return_std=True)
    mean_2d = mean.reshape(hist.shape)
    std_2d = std.reshape(hist.shape)
    return _shift_min_zero(mean_2d), std_2d


def compute_fes_1d_gpr(
    values: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    n_bins: int = 60,
    kbt: float = 1.0,
    std_mask_kbt: GprStdMask = _DEFAULT_GPR_STD_MASK_KBT,
    gpr_support_close_iterations: int = _DEFAULT_GPR_SUPPORT_CLOSE_ITERATIONS,
    value_min: float | None = None,
    value_max: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(bin_centres, fes, fes_std)`` from GPR on histogram observations."""
    arr, w = _validate_1d(values, weights)
    edges, centres, _, _ = _grid_1d(arr, n_bins=n_bins, value_min=value_min, value_max=value_max)
    hist, _ = np.histogram(arr, bins=edges, weights=w)
    fes, std = _fit_gpr_1d(centres, hist, kbt=kbt)
    fes = _apply_gpr_isocontour_mask(
        fes,
        std,
        hist,
        kbt=kbt,
        std_mask_kbt=std_mask_kbt,
        dist_margin_scale=float(gpr_support_close_iterations),
        centres=centres,
    )
    return centres, fes, std


def compute_fes_2d_gpr(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    n_bins_x: int = 60,
    n_bins_y: int = 60,
    kbt: float = 1.0,
    std_mask_kbt: GprStdMask = _DEFAULT_GPR_STD_MASK_KBT,
    gpr_support_close_iterations: int = _DEFAULT_GPR_SUPPORT_CLOSE_ITERATIONS,
    x_min: float | None = None,
    x_max: float | None = None,
    y_min: float | None = None,
    y_max: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(x_centres, y_centres, fes_2d, fes_std)`` from 2-D GPR."""
    x_arr, y_arr, w = _validate_2d(x, y, weights)
    x_edges, y_edges, x_centres, y_centres, _, _, _, _ = _grid_2d(
        x_arr,
        y_arr,
        n_bins_x=n_bins_x,
        n_bins_y=n_bins_y,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
    )
    hist, _, _ = np.histogram2d(x_arr, y_arr, bins=[x_edges, y_edges], weights=w)
    hist = hist.T
    fes, std = _fit_gpr_2d(x_centres, y_centres, hist, kbt=kbt)
    fes = _apply_gpr_isocontour_mask(
        fes,
        std,
        hist,
        kbt=kbt,
        std_mask_kbt=std_mask_kbt,
        dist_margin_scale=float(gpr_support_close_iterations),
        x_centres=x_centres,
        y_centres=y_centres,
    )
    return x_centres, y_centres, fes, std


def _parse_methods(methods: tuple[str, ...] | list[str]) -> tuple[FesMethod, ...]:
    valid: set[FesMethod] = {"histogram", "kde", "gpr"}
    parsed: list[FesMethod] = []
    for method in methods:
        if method not in valid:
            raise ValueError(f"unsupported FES method: {method!r}")
        parsed.append(method)  # type: ignore[arg-type]
    if not parsed:
        raise ValueError("methods must be non-empty")
    return tuple(parsed)


def compute_multimethod_fes(
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    n_bins: int = 50,
    kbt: float = 1.0,
    methods: tuple[str, ...] | list[str] = _DEFAULT_METHODS,
    bw_method: str | float = "scott",
    kde_2d_bw_scale: float = _DEFAULT_KDE_2D_BW_SCALE,
    kde_density_floor: float = _DEFAULT_KDE_DENSITY_FLOOR,
    gpr_std_mask_kbt: float = _DEFAULT_GPR_STD_MASK_KBT,
    gpr_support_close_iterations: int = _DEFAULT_GPR_SUPPORT_CLOSE_ITERATIONS,
    x_min: float | None = None,
    x_max: float | None = None,
    y_min: float | None = None,
    y_max: float | None = None,
) -> MultiMethodFesBundle:
    """Compute 1-D marginals and 2-D FES with histogram, KDE, and/or GPR."""
    parsed = _parse_methods(methods)
    x_arr = np.asarray(x_vals, dtype=np.float64).ravel()
    y_arr = np.asarray(y_vals, dtype=np.float64).ravel()
    if x_arr.shape != y_arr.shape:
        raise ValueError("x and y must have the same shape")
    w_arr = None
    if weights is not None:
        w_arr = np.asarray(weights, dtype=np.float64).ravel()
        if w_arr.shape != x_arr.shape:
            raise ValueError("weights must match x/y shape")

    grid_kwargs = {
        "n_bins_x": n_bins,
        "n_bins_y": n_bins,
        "kbt": kbt,
        "x_min": x_min,
        "x_max": x_max,
        "y_min": y_min,
        "y_max": y_max,
    }
    marginal_kwargs = {
        "n_bins": n_bins,
        "kbt": kbt,
    }

    fes_2d: np.ndarray | None = None
    fes_x: np.ndarray | None = None
    fes_y: np.ndarray | None = None
    x_centres: np.ndarray | None = None
    y_centres: np.ndarray | None = None

    fes_2d_kde = fes_x_kde = fes_y_kde = None
    fes_2d_gpr = fes_x_gpr = fes_y_gpr = None
    fes_2d_gpr_std = fes_x_gpr_std = fes_y_gpr_std = None

    if "histogram" in parsed:
        x_centres, fes_x = compute_fes_1d(
            x_arr,
            w_arr,
            **marginal_kwargs,
            value_min=x_min,
            value_max=x_max,
        )
        y_centres, fes_y = compute_fes_1d(
            y_arr,
            w_arr,
            **marginal_kwargs,
            value_min=y_min,
            value_max=y_max,
        )
        x_centres, y_centres, fes_2d = compute_fes_2d(x_arr, y_arr, w_arr, **grid_kwargs)

    if "kde" in parsed:
        x_centres, fes_x_kde = compute_fes_1d_kde(
            x_arr,
            w_arr,
            **marginal_kwargs,
            bw_method=bw_method,
            value_min=x_min,
            value_max=x_max,
        )
        y_centres, fes_y_kde = compute_fes_1d_kde(
            y_arr,
            w_arr,
            **marginal_kwargs,
            bw_method=bw_method,
            value_min=y_min,
            value_max=y_max,
        )
        x_centres, y_centres, fes_2d_kde = compute_fes_2d_kde(
            x_arr,
            y_arr,
            w_arr,
            bw_method=bw_method,
            kde_2d_bw_scale=kde_2d_bw_scale,
            density_floor=kde_density_floor,
            **grid_kwargs,
        )

    if "gpr" in parsed:
        x_centres, fes_x_gpr, fes_x_gpr_std = compute_fes_1d_gpr(
            x_arr,
            w_arr,
            **marginal_kwargs,
            std_mask_kbt=gpr_std_mask_kbt,
            gpr_support_close_iterations=gpr_support_close_iterations,
            value_min=x_min,
            value_max=x_max,
        )
        y_centres, fes_y_gpr, fes_y_gpr_std = compute_fes_1d_gpr(
            y_arr,
            w_arr,
            **marginal_kwargs,
            std_mask_kbt=gpr_std_mask_kbt,
            gpr_support_close_iterations=gpr_support_close_iterations,
            value_min=y_min,
            value_max=y_max,
        )
        x_centres, y_centres, fes_2d_gpr, fes_2d_gpr_std = compute_fes_2d_gpr(
            x_arr,
            y_arr,
            w_arr,
            std_mask_kbt=gpr_std_mask_kbt,
            gpr_support_close_iterations=gpr_support_close_iterations,
            **grid_kwargs,
        )

    if x_centres is None or y_centres is None:
        raise RuntimeError("no FES method produced a grid")

    if fes_2d is None:
        if fes_2d_kde is not None:
            fes_2d = fes_2d_kde
        elif fes_2d_gpr is not None:
            fes_2d = fes_2d_gpr
        else:
            fes_2d = np.full((n_bins, n_bins), np.nan)
    if fes_x is None:
        if fes_x_kde is not None:
            fes_x = fes_x_kde
        elif fes_x_gpr is not None:
            fes_x = fes_x_gpr
        else:
            fes_x = np.full(n_bins, np.nan)
    if fes_y is None:
        if fes_y_kde is not None:
            fes_y = fes_y_kde
        elif fes_y_gpr is not None:
            fes_y = fes_y_gpr
        else:
            fes_y = np.full(n_bins, np.nan)

    return MultiMethodFesBundle(
        x_centres=x_centres,
        y_centres=y_centres,
        fes_2d=fes_2d,
        fes_x=fes_x,
        fes_y=fes_y,
        fes_2d_kde=fes_2d_kde,
        fes_x_kde=fes_x_kde,
        fes_y_kde=fes_y_kde,
        fes_2d_gpr=fes_2d_gpr,
        fes_x_gpr=fes_x_gpr,
        fes_y_gpr=fes_y_gpr,
        fes_2d_gpr_std=fes_2d_gpr_std,
        fes_x_gpr_std=fes_x_gpr_std,
        fes_y_gpr_std=fes_y_gpr_std,
        methods=parsed,
    )


def save_multimethod_npz_fields(
    bundle: MultiMethodFesBundle,
    save_dict: dict[str, np.ndarray | float | int | str],
) -> None:
    """Add optional KDE/GPR arrays to an NPZ save dictionary."""
    save_dict["methods"] = ",".join(bundle.methods)
    if bundle.fes_2d_kde is not None:
        save_dict["fes_2d_kde"] = bundle.fes_2d_kde
        save_dict["fes_x_kde"] = bundle.fes_x_kde
        save_dict["fes_y_kde"] = bundle.fes_y_kde
    if bundle.fes_2d_gpr is not None:
        save_dict["fes_2d_gpr"] = bundle.fes_2d_gpr
        save_dict["fes_x_gpr"] = bundle.fes_x_gpr
        save_dict["fes_y_gpr"] = bundle.fes_y_gpr
        save_dict["fes_2d_gpr_std"] = bundle.fes_2d_gpr_std
        save_dict["fes_x_gpr_std"] = bundle.fes_x_gpr_std
        save_dict["fes_y_gpr_std"] = bundle.fes_y_gpr_std


def plot_fes_comparison(
    *,
    target_name: str,
    cv_x: str,
    cv_y: str,
    kbt: float,
    bundle: MultiMethodFesBundle,
    png_path: str | Path,
    gpr_std_mask_kbt: float = _DEFAULT_GPR_STD_MASK_KBT,
) -> None:
    """Write a 2×2 histogram vs GPR comparison (no KDE).

    Layout
    ------
    Top row: 2-D FES (histogram | GPR).
    Bottom row: 1-D marginals for ``cv_x`` and ``cv_y``; histogram and GPR on
    the same axes in each panel.
    """
    import matplotlib.pyplot as plt

    try:
        cmap = plt.colormaps["viridis"].copy()
    except AttributeError:
        import matplotlib.cm as cm

        cmap = cm.get_cmap("viridis").copy()
    cmap.set_bad(color="#d9d9d9")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), squeeze=False)
    ax_hist_2d = axes[0, 0]
    ax_gpr_2d = axes[0, 1]
    ax_x = axes[1, 0]
    ax_y = axes[1, 1]

    xx, yy = np.meshgrid(bundle.x_centres, bundle.y_centres)

    fes_hist_2d = bundle.fes_2d / kbt
    im_hist = ax_hist_2d.pcolormesh(xx, yy, fes_hist_2d, shading="auto", cmap=cmap)
    ax_hist_2d.set_xlabel(cv_x)
    ax_hist_2d.set_ylabel(cv_y)
    ax_hist_2d.set_title(f"{target_name}: 2-D FES (histogram)")
    fig.colorbar(im_hist, ax=ax_hist_2d, label="F / kBT")

    if bundle.fes_2d_gpr is not None:
        fes_gpr_2d = bundle.fes_2d_gpr / kbt
        vmin = float(np.nanmin(fes_hist_2d))
        vmax = float(np.nanmax(fes_hist_2d[np.isfinite(fes_hist_2d)]))
        im_gpr = ax_gpr_2d.pcolormesh(
            xx,
            yy,
            fes_gpr_2d,
            shading="auto",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )
        ax_gpr_2d.set_xlabel(cv_x)
        ax_gpr_2d.set_ylabel(cv_y)
        ax_gpr_2d.set_title(f"{target_name}: 2-D FES (gpr)")
        fig.colorbar(im_gpr, ax=ax_gpr_2d, label="F / kBT")
    else:
        ax_gpr_2d.set_title(f"{target_name}: 2-D FES (gpr, unavailable)")
        ax_gpr_2d.axis("off")

    ax_x.plot(
        bundle.x_centres,
        bundle.fes_x / kbt,
        color="C0",
        label="histogram",
    )
    if bundle.fes_x_gpr is not None:
        x_valid = np.isfinite(bundle.fes_x_gpr)
        x_plot = np.where(x_valid, bundle.fes_x_gpr / kbt, np.nan)
        ax_x.plot(bundle.x_centres, x_plot, color="C3", label="gpr")
        if bundle.fes_x_gpr_std is not None:
            x_lo = np.where(
                x_valid,
                (bundle.fes_x_gpr - bundle.fes_x_gpr_std) / kbt,
                np.nan,
            )
            x_hi = np.where(
                x_valid,
                (bundle.fes_x_gpr + bundle.fes_x_gpr_std) / kbt,
                np.nan,
            )
            ax_x.fill_between(bundle.x_centres, x_lo, x_hi, alpha=0.2, color="C3")
    ax_x.set_xlabel(cv_x)
    ax_x.set_ylabel("F / kBT")
    ax_x.set_title(f"1-D marginal ({cv_x})")
    ax_x.legend(loc="best")

    ax_y.plot(
        bundle.y_centres,
        bundle.fes_y / kbt,
        color="C1",
        label="histogram",
    )
    if bundle.fes_y_gpr is not None:
        y_valid = np.isfinite(bundle.fes_y_gpr)
        y_plot = np.where(y_valid, bundle.fes_y_gpr / kbt, np.nan)
        ax_y.plot(bundle.y_centres, y_plot, color="C4", label="gpr")
        if bundle.fes_y_gpr_std is not None:
            y_lo = np.where(
                y_valid,
                (bundle.fes_y_gpr - bundle.fes_y_gpr_std) / kbt,
                np.nan,
            )
            y_hi = np.where(
                y_valid,
                (bundle.fes_y_gpr + bundle.fes_y_gpr_std) / kbt,
                np.nan,
            )
            ax_y.fill_between(bundle.y_centres, y_lo, y_hi, alpha=0.2, color="C4")
    ax_y.set_xlabel(cv_y)
    ax_y.set_ylabel("F / kBT")
    ax_y.set_title(f"1-D marginal ({cv_y})")
    ax_y.legend(loc="best")

    fig.tight_layout()
    fig.savefig(Path(png_path), dpi=150)
    plt.close(fig)
