"""Data-driven OPES/Silverman bandwidth for post-hoc FES KDE.

Mirrors PLUMED ``OPESmetad.cpp`` / :meth:`TorchOPESBias._silverman_rescale`:

    σ_i = σ_i^{(0)} (N_eff (d+2)/4 )^{-1/(d+4)}

with ``N_eff = (∑ w)^2 / ∑ w^2`` and ``σ^{(0)}`` the per-CV weighted standard
deviation of the analysis samples (Invernizzi & Parrinello, JPCL 2020).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from tps_cofolding.physics.bias.opes_postprocess.fes_reweight import (
    effective_sample_size_np,
)

DEFAULT_FLOOR_FRAC_OF_SPAN = 1.0 / 500.0
DEFAULT_PERCENTILE = (0.5, 99.5)
DEFAULT_GRID_PAD_FRAC = 0.08
DEFAULT_BINS_PER_SIGMA = 3.0
MIN_BINS = 32
MAX_BINS = 240


@dataclass(frozen=True)
class BandwidthDiagnostics:
    """Sidecar numbers for one analysis KDE."""

    sigma0_data: np.ndarray
    n_eff: float
    n_samples: int
    shrink_factor: float
    sigma_used: np.ndarray
    span: np.ndarray
    floor: np.ndarray
    ndim: int


def weights_from_log_w(log_weights: np.ndarray) -> np.ndarray:
    """Finite SNIS weights; non-finite log-weights become 0."""
    logw = np.asarray(log_weights, dtype=np.float64).reshape(-1)
    finite = np.isfinite(logw) & (logw > -1e300)
    out = np.zeros_like(logw)
    if not np.any(finite):
        return out
    shifted = logw[finite] - float(np.max(logw[finite]))
    out[finite] = np.exp(np.clip(shifted, -700.0, 0.0))
    return out


def weighted_cv_std(
    cv: np.ndarray,
    log_weights: np.ndarray,
) -> np.ndarray:
    """Per-CV weighted standard deviation of finite-weight samples."""
    xy = np.asarray(cv, dtype=np.float64)
    if xy.ndim != 2:
        raise ValueError(f"cv must be (n, d); got {xy.shape}")
    w = weights_from_log_w(log_weights)
    if w.size != xy.shape[0]:
        raise ValueError(
            f"log_weights length {w.size} != n_samples {xy.shape[0]}",
        )
    mass = float(w.sum())
    if mass <= 0.0:
        return np.full(xy.shape[1], np.nan, dtype=np.float64)
    mean = (w[:, None] * xy).sum(axis=0) / mass
    var = (w[:, None] * (xy - mean) ** 2).sum(axis=0) / mass
    return np.sqrt(np.maximum(var, 0.0))


def opes_silverman_bandwidth(
    sigma0: np.ndarray | Sequence[float],
    *,
    n_eff: float,
    ndim: int,
) -> np.ndarray:
    """Shrink ``sigma0`` with the OPES/PLUMED Silverman factor.

    Parameters
    ----------
    sigma0
        Per-CV initial bandwidth (CV units).
    n_eff
        Effective sample size ``(∑w)^2 / ∑w^2``.
    ndim
        CV dimensionality ``d``.

    Returns
    -------
    np.ndarray
        ``sigma0 * (n_eff (d+2)/4)^{-1/(d+4)}``.
    """
    s0 = np.asarray(sigma0, dtype=np.float64).reshape(-1)
    size = max(float(n_eff), 1e-300)
    d = float(ndim)
    factor = (size * (d + 2.0) / 4.0) ** (-1.0 / (4.0 + d))
    return s0 * float(factor)


def analysis_bandwidth_from_samples(
    cv: np.ndarray,
    log_weights: np.ndarray,
    *,
    ndim: int | None = None,
    floor_frac_of_span: float = DEFAULT_FLOOR_FRAC_OF_SPAN,
) -> tuple[np.ndarray, BandwidthDiagnostics]:
    """Per-CV analysis bandwidth from weighted samples.

    ``σ^{(0)}`` is the weighted std; then Silverman shrinks by ``N_eff``.
    Each component is floored at ``floor_frac_of_span * span`` so a
    degenerate cloud cannot collapse to a delta.
    """
    xy = np.asarray(cv, dtype=np.float64)
    if xy.ndim != 2:
        raise ValueError(f"cv must be (n, d); got {xy.shape}")
    d = int(ndim if ndim is not None else xy.shape[1])
    w = weights_from_log_w(log_weights)
    n_eff = effective_sample_size_np(w) if float(w.sum()) > 0.0 else float("nan")
    sigma0 = weighted_cv_std(xy, log_weights)
    span = _weighted_span(xy, w)
    floor = np.maximum(float(floor_frac_of_span) * span, 1e-12)
    if not np.isfinite(n_eff) or n_eff <= 0.0:
        used = np.maximum(np.where(np.isfinite(sigma0), sigma0, floor), floor)
        shrink = float("nan")
    else:
        shrunk = opes_silverman_bandwidth(sigma0, n_eff=float(n_eff), ndim=d)
        used = np.maximum(np.where(np.isfinite(shrunk), shrunk, floor), floor)
        shrink = float(used[0] / sigma0[0]) if sigma0[0] > 0.0 else float("nan")
    diag = BandwidthDiagnostics(
        sigma0_data=np.asarray(sigma0, dtype=np.float64),
        n_eff=float(n_eff),
        n_samples=int(xy.shape[0]),
        shrink_factor=shrink,
        sigma_used=np.asarray(used, dtype=np.float64),
        span=span,
        floor=floor,
        ndim=d,
    )
    return diag.sigma_used, diag


def _weighted_span(cv: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """0.5–99.5 percentile span; falls back to max−min if weights vanish."""
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    xy = np.asarray(cv, dtype=np.float64)
    keep = w > 0.0
    if not np.any(keep):
        return np.maximum(xy.max(axis=0) - xy.min(axis=0), 1e-12)
    pts = xy[keep]
    lo = np.percentile(pts, 0.5, axis=0)
    hi = np.percentile(pts, 99.5, axis=0)
    return np.maximum(hi - lo, 1e-12)


def analysis_grid_from_samples(
    cv: np.ndarray,
    log_weights: np.ndarray,
    sigma: np.ndarray | Sequence[float],
    *,
    percentile: tuple[float, float] = DEFAULT_PERCENTILE,
    pad_frac: float = DEFAULT_GRID_PAD_FRAC,
    bins_per_sigma: float = DEFAULT_BINS_PER_SIGMA,
    min_bins: int = MIN_BINS,
    max_bins: int = MAX_BINS,
) -> tuple[tuple[float, float], tuple[float, float], int]:
    """Crop the analysis box to the sampled cloud and resolve ``sigma/3``.

    Returns ``(grid_x, grid_y, n_bins)`` with the same bin count on both
    axes so ``bin_width <= sigma_i / bins_per_sigma`` on the tighter CV.
    """
    xy = np.asarray(cv, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] < 2:
        raise ValueError(f"cv must be (n, >=2); got {xy.shape}")
    w = weights_from_log_w(log_weights)
    keep = w > 0.0
    pts = xy[keep] if np.any(keep) else xy
    lo = np.percentile(pts, float(percentile[0]), axis=0)
    hi = np.percentile(pts, float(percentile[1]), axis=0)
    span = np.maximum(hi - lo, 1e-12)
    pad = float(pad_frac) * span
    grid_x = (float(lo[0] - pad[0]), float(hi[0] + pad[0]))
    grid_y = (float(lo[1] - pad[1]), float(hi[1] + pad[1]))
    sig = np.asarray(sigma, dtype=np.float64).reshape(-1)
    sx = max(float(sig[0]), 1e-12)
    sy = max(float(sig[1] if sig.size > 1 else sig[0]), 1e-12)
    width_x = grid_x[1] - grid_x[0]
    width_y = grid_y[1] - grid_y[0]
    need = max(
        width_x / (sx / float(bins_per_sigma)),
        width_y / (sy / float(bins_per_sigma)),
    )
    n_bins = int(np.clip(np.ceil(need), min_bins, max_bins))
    return grid_x, grid_y, n_bins
