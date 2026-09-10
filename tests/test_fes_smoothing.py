"""Tests for KDE and GPR free energy surface estimators."""

from __future__ import annotations

import numpy as np
import pytest

from tps_cofolding.evaluation.fes_histogram import compute_fes_1d, compute_fes_2d
from tps_cofolding.evaluation.fes_smoothing import (
    compute_fes_1d_gpr,
    compute_fes_1d_kde,
    compute_fes_2d_gpr,
    compute_fes_2d_kde,
    compute_multimethod_fes,
    resolve_gpr_std_threshold,
)


def _total_variation(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if finite.size < 2:
        return 0.0
    return float(np.sum(np.abs(np.diff(finite))))


def test_compute_fes_1d_kde_bimodal_has_two_minima() -> None:
    rng = np.random.default_rng(0)
    samples = np.concatenate(
        [rng.normal(-2.0, 0.35, 5000), rng.normal(2.0, 0.35, 5000)]
    )
    centres, fes_hist = compute_fes_1d(samples, n_bins=40, kbt=1.0)
    _, fes_kde = compute_fes_1d_kde(samples, n_bins=40, kbt=1.0)
    assert np.all(np.isfinite(fes_kde))
    low_bins = centres[fes_kde < 0.5]
    assert np.any(low_bins < -0.5)
    assert np.any(low_bins > 0.5)
    assert _total_variation(fes_kde) < _total_variation(fes_hist[np.isfinite(fes_hist)])


def test_compute_fes_1d_gpr_bimodal_has_two_minima() -> None:
    rng = np.random.default_rng(1)
    samples = np.concatenate(
        [rng.normal(-2.0, 0.35, 5000), rng.normal(2.0, 0.35, 5000)]
    )
    centres, fes_gpr, std = compute_fes_1d_gpr(samples, n_bins=40, kbt=1.0)
    finite = np.isfinite(fes_gpr)
    assert finite.any()
    assert np.all(std >= 0.0)
    low_bins = centres[finite & (fes_gpr < 0.5)]
    assert low_bins.size > 0


def test_compute_fes_2d_kde_shape_and_finite_interior() -> None:
    rng = np.random.default_rng(2)
    x = rng.normal(0.0, 0.5, 2000)
    y = rng.normal(0.0, 0.5, 2000)
    x_centres, y_centres, fes_hist = compute_fes_2d(x, y, n_bins_x=25, n_bins_y=25, kbt=1.0)
    x_c, y_c, fes_kde = compute_fes_2d_kde(x, y, n_bins_x=25, n_bins_y=25, kbt=1.0)
    assert fes_kde.shape == fes_hist.shape == (25, 25)
    assert x_c.shape == x_centres.shape
    assert y_c.shape == y_centres.shape
    finite = np.isfinite(fes_kde)
    assert finite.any()
    assert float(np.nanmin(fes_kde)) == pytest.approx(0.0, abs=1e-6)
    assert float(np.nanmax(fes_kde[finite])) < 20.0


def test_compute_fes_2d_gpr_shape_finite_and_std() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(0.0, 0.5, 3000)
    y = rng.normal(0.0, 0.5, 3000)
    x_centres, y_centres, fes_gpr, std = compute_fes_2d_gpr(
        x, y, n_bins_x=25, n_bins_y=25, kbt=1.0
    )
    assert fes_gpr.shape == std.shape == (25, 25)
    finite = np.isfinite(fes_gpr)
    assert finite.any()
    assert np.all(std >= 0.0)
    assert float(np.nanmin(fes_gpr)) == pytest.approx(0.0, abs=1e-6)


def test_resolve_gpr_std_threshold_median_is_nanmedian() -> None:
    std = np.array([0.2, 1.0, 1.4, np.nan, 3.0], dtype=np.float64)
    assert resolve_gpr_std_threshold(std, "median", kbt=1.0) == pytest.approx(1.2)


def test_median_std_mask_keeps_only_below_median() -> None:
    from tps_cofolding.evaluation.fes_smoothing import _build_gpr_isocontour_valid_mask

    fes = np.zeros((2, 4), dtype=np.float64)
    hist = np.ones((2, 4), dtype=np.float64)
    std = np.array([[0.2, 0.4, 1.6, 1.8], [0.3, 0.5, 1.7, 1.9]], dtype=np.float64)
    x = np.linspace(0.0, 1.0, 4)
    y = np.linspace(0.0, 1.0, 2)
    valid = _build_gpr_isocontour_valid_mask(
        fes,
        std,
        hist,
        kbt=1.0,
        std_mask_kbt="median",
        dist_margin_scale=0.0,
        x_centres=x,
        y_centres=y,
    )
    cutoff = float(np.median(std))
    assert cutoff == pytest.approx(1.05)
    assert np.all(valid[std <= cutoff])
    assert np.all(~valid[std > cutoff])


def test_gpr_uncertainty_mask_cuts_off_high_std() -> None:
    from tps_cofolding.evaluation.fes_smoothing import _apply_gpr_uncertainty_mask

    fes = np.linspace(0.0, 5.0, 10)
    std = np.linspace(0.0, 5.0, 10)
    masked = _apply_gpr_uncertainty_mask(fes, std, kbt=1.0, std_mask_kbt=2.0)
    assert np.all(np.isfinite(masked[:4]))
    assert np.isnan(masked[-1])


def test_gpr_histogram_support_mask_cuts_extrapolation() -> None:
    from tps_cofolding.evaluation.fes_smoothing import _apply_histogram_support_mask

    fes = np.ones((3, 3))
    hist = np.array([[1.0, 0.0, 1.0], [0.0, 2.0, 0.0], [1.0, 0.0, 1.0]])
    masked = _apply_histogram_support_mask(fes, hist)
    assert np.isfinite(masked[1, 1])
    assert np.isnan(masked[0, 1])
    assert np.isnan(masked[1, 0])


def test_gpr_isocontour_mask_fills_histogram_holes() -> None:
    from tps_cofolding.evaluation.fes_smoothing import _build_gpr_isocontour_valid_mask

    hist = np.zeros((5, 5), dtype=float)
    hist[1:4, 1:4] = 1.0
    hist[2, 2] = 0.0
    fes = np.arange(25, dtype=float).reshape(5, 5)
    fes[2, 2] = -1.0
    std = np.zeros((5, 5))
    x_centres = np.linspace(0.0, 1.0, 5)
    y_centres = np.linspace(0.0, 1.0, 5)
    valid = _build_gpr_isocontour_valid_mask(
        fes,
        std,
        hist,
        kbt=1.0,
        std_mask_kbt=3.0,
        dist_margin_scale=2.0,
        x_centres=x_centres,
        y_centres=y_centres,
    )
    assert valid[2, 2]
    assert valid.sum() > (hist > 0).sum()


def test_gpr_isocontour_mask_1d_spans_gap_in_component() -> None:
    from tps_cofolding.evaluation.fes_smoothing import _build_gpr_isocontour_valid_mask

    hist = np.array([0.0, 1.0, 0.0, 1.0, 0.0])
    centres = np.linspace(0.0, 1.0, 5)
    fes = np.array([5.0, 0.0, 1.0, 2.0, 5.0])
    std = np.zeros(5)
    valid = _build_gpr_isocontour_valid_mask(
        fes,
        std,
        hist,
        kbt=1.0,
        std_mask_kbt=3.0,
        dist_margin_scale=1.0,
        centres=centres,
    )
    assert valid[1]
    assert valid[2]


def test_gpr_isocontour_mask_uses_valid_minimum_not_extrapolated() -> None:
    from tps_cofolding.evaluation.fes_smoothing import _build_gpr_isocontour_valid_mask

    hist = np.concatenate([np.zeros(8), np.ones(57), np.zeros(15)])
    centres = np.linspace(0.125, 19.875, 80)
    fes = np.linspace(1.0, 4.0, 80)
    fes[5] = 0.0
    std = np.zeros(80)
    valid = _build_gpr_isocontour_valid_mask(
        fes,
        std,
        hist,
        kbt=1.0,
        std_mask_kbt=3.0,
        dist_margin_scale=1.0,
        centres=centres,
    )
    assert valid.any()
    assert not valid[5]


def test_gpr_isocontour_mask_single_component() -> None:
    from scipy import ndimage

    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 0.15, 400)
    y = rng.normal(0.0, 0.15, 400)
    _, _, fes_gpr, _ = compute_fes_2d_gpr(x, y, n_bins_x=30, n_bins_y=30, kbt=1.0)
    finite = np.isfinite(fes_gpr)
    _, n_components = ndimage.label(finite, structure=np.ones((3, 3)))
    assert n_components == 1


def test_gpr_std_larger_in_unoccupied_regions() -> None:
    rng = np.random.default_rng(4)
    samples = rng.normal(0.0, 0.2, 500)
    centres, fes, std = compute_fes_1d_gpr(samples, n_bins=30, kbt=1.0)
    centre_idx = int(np.argmin(np.abs(centres)))
    edge_idx = 0
    assert std[edge_idx] >= std[centre_idx]


def test_compute_fes_1d_kde_empty_raises() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        compute_fes_1d_kde(np.array([]), n_bins=10, kbt=1.0)


def test_compute_fes_1d_gpr_degenerate_range_raises() -> None:
    with pytest.raises(ValueError, match="degenerate"):
        compute_fes_1d_gpr(np.array([1.0, 1.0, 1.0]), n_bins=10, kbt=1.0)


def test_compute_multimethod_fes_all_methods() -> None:
    rng = np.random.default_rng(5)
    x = rng.normal(0.0, 0.4, 1000)
    y = rng.normal(0.0, 0.4, 1000)
    bundle = compute_multimethod_fes(
        x,
        y,
        n_bins=20,
        kbt=1.0,
        methods=("histogram", "kde", "gpr"),
    )
    assert bundle.fes_2d.shape == (20, 20)
    assert bundle.fes_2d_kde is not None
    assert bundle.fes_2d_gpr is not None
    assert bundle.fes_2d_gpr_std is not None
    assert np.isfinite(bundle.fes_2d_kde).any()
    assert np.isfinite(bundle.fes_2d_gpr).any()
