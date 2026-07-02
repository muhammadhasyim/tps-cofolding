"""Tests for weighted FES estimation (OPES reweighting)."""

from __future__ import annotations

import numpy as np

from tps_cofolding.evaluation.fes_smoothing import compute_multimethod_fes


def test_compute_multimethod_fes_weights_none_matches_unweighted() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(0.0, 0.4, 200)
    y = rng.normal(0.0, 0.4, 200)
    unweighted = compute_multimethod_fes(x, y, n_bins=20, methods=("histogram", "kde"))
    explicit = compute_multimethod_fes(
        x, y, n_bins=20, methods=("histogram", "kde"), weights=np.ones(x.size)
    )
    np.testing.assert_allclose(unweighted.fes_2d, explicit.fes_2d, equal_nan=True)
    np.testing.assert_allclose(unweighted.fes_x, explicit.fes_x, equal_nan=True)
    np.testing.assert_allclose(unweighted.fes_y, explicit.fes_y, equal_nan=True)
    if unweighted.fes_2d_kde is not None and explicit.fes_2d_kde is not None:
        np.testing.assert_allclose(unweighted.fes_2d_kde, explicit.fes_2d_kde, equal_nan=True)


def test_weighted_histogram_shifts_peak_toward_heavier_bin() -> None:
    x = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
    y = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5], dtype=np.float64)
    w_low = np.array([10.0, 10.0, 10.0, 1.0, 1.0, 1.0])
    w_high = np.array([1.0, 1.0, 1.0, 10.0, 10.0, 10.0], dtype=np.float64)
    bundle_low = compute_multimethod_fes(x, y, n_bins=10, methods=("histogram",), weights=w_low)
    bundle_high = compute_multimethod_fes(x, y, n_bins=10, methods=("histogram",), weights=w_high)
    assert bundle_low.fes_x is not None and bundle_high.fes_x is not None
    idx_low = int(np.nanargmin(bundle_low.fes_x))
    idx_high = int(np.nanargmin(bundle_high.fes_x))
    assert bundle_low.x_centres[idx_low] < bundle_high.x_centres[idx_high]


def test_weighted_kde_differs_from_uniform_on_skewed_weights() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(0.0, 0.3, 100)
    y = rng.normal(0.0, 0.3, 100)
    w = np.where(x > 0.0, 5.0, 1.0)
    uniform = compute_multimethod_fes(x, y, n_bins=15, methods=("kde",))
    weighted = compute_multimethod_fes(x, y, w, n_bins=15, methods=("kde",))
    assert uniform.fes_x_kde is not None and weighted.fes_x_kde is not None
    assert not np.allclose(uniform.fes_x_kde, weighted.fes_x_kde, equal_nan=True)
