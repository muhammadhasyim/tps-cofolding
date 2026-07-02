"""Workstream D bugfix tests for fes_smoothing.py."""

from __future__ import annotations

import numpy as np
import pytest

from tps_cofolding.evaluation.fes_smoothing import (
    _kde_1d_bandwidth,
    compute_multimethod_fes,
)


def test_multimethod_fes_kde_only_populates_primary_fields() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(0.0, 0.3, 500)
    y = rng.normal(0.0, 0.3, 500)

    bundle = compute_multimethod_fes(
        x,
        y,
        n_bins=20,
        kbt=1.0,
        methods=("kde",),
    )

    assert bundle.fes_2d_kde is not None
    assert np.isfinite(bundle.fes_2d).any()
    assert np.isfinite(bundle.fes_x).any()
    assert np.isfinite(bundle.fes_y).any()
    np.testing.assert_array_equal(bundle.fes_2d, bundle.fes_2d_kde)
    np.testing.assert_array_equal(bundle.fes_x, bundle.fes_x_kde)
    np.testing.assert_array_equal(bundle.fes_y, bundle.fes_y_kde)


def test_multimethod_fes_gpr_only_populates_primary_fields() -> None:
    rng = np.random.default_rng(43)
    x = rng.normal(0.0, 0.3, 800)
    y = rng.normal(0.0, 0.3, 800)

    bundle = compute_multimethod_fes(
        x,
        y,
        n_bins=15,
        kbt=1.0,
        methods=("gpr",),
    )

    assert bundle.fes_2d_gpr is not None
    assert np.isfinite(bundle.fes_2d).any()
    np.testing.assert_array_equal(bundle.fes_2d, bundle.fes_2d_gpr)


def test_kde_1d_bandwidth_uses_weighted_variance() -> None:
    rng = np.random.default_rng(44)
    values = np.concatenate([rng.normal(-2.0, 0.1, 200), rng.normal(2.0, 0.1, 50)])
    weights = np.concatenate([np.full(200, 1.0), np.full(50, 10.0)])

    bw_weighted = _kde_1d_bandwidth(values, weights, bw_method="scott")
    bw_uniform = _kde_1d_bandwidth(values, np.ones_like(values), bw_method="scott")

    assert bw_weighted != pytest.approx(bw_uniform, rel=0.05)
