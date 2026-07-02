"""Round 4 WS1: fes_histogram / fes_smoothing finite-sample validation."""

from __future__ import annotations

import numpy as np
import pytest

from tps_cofolding.evaluation.fes_histogram import compute_fes_1d, compute_fes_2d
from tps_cofolding.evaluation.fes_smoothing import compute_multimethod_fes


def test_compute_fes_1d_rejects_all_nan_samples() -> None:
    with pytest.raises(ValueError, match="finite"):
        compute_fes_1d(np.full(50, np.nan), n_bins=10)


def test_compute_fes_1d_ignores_nan_when_some_finite() -> None:
    values = np.array([np.nan, 0.0, 1.0, 2.0, np.nan], dtype=np.float64)
    centres, fes = compute_fes_1d(values, n_bins=5)
    assert np.all(np.isfinite(centres))
    assert np.isfinite(fes).any()


def test_compute_fes_2d_rejects_all_nan_samples() -> None:
    x = np.full(40, np.nan)
    y = np.linspace(0.0, 1.0, 40)
    with pytest.raises(ValueError, match="finite"):
        compute_fes_2d(x, y, n_bins_x=8, n_bins_y=8)


def test_compute_multimethod_fes_validates_xy_length_before_marginals() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(0.0, 1.0, 10)
    y = rng.normal(0.0, 1.0, 5)
    with pytest.raises(ValueError, match="same shape"):
        compute_multimethod_fes(x, y, methods=("histogram",))
