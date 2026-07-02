"""Round 4 WS1: fes_histogram / fes_smoothing finite-sample validation."""

from __future__ import annotations

import numpy as np
import pytest

from tps_cofolding.evaluation.fes_histogram import compute_fes_1d, compute_fes_2d
from tps_cofolding.evaluation.fes_smoothing import (
    compute_fes_1d_gpr,
    compute_fes_1d_kde,
    compute_fes_2d_gpr,
    compute_fes_2d_kde,
)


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


def test_compute_fes_1d_kde_rejects_all_nan_samples() -> None:
    with pytest.raises(ValueError, match="finite"):
        compute_fes_1d_kde(np.full(50, np.nan), n_bins=10)


def test_compute_fes_2d_kde_rejects_all_nan_samples() -> None:
    x = np.full(40, np.nan)
    y = np.linspace(0.0, 1.0, 40)
    with pytest.raises(ValueError, match="finite"):
        compute_fes_2d_kde(x, y, n_bins_x=8, n_bins_y=8)


def test_compute_fes_1d_gpr_rejects_all_nan_samples() -> None:
    with pytest.raises(ValueError, match="finite"):
        compute_fes_1d_gpr(np.full(50, np.nan), n_bins=10)


def test_compute_fes_2d_gpr_rejects_all_nan_samples() -> None:
    x = np.full(40, np.nan)
    y = np.linspace(0.0, 1.0, 40)
    with pytest.raises(ValueError, match="finite"):
        compute_fes_2d_gpr(x, y, n_bins_x=8, n_bins_y=8)
