"""Tests for 1D FES comparison on common support."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tps_cofolding.evaluation.tps.fes_compare import (
    max_abs_df_on_common_support,
    rmse_on_common_support,
)


def _fes_dict(grid: np.ndarray, fes: np.ndarray) -> dict:
    return {"grid_cv": grid, "fes_kbt": fes}


def test_max_abs_df_identical_curves() -> None:
    grid = np.linspace(0.0, 2.0, 50)
    fes = 0.5 * (grid - 1.0) ** 2
    left = _fes_dict(grid, fes)
    right = _fes_dict(grid + 0.01, fes + 0.02)
    assert max_abs_df_on_common_support(left, right) == pytest.approx(0.02, abs=0.05)


def test_max_abs_df_partial_overlap_interpolates() -> None:
    grid_a = np.linspace(0.0, 1.0, 21)
    grid_b = np.linspace(0.5, 1.5, 21)
    fes_a = grid_a**2
    fes_b = grid_b**2
    left = _fes_dict(grid_a, fes_a)
    right = _fes_dict(grid_b, fes_b)
    # Overlap [0.5, 1.0]: fes_b interpolated onto grid_a should match grid^2
    delta = max_abs_df_on_common_support(left, right)
    assert delta == pytest.approx(0.0, abs=1e-10)


def test_rmse_on_common_support() -> None:
    grid = np.linspace(0.0, 1.0, 5)
    left = _fes_dict(grid, np.zeros(5))
    right = _fes_dict(grid, np.full(5, 2.0))
    assert rmse_on_common_support(left, right) == pytest.approx(2.0)


def test_plateau_mask_excludes_high_fes_bins() -> None:
    grid = np.linspace(0.0, 1.0, 5)
    left_fes = np.array([0.0, 1.0, 20.0, 20.0, 20.0])
    right_fes = np.array([0.0, 1.0, 5.0, 5.0, 5.0])
    left = _fes_dict(grid, left_fes)
    right = _fes_dict(grid, right_fes)
    mask = left_fes < 10.0
    assert max_abs_df_on_common_support(left, right, support_mask=mask) == pytest.approx(0.0)
    assert max_abs_df_on_common_support(left, right) == pytest.approx(15.0)


def test_empty_support_returns_nan() -> None:
    grid = np.linspace(0.0, 1.0, 3)
    left = _fes_dict(grid, np.array([np.nan, np.nan, np.nan]))
    right = _fes_dict(grid, np.array([1.0, 2.0, 3.0]))
    assert math.isnan(max_abs_df_on_common_support(left, right))
    assert math.isnan(rmse_on_common_support(left, right))
