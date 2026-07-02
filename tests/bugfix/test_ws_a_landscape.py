"""WS-A bugs 1 & 7: landscape FES unit conversion and barrier map_coordinates."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tps_cofolding.evaluation.suite import landscape


def _write_ref_npz(tmp_path, x_centres, y_centres, fes_2d, kbt):
    npz = tmp_path / "ref_fes.npz"
    ny, nx = fes_2d.shape
    np.savez(
        npz,
        x_centres=np.asarray(x_centres, dtype=np.float64),
        y_centres=np.asarray(y_centres, dtype=np.float64),
        fes_2d=np.asarray(fes_2d, dtype=np.float64),
        fes_x=np.zeros(nx, dtype=np.float64),
        fes_y=np.zeros(ny, dtype=np.float64),
        kbt=float(kbt),
    )
    return npz


def _make_model(x_centres, y_centres, fes_2d_kbt, cv_x="rg", cv_y="rmsd"):
    return SimpleNamespace(
        x_centres=np.asarray(x_centres, dtype=np.float64),
        y_centres=np.asarray(y_centres, dtype=np.float64),
        fes_2d_kbt=np.asarray(fes_2d_kbt, dtype=np.float64),
        cv_x=cv_x,
        cv_y=cv_y,
    )


def test_load_ref_fes_divides_by_kbt(tmp_path):
    """Bug 1: reference fes_2d is kJ/mol; must be divided by kbt to reach kBT units."""
    kbt = 2.5
    x = np.linspace(0.0, 1.0, 5)
    y = np.linspace(0.0, 1.0, 4)
    # Reference FES stored in energy units (kJ/mol).
    ref_fes_energy = np.arange(20, dtype=np.float64).reshape(4, 5) * 0.5
    npz = _write_ref_npz(tmp_path, x, y, ref_fes_energy, kbt)

    # Model landscape already in kBT units == ref/kbt (identical grid -> identity interp).
    model = _make_model(x, y, ref_fes_energy / kbt)

    model_fes, ref_on_model = landscape._load_ref_fes_on_model_grid(model, npz)

    np.testing.assert_allclose(ref_on_model, ref_fes_energy / kbt, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(model_fes, ref_fes_energy / kbt, rtol=1e-9, atol=1e-9)


def test_fes_rmse_zero_when_model_matches_ref_in_kbt(tmp_path):
    """Bug 1: RMSE ~0 when the model kBT landscape equals ref/kbt."""
    kbt = 3.0
    x = np.linspace(0.0, 1.0, 6)
    y = np.linspace(0.0, 1.0, 6)
    # Keep values small so ref/kbt <= cutoff on the whole grid.
    ref_fes_energy = (np.ones((6, 6)) * 6.0)  # -> 2.0 kBT everywhere
    npz = _write_ref_npz(tmp_path, x, y, ref_fes_energy, kbt)
    model = _make_model(x, y, ref_fes_energy / kbt)

    rmse = landscape.fes_rmse_kbt(model, npz, energy_cutoff_kbt=8.0)
    assert rmse == pytest.approx(0.0, abs=1e-9)


def test_barrier_height_nan_aware_with_out_of_support_regions(tmp_path):
    """Bug 7: barrier path sampling stays nan-aware; NaNs must not become the max."""
    x = np.linspace(0.0, 1.0, 11)
    y = np.linspace(0.0, 1.0, 3)
    fes = np.zeros((3, 11), dtype=np.float64)
    # Barrier ridge along the middle row between the two basins.
    fes[1, :] = np.array([0.0, 1, 2, 3, 4, 5, 4, 3, 2, 1, 0.0])
    # Basin minima at the two ends of the middle row.
    basin_a = (0.0, 0.5)
    basin_b = (1.0, 0.5)
    # Introduce NaNs off the ridge (upper/lower rows) which the interpolation of a
    # near-boundary path could pull in with edge-clamping ("nearest") semantics.
    fes[0, :] = np.nan
    fes[2, :] = np.nan

    barrier = landscape._barrier_height_kbt(
        fes, basin_a, basin_b, x, y,
    )
    # Peak of ridge is 5, basin minima are 0 -> barrier height 5 (nan-aware).
    assert np.isfinite(barrier)
    assert barrier == pytest.approx(5.0, abs=1e-6)
