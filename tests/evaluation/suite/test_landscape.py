"""Tests for FES landscape metrics (Section 2.4)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from tps_cofolding.evaluation.suite.landscape import (
    barrier_error,
    estimate_metad_fes_from_hills,
    estimate_umbrella_fes_from_samples,
    fes_rmse_kbt,
    population_js_from_fes,
)
from tps_cofolding.evaluation.tps.opes_fes_estimate import OpesKernelFesResult


def _make_fes_result(
    fes_2d: np.ndarray,
    x_centres: np.ndarray,
    y_centres: np.ndarray,
    *,
    cv_x: str = "cv_x",
    cv_y: str = "cv_y",
) -> OpesKernelFesResult:
    fes_x = np.min(fes_2d, axis=0)
    fes_y = np.min(fes_2d, axis=1)
    return OpesKernelFesResult(
        target_name="test",
        cv_x=cv_x,
        cv_y=cv_y,
        x_centres=x_centres,
        y_centres=y_centres,
        fes_2d_kbt=fes_2d,
        fes_x_kbt=fes_x,
        fes_y_kbt=fes_y,
        kbt=1.0,
        n_kernels=10,
    )


def _save_ref_npz(path: Path, x: np.ndarray, y: np.ndarray, fes: np.ndarray) -> None:
    fes_x = np.min(fes, axis=0)
    fes_y = np.min(fes, axis=1)
    np.savez(
        path,
        x_centres=x,
        y_centres=y,
        fes_2d=fes,
        fes_x=fes_x,
        fes_y=fes_y,
        kbt=1.0,
    )


class TestFesRmseKbt:
    def test_identical_grids_zero_rmse(self, tmp_path: Path) -> None:
        x = np.linspace(0.0, 1.0, 5)
        y = np.linspace(0.0, 1.0, 5)
        xx, yy = np.meshgrid(x, y, indexing="xy")
        fes = 0.5 * (xx - 0.3) ** 2 + 0.5 * (yy - 0.7) ** 2
        fes -= np.min(fes)
        ref_path = tmp_path / "ref.npz"
        _save_ref_npz(ref_path, x, y, fes)
        model = _make_fes_result(fes.copy(), x, y)
        rmse = fes_rmse_kbt(model, ref_path, energy_cutoff_kbt=8.0)
        assert rmse == pytest.approx(0.0, abs=1e-12)

    def test_invariant_to_global_shift(self, tmp_path: Path) -> None:
        x = np.linspace(0.0, 1.0, 5)
        y = np.linspace(0.0, 1.0, 5)
        xx, yy = np.meshgrid(x, y, indexing="xy")
        fes = (xx - 0.5) ** 2 + (yy - 0.5) ** 2
        fes -= np.min(fes)

        ref_a = tmp_path / "ref_a.npz"
        ref_b = tmp_path / "ref_b.npz"
        _save_ref_npz(ref_a, x, y, fes)
        fes_shifted = fes + 5.0
        fes_shifted -= np.min(fes_shifted)
        _save_ref_npz(ref_b, x, y, fes_shifted)

        model = _make_fes_result(fes.copy(), x, y)
        rmse_a = fes_rmse_kbt(model, ref_a, energy_cutoff_kbt=8.0)
        rmse_b = fes_rmse_kbt(model, ref_b, energy_cutoff_kbt=8.0)
        assert rmse_a == pytest.approx(rmse_b, abs=1e-12)

    def test_mismatched_grid_resolution_and_footprint(self, tmp_path: Path) -> None:
        """Reproduces the reviewer's scenario: same analytic FES, different grids.

        A previous implementation re-zeroed each grid to its own min *after*
        interpolating the reference onto the model footprint, which biased
        the comparison whenever the two grids had different resolutions or
        footprints (RMSE ~= 0.015 instead of ~0 for an identical underlying
        function). This test asserts the fix: RMSE should be close to 0 even
        though the model and reference grids differ in resolution and extent.
        """

        def quadratic_bowl(xx: np.ndarray, yy: np.ndarray) -> np.ndarray:
            return xx**2 + yy**2

        # Model: finer grid, moderate extent.
        model_x = np.linspace(-2.0, 2.0, 41)
        model_y = np.linspace(-2.0, 2.0, 33)
        mxx, myy = np.meshgrid(model_x, model_y, indexing="xy")
        model_fes = quadratic_bowl(mxx, myy)
        model_fes -= np.min(model_fes)

        # Reference: coarser grid, different (larger) footprint and offset centres.
        ref_x = np.linspace(-3.0, 3.0, 19)
        ref_y = np.linspace(-2.7, 2.7, 17)
        rxx, ryy = np.meshgrid(ref_x, ref_y, indexing="xy")
        ref_fes = quadratic_bowl(rxx, ryy)
        ref_fes -= np.min(ref_fes)

        ref_path = tmp_path / "ref_mismatched.npz"
        _save_ref_npz(ref_path, ref_x, ref_y, ref_fes)
        model = _make_fes_result(model_fes, model_x, model_y)

        # Restrict cutoff so we compare a well-interior region, away from the
        # coarse reference grid's boundary where linear interpolation error
        # and extrapolation NaNs would otherwise dominate.
        rmse = fes_rmse_kbt(model, ref_path, energy_cutoff_kbt=3.0)
        assert rmse == pytest.approx(0.0, abs=0.05)


class TestBarrierError:
    def test_symmetric_double_well(self, tmp_path: Path) -> None:
        x = np.linspace(-2.0, 2.0, 41)
        y = np.linspace(-1.0, 1.0, 21)
        xx, yy = np.meshgrid(x, y, indexing="xy")
        well_a = 0.5 * ((xx + 1.5) ** 2 + yy**2)
        well_b = 0.5 * ((xx - 1.5) ** 2 + yy**2)
        fes = np.minimum(well_a, well_b)
        fes -= np.min(fes)

        ref_path = tmp_path / "ref.npz"
        _save_ref_npz(ref_path, x, y, fes)
        model = _make_fes_result(fes.copy(), x, y)

        result = barrier_error(model, ref_path, basin_a_xy=(-1.5, 0.0), basin_b_xy=(1.5, 0.0))
        assert result["error_kbt"] == pytest.approx(0.0, abs=1e-6)
        assert result["model_barrier_kbt"] > 0.0

        # Independent brute-force check: by construction, both basin minima
        # (-1.5, 0) / (1.5, 0) and the ridge between them (at x=0, by symmetry
        # of the two paraboloids) all lie exactly on the y=0 grid row, so the
        # true barrier is just max(F) along that row segment minus the lower
        # basin floor — computable directly from the grid without going
        # through barrier_error's straight-line-path machinery.
        row_idx = int(np.argmin(np.abs(y - 0.0)))
        col_a = int(np.argmin(np.abs(x - (-1.5))))
        col_b = int(np.argmin(np.abs(x - 1.5)))
        lo, hi = min(col_a, col_b), max(col_a, col_b)
        brute_force_barrier = float(np.max(fes[row_idx, lo : hi + 1])) - min(
            float(fes[row_idx, col_a]), float(fes[row_idx, col_b])
        )
        assert result["model_barrier_kbt"] == pytest.approx(brute_force_barrier, abs=1e-9)


class TestPopulationJsFromFes:
    def test_different_basins_high_js(self, tmp_path: Path) -> None:
        x = np.linspace(0.0, 1.0, 21)
        y = np.linspace(0.0, 10.0, 21)
        xx, yy = np.meshgrid(x, y, indexing="xy")

        fes_left = 0.5 * ((xx - 0.1) ** 2 + (yy - 2.0) ** 2)
        fes_right = 0.5 * ((xx - 0.9) ** 2 + (yy - 8.0) ** 2)
        fes_model = fes_left.copy()
        fes_model -= np.min(fes_model)
        fes_ref = fes_right.copy()
        fes_ref -= np.min(fes_ref)

        ref_path = tmp_path / "ref.npz"
        _save_ref_npz(ref_path, x, y, fes_ref)
        model = _make_fes_result(fes_model, x, y, cv_x="cv_x", cv_y="cv_y")

        basins = {
            "left": {"cv_x": [0.0, 0.4], "cv_y": [0.0, 5.0]},
            "right": {"cv_x": [0.6, 1.0], "cv_y": [5.0, 10.0]},
        }
        js_diff = population_js_from_fes(model, ref_path, basins)
        assert js_diff > 0.5

        ref_same = tmp_path / "ref_same.npz"
        _save_ref_npz(ref_same, x, y, fes_model)
        js_identical = population_js_from_fes(model, ref_same, basins)
        assert js_identical == pytest.approx(0.0, abs=1e-10)
        assert not math.isclose(js_diff, js_identical)


class TestMetadFesGridOrientation:
    def test_peak_index_matches_xy_convention(self, tmp_path: Path) -> None:
        hills_path = tmp_path / "HILLS"
        hills_path.write_text(
            "#! FIELDS time cv1 cv2 sigma_cv1 sigma_cv2 height biasfactor\n"
            "1.0 1.0 20.0 0.2 0.2 5.0 6.0\n",
            encoding="utf-8",
        )
        result = estimate_metad_fes_from_hills(
            hills_path,
            "target",
            "cv1",
            "cv2",
            kbt=1.0,
            biasfactor=6.0,
            n_grid_points=5,
        )
        assert result.fes_2d_kbt.shape == (5, 5)
        iy, ix = np.unravel_index(
            int(np.argmin(result.fes_2d_kbt)),
            result.fes_2d_kbt.shape,
        )
        assert abs(result.x_centres[ix] - 1.0) < 0.5
        assert abs(result.y_centres[iy] - 20.0) < 5.0


class TestUmbrellaFesGridOrientation:
    def test_weighted_peak_at_sample_location(self) -> None:
        sample_cvs = np.array([[1.0, 20.0], [1.05, 20.1], [0.95, 19.9]])
        weights = np.array([10.0, 10.0, 10.0])
        result = estimate_umbrella_fes_from_samples(
            sample_cvs,
            weights,
            "target",
            "cv1",
            "cv2",
            kbt=1.0,
            sigma=0.5,
            n_grid_points=5,
        )
        assert result.fes_2d_kbt.shape == (5, 5)
        iy, ix = np.unravel_index(
            int(np.argmin(result.fes_2d_kbt)),
            result.fes_2d_kbt.shape,
        )
        assert abs(result.x_centres[ix] - 1.0) < 0.5
        assert abs(result.y_centres[iy] - 20.0) < 5.0
