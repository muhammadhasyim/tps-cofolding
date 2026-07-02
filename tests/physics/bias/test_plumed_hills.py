"""Tests for PLUMED HILLS parsing and MetaD bias evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tps_cofolding.physics.bias.plumed_hills import (
    MetadHills,
    metad_bias_at_points,
    metad_bias_on_grid,
    read_plumed_hills,
    tiwary_parrinello_c_t,
)
from tps_cofolding.physics.bias.reweighting import compute_unbiased_weights


class TestReadPlumedHills2D:
    def test_parses_two_cv_hills(self, tmp_path: Path) -> None:
        hills_path = tmp_path / "HILLS"
        hills_path.write_text(
            "#! FIELDS time cv1 cv2 sigma_cv1 sigma_cv2 height biasfactor\n"
            "1.0 0.0 10.0 0.2 0.2 1.0 6.0\n"
            "2.0 1.0 20.0 0.2 0.2 1.0 6.0\n",
            encoding="utf-8",
        )
        hills = read_plumed_hills(hills_path)
        assert hills.ndim == 2
        assert hills.centers.shape == (2, 2)
        assert hills.sigmas.shape == (2, 2)


class TestMetadBiasOnGrid2D:
    def test_peak_at_deposited_center(self) -> None:
        hills = MetadHills(
            times=np.array([1.0]),
            centers=np.array([[1.0, 20.0]]),
            sigmas=np.array([[0.2, 0.2]]),
            heights=np.array([5.0]),
            biasfactor=6.0,
            field_names=("time", "cv1", "cv2", "sigma_cv1", "sigma_cv2", "height", "biasfactor"),
        )
        x = np.linspace(0.0, 2.0, 5)
        y = np.linspace(10.0, 30.0, 3)
        gx, gy = np.meshgrid(x, y, indexing="xy")
        grid = np.column_stack([gx.ravel(), gy.ravel()])
        bias = metad_bias_on_grid(hills, grid)
        iy, ix = np.unravel_index(int(np.argmax(bias)), (len(y), len(x)))
        assert abs(x[ix] - 1.0) < 0.5
        assert abs(y[iy] - 20.0) < 5.0


class TestTiwaryParrinelloCT:
    def test_raises_on_non_positive_denominator(self) -> None:
        hills = MetadHills(
            times=np.array([1.0]),
            centers=np.array([[0.0]]),
            sigmas=np.array([[0.2]]),
            heights=np.array([1.0]),
            biasfactor=6.0,
            field_names=("time", "cv", "sigma", "height", "biasfactor"),
        )
        grid = np.empty((0, 1))
        with pytest.raises(ValueError, match="non-positive"):
            tiwary_parrinello_c_t(hills, grid, kbt=1.0, biasfactor=6.0, t=1.0)


class TestMetadFinalBiasApprox:
    def test_non_well_tempered_fallback(self, tmp_path: Path) -> None:
        hills_path = tmp_path / "HILLS"
        hills_path.write_text(
            "#! FIELDS time cv sigma height\n"
            "1.0 0.0 0.2 1.0\n"
            "2.0 0.5 0.2 1.0\n",
            encoding="utf-8",
        )
        colvar = {
            "cv": np.array([[0.0], [0.5]]),
            "time": np.array([1.0, 2.0]),
            "bias_kbt": np.zeros(2),
        }
        result = compute_unbiased_weights(
            method="metad",
            kbt=1.0,
            colvar=colvar,
            hills_path=hills_path,
        )
        assert result.reweight_method == "metad_final_bias_approx"
        assert np.all(result.weights > 0.0)


class TestMetadReweightFailureTag:
    def test_missing_hills_uses_uniform_degraded(self) -> None:
        colvar = {"cv": np.array([[0.0], [0.5]]), "time": np.array([1.0, 2.0])}
        with pytest.warns(UserWarning, match="no HILLS file"):
            result = compute_unbiased_weights(
                method="metad",
                kbt=1.0,
                colvar=colvar,
                hills_path=None,
            )
        assert result.reweight_method == "uniform_degraded"

    def test_parse_failure_uses_uniform_degraded(self, tmp_path: Path) -> None:
        bad_hills = tmp_path / "HILLS"
        bad_hills.write_text("not a hills file\n", encoding="utf-8")
        colvar = {"cv": np.array([[0.0]]), "time": np.array([1.0])}
        result = compute_unbiased_weights(
            method="metad",
            kbt=1.0,
            colvar=colvar,
            hills_path=bad_hills,
            biasfactor=6.0,
        )
        assert result.reweight_method == "uniform_degraded"
