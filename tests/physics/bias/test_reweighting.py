"""Tests for engine-agnostic bias reweighting."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from tps_cofolding.physics.bias.plumed_hills import MetadHills, metad_bias_at_points
from tps_cofolding.physics.bias.reweighting import (
    compute_unbiased_weights,
    is_uniform_weights,
)
from tps_cofolding.physics.bias.umbrella import HarmonicUmbrellaBias


class TestUniformWeights:
    def test_detects_uniform(self) -> None:
        assert is_uniform_weights(np.ones(5))

    def test_detects_non_uniform(self) -> None:
        assert not is_uniform_weights(np.array([1.0, 2.0, 3.0]))


class TestOpesOnTheFly:
    def test_exp_bias_kbt(self) -> None:
        colvar = {"cv": np.array([[0.1], [0.2]]), "bias_kbt": np.array([0.0, 1.0])}
        result = compute_unbiased_weights(
            method="opes_metad",
            kbt=2.5,
            colvar=colvar,
        )
        assert result.reweight_method == "opes_on_the_fly"
        np.testing.assert_allclose(result.weights, np.array([1.0, math.e]))


class TestRestraintReweight:
    def test_static_umbrella(self) -> None:
        colvar = {"cv": np.array([[0.0], [0.5]])}
        result = compute_unbiased_weights(
            method="restraint",
            kbt=1.0,
            colvar=colvar,
            params={"at": 0.0, "kappa": 2.0},
        )
        assert result.reweight_method == "restraint_static"
        assert result.weights[0] == pytest.approx(1.0)
        assert result.weights[1] > 1.0


class TestMetadHills:
    def test_gaussian_sum(self) -> None:
        hills = MetadHills(
            times=np.array([1.0, 2.0]),
            centers=np.array([[0.0], [1.0]]),
            sigmas=np.array([[0.2], [0.2]]),
            heights=np.array([1.0, 1.0]),
            biasfactor=6.0,
            field_names=("time", "cv", "sigma", "height", "biasfactor"),
        )
        v0 = metad_bias_at_points(hills, np.array([[0.0]]), t_max=1.0)[0]
        v1 = metad_bias_at_points(hills, np.array([[0.0]]), t_max=2.0)[0]
        assert v1 > v0


class TestMetadTiwaryParrinello:
    def test_weights_from_synthetic_hills(self, tmp_path: Path) -> None:
        hills_path = tmp_path / "HILLS"
        hills_path.write_text(
            "#! FIELDS time cv sigma height biasfactor\n"
            "1.0 0.0 0.2 1.0 6.0\n"
            "2.0 0.5 0.2 1.0 6.0\n"
            "3.0 1.0 0.2 1.0 6.0\n",
            encoding="utf-8",
        )
        colvar = {
            "cv": np.array([[0.0], [0.5], [1.0]]),
            "time": np.array([1.0, 2.0, 3.0]),
            "bias_kbt": np.zeros(3),
        }
        result = compute_unbiased_weights(
            method="metad",
            kbt=1.0,
            colvar=colvar,
            hills_path=hills_path,
            biasfactor=6.0,
        )
        assert result.reweight_method == "metad_tiwary_parrinello"
        assert np.all(result.weights > 0.0)


class TestEvaluateBiasKbt:
    def test_harmonic_umbrella(self) -> None:
        from tps_cofolding.physics.bias.reweighting import evaluate_bias_kbt

        bias = HarmonicUmbrellaBias(center=0.0, kappa=500.0, kbt=2.494)
        cv = torch.tensor([0.1], dtype=torch.float64)
        bk = evaluate_bias_kbt(bias, cv)
        assert bk > 0.0
