"""Tests for engine-agnostic bias reweighting."""

from __future__ import annotations


import pytest
import torch

from tps_cofolding.enhanced.unwrap import evaluate_bias_kbt
from tps_cofolding.enhanced.restraints import HarmonicUmbrellaBias
from tps_cofolding.enhanced.restraints import CompositeBias, OneSidedWallBias


class TestEvaluateBiasKbt:
    def test_harmonic_umbrella(self) -> None:
        bias = HarmonicUmbrellaBias(center=0.0, kappa=500.0, kbt=2.494)
        cv = torch.tensor([0.1], dtype=torch.float64)
        bk = evaluate_bias_kbt(bias, cv)
        assert bk > 0.0

    def test_composite_umbrella(self) -> None:
        main = HarmonicUmbrellaBias(center=0.0, kappa=500.0, kbt=2.494)
        wall = OneSidedWallBias(
            cv_index=0,
            at=2.0,
            kappa=100.0,
            kind="upper",
            kbt=2.494,
        )
        composite = CompositeBias(main, [wall], cv_names=("cv",), main_ndim=1)
        cv = torch.tensor([0.1], dtype=torch.float64)
        expected = evaluate_bias_kbt(main, cv)
        assert evaluate_bias_kbt(composite, cv) == pytest.approx(expected)
