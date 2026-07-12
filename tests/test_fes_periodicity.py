"""FES periodicity and scale-factor regression tests."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.bias.opes_postprocess.fes_reweight import fes_reweight_grid_cpu
from tps_cofolding.physics.bias.opes_postprocess.fes_state import (
    fes_scale_factor_from_state,
    fes_state_grid_2d,
)


def test_fes_scale_factor_inf_biasfactor() -> None:
    assert fes_scale_factor_from_state({"explore": True, "biasfactor": math.inf}) == 1.0
    assert fes_scale_factor_from_state({"explore": True, "biasfactor": "inf"}) == 1.0


def test_fes_state_grid_2d_respects_period() -> None:
    bias = TorchOPESBias(
        ndim=2,
        kbt=1.0,
        biasfactor=10.0,
        fixed_sigma=0.3,
        pace=1,
        explore=True,
        cv_period=[2 * math.pi, 2 * math.pi],
        device="cpu",
    )
    bias.update(torch.tensor([3.0, 0.0]), 1)
    bias.update(torch.tensor([-3.0, 0.0]), 2)
    axis = np.linspace(-math.pi, math.pi, 20)
    fes = fes_state_grid_2d(
        bias,
        axis,
        axis,
        cv_period=np.array([2 * math.pi, 2 * math.pi]),
    )
    assert np.all(np.isfinite(fes))


def test_reweight_min_image_before_sigma() -> None:
    grid = np.array([[0.0, 0.0], [0.01, 0.0]])
    samples = np.array([[2 * math.pi - 0.05, 0.0], [0.05, 0.0]])
    bias_kbt = np.zeros(2)
    sigma = np.array([0.2, 0.2])
    period = np.array([2 * math.pi, 2 * math.pi])
    fes = fes_reweight_grid_cpu(
        grid,
        samples,
        bias_kbt,
        sigma,
        kbt=1.0,
        period=period,
        mintozero=False,
    )
    assert fes[0] == pytest.approx(fes[1], rel=0.1)
