"""TDD tests for 3-D OPES kernel FES grids and pocket pathway extraction."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.bias.opes_postprocess.fes_state import (
    extract_pocket_pathways,
    fes_state_grid_3d,
    meshgrid_3d,
)


def _explore_bias_3d(**kwargs) -> TorchOPESBias:
    defaults = dict(
        ndim=3,
        kbt=1.0,
        barrier=5.0,
        biasfactor=10.0,
        explore=True,
        device="cpu",
    )
    defaults.update(kwargs)
    bias = TorchOPESBias(**defaults)
    centers = torch.tensor(
        [
            [0.2, 1.0, 0.0],
            [0.25, 1.2, 0.5],
            [0.3, 0.8, -0.5],
        ],
        dtype=torch.float64,
    )
    bias.batch_update(centers, torch.ones(3), base_height=1.0)
    return bias


def test_meshgrid_3d_shape_and_order() -> None:
    rho = np.linspace(0.1, 0.3, 4)
    theta = np.linspace(0.2, 1.0, 3)
    phi = np.linspace(-math.pi, math.pi, 5, endpoint=False)
    flat, shape = meshgrid_3d(rho, theta, phi)
    assert flat.shape == (4 * 3 * 5, 3)
    assert shape == (3, 4, 5)  # (n_theta, n_rho, n_phi)
    assert flat[0, 0] == pytest.approx(rho[0])
    assert flat[0, 1] == pytest.approx(theta[0])
    assert flat[0, 2] == pytest.approx(phi[0])


def test_fes_state_grid_3d_mintozero_and_finite() -> None:
    bias = _explore_bias_3d()
    rho = np.linspace(0.1, 0.35, 6)
    theta = np.linspace(0.1, math.pi - 0.1, 5)
    phi = np.linspace(-math.pi, math.pi, 7, endpoint=False)
    fes = fes_state_grid_3d(bias, rho, theta, phi, device="cpu")
    assert fes.shape == (5, 6, 7)
    assert np.isfinite(fes).all()
    assert float(np.min(fes)) == pytest.approx(0.0, abs=1e-5)


def test_fes_state_grid_3d_respects_phi_periodicity() -> None:
    bias = _explore_bias_3d()
    rho = np.array([0.22], dtype=np.float64)
    theta = np.array([1.0], dtype=np.float64)
    phi_lo = np.array([-math.pi + 0.01], dtype=np.float64)
    phi_hi = np.array([math.pi - 0.01], dtype=np.float64)
    fes_lo = fes_state_grid_3d(bias, rho, theta, phi_lo, device="cpu")
    fes_hi = fes_state_grid_3d(bias, rho, theta, phi_hi, device="cpu")
    assert float(fes_lo.ravel()[0]) == pytest.approx(float(fes_hi.ravel()[0]), rel=0.05)


def test_extract_pocket_pathways_finds_two_components() -> None:
    fes = np.full((6, 6, 6), 8.0, dtype=np.float64)
    fes[0:2, 0:2, 0:2] = 0.5
    fes[4:6, 4:6, 4:6] = 1.0
    pathways = extract_pocket_pathways(fes, threshold_kbt=2.0)
    assert len(pathways) == 2
    sizes = sorted(p.n_voxels for p in pathways)
    assert sizes == [8, 8]


def test_extract_pocket_pathways_empty_when_above_threshold() -> None:
    fes = np.ones((4, 4, 4), dtype=np.float64)
    assert extract_pocket_pathways(fes, threshold_kbt=-0.1) == []
