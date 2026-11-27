"""Tests for OPES FES-from-state (PLUMED parity, GPU vs CPU)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from tps_cofolding.enhanced.opes.bias import TorchOPESBias
from tps_cofolding.enhanced.opes.landscape import fes_state_grid, fes_state_grid_cpu, prob_grid_from_state_cpu
from tps_cofolding.enhanced.opes.serialization import dump_plumed_state, load_plumed_state




def _explore_bias(**kwargs) -> TorchOPESBias:
    defaults = dict(
        ndim=2,
        kbt=1.0,
        barrier=5.0,
        biasfactor=10.0,
        explore=True,
        adaptive_sigma=True,
        device="cpu",
    )
    defaults.update(kwargs)
    bias = TorchOPESBias(**defaults)
    cv_a = torch.tensor([7.0, 10.0], dtype=torch.float64)
    cv_b = torch.tensor([9.0, 12.0], dtype=torch.float64)
    bias.batch_update(torch.stack([cv_a, cv_b]), torch.ones(2), base_height=1.0)
    return bias


def test_gpu_cpu_fes_state_parity() -> None:
    bias = _explore_bias()
    grid = np.array([[7.5, 10.5], [8.0, 11.0], [9.5, 11.5]], dtype=np.float64)
    cpu = fes_state_grid_cpu(bias.state_dict(), grid)
    gpu = fes_state_grid(bias, torch.as_tensor(grid)).detach().cpu().numpy()
    np.testing.assert_allclose(cpu, gpu, rtol=1e-5, atol=1e-6)


def test_fes_mintozero_minimum_is_zero() -> None:
    bias = _explore_bias()
    axis = np.linspace(6.0, 11.0, 12)
    xx, yy = np.meshgrid(axis, axis)
    flat = np.stack([xx.ravel(), yy.ravel()], axis=1)
    fes = fes_state_grid(bias, torch.as_tensor(flat))
    assert float(fes.min().item()) == pytest.approx(0.0, abs=1e-5)


def test_plumed_state_roundtrip(tmp_path) -> None:
    bias = _explore_bias()
    p = tmp_path / "STATE"
    dump_plumed_state(bias, p, cv_names=["rmsd", "rg"])
    state = load_plumed_state(p)
    assert state["explore"] is True
    assert len(state["kernels"]) >= 1
    loaded = TorchOPESBias(
        ndim=int(state["ndim"]),
        kbt=float(state["kbt"]),
        barrier=float(state["barrier"]),
        biasfactor=float(state["biasfactor"]),
        epsilon=float(state["epsilon"]),
        kernel_cutoff=float(state["kernel_cutoff"]),
        explore=True,
        device="cpu",
        dtype=torch.float64,
    )
    loaded.load_state_dict(state)
    assert loaded.n_kernels == len(state["kernels"])
    cv = torch.tensor([8.0, 11.0], dtype=torch.float64)
    assert torch.isfinite(loaded.evaluate(cv))


def test_fes_state_periodic_min_image() -> None:
    """Periodic CV min-image in CPU STATE FES reference."""
    import math

    state = {
        "ndim": 1,
        "explore": False,
        "biasfactor": 5.0,
        "zed": 1.0,
        "kde_norm": 1.0,
        "epsilon": 1e-10,
        "kernel_cutoff": 6.0,
        "kernels": [
            {"center": [0.0], "sigma": [0.2], "height": 1.0},
        ],
    }
    period = np.array([2.0 * math.pi])
    grid = np.array([[0.1], [2.0 * math.pi - 0.1]], dtype=np.float64)
    fes = fes_state_grid_cpu(state, grid, period=period, mintozero=True)
    assert float(fes[0]) == pytest.approx(float(fes[1]), abs=0.05)


def test_explore_sf_is_gamma() -> None:
    bias = _explore_bias()
    state = bias.state_dict()
    grid = np.array([[8.0, 11.0]], dtype=np.float64)
    prob = prob_grid_from_state_cpu(state, grid)
    sf = 10.0
    fes = -sf * math.log(prob[0] / prob.max())
    gpu = float(fes_state_grid(bias, torch.as_tensor(grid)).item())
    assert gpu == pytest.approx(fes, rel=1e-5)


def _bias_with_kernels_at_rmsd_12(**kwargs) -> TorchOPESBias:
    """Explore bias with kernels near ligand_rmsd ~ 1.2 nm (MDD-like scale)."""
    defaults = dict(
        ndim=2,
        kbt=1.0,
        barrier=5.0,
        biasfactor=10.0,
        explore=True,
        device="cpu",
    )
    defaults.update(kwargs)
    bias = TorchOPESBias(**defaults)
    cv_a = torch.tensor([1.18, 150.0], dtype=torch.float64)
    cv_b = torch.tensor([1.35, 180.0], dtype=torch.float64)
    bias.batch_update(torch.stack([cv_a, cv_b]), torch.ones(2), base_height=1.0)
    return bias


