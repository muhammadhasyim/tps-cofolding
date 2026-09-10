"""Pointwise state-kernel FES and CV force for terminal backward Euler."""

from __future__ import annotations

import math

import torch

from tps_cofolding.evaluation.tps.terminal_langevin import state_fes_force
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.bias.opes_postprocess.fes_state import fes_state_point


def _metad_bias(*, biasfactor: float = 10.0) -> TorchOPESBias:
    return TorchOPESBias(
        ndim=2,
        kbt=1.0,
        biasfactor=biasfactor,
        fixed_sigma=0.2,
        pace=1,
        explore=False,
        device="cpu",
        dtype=torch.float64,
    )


def _deposit(bias: TorchOPESBias, center: torch.Tensor) -> None:
    sigma = torch.full((int(bias.ndim),), 0.2, dtype=torch.float64)
    bias._add_kernel(center.to(dtype=torch.float64), sigma, 1.0)
    bias._sync_has_kernels()
    assert bias.n_kernels > 0


def test_fes_state_point_matches_grid_mintozero_false() -> None:
    bias = _metad_bias()
    _deposit(bias, torch.tensor([0.4, 0.1], dtype=torch.float64))
    cv = torch.tensor([[0.4, 0.1], [0.8, 0.0]], dtype=torch.float64)
    from tps_cofolding.physics.bias.opes_postprocess.fes_state import fes_state_grid

    grid = fes_state_grid(bias, cv, mintozero=False)
    point = fes_state_point(bias, cv)
    torch.testing.assert_close(point, grid)


def test_fes_state_point_mintozero_true_on_singleton_is_zero() -> None:
    bias = _metad_bias()
    _deposit(bias, torch.tensor([0.4, 0.1], dtype=torch.float64))
    cv = torch.tensor([[0.55, 0.2]], dtype=torch.float64)
    zeroed = fes_state_point(bias, cv, mintozero=True)
    assert torch.allclose(zeroed, torch.zeros_like(zeroed))


def test_fes_state_point_slices_wide_dump_cv_to_ndim() -> None:
    bias = _metad_bias()
    _deposit(bias, torch.tensor([0.4, 0.1], dtype=torch.float64))
    wide = torch.tensor([[0.4, 0.1, 9.0, 8.0, 7.0, 6.0]], dtype=torch.float64)
    narrow = wide[:, :2]
    torch.testing.assert_close(
        fes_state_point(bias, wide),
        fes_state_point(bias, narrow),
    )


def test_empty_bank_force_is_zero() -> None:
    bias = _metad_bias()
    cv = torch.tensor([[0.3, 0.0], [1.5, 0.2]], dtype=torch.float64)
    force = state_fes_force(bias, cv)
    assert force.shape == (2, 2)
    assert torch.allclose(force, torch.zeros_like(force))


def test_infinite_biasfactor_force_is_zero() -> None:
    bias = TorchOPESBias(
        ndim=2,
        kbt=1.0,
        biasfactor=math.inf,
        fixed_sigma=0.2,
        pace=1,
        explore=False,
        device="cpu",
        dtype=torch.float64,
    )
    _deposit(bias, torch.tensor([0.4, 0.1], dtype=torch.float64))
    cv = torch.tensor([[0.4, 0.1]], dtype=torch.float64, requires_grad=False)
    force = state_fes_force(bias, cv)
    assert torch.allclose(force, torch.zeros_like(force))


def test_state_fes_force_is_minus_grad_f_over_gamma() -> None:
    bias = _metad_bias(biasfactor=10.0)
    _deposit(bias, torch.tensor([0.5, 0.0], dtype=torch.float64))
    cv = torch.tensor([[0.45, 0.05]], dtype=torch.float64, requires_grad=True)
    f_kbt = fes_state_point(bias, cv, mintozero=False)
    grad = torch.autograd.grad(f_kbt.sum(), cv)[0]
    force = state_fes_force(bias, cv.detach())
    torch.testing.assert_close(force, -grad / 10.0)
