"""FKC steer-bias resolution across TPS-OPES wrappers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tps_cofolding.evaluation.tps.fkc_steer import (
    require_evaluate_with_grad,
    resolve_steer_bias,
    steer_target_ndim,
)
from tps_cofolding.evaluation.tps.opes_steer import make_opes_steer_guide_fn
from tps_cofolding.evaluation.tps.replica_exchange import ScaledExploreBias
from tps_cofolding.physics.bias.composite_kernel_expanded import CompositeOpesBias
from tps_cofolding.physics.bias.opes_expanded_score_pt import TorchOPESExpandedScorePT
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias

from tests.test_opes_steer_tube import _geom_cv, _opes_with_kernels, _xyz_mean_cv


def _plain_kernel(*, ndim: int = 2) -> TorchOPESBias:
    return TorchOPESBias(
        ndim=ndim,
        kbt=2.5,
        barrier=50.0,
        biasfactor=10.0,
        pace=1,
        explore=True,
        fixed_sigma=[0.05] * ndim,
        device="cpu",
    )


def _composite(*, ndim: int = 2) -> CompositeOpesBias:
    return CompositeOpesBias(
        kernel=_plain_kernel(ndim=ndim),
        multithermal=None,
        cv_names=("a", "b")[:ndim],
        score_scale=0.7,
        noise_scale=1.0,
    )


def _expanded() -> TorchOPESExpandedScorePT:
    return TorchOPESExpandedScorePT(
        kbt=2.5,
        score_scales=(1.0, 0.9),
        noise_scales=(1.0, 1.0),
        pace=1,
        device="cpu",
    )


def test_resolve_steer_bias_plain_opes_is_self() -> None:
    kernel = _plain_kernel()
    steer, ndim, full = resolve_steer_bias(kernel)
    assert steer is kernel
    assert ndim == 2
    assert full is kernel


def test_resolve_steer_bias_composite_uses_kernel_only() -> None:
    composite = _composite()
    steer, ndim, full = resolve_steer_bias(composite)
    assert steer is composite.kernel
    assert ndim == 2
    assert full is composite


def test_resolve_steer_bias_scaled_explore_unwraps_inner_kernel() -> None:
    kernel = _plain_kernel()
    scaled = ScaledExploreBias(inner=kernel, bias_scale=0.5)
    steer, ndim, full = resolve_steer_bias(scaled)
    assert steer is kernel
    assert ndim == 2
    assert full is scaled


def test_resolve_steer_bias_scaled_composite_unwraps_to_kernel() -> None:
    composite = _composite()
    scaled = ScaledExploreBias(inner=composite, bias_scale=0.25)
    steer, ndim, full = resolve_steer_bias(scaled)
    assert steer is composite.kernel
    assert ndim == 2
    assert full is scaled


def test_resolve_steer_bias_expanded_score_pt_is_path_level_only() -> None:
    expanded = _expanded()
    steer, ndim, full = resolve_steer_bias(expanded)
    assert steer is None
    assert ndim is None
    assert full is expanded


def test_resolve_steer_bias_none() -> None:
    steer, ndim, full = resolve_steer_bias(None)
    assert steer is None
    assert ndim is None
    assert full is None


def test_require_evaluate_with_grad_rejects_missing_api() -> None:
    with pytest.raises(ValueError, match="evaluate_with_grad"):
        require_evaluate_with_grad(SimpleNamespace(kbt=1.0))


def test_require_evaluate_with_grad_accepts_kernel() -> None:
    require_evaluate_with_grad(_plain_kernel())


def test_steer_target_ndim_uses_resolved_kernel() -> None:
    assert steer_target_ndim(_composite(ndim=2)) == 2
    assert steer_target_ndim(_expanded()) is None


def test_composite_evaluate_with_grad_matches_kernel() -> None:
    kernel = _opes_with_kernels()
    composite = CompositeOpesBias(
        kernel=kernel,
        multithermal=None,
        cv_names=("x", "y", "z"),
        score_scale=1.0,
        noise_scale=1.0,
    )
    torch.manual_seed(0)
    coords = torch.randn(4, 3, dtype=torch.float64)
    v_c, g_c = composite.evaluate_with_grad(coords, _xyz_mean_cv)
    v_k, g_k = kernel.evaluate_with_grad(coords, _xyz_mean_cv)
    assert torch.allclose(v_c, v_k)
    assert torch.allclose(g_c, g_k)


def test_scaled_explore_evaluate_with_grad_delegates_to_inner() -> None:
    kernel = _opes_with_kernels()
    scaled = ScaledExploreBias(inner=kernel, bias_scale=0.4)
    torch.manual_seed(1)
    coords = torch.randn(4, 3, dtype=torch.float64)
    v_s, g_s = scaled.evaluate_with_grad(coords, _xyz_mean_cv)
    v_k, g_k = kernel.evaluate_with_grad(coords, _xyz_mean_cv)
    assert torch.allclose(v_s, v_k)
    assert torch.allclose(g_s, g_k)


def test_steer_guide_force_updates_after_each_deposit() -> None:
    """A long-lived guide_fn must reread the live bank after every deposit."""
    bias = _plain_kernel(ndim=2)
    sigmas = torch.linspace(1.0, 0.25, 4)
    guide = make_opes_steer_guide_fn(
        bias,
        _geom_cv,
        lambda_t=1.0,
        sigmas=sigmas,
        noise_scale=1.0,
    )
    assert guide is not None
    coords = torch.zeros(4, 3, dtype=torch.float64)
    coords[:, 0] = 0.4
    shift0 = guide(coords, 0)
    assert torch.allclose(shift0, torch.zeros_like(shift0))

    sigma = torch.full((2,), 0.4, dtype=torch.float64)
    # Off-center kernels so ∇V at the query CV is nonzero.
    bias._add_kernel(torch.tensor([0.0, 0.0], dtype=torch.float64), sigma, 2.0)
    shift1 = guide(coords, 0)
    assert not torch.allclose(shift1, shift0)
    assert torch.isfinite(shift1).all()

    bias._add_kernel(torch.tensor([1.2, 0.6], dtype=torch.float64), sigma, 2.0)
    shift2 = guide(coords, 0)
    assert not torch.allclose(shift2, shift1)
