"""Tests for Boltz prior-exploration KPIs and shared CV-tempering deposits."""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from tps_cofolding.campaign.bias_stacks import validate_oneopes_cadence
from tps_cofolding.enhanced.opes.saturation import bias_v_contrast_kbt, warn_if_bias_saturated
from tps_cofolding.campaign.replicas import ReplicaConfig
from tps_cofolding.enhanced.opes.scaled_explore import ScaledExploreBias
from tps_cofolding.tps.round import advance_oneopes_round
from tps_cofolding.tps.runner import init_oneopes_state
from tps_cofolding.enhanced.opes.bias import TorchOPESBias

from tests.test_replica_exchange import MockBias
from tests.test_tps_loop import LoopFakeKernel, _terminal_x_cv


def test_warn_if_bias_saturated() -> None:
    assert warn_if_bias_saturated(0.5) is not None
    assert warn_if_bias_saturated(2.0) is None


def test_bias_v_contrast_finite() -> None:
    bias = TorchOPESBias(
        ndim=2,
        kbt=2.4943398,
        barrier=50.0,
        biasfactor=10.0,
        explore=True,
        fixed_sigma=torch.tensor([0.2, 0.2]),
        pace=1,
        device="cpu",
        dtype=torch.float64,
        cv_period=torch.tensor([2.0 * np.pi, 2.0 * np.pi]),
    )
    bias.update(torch.tensor([1.2, 0.2], dtype=torch.float64), mc_step=1)
    bias.update(torch.tensor([1.2, 0.2], dtype=torch.float64), mc_step=2)
    v_min, v_max, contrast = bias_v_contrast_kbt(bias, n_bins=12)
    assert np.isfinite(contrast)
    assert v_max >= v_min


def test_bias_v_contrast_uses_kernel_centers_not_phi_psi_box() -> None:
    """Funnel/Å CVs must not be probed on a hardcoded [-π, π] grid."""
    bias = TorchOPESBias(
        ndim=2,
        kbt=2.4943398,
        barrier=30.0,
        biasfactor=10.0,
        explore=True,
        fixed_sigma=torch.tensor([0.02, 0.02]),
        pace=1,
        device="cpu",
        dtype=torch.float64,
    )
    # Deposit near a typical bound funnel location (nm), far outside [-π, π].
    bias.update(torch.tensor([0.8, 0.15], dtype=torch.float64), mc_step=1)
    bias.update(torch.tensor([0.85, 0.18], dtype=torch.float64), mc_step=2)
    _, _, contrast_default = bias_v_contrast_kbt(bias, n_bins=12)
    _, _, contrast_explicit = bias_v_contrast_kbt(
        bias,
        n_bins=12,
        grid_min=[0.0, 0.0],
        grid_max=[2.5, 1.0],
    )
    assert np.isfinite(contrast_default)
    assert contrast_default > 1.0  # kernel-aware probe should see drive
    assert np.isfinite(contrast_explicit)
    assert contrast_explicit > 1.0


def test_cadence_fail_hard_on_inverted() -> None:
    with pytest.raises(ValueError, match="exchange_interval"):
        validate_oneopes_cadence(leading_pace=10, exchange_interval=10)


def test_shared_scaled_explore_uses_single_update_batch() -> None:
    kernel = LoopFakeKernel()
    shared = MockBias(scale=0.1)
    state = init_oneopes_state(
        kernel,
        _terminal_x_cv,
        (
            ReplicaConfig(kbt=1.0, bias_scale=1.0),
            ReplicaConfig(kbt=1.0, bias_scale=2.0),
            ReplicaConfig(kbt=1.0, bias_scale=3.0),
            ReplicaConfig(kbt=1.0, bias_scale=4.0),
        ),
        explore_biases=(
            ScaledExploreBias(shared, bias_scale=1.0),
            ScaledExploreBias(shared, bias_scale=2.0),
            ScaledExploreBias(shared, bias_scale=3.0),
            ScaledExploreBias(shared, bias_scale=4.0),
        ),
    )
    for step in (1, 2, 3):
        advance_oneopes_round(
            state,
            mc_step=step,
            kernel=kernel,
            cv_fn=_terminal_x_cv,
            exchange_interval=1,
            rng=random.Random(step),
            collect_replica0_interval=1,
        )
    assert len(shared.batch_updates or []) == 3
    for cvs, _mc in shared.batch_updates or []:
        assert cvs.shape[0] == 4
