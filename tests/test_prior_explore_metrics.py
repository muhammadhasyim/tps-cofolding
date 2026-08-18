"""Tests for Boltz prior-exploration KPIs and shared CV-tempering deposits."""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from tps_cofolding.evaluation.tps.oneopes_cadence import validate_oneopes_cadence
from tps_cofolding.evaluation.tps.prior_explore_metrics import (
    bias_v_contrast_kbt,
    compute_prior_explore_kpis,
    occupancy_secondary_basin,
    phi_neg_rate,
    warn_if_bias_saturated,
)
from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig
from tps_cofolding.evaluation.tps.replica_exchange import (
    ScaledExploreBias,
    advance_oneopes_round,
    init_oneopes_state,
)
from tps_cofolding.evaluation.tps.studies.oneopes import load_campaign_yaml
from tps_cofolding.paths import repo_root
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias

from tests.conftest import require_repo_path
from tests.test_replica_exchange import MockBias
from tests.test_tps_loop import LoopFakeKernel, _always_reactive, _terminal_x_cv


def test_occupancy_secondary_basin_and_phi_neg() -> None:
    phi = np.array([1.4, 1.5, -1.0, 0.5])
    psi = np.array([-2.0, -1.8, 0.0, 0.2])
    assert occupancy_secondary_basin(phi, psi) == pytest.approx(0.5)
    assert phi_neg_rate(phi) == pytest.approx(0.25)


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


def test_compute_prior_explore_kpis_from_fake_state() -> None:
    st = {
        "completed_round": 100,
        "replica0_samples": [
            {"mc_step": 50, "cv": (1.4, -2.0), "explore_bias_kbt": 0.0},
            {"mc_step": 100, "cv": (1.1, 0.2), "explore_bias_kbt": 0.0},
        ],
        "event_stats": [
            {"move": "shoot"},
            {"move": "reshuffle"},
            {"move": "shoot"},
            {"move": "exchange"},
        ],
        "bias_graph": {},
    }
    iid_phi = np.array([1.4, 1.5, 1.1, -0.5])
    iid_psi = np.array([-2.0, -1.9, 0.2, 0.0])
    kpis = compute_prior_explore_kpis(st, iid_phi=iid_phi, iid_psi=iid_psi)
    assert kpis.n_replica0 == 2
    assert kpis.secondary_frac_replica0 == pytest.approx(0.5)
    assert kpis.reshuffle_frac_events == pytest.approx(1.0 / 3.0)


def test_cv_tempering_campaign_pace_and_exchange_aligned() -> None:
    campaign = load_campaign_yaml(
        require_repo_path("data/campaigns/studies/oneopes_alanine_cv_tempering.yaml"),
    )
    pace = int(campaign["bias"]["pace"])
    exchange = int(campaign["replicas"]["exchange_interval"])
    validate_oneopes_cadence(leading_pace=pace, exchange_interval=exchange)
    assert float(campaign["study"]["reshuffle_prob"]) == pytest.approx(0.2)
    assert pace == 10
    assert exchange == 1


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
            reactivity_fn=_always_reactive,
            rng=random.Random(step),
            collect_replica0_interval=1,
        )
    assert len(shared.batch_updates or []) == 3
    for cvs, _mc in shared.batch_updates or []:
        assert cvs.shape[0] == 4
