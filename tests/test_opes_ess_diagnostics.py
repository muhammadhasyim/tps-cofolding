"""Regression tests for OPES ESS diagnostics and probe-box correctness.


# Confirm .cursorrules / TDD are active for this scientific fix.
"""

from __future__ import annotations


import numpy as np
import pytest
import torch

from tps_cofolding.evaluation.tps.oneopes_cv_dump import (
    compute_all_replicas_cv_dump,
    compute_replica0_cv_dump,
    ess_diagnostics_from_log_weights,
    grid_coverage_fraction,
    stable_weights_from_logw,
    warn_if_grid_coverage_low,
)
from tps_cofolding.evaluation.tps.oneopes_fes import ReplicaCVSample
from tps_cofolding.evaluation.tps.prior_explore_metrics import (
    bias_v_contrast_kbt,
    resolve_probe_n_bins,
)
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.bias.opes_postprocess.fes_reweight import (
    effective_sample_size_np,
)
from tps_cofolding.physics.bias.reweighting import _opes_on_the_fly_weights


def test_ess_over_n_matches_one_over_one_plus_cv2() -> None:
    """ESS/N = 1 / (1 + CV^2(w)) for positive weights."""
    rng = np.random.default_rng(0)
    logw = rng.normal(loc=0.0, scale=1.0, size=5000)
    diag = ess_diagnostics_from_log_weights(logw)
    w = stable_weights_from_logw(logw)
    mean = float(np.mean(w))
    cv2 = float(np.var(w) / (mean * mean))
    expected = 1.0 / (1.0 + cv2)
    assert diag["ess_over_n"] == pytest.approx(expected, rel=1e-6, abs=1e-8)


def test_stable_weights_invariant_to_logw_shift() -> None:
    """Adding a huge constant to log-weights must leave ESS unchanged."""
    logw = np.array([0.0, 1.0, 2.5, -0.5, 10.0], dtype=np.float64)
    ess0 = effective_sample_size_np(stable_weights_from_logw(logw))
    ess1 = effective_sample_size_np(stable_weights_from_logw(logw + 1000.0))
    ess2 = effective_sample_size_np(_opes_on_the_fly_weights(logw + 1000.0))
    assert ess0 == pytest.approx(ess1, rel=1e-12)
    assert ess0 == pytest.approx(ess2, rel=1e-12)


def test_pooled_dump_uses_path_weights_for_ess() -> None:
    """All-replica dump ESS must use explore_bias_kbt + log_path_weight."""
    rows = [
        ReplicaCVSample(
            replica_idx=0,
            mc_step=i,
            cv=(0.1 * i, 0.0),
            explore_bias_kbt=0.0,
            log_path_weight=0.0,
            replica_score_scale=1.0,
            tempering_mode="score_tempering",
        )
        for i in range(20)
    ] + [
        ReplicaCVSample(
            replica_idx=1,
            mc_step=i,
            cv=(0.1 * i, 1.0),
            explore_bias_kbt=0.0,
            # Huge path weight on one tempered sample → ESS collapses if used.
            log_path_weight=20.0 if i == 0 else -20.0,
            replica_score_scale=0.8,
            tempering_mode="score_tempering",
        )
        for i in range(20)
    ]
    out = compute_all_replicas_cv_dump(
        rows,
        dump_cvs=["phi", "psi"],
        stored_cv_names=["phi", "psi"],
        sigma=[0.2, 0.2],
        burnin_fraction=0.0,
        tempering_mode="score_tempering",
    )
    # Without path weights ESS would be ~40 (uniform bias). With path weights
    # one sample dominates → ESS near 1.
    assert out["effective_sample_size"] < 5.0
    assert "per_replica_ess" in out
    assert "0" in out["per_replica_ess"]
    assert "1" in out["per_replica_ess"]
    assert out["samples"][0]["log_path_weight"] is not None
    assert out["std_bias_kbt"] >= 0.0
    assert out["max_weight_ratio"] >= 1.0


def test_compute_replica0_dump_ess_logsumexp_stable() -> None:
    samples = [
        ReplicaCVSample(
            replica_idx=0,
            mc_step=i,
            cv=(float(i) * 0.05, 0.1),
            explore_bias_kbt=500.0 + 0.1 * i,
        )
        for i in range(30)
    ]
    out = compute_replica0_cv_dump(
        samples,
        dump_cvs=["phi", "psi"],
        stored_cv_names=["phi", "psi"],
        sigma=[0.2, 0.2],
        burnin_fraction=0.0,
    )
    assert np.isfinite(out["effective_sample_size"])
    assert out["effective_sample_size"] > 1.0


def test_narrow_kernel_contrast_ignores_mismatched_yaml_grid() -> None:
    """Probe must see deposited kernels even when dump_grid is empty of data."""
    bias = TorchOPESBias(
        ndim=2,
        kbt=2.4943398,
        barrier=30.0,
        biasfactor=10.0,
        explore=True,
        fixed_sigma=torch.tensor([0.05, 0.05]),
        pace=1,
        device="cpu",
        dtype=torch.float64,
    )
    # Kernels live near ~2.0 nm; YAML dump box is [0, 1.5] (matches kinase bug).
    for step, x in enumerate((2.0, 2.05, 2.1), start=1):
        bias.update(torch.tensor([x, x], dtype=torch.float64), mc_step=step)
    _, _, contrast = bias_v_contrast_kbt(
        bias,
        n_bins=12,
        grid_min=[0.0, 0.0],
        grid_max=[1.5, 1.5],
    )
    assert np.isfinite(contrast)
    assert contrast > 1.0


def test_resolve_probe_n_bins_respects_sigma_half() -> None:
    n = resolve_probe_n_bins(
        grid_min=np.array([0.0, 0.0]),
        grid_max=np.array([2.0, 2.0]),
        sigma=np.array([0.02, 0.02]),
        n_bins_request=24,
    )
    # spacing = 2.0 / (n-1) <= 0.01 → n-1 >= 200 → n >= 201
    assert n >= 201


def test_grid_coverage_guard_fires_for_out_of_box_samples() -> None:
    cvs = np.array([[2.0, 2.0], [2.1, 2.2], [0.5, 0.5]], dtype=np.float64)
    frac = grid_coverage_fraction(
        cvs,
        grid_min=(0.0, 0.0),
        grid_max=(1.5, 1.5),
    )
    assert frac == pytest.approx(1.0 / 3.0)
    msg = warn_if_grid_coverage_low(
        frac,
        observed_min=(2.0, 2.0),
        observed_max=(2.1, 2.2),
        grid_min=(0.0, 0.0),
        grid_max=(1.5, 1.5),
        threshold=0.9,
    )
    assert msg is not None
    assert "grid coverage" in msg.lower()
    assert "2.0" in msg


def test_update_until_freezes_deposits() -> None:
    bias = TorchOPESBias(
        ndim=1,
        kbt=1.0,
        barrier=5.0,
        biasfactor=5.0,
        explore=True,
        fixed_sigma=torch.tensor([0.05]),
        pace=1,
        update_until=4,
        compression_threshold=0.0,
        device="cpu",
        dtype=torch.float64,
    )
    # Distant CVs so compression cannot merge deposits.
    for step, x in enumerate((0.0, 1.0, 2.0, 3.0, 4.0, 5.0), start=1):
        bias.update(torch.tensor([x], dtype=torch.float64), mc_step=step)
    # First step skipped; deposits at 2,3,4 then freeze at 5+.
    assert int(bias.n_kernels) == 3
    n_before = int(bias.n_kernels)
    bias.update(torch.tensor([10.0], dtype=torch.float64), mc_step=20)
    assert int(bias.n_kernels) == n_before
