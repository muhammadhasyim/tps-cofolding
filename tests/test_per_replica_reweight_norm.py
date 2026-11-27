"""Per-replica log-weight normalization and r0 ESS reporting."""

from __future__ import annotations

import math

import numpy as np

from tps_cofolding.tps.samples import ReplicaCVSample
from tps_cofolding.reweighting.snis import reweight_log_weights_for_samples, reweight_ess_summary


def _rows() -> list[ReplicaCVSample]:
    return [
        ReplicaCVSample(
            replica_idx=0,
            mc_step=1,
            cv=(0.1,),
            explore_bias_kbt=0.0,
            log_path_weight=0.0,
            replica_score_scale=1.0,
            tempering_mode="score_tempering",
        ),
        ReplicaCVSample(
            replica_idx=0,
            mc_step=2,
            cv=(0.2,),
            explore_bias_kbt=1.0,
            log_path_weight=0.0,
            replica_score_scale=1.0,
            tempering_mode="score_tempering",
        ),
        ReplicaCVSample(
            replica_idx=1,
            mc_step=1,
            cv=(0.3,),
            explore_bias_kbt=10.0,
            log_path_weight=0.0,
            replica_score_scale=0.8,
            tempering_mode="score_tempering",
        ),
        ReplicaCVSample(
            replica_idx=1,
            mc_step=2,
            cv=(0.4,),
            explore_bias_kbt=11.0,
            log_path_weight=0.0,
            replica_score_scale=0.8,
            tempering_mode="score_tempering",
        ),
    ]


def test_raw_combined_weights_without_normalization() -> None:
    log_w = reweight_log_weights_for_samples(
        _rows(),
        kbt0=2.5,
        normalize_per_replica=False,
    )
    assert math.isclose(float(log_w[0]), 0.0)
    assert math.isclose(float(log_w[2]), 10.0)


def test_per_replica_normalization_equalizes_replica_mass() -> None:
    log_w = reweight_log_weights_for_samples(
        _rows(),
        kbt0=2.5,
        normalize_per_replica=True,
    )
    # Each replica's weights sum to 1 after exp(log_w - max) style check via logsumexp.
    r0 = log_w[:2]
    r1 = log_w[2:]
    mass0 = float(np.exp(r0 - np.max(np.concatenate([r0, r1]))).sum())
    # Better: logsumexp per replica should be identical (both ~0 after offset).
    lse0 = float(np.logaddexp.reduce(r0))
    lse1 = float(np.logaddexp.reduce(r1))
    assert abs(lse0 - lse1) < 1e-9
    assert mass0 > 0.0


def test_reweight_ess_summary_reports_r0_and_pooled() -> None:
    summary = reweight_ess_summary(_rows(), kbt0=2.5, normalize_per_replica=True)
    assert "ess_over_n_pooled" in summary
    assert "ess_over_n_replica0" in summary
    assert summary["n_pooled"] == 4
    assert summary["n_replica0"] == 2
    # Naive concat without norm is worse or equal; with huge bias offset, r0-only is healthier.
    assert summary["ess_over_n_replica0"] > summary["ess_over_n_pooled_raw"]
