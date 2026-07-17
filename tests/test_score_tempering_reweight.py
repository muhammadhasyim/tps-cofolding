"""Unit tests for score-tempering path weights and FES reweighting."""

from __future__ import annotations

import math

import numpy as np
import torch

from tps_cofolding.backends.boltz.edm_sampler import girsanov_log_increment_edm
from tps_cofolding.evaluation.tps.kernel import TPSPath, cumulative_log_path_weight
from tps_cofolding.evaluation.tps.loop import _splice_path
from tps_cofolding.evaluation.tps.oneopes_checkpoint import (
    pack_run_state_payload,
    unpack_run_state_payload,
)
from tps_cofolding.evaluation.tps.oneopes_fes import (
    ReplicaCVSample,
    compute_samples_reweight_fes_2d,
    has_score_tempering_metadata,
    reweight_log_weights_for_samples,
)
from tps_cofolding.evaluation.tps.replica_config import (
    ReplicaConfig,
    ReplicaExchangeConfig,
    validate_score_tempering_config,
)
from tps_cofolding.evaluation.tps.replica_exchange import OneOPESProgress, OneOPESRunState, ReplicaState


def test_girsanov_increment_zero_when_delta_mu_zero() -> None:
    noise = torch.randn(1, 4, 3)
    delta_mu = torch.zeros_like(noise)
    log_w = girsanov_log_increment_edm(noise, delta_mu, 0.25)
    assert math.isclose(float(log_w.reshape(-1)[0].item()), 0.0, abs_tol=1e-12)


def test_girsanov_identity_noise_term() -> None:
    sigma = 0.4
    z = torch.randn(1, 2, 3)
    noise_draw = sigma * z
    delta_mu = 0.1 * torch.ones_like(noise_draw)
    log_w = float(girsanov_log_increment_edm(noise_draw, delta_mu, sigma).item())
    expected = -(float((z * delta_mu).sum()) / sigma + float((delta_mu * delta_mu).sum()) / (2.0 * sigma * sigma))
    assert math.isclose(log_w, expected, rel_tol=1e-6, abs_tol=1e-6)


def test_toy_gaussian_reweight_recovers_base_mean() -> None:
    rng = np.random.default_rng(0)
    n = 8000
    mu_base = 1.0
    x = rng.normal(loc=2.0, scale=1.0, size=n)
    log_w = (mu_base - 2.0) * x
    w = np.exp(log_w - log_w.max())
    w /= w.sum()
    est = float(np.sum(w * x))
    assert abs(est - mu_base) < 0.1


def test_splice_path_accumulates_step_logw() -> None:
    device = torch.device("cpu")
    prefix = TPSPath(
        trajectory=torch.zeros(4, 1, 2, 3),
        sigmas=torch.linspace(1.0, 0.1, 4),
        step_logw=torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64),
    )
    suffix = TPSPath(
        trajectory=torch.ones(3, 1, 2, 3),
        sigmas=torch.linspace(0.5, 0.0, 3),
        step_logw=torch.tensor([1.0, 2.0], dtype=torch.float64),
    )
    merged = _splice_path(prefix, suffix, shoot_index=2)
    assert merged.step_logw is not None
    assert torch.allclose(
        merged.step_logw,
        torch.tensor([0.1, 0.2, 1.0, 2.0], dtype=torch.float64),
    )
    assert math.isclose(merged.log_path_weight, 3.3, rel_tol=1e-12)


def test_checkpoint_roundtrip_step_logw() -> None:
    traj = torch.randn(3, 1, 2, 3)
    sigmas = torch.tensor([1.0, 0.5, 0.0])
    step_logw = torch.tensor([0.5, -0.1], dtype=torch.float64)
    path = TPSPath(trajectory=traj, sigmas=sigmas, step_logw=step_logw)
    rep = ReplicaState(
        config=ReplicaConfig(kbt=2.5, score_scale=0.8),
        path=path,
    )
    state = OneOPESRunState(
        replicas=[rep],
        completed_round=1,
        exchange_round=0,
        replica0_terminals=[traj[-1]],
        replica0_samples=[],
        all_replica_samples=[],
        progress=OneOPESProgress(0, 0, 0, 0, []),
    )
    payload = pack_run_state_payload(state)
    restored, _ = unpack_run_state_payload(payload)
    assert restored.replicas[0].path.step_logw is not None
    assert torch.allclose(restored.replicas[0].path.step_logw, step_logw)
    assert math.isclose(
        cumulative_log_path_weight(restored.replicas[0].path.step_logw),
        0.4,
        rel_tol=1e-12,
    )


def test_score_tempering_fes_reweight_mode() -> None:
    rows = [
        ReplicaCVSample(
            replica_idx=0,
            mc_step=1,
            cv=(0.1, 0.2),
            explore_bias_kbt=0.5,
            log_path_weight=0.2,
        ),
        ReplicaCVSample(
            replica_idx=1,
            mc_step=2,
            cv=(0.3, 0.4),
            explore_bias_kbt=0.6,
            log_path_weight=-0.1,
        ),
    ]
    assert has_score_tempering_metadata(rows)
    log_w = reweight_log_weights_for_samples(rows, kbt0=2.5)
    assert np.allclose(log_w, np.array([0.7, 0.5]))
    _, _, _, meta = compute_samples_reweight_fes_2d(
        rows,
        kbt0=2.5,
        n_bins=8,
        sigma=0.5,
        burnin_fraction=0.0,
    )
    assert meta["reweight_mode"] == "score_tempering"
    assert meta["ess"] > 0.0


def test_validate_score_tempering_config() -> None:
    cfg = ReplicaExchangeConfig.from_dict(
        {
            "mode": "score_tempering",
            "exchange_interval": 0,
            "configs": [
                {"kbt": 2.5, "score_scale": 1.0},
                {"kbt": 2.5, "score_scale": 0.9},
            ],
        },
    )
    validate_score_tempering_config(cfg)
