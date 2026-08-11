"""Unit tests for noise-tempering path weights and FES reweighting."""

from __future__ import annotations

import math

import numpy as np
import torch

from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore
from tps_cofolding.backends.boltz.edm_sampler import noise_tempering_log_increment
from tests.mock_boltz_diffusion import MockDiffusion
from tps_cofolding.evaluation.tps.kernel import TPSPath, cumulative_log_path_weight
from tps_cofolding.evaluation.tps.loop import _splice_path
from tps_cofolding.evaluation.tps.oneopes_checkpoint import (
    pack_run_state_payload,
    unpack_run_state_payload,
)
from tps_cofolding.evaluation.tps.oneopes_fes import (
    ReplicaCVSample,
    compute_samples_reweight_fes_2d,
    has_noise_tempering_metadata,
    reweight_log_weights_for_samples,
)
from tps_cofolding.evaluation.tps.replica_config import (
    ReplicaConfig,
    ReplicaExchangeConfig,
    validate_noise_tempering_config,
)
from tps_cofolding.evaluation.tps.replica_exchange import OneOPESProgress, OneOPESRunState, ReplicaState, init_oneopes_state


def test_noise_tempering_log_increment_identity_at_c_one() -> None:
    z = torch.randn(2, 4, 3)
    log_w = noise_tempering_log_increment(z, 1.0)
    assert torch.allclose(log_w, torch.zeros(2))


def test_noise_tempering_log_increment_formula() -> None:
    c = 1.1
    z = torch.randn(1, 3, 3)
    log_w = float(noise_tempering_log_increment(z, c).item())
    d = z.numel()
    z_sq = float((z * z).sum().item())
    expected = d * math.log(c) + 0.5 * (1.0 - c * c) * z_sq
    assert math.isclose(log_w, expected, rel_tol=1e-6, abs_tol=1e-6)


def test_toy_variance_tempered_reweight_recovers_base_moments() -> None:
    rng = np.random.default_rng(0)
    n = 12000
    c = 1.15
    x = rng.normal(loc=0.0, scale=c, size=n)
    log_w = np.log(1.0 / c) + 0.5 * (1.0 / (c * c) - 1.0) * (x * x)
    w = np.exp(log_w - log_w.max())
    w /= w.sum()
    est_mean = float(np.sum(w * x))
    est_var = float(np.sum(w * (x - est_mean) ** 2))
    assert abs(est_mean) < 0.05
    assert abs(est_var - 1.0) < 0.08


def test_splice_path_accumulates_step_logw() -> None:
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


def test_splice_path_fills_missing_suffix_step_logw() -> None:
    """Resume/shoot from a path that tracks step_logw onto a suffix that does not.

    Prefix may carry step_logw after checkpoint restore while a non-tempering
    kernel suffix omits it; fill zeros so the path remains well-formed.
    """
    prefix = TPSPath(
        trajectory=torch.zeros(4, 1, 2, 3),
        sigmas=torch.linspace(1.0, 0.1, 4),
        step_logw=torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64),
    )
    suffix = TPSPath(
        trajectory=torch.ones(3, 1, 2, 3),
        sigmas=torch.linspace(0.5, 0.0, 3),
        step_logw=None,
    )
    merged = _splice_path(prefix, suffix, shoot_index=2)
    assert merged.step_logw is not None
    assert torch.allclose(
        merged.step_logw,
        torch.tensor([0.1, 0.2, 0.0, 0.0], dtype=torch.float64),
    )
    assert math.isclose(merged.log_path_weight, 0.3, rel_tol=1e-12)


def test_checkpoint_roundtrip_step_logw() -> None:
    traj = torch.randn(3, 1, 2, 3)
    sigmas = torch.tensor([1.0, 0.5, 0.0])
    step_logw = torch.tensor([0.5, -0.1], dtype=torch.float64)
    path = TPSPath(trajectory=traj, sigmas=sigmas, step_logw=step_logw)
    rep = ReplicaState(
        config=ReplicaConfig(kbt=2.5, noise_scale=1.1),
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


def test_noise_tempering_log_increment_uses_real_atom_count() -> None:
    c = 1.1
    z = torch.randn(1, 6, 3)
    mask = torch.tensor([[1.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
    z_real = z * mask.unsqueeze(-1)
    n_real = int(mask.sum().item())
    log_w = float(noise_tempering_log_increment(z_real, c, n_real=n_real).item())
    z_sq = float((z_real * z_real).sum().item())
    d = 3.0 * n_real
    expected = d * math.log(c) + 0.5 * (1.0 - c * c) * z_sq
    wrong = z.numel() * math.log(c) + 0.5 * (1.0 - c * c) * z_sq
    assert math.isclose(log_w, expected, rel_tol=1e-6)
    assert not math.isclose(log_w, wrong, rel_tol=1e-3)


def test_noise_tempering_replay_matches_fresh_at_c_not_one() -> None:
    mock = MockDiffusion(device=torch.device("cpu"))
    atom_mask = torch.ones(1, 4, dtype=torch.float32)
    core = BoltzSamplerCore(mock, atom_mask, {}, multiplicity=1)
    core.build_schedule(3)
    x0 = core.sample_initial_noise()
    c = 1.05

    torch.manual_seed(42)
    x_fresh, base_eps, _, _, _, _, _ = core.single_forward_step_deterministic_identity(
        x0, 0, eps=None, noise_scale=c,
    )
    x_replay, _, _, _, _, _, _ = core.single_forward_step_deterministic_identity(
        x0, 0, eps=base_eps, noise_scale=c,
    )
    assert torch.allclose(x_fresh, x_replay, atol=1e-5)


def test_noise_tempering_fes_reweight_mode() -> None:
    rows = [
        ReplicaCVSample(
            replica_idx=0,
            mc_step=1,
            cv=(0.1, 0.2),
            explore_bias_kbt=0.5,
            log_path_weight=0.2,
            tempering_mode="noise_tempering_edm",
        ),
        ReplicaCVSample(
            replica_idx=1,
            mc_step=2,
            cv=(0.3, 0.4),
            explore_bias_kbt=0.6,
            log_path_weight=-0.1,
            tempering_mode="noise_tempering_edm",
        ),
    ]
    assert has_noise_tempering_metadata(rows)
    log_w = reweight_log_weights_for_samples(rows, kbt0=2.5)
    assert np.allclose(log_w, np.array([0.7, 0.5]))
    _, _, _, meta = compute_samples_reweight_fes_2d(
        rows,
        kbt0=2.5,
        n_bins=8,
        sigma=0.5,
        burnin_fraction=0.0,
    )
    assert meta["reweight_mode"] == "noise_tempering_edm"
    assert meta["ess"] > 0.0


def test_noise_scale_one_parity_and_zero_log_weight() -> None:
    mock = MockDiffusion(device=torch.device("cpu"))
    atom_mask = torch.ones(1, 4, dtype=torch.float32)
    core = BoltzSamplerCore(mock, atom_mask, {}, multiplicity=1)
    core.build_schedule(3)
    x0 = core.sample_initial_noise()

    torch.manual_seed(123)
    traj_base, _, _, _, meta_base = core.generate_segment(x0.clone(), 0, 3, noise_scale=1.0)
    torch.manual_seed(123)
    traj_tempered, _, _, _, meta_tempered = core.generate_segment(
        x0.clone(), 0, 3, noise_scale=1.0,
    )

    for frame_a, frame_b in zip(traj_base, traj_tempered, strict=True):
        assert torch.allclose(frame_a, frame_b)
    for meta in meta_base + meta_tempered:
        lw = meta["log_w_k"]
        val = float(lw.reshape(-1)[0].item()) if isinstance(lw, torch.Tensor) else float(lw)
        assert math.isclose(val, 0.0, abs_tol=1e-12)


def test_validate_noise_tempering_config() -> None:
    cfg = ReplicaExchangeConfig.from_dict(
        {
            "mode": "noise_tempering_edm",
            "exchange_interval": 0,
            "configs": [
                {"kbt": 2.5, "noise_scale": 1.0},
                {"kbt": 2.5, "noise_scale": 1.05},
            ],
        },
    )
    validate_noise_tempering_config(cfg)
    # Cross-c rescoring exists now, so exchange is allowed on a noise ladder
    # provided it keeps an untempered rung to build the FES from.
    with_exchange = ReplicaExchangeConfig.from_dict(
        {
            "mode": "noise_tempering_edm",
            "exchange_interval": 10,
            "configs": [
                {"kbt": 2.5, "noise_scale": 1.0},
                {"kbt": 2.5, "noise_scale": 1.05},
            ],
        },
    )
    validate_noise_tempering_config(with_exchange)
    no_base_rung = ReplicaExchangeConfig.from_dict(
        {
            "mode": "noise_tempering_edm",
            "exchange_interval": 10,
            "configs": [
                {"kbt": 2.5, "noise_scale": 1.02},
                {"kbt": 2.5, "noise_scale": 1.05},
            ],
        },
    )
    try:
        validate_noise_tempering_config(no_base_rung)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
    for bad_scale in (0.0, -0.1, float("nan")):
        invalid = ReplicaExchangeConfig.from_dict(
            {
                "mode": "noise_tempering_edm",
                "exchange_interval": 0,
                "configs": [
                    {"kbt": 2.5, "noise_scale": 1.0},
                    {"kbt": 2.5, "noise_scale": bad_scale},
                ],
            },
        )
        try:
            validate_noise_tempering_config(invalid)
            raise AssertionError(f"expected ValueError for noise_scale={bad_scale}")
        except ValueError as exc:
            assert "finite positive noise_scale" in str(exc)


def test_init_paths_use_per_replica_noise_scale() -> None:
    mock = MockDiffusion(device=torch.device("cpu"))
    atom_mask = torch.ones(1, 4, dtype=torch.float32)
    core = BoltzSamplerCore(mock, atom_mask, {}, multiplicity=1)
    from tps_cofolding.evaluation.tps.boltz_heun_kernel import BoltzHeunKernel

    kernel = BoltzHeunKernel(core, n_steps=3)
    configs = [
        ReplicaConfig(kbt=2.5, noise_scale=1.0),
        ReplicaConfig(kbt=2.5, noise_scale=1.05),
    ]
    state = init_oneopes_state(
        kernel,
        lambda x: torch.zeros(1),
        configs,
        noise_tempering=True,
    )
    assert len(state.replicas) == 2
    assert state.replicas[1].path.step_logw is not None
