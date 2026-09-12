"""Regression tests for OneOPES parity fixes (cadence, FES, batched exchange)."""

from __future__ import annotations


import numpy as np
import pytest
import torch

from tps_cofolding.evaluation.tps.oneopes_cadence import (
    expected_exchange_interval,
    expected_multithermal_pace,
    validate_oneopes_cadence,
)
from tps_cofolding.evaluation.tps.oneopes_fes import (
    Replica0Sample,
    compute_replica0_reweight_fes,
)
from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig
from tps_cofolding.evaluation.tps.replica_exchange import run_oneopes
from tps_cofolding.evaluation.tps.studies.oneopes import load_campaign_yaml
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.bias.opes_postprocess.fes_reweight import (
    delta_f_between_basins_1d,
    fes_reweight_block_average,
    fes_reweight_grid_cpu,
    fes_reweight_running_stride,
)
from tps_cofolding.physics.bias.opes_postprocess.fes_state import (
    fes_scale_factor_from_state,
    fes_state_grid_cpu,
    prob_grid_from_state_cpu,
    zed_denominator_from_state,
)

from tests.conftest import require_repo_path
from tests.test_replica_exchange import MockBias
from tests.test_tps_loop import LoopFakeKernel, _always_reactive, _terminal_x_cv


def test_cadence_paper_mapping() -> None:
    assert expected_exchange_interval(5000) == 500
    assert expected_multithermal_pace(5000) == 50
    validate_oneopes_cadence(
        leading_pace=5000,
        exchange_interval=500,
        multithermal_pace=50,
    )


def test_cadence_rejects_inverted_exchange() -> None:
    with pytest.raises(ValueError, match="exchange_interval"):
        validate_oneopes_cadence(leading_pace=5000, exchange_interval=5000)


def test_alanine_campaign_boltz_tps_cadence() -> None:
    campaign = load_campaign_yaml(require_repo_path("data/campaigns/studies/oneopes_alanine.yaml"))
    assert campaign["bias"]["cvs"] == ["phi", "psi"]
    assert campaign["bias"]["pace"] == 1
    assert campaign["bias"]["params"]["biasfactor"] == pytest.approx(10.0)
    # pace=1 → paper-relative exchange_interval = pace//10 = 1
    assert campaign["replicas"]["exchange_interval"] == 1
    validate_oneopes_cadence(
        leading_pace=campaign["bias"]["pace"],
        exchange_interval=campaign["replicas"]["exchange_interval"],
    )


def test_alanine_cv_tempering_boltz_tps_cadence() -> None:
    campaign = load_campaign_yaml(
        require_repo_path("data/campaigns/studies/oneopes_alanine_cv_tempering.yaml"),
    )
    assert campaign["bias"]["cvs"] == ["phi", "psi"]
    assert campaign["bias"]["pace"] == 10
    assert campaign["bias"]["params"]["biasfactor"] == pytest.approx(10.0)
    assert campaign["replicas"]["exchange_interval"] == 1
    assert float(campaign["study"]["reshuffle_prob"]) == pytest.approx(0.2)
    assert campaign["study"]["fes"]["cv_names"] == ["phi", "psi"]
    validate_oneopes_cadence(
        leading_pace=campaign["bias"]["pace"],
        exchange_interval=campaign["replicas"]["exchange_interval"],
    )


def test_alanine_multicv_campaign_has_aux_cvs() -> None:
    campaign = load_campaign_yaml(
        require_repo_path("data/campaigns/studies/oneopes_alanine_multicv.yaml"),
    )
    params = campaign["bias"]["params"]
    assert params["aux_cvs"] == ["d1", "d2", "d3"]


def test_replica0_sample_collection_and_fes() -> None:
    kernel = LoopFakeKernel()
    configs = (ReplicaConfig(kbt=2.5), ReplicaConfig(kbt=2.5))
    explore = MockBias(scale=0.2)
    result = run_oneopes(
        kernel,
        _terminal_x_cv,
        configs,
        n_rounds=6,
        exchange_interval=2,
        explore_bias=explore,
        reactivity_fn=_always_reactive,
        seed=1,
        collect_replica0_interval=1,
    )
    assert len(result.replica0_samples) == 6
    assert len(result.all_replica_samples) == 12
    assert {s.replica_idx for s in result.all_replica_samples} == {0, 1}
    samples = [
        Replica0Sample(mc_step=i, cv=(float(i) * 0.1,), explore_bias_kbt=0.5 + 0.01 * i)
        for i in range(100)
    ]
    fes = compute_replica0_reweight_fes(
        samples,
        cv_index=0,
        kbt=2.5,
        sigma=0.2,
        grid_min=-1.0,
        grid_max=1.0,
        n_bins=20,
        burnin_fraction=0.1,
        delta_f_at=0.0,
        n_blocks=5,
    )
    assert fes["n_samples"] == 90
    assert fes["effective_sample_size"] > 0
    assert "delta_f_kj_mol" in fes
    assert "fes_block_avg_kj_mol" in fes


def test_fes_reweight_cpu_matches_torch_grid() -> None:
    rng = np.random.default_rng(0)
    samples = rng.normal(size=(80, 1))
    bias = rng.normal(size=80)
    grid = np.linspace(-2.0, 2.0, 25)
    sigma = np.array([0.2])
    cpu = fes_reweight_grid_cpu(grid.reshape(-1, 1), samples, bias, sigma, 2.5)
    grid_t = torch.as_tensor(grid.reshape(-1, 1), dtype=torch.float64)
    from tps_cofolding.physics.bias.opes_postprocess.fes_reweight import fes_reweight_grid

    gpu = fes_reweight_grid(
        grid_t,
        torch.as_tensor(samples, dtype=torch.float64),
        torch.as_tensor(bias, dtype=torch.float64),
        torch.as_tensor(sigma, dtype=torch.float64),
        2.5,
    ).detach().cpu().numpy()
    np.testing.assert_allclose(cpu, gpu, rtol=1e-6, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fes_reweight_block_average_stays_on_cuda() -> None:
    device = torch.device("cuda")
    rng = np.random.default_rng(2)
    n = 80
    samples = torch.as_tensor(rng.normal(size=(n, 1)), dtype=torch.float64, device=device)
    bias = torch.as_tensor(rng.normal(size=n), dtype=torch.float64, device=device)
    grid = torch.linspace(-2.0, 2.0, 16, dtype=torch.float64, device=device).reshape(-1, 1)
    sigma = torch.tensor([0.2], dtype=torch.float64, device=device)
    fes, err, size, ess = fes_reweight_block_average(
        grid, samples, bias, sigma, 2.5, n_blocks=4,
    )
    assert fes.device.type == "cuda"
    assert err.device.type == "cuda"
    assert size > 0
    assert ess > 0


def test_fes_reweight_block_and_stride() -> None:
    rng = np.random.default_rng(1)
    n = 200
    samples = torch.as_tensor(rng.normal(size=(n, 1)), dtype=torch.float64)
    bias = torch.as_tensor(rng.normal(size=n), dtype=torch.float64)
    grid = torch.linspace(-2.0, 2.0, 30).reshape(-1, 1)
    sigma = torch.tensor([0.2], dtype=torch.float64)
    fes, err, size, ess = fes_reweight_block_average(
        grid, samples, bias, sigma, 2.5, n_blocks=5,
    )
    assert fes.shape == (30,)
    assert err.shape == (30,)
    assert size > 0
    assert ess > 0
    running = fes_reweight_running_stride(
        grid, samples, bias, sigma, 2.5, stride=50,
    )
    assert len(running) >= 2


def test_delta_f_between_basins_sign() -> None:
    grid = np.linspace(-1.0, 1.0, 5)
    fes = np.array([0.0, 0.0, 5.0, 0.0, 0.0])
    delta = delta_f_between_basins_1d(grid, fes, split_at=0.0, kbt=1.0)
    assert delta == pytest.approx(0.0, abs=1e-3)


def test_fes_state_explore_scale_and_zed_denominator() -> None:
    state = {
        "ndim": 1,
        "explore": True,
        "biasfactor": 10.0,
        "zed": 2.0,
        "kde_norm": 5.0,
        "counter": 5.0,
        "epsilon": 1e-10,
        "kernel_cutoff": 6.0,
        "kernels": [
            {"center": [0.0], "sigma": [0.2], "height": 1.0},
        ],
    }
    assert fes_scale_factor_from_state(state) == pytest.approx(10.0)
    assert zed_denominator_from_state(state) == pytest.approx(10.0)
    grid = np.array([[0.0], [0.5]], dtype=np.float64)
    prob = prob_grid_from_state_cpu(state, grid)
    fes = fes_state_grid_cpu(state, grid, mintozero=True)
    assert np.all(np.isfinite(prob))
    assert float(fes.min()) == pytest.approx(0.0, abs=1e-6)


def test_configured_sigma_preferred_over_last_kernel() -> None:
    bias = TorchOPESBias(
        ndim=2,
        kbt=1.0,
        biasfactor=10.0,
        fixed_sigma=torch.tensor([0.2, 0.2]),
        pace=1,
        device="cpu",
    )
    bias.update(torch.tensor([0.0, 0.0]), 1)
    bias.update(torch.tensor([1.0, 1.0]), 2)
    last = bias._active_sigmas()[-1].detach().cpu().numpy()  # noqa: SLF001
    configured = bias.fixed_sigma.detach().cpu().numpy()
    assert not np.allclose(last, configured)
    assert configured.tolist() == pytest.approx([0.2, 0.2])


def test_explore_fixed_sigma_sqrt_gamma() -> None:
    """Explore fixed SIGMA is scaled by sqrt(gamma) per PLUMED OPESmetad.cpp:429-431."""
    import math

    kbt = 2.4943398
    barrier = 50.0
    gamma = barrier / kbt
    bias = TorchOPESBias(
        ndim=1,
        kbt=kbt,
        barrier=barrier,
        fixed_sigma=0.2,
        explore=True,
        pace=5000,
        device="cpu",
    )
    expected_sigma = 0.2 * math.sqrt(gamma)
    assert float(bias.sigma_0[0]) == pytest.approx(expected_sigma, rel=1e-6)


def test_shared_explore_rejected_for_torch_oneopes() -> None:
    """multiple_walkers mode shares explore bias and is invalid for torch OneOPES."""
    campaign = {
        "name": "test_oneopes_mw",
        "system": {"benchmark": "alanine", "boltz_yaml": "data/boltz_yamls/alanine/alanine_dipeptide.yaml"},
        "bias": {
            "engine": "torch",
            "method": "opes_explore",
            "kbt": 2.4943398,
            "pace": 5000,
            "cvs": ["psi"],
            "params": {"barrier": 50.0, "sigma": 0.2, "oneopes_mode": "multiple_walkers"},
        },
        "replicas": {
            "exchange_interval": 500,
            "configs": [{"kbt": 2.4943398}, {"kbt": 2.4943398}],
        },
    }
    from tps_cofolding.evaluation.tps.studies.oneopes import run_oneopes_study

    with pytest.raises(ValueError, match="multiple_walkers"):
        run_oneopes_study(campaign)


def test_run_oneopes_exchange_acceptance_rate_sanity() -> None:
    """Mock exchange should accept sometimes with distinct per-replica biases."""
    kernel = LoopFakeKernel()
    configs = tuple(ReplicaConfig(kbt=2.5) for _ in range(4))
    explores = [MockBias(scale=float(i + 1) * 0.3) for i in range(4)]
    result = run_oneopes(
        kernel,
        _terminal_x_cv,
        configs,
        n_rounds=20,
        exchange_interval=2,
        explore_biases=explores,
        reactivity_fn=_always_reactive,
        seed=42,
        collect_replica0_interval=1,
    )
    n_ex = sum(1 for s in result.stats if s.get("move") == "exchange")
    n_acc = sum(
        1 for s in result.stats if s.get("move") == "exchange" and s.get("accepted")
    )
    if n_ex > 0:
        assert n_acc / n_ex > 0.05
