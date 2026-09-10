"""Adaptive OPES sigma must have a ceiling so multi-walker r0 cannot blob."""

from __future__ import annotations

import torch

from tps_cofolding.physics.bias.factory import build_bias_from_config, resolve_bias_config_from_campaign
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias


def _bias() -> TorchOPESBias:
    return TorchOPESBias(
        ndim=2,
        kbt=2.4943398,
        barrier=250.0,
        biasfactor=50.0,
        explore=True,
        adaptive_sigma=True,
        sigma_min=[0.01, 0.01],
        sigma_max=[0.05, 0.05],
        recursive_merge=False,
        pace=1,
        num_walkers=10,
        device="cpu",
    )


def test_deposition_sigma_clamps_runaway_adaptive_variance() -> None:
    bias = _bias()
    bias.adaptive_counter = 20
    bias.counter = 11
    bias.av_cv[:] = 0.55
    bias.av_M2[:] = 1.0e12
    sigma = bias._deposition_sigma()
    assert float(sigma.max()) <= 0.05 + 1e-12
    assert float(sigma.min()) >= 0.01 - 1e-12


def test_merge_clamps_blob_sigma() -> None:
    bias = _bias()
    narrow = torch.tensor([0.04, 0.02], dtype=torch.float64)
    huge = torch.tensor([4.4e5, 1.3e5], dtype=torch.float64)
    bias._add_kernel(torch.tensor([0.55, 0.09], dtype=torch.float64), narrow, 2.5)
    bias._add_kernel(torch.tensor([0.56, 0.08], dtype=torch.float64), huge, 2.5)
    assert bias.n_kernels == 1
    assert float(bias.sigmas[0].max()) <= 0.05 + 1e-12


def test_ten_walker_first_deposit_scales_av_m2_once() -> None:
    """PLUMED scales each walker's av_M2 by biasfactor once, not 50**10.

    Cross-walker spacing is large; each walker only jiggles in time. σ must
    track the oscillation, not the ensemble diameter, and stay <= sigma_max.
    """
    bias = _bias()
    n_walkers = 10
    parked = torch.tensor(
        [[0.55 + 0.08 * i, 0.09] for i in range(n_walkers)],
        dtype=torch.float64,
    )
    step = 1
    bias.update_batch(parked, mc_step=step)
    step += 1
    while bias.n_kernels == 0:
        jiggle = 0.003 * ((-1.0) ** step)
        cvs = parked + torch.tensor([jiggle, 0.0], dtype=torch.float64)
        m2_before = bias.av_M2.detach().clone()
        bias.update_batch(cvs, mc_step=step)
        step += 1
        if step > 80:
            raise AssertionError("warmup never ended")
        if bias.n_kernels == 0:
            continue
        m2_after = bias.av_M2
        ratio = (m2_after / m2_before.clamp(min=1e-30)).max().item()
        assert ratio < float(bias.biasfactor) * 4.0
        assert float(bias.sigmas[: bias.n_kernels].max()) <= 0.05 + 1e-12
        assert bias.n_kernels > 1
        return


def test_factory_forwards_sigma_max() -> None:
    campaign = {
        "bias": {
            "engine": "torch",
            "method": "opes_explore",
            "kbt": 2.4943398,
            "pace": 1,
            "cvs": ["ligand_rmsd", "ligand_pocket_dist"],
            "params": {
                "barrier": 250.0,
                "biasfactor": 50.0,
                "sigma": "ADAPTIVE",
                "sigma_min": [0.01, 0.01],
                "sigma_max": [0.05, 0.05],
            },
        }
    }
    cfg = resolve_bias_config_from_campaign(campaign)
    bias = build_bias_from_config(cfg, device="cpu")
    assert isinstance(bias, TorchOPESBias)
    assert bias.sigma_max.tolist() == [0.05, 0.05]
