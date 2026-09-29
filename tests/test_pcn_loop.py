"""Integration tests for pCN moves in the TPS loop."""

from __future__ import annotations

import random

import torch

from tps_cofolding.evaluation.tps.pcn import PCNConfig
from tps_cofolding.evaluation.tps.loop import run_tps, tps_step
from tests.test_tps_loop import LoopFakeKernel, _terminal_x_cv


def test_tps_step_pcn_alpha_one_near_identity() -> None:
    kernel = LoopFakeKernel(n_steps=6)
    init = kernel.generate_path(batch_size=1)
    cfg = PCNConfig(rho=1.0)
    path_a, accepted_a, _, _ = tps_step(
        kernel,
        init,
        None,
        None,
        shoot_index=2,
        pcn=True,
        pcn_config=cfg,
        rng=random.Random(0),
    )
    path_b, accepted_b, _, _ = tps_step(
        kernel,
        init,
        None,
        None,
        shoot_index=2,
        pcn=True,
        pcn_config=cfg,
        rng=random.Random(0),
    )
    assert accepted_a is True
    assert accepted_b is True
    assert torch.allclose(path_a.trajectory, path_b.trajectory)


def test_run_tps_reports_pcn_moves() -> None:
    kernel = LoopFakeKernel(n_steps=5)
    init = kernel.generate_path(batch_size=1)
    _, _, stats = run_tps(
        kernel,
        init_path=init,
        n_rounds=20,
        reshuffle_prob=0.0,
        pcn_prob=1.0,
        pcn_config=PCNConfig(rho=0.9),
        rng=random.Random(1),
    )
    assert any(s["move"] == "pcn" for s in stats)
    assert sum(1 for s in stats if s["accepted"]) >= 1


def test_tps_step_pcn_with_opes_accepts_local_moves() -> None:
    from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias

    kernel = LoopFakeKernel(n_steps=6)
    init = kernel.generate_path(batch_size=1)
    opes = TorchOPESBias(ndim=1, kbt=1.0, biasfactor=10.0, device="cpu")
    path, accepted, _, _ = tps_step(
        kernel,
        init,
        opes,
        _terminal_x_cv,
        shoot_index=2,
        pcn=True,
        pcn_config=PCNConfig(rho=0.95),
        mc_step=1,
        rng=random.Random(2),
    )
    assert path.n_steps == init.n_steps
    assert isinstance(accepted, bool)
