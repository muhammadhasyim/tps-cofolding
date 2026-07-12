"""Smoke tests for batched OneOPES replica exchange."""

from __future__ import annotations

from unittest.mock import patch

import torch

from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig
from tps_cofolding.evaluation.tps.replica_exchange import run_oneopes_batched
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias

from tests.test_replica_exchange import MockBias
from tests.test_tps_loop import LoopFakeKernel, _terminal_x_cv
from tests.test_tps_walkers import MultiWalkerFakeKernel, _always_reactive


def test_run_oneopes_batched_delegates_to_run_oneopes_when_w1() -> None:
    kernel = LoopFakeKernel()
    configs = (ReplicaConfig(kbt=2.5), ReplicaConfig(kbt=2.5))
    with patch("tps_cofolding.evaluation.tps.replica_exchange.run_oneopes") as mock_run:
        mock_run.return_value.replicas = ()
        mock_run.return_value.replica0_terminals = []
        mock_run.return_value.stats = []
        mock_run.return_value.explore_bias = None
        run_oneopes_batched(
            kernel,
            _terminal_x_cv,
            configs,
            n_rounds=1,
            exchange_interval=1,
            n_walkers_per_replica=1,
            explore_bias=MockBias(),
        )
        mock_run.assert_called_once()


def test_run_oneopes_batched_smoke_two_walkers() -> None:
    torch.manual_seed(0)
    kernel = MultiWalkerFakeKernel()
    opes = TorchOPESBias(ndim=1, kbt=1.0, biasfactor=10.0, fixed_sigma=0.1, device="cpu")
    configs = (ReplicaConfig(kbt=2.5),)
    result = run_oneopes_batched(
        kernel,
        lambda x: (x[0] if x.dim() == 3 else x)[0, 0].reshape(()),
        configs,
        n_rounds=2,
        exchange_interval=10,
        n_walkers_per_replica=2,
        explore_bias=opes,
        reactivity_fn=_always_reactive,
        seed=0,
    )
    assert len(result.replicas) == 1
    assert result.replicas[0].path.trajectory.shape[1] == 2
