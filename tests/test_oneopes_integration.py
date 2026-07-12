"""End-to-end OneOPES integration smoke test (torch OPES, Eq. 3 exchange)."""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig
from tps_cofolding.evaluation.tps.replica_exchange import (
    ReplicaState,
    _exchange_pair_starts,
    attempt_replica_swap,
)
from tps_cofolding.evaluation.tps.opes_fes_estimate import _marginals_from_2d_kbt
from tps_cofolding.evaluation.tps.loop import tps_step
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias

from tests.test_tps_loop import LoopFakeKernel, _terminal_x_cv


def _make_path(terminal_x: float) -> TPSPath:
    kernel = LoopFakeKernel(terminal_shift=terminal_x - 1.0)
    return kernel.generate_path(batch_size=1)


from tests.test_replica_exchange import MockBias


def test_oneopes_integration_distinct_biases_selective_exchanges() -> None:
    """Four replicas with distinct biases: Eq. 3 exchanges not all accepted."""
    rng = random.Random(5)
    replicas: list[ReplicaState] = []
    for i in range(4):
        path = _make_path(1.0 + 2.5 * i)
        replicas.append(
            ReplicaState(
                config=ReplicaConfig(kbt=2.0),
                path=path,
                cv_committed=_terminal_x_cv(path.terminal),
                explore_bias=MockBias(scale=1.0 + 4.0 * i),
            ),
        )

    exchange_stats: list[bool] = []
    for round_idx in range(6):
        for pair_start in _exchange_pair_starts(len(replicas), exchange_round=round_idx):
            accepted, log_accept = attempt_replica_swap(
                replicas[pair_start],
                replicas[pair_start + 1],
                explore_bias=None,
                cv_fn=_terminal_x_cv,
                rng=rng,
            )
            exchange_stats.append(accepted)
            if round_idx == 0 and pair_start == 0:
                assert log_accept != pytest.approx(0.0)

    assert exchange_stats
    assert not all(exchange_stats)


def test_marginals_match_boltzmann_projection() -> None:
    fes_2d = np.array([[0.0, 3.0], [3.0, 0.0]], dtype=np.float64)
    fx, _ = _marginals_from_2d_kbt(fes_2d, mintozero=False)
    expected = -np.logaddexp.reduce(-fes_2d, axis=0)
    assert fx == pytest.approx(expected)
