"""Large-Δγ pairs omit path Δlog W (terminal-reshoot Metropolis)."""

from __future__ import annotations

import math
import random

import torch

from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig
from tps_cofolding.evaluation.tps.replica_exchange import (
    ReplicaState,
    attempt_replica_swap,
    pair_uses_terminal_reshoot,
    _score_tempering_swap_log_path,
)
from tests.test_replica_exchange import MockBias


def _path(linear: float, quadratic: float, fill: float) -> TPSPath:
    return TPSPath(
        trajectory=torch.full((2, 1, 1, 3), fill),
        sigmas=torch.tensor([1.0, 0.0]),
        step_score_linear=torch.tensor([linear], dtype=torch.float64),
        step_score_quadratic=torch.tensor([quadratic], dtype=torch.float64),
    )


def test_pair_uses_terminal_reshoot_on_large_dgamma() -> None:
    left = ReplicaState(config=ReplicaConfig(kbt=2.5, score_scale=1.0), path=_path(0.5, 2.0, 0.0))
    right = ReplicaState(config=ReplicaConfig(kbt=2.5, score_scale=0.70), path=_path(-0.2, 1.5, 1.0))
    assert pair_uses_terminal_reshoot(left, right, dgamma_min=0.05) is True
    assert pair_uses_terminal_reshoot(left, right, dgamma_min=0.40) is False
    assert pair_uses_terminal_reshoot(left, right, dgamma_min=None) is False


def test_terminal_reshoot_omits_path_weight() -> None:
    left = ReplicaState(config=ReplicaConfig(kbt=2.5, score_scale=1.0), path=_path(0.5, 2.0, 0.0))
    right = ReplicaState(config=ReplicaConfig(kbt=2.5, score_scale=0.70), path=_path(-0.2, 1.5, 1.0))

    def cv_fn(x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(1)

    path_term = _score_tempering_swap_log_path(left, right)
    assert abs(path_term) > 1e-6
    _, log_accept = attempt_replica_swap(
        left,
        right,
        explore_bias=MockBias(scale=0.0),
        cv_fn=cv_fn,
        rng=random.Random(0),
        terminal_reshoot_dgamma=0.05,
    )
    assert math.isclose(log_accept, 0.0, abs_tol=1e-12)


def test_small_dgamma_keeps_path_swap_weight() -> None:
    left = ReplicaState(config=ReplicaConfig(kbt=2.5, score_scale=1.0), path=_path(0.5, 2.0, 0.0))
    right = ReplicaState(config=ReplicaConfig(kbt=2.5, score_scale=0.99), path=_path(-0.2, 1.5, 1.0))

    def cv_fn(x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(1)

    expected = _score_tempering_swap_log_path(left, right)
    _, log_accept = attempt_replica_swap(
        left,
        right,
        explore_bias=MockBias(scale=0.0),
        cv_fn=cv_fn,
        rng=random.Random(0),
        terminal_reshoot_dgamma=0.05,
    )
    assert math.isclose(log_accept, expected, rel_tol=1e-9)
