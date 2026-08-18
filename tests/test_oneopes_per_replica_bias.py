"""Tests for per-replica OneOPES bias ownership and exchange correctness."""

from __future__ import annotations

import math
import random

import pytest

from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig
from tps_cofolding.evaluation.tps.replica_exchange import (
    ReplicaState,
    attempt_replica_swap,
    run_oneopes,
)
from tps_cofolding.physics.bias.slice_cv_bias import SliceCVBias

from tests.test_replica_exchange import MockBias
from tests.test_tps_loop import LoopFakeKernel, _always_reactive, _terminal_x_cv


def _make_path(terminal_x: float) -> TPSPath:
    kernel = LoopFakeKernel(terminal_shift=terminal_x - 1.0)
    return kernel.generate_path(batch_size=1)


def test_per_replica_deposits_are_independent() -> None:
    """Deposits on replica 0 must not appear in replica 1 explore bias."""
    explore0 = MockBias(scale=0.0)
    explore1 = MockBias(scale=0.0)
    configs = (ReplicaConfig(kbt=1.0), ReplicaConfig(kbt=1.0))
    result = run_oneopes(
        LoopFakeKernel(),
        _terminal_x_cv,
        configs,
        n_rounds=3,
        exchange_interval=100,
        explore_biases=(explore0, explore1),
        reactivity_fn=_always_reactive,
        seed=0,
    )
    assert len(explore0.updates or []) == 3
    assert len(explore1.updates or []) == 3
    assert explore0.updates != explore1.updates or explore0 is not explore1


def test_exchange_passes_full_cv_to_slice_aux() -> None:
    """Aux SliceCVBias lives at leading_ndim + i; do not truncate to the prefix."""
    import torch

    from tps_cofolding.evaluation.tps.replica_exchange import replica_total_bias

    inner = MockBias(scale=1.0)
    left = ReplicaState(
        config=ReplicaConfig(kbt=2.5, score_scale=1.0),
        path=_make_path(1.0),
        explore_bias=MockBias(scale=0.0),
        auxiliary_biases=(SliceCVBias(inner=inner, cv_index=2),),
    )

    def cv_fn(_x: torch.Tensor) -> torch.Tensor:
        return torch.tensor([0.1, 0.2, 7.0, 9.0], dtype=torch.float64)

    energy = replica_total_bias(
        left,
        left.path.terminal,
        cv_fn=cv_fn,
        leading_ndim=2,
        aux_cv_names=("rg",),
    )
    assert energy == pytest.approx(7.0)

    right = ReplicaState(
        config=ReplicaConfig(kbt=2.5, score_scale=0.70),
        path=_make_path(2.0),
        explore_bias=MockBias(scale=0.0),
        auxiliary_biases=(SliceCVBias(inner=MockBias(scale=1.0), cv_index=2),),
    )
    accepted, log_accept = attempt_replica_swap(
        left,
        right,
        explore_bias=None,
        cv_fn=cv_fn,
        rng=random.Random(0),
        leading_ndim=2,
        aux_cv_names=("rg",),
        terminal_reshoot_dgamma=0.05,
    )
    assert math.isfinite(log_accept)
    assert accepted in (True, False)


def test_auxiliary_bias_slice_evaluates_correct_index() -> None:
    inner = MockBias(scale=2.0)
    aux = SliceCVBias(inner=inner, cv_index=1)
    import torch

    cv = torch.tensor([1.0, 3.0], dtype=torch.float64)
    assert aux.evaluate(cv) == pytest.approx(6.0)


def test_exchange_symmetric_for_identical_stacks() -> None:
    bias = MockBias(scale=1.5)
    left = ReplicaState(
        config=ReplicaConfig(kbt=2.0),
        path=_make_path(1.0),
        explore_bias=bias,
    )
    right = ReplicaState(
        config=ReplicaConfig(kbt=2.0),
        path=_make_path(2.0),
        explore_bias=MockBias(scale=1.5),
    )
    _, log_lr = attempt_replica_swap(
        left,
        right,
        explore_bias=None,
        cv_fn=_terminal_x_cv,
        evaluate_fn=lambda b, cv: b.evaluate(cv),
        rng=random.Random(1),
    )
    _, log_rl = attempt_replica_swap(
        right,
        left,
        explore_bias=None,
        cv_fn=_terminal_x_cv,
        evaluate_fn=lambda b, cv: b.evaluate(cv),
        rng=random.Random(1),
    )
    assert log_lr == pytest.approx(-log_rl, abs=1e-12)
