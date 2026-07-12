"""Unit tests for CV-space parallel tempering (ScaledExploreBias + Eq. 3 swaps)."""

from __future__ import annotations

import random
from dataclasses import dataclass

import pytest
import torch

from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.replica_config import (
    ReplicaConfig,
    ReplicaExchangeConfig,
    replica_configs_from_campaign,
)
from tps_cofolding.evaluation.tps.replica_exchange import (
    ReplicaState,
    ScaledExploreBias,
    attempt_replica_swap,
)
from tps_cofolding.physics.bias import CVValue

from tests.test_replica_exchange import MockBias, _make_path
from tests.test_tps_loop import _terminal_x_cv


@dataclass
class _SharedMockBias(MockBias):
    """Mock bias with explicit kbt for ScaledExploreBias tests."""

    kbt: float = 2.0


def test_replica_config_parses_bias_scale() -> None:
    cfg = ReplicaConfig.from_dict({"kbt": 2.5, "bias_scale": 3.5})
    assert cfg.bias_scale == pytest.approx(3.5)


def test_replica_exchange_config_parses_cv_tempering_mode() -> None:
    cfg = replica_configs_from_campaign(
        {
            "replicas": {
                "mode": "cv_tempering",
                "exchange_interval": 10,
                "configs": [
                    {"kbt": 2.4943398, "bias_scale": 1.0},
                    {"kbt": 2.4943398, "bias_scale": 2.0},
                ],
            },
        },
    )
    assert isinstance(cfg, ReplicaExchangeConfig)
    assert cfg.mode == "cv_tempering"
    assert cfg.exchange_interval == 10
    assert cfg.replicas[1].bias_scale == pytest.approx(2.0)


def test_scaled_explore_bias_scales_evaluate_and_acceptance() -> None:
    inner = _SharedMockBias(scale=2.0, kbt=2.0)
    wrapped = ScaledExploreBias(inner, bias_scale=3.0)
    assert wrapped.evaluate(1.0) == pytest.approx(6.0)
    factor_inner = inner.compute_acceptance_factor(0.0, 1.0)
    factor_wrapped = wrapped.compute_acceptance_factor(0.0, 1.0)
    expected = factor_inner ** 3.0
    assert float(factor_wrapped.item()) == pytest.approx(float(expected.item()))


def test_scaled_explore_bias_forwards_updates_to_shared_inner() -> None:
    inner = _SharedMockBias(scale=1.0)
    left = ScaledExploreBias(inner, bias_scale=1.0)
    right = ScaledExploreBias(inner, bias_scale=2.0)
    left.update(1.0, 1)
    right.update(2.0, 2)
    assert inner.updates == [1.0, 2.0]


def test_cv_tempering_swap_log_accept_matches_eq3() -> None:
    """Shared V(s); scales s_i, s_j give Δ = β0 (s_i - s_j)(V_i - V_j)."""
    kbt = 2.0
    beta = 1.0 / kbt
    shared = _SharedMockBias(scale=1.0, kbt=kbt)
    bias_i = ScaledExploreBias(shared, bias_scale=1.0)
    bias_j = ScaledExploreBias(shared, bias_scale=2.0)
    left = ReplicaState(config=ReplicaConfig(kbt=kbt), path=_make_path(1.0), explore_bias=bias_i)
    right = ReplicaState(config=ReplicaConfig(kbt=kbt), path=_make_path(3.0), explore_bias=bias_j)
    x_i = _make_path(1.0).terminal
    x_j = _make_path(3.0).terminal
    cv_i = _terminal_x_cv(x_i)
    cv_j = _terminal_x_cv(x_j)
    v_i = shared.evaluate(cv_i)
    v_j = shared.evaluate(cv_j)
    expected = beta * ((1.0 - 2.0) * (v_i - v_j))
    _, log_accept = attempt_replica_swap(
        left,
        right,
        explore_bias=None,
        cv_fn=_terminal_x_cv,
        evaluate_fn=lambda b, cv: b.evaluate(cv),
        rng=random.Random(0),
    )
    assert log_accept == pytest.approx(expected)


def test_cv_tempering_swap_can_accept() -> None:
    shared = _SharedMockBias(scale=1.0, kbt=2.0)
    left = ReplicaState(
        config=ReplicaConfig(kbt=2.0, bias_scale=1.0),
        path=_make_path(1.0),
        explore_bias=ScaledExploreBias(shared, bias_scale=1.0),
    )
    right = ReplicaState(
        config=ReplicaConfig(kbt=2.0, bias_scale=3.0),
        path=_make_path(4.0),
        explore_bias=ScaledExploreBias(shared, bias_scale=3.0),
    )
    accepted, log_accept = attempt_replica_swap(
        left,
        right,
        explore_bias=None,
        cv_fn=_terminal_x_cv,
        evaluate_fn=lambda b, cv: b.evaluate(cv),
        rng=random.Random(0),
    )
    assert log_accept != pytest.approx(0.0)
    assert isinstance(accepted, bool)
