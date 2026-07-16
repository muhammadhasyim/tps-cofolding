"""Unit tests for full-Hamiltonian thermal tempering (T-RE on H=U+V)."""

from __future__ import annotations

import math
import random

import numpy as np
import pytest
import torch

from tps_cofolding.evaluation.tps.oneopes_fes import (
    thermal_tempering_log_weights,
    thermal_tempering_weights,
)
from tps_cofolding.evaluation.tps.replica_config import (
    ReplicaConfig,
    ReplicaExchangeConfig,
    expand_thermal_tempering_config,
    replica_configs_from_campaign,
)
from tps_cofolding.evaluation.tps.replica_exchange import (
    KbtRescaledBias,
    ReplicaState,
    attempt_replica_swap,
)
from tps_cofolding.physics.bias import CVValue

from tests.test_replica_exchange import MockBias, _make_path
from tests.test_tps_loop import _terminal_x_cv


def test_expand_thermal_tempering_sets_effective_kbt() -> None:
    cfg = replica_configs_from_campaign(
        {
            "replicas": {
                "mode": "thermal_tempering",
                "exchange_interval": 1,
                "configs": [
                    {"kbt": 2.0, "bias_scale": 1.0},
                    {"kbt": 2.0, "bias_scale": 2.0},
                    {"kbt": 2.0, "bias_scale": 4.0},
                ],
            },
        },
    )
    expanded, kbt0 = expand_thermal_tempering_config(cfg)
    assert kbt0 == pytest.approx(2.0)
    assert [r.kbt for r in expanded.replicas] == pytest.approx([2.0, 4.0, 8.0])
    assert [r.bias_scale for r in expanded.replicas] == pytest.approx([1.0, 2.0, 4.0])


def test_expand_thermal_tempering_rejects_lambda_below_one() -> None:
    cfg = ReplicaExchangeConfig(
        replicas=(ReplicaConfig(kbt=2.0, bias_scale=0.5),),
        exchange_interval=1,
        mode="thermal_tempering",
    )
    with pytest.raises(ValueError, match="bias_scale"):
        expand_thermal_tempering_config(cfg)


def test_kbt_rescaled_bias_uses_one_over_lambda() -> None:
    """λ=2 → T_i=2 T_0 → factor ** (T_0/T_i) = factor ** 0.5."""
    kbt0 = 2.0
    inner = MockBias(scale=1.0)
    # Monkeypatch kbt on mock for KbtRescaledBias
    inner.kbt = kbt0  # type: ignore[attr-defined]
    wrapped = KbtRescaledBias(inner, replica_kbt=2.0 * kbt0)
    factor_inner = inner.compute_acceptance_factor(0.0, 1.0)
    factor_wrapped = wrapped.compute_acceptance_factor(0.0, 1.0)
    expected = factor_inner ** 0.5
    assert float(factor_wrapped.item()) == pytest.approx(float(expected.item()))


def test_thermal_swap_log_accept_matches_temperature_re() -> None:
    """log α = (β_i − β_j)(H_i − H_j) with H = U + V; U difference changes α."""
    kbt_i = 2.0
    kbt_j = 4.0
    beta_i = 1.0 / kbt_i
    beta_j = 1.0 / kbt_j
    shared = MockBias(scale=1.0)
    shared.kbt = kbt_i  # type: ignore[attr-defined]

    left = ReplicaState(
        config=ReplicaConfig(kbt=kbt_i, bias_scale=1.0),
        path=_make_path(1.0),
        explore_bias=shared,
    )
    right = ReplicaState(
        config=ReplicaConfig(kbt=kbt_j, bias_scale=2.0),
        path=_make_path(3.0),
        explore_bias=shared,
    )

    def energy_fn(x: torch.Tensor) -> CVValue:
        # U = 10 * x_coord so U differs strongly between terminals
        return 10.0 * x.reshape(-1)[0]

    x_i = left.path.terminal
    x_j = right.path.terminal
    u_i = float(energy_fn(x_i).reshape(()).item())
    u_j = float(energy_fn(x_j).reshape(()).item())
    v_i = float(shared.evaluate(_terminal_x_cv(x_i)))
    v_j = float(shared.evaluate(_terminal_x_cv(x_j)))
    h_i = u_i + v_i
    h_j = u_j + v_j
    expected = (beta_i - beta_j) * (h_i - h_j)

    _, log_accept = attempt_replica_swap(
        left,
        right,
        explore_bias=None,
        cv_fn=_terminal_x_cv,
        energy_fn=energy_fn,
        evaluate_fn=lambda b, cv: b.evaluate(cv),
        rng=random.Random(0),
    )
    assert log_accept == pytest.approx(expected)

    # Bias-only (no U) would give a different value — U must matter.
    expected_bias_only = (beta_i - beta_j) * (v_i - v_j)
    assert not math.isclose(expected, expected_bias_only, rel_tol=0.0, abs_tol=1e-9)


def test_thermal_swap_requires_energy_fn_when_kbt_differs() -> None:
    shared = MockBias(scale=1.0)
    left = ReplicaState(
        config=ReplicaConfig(kbt=2.0),
        path=_make_path(1.0),
        explore_bias=shared,
    )
    right = ReplicaState(
        config=ReplicaConfig(kbt=4.0),
        path=_make_path(2.0),
        explore_bias=shared,
    )
    with pytest.raises(ValueError, match="energy_fn"):
        attempt_replica_swap(
            left,
            right,
            explore_bias=None,
            cv_fn=_terminal_x_cv,
            energy_fn=None,
            rng=random.Random(0),
        )


def test_thermal_tempering_weights_lambda_one_reduces_to_exp_beta_v() -> None:
    kbt0 = 2.0
    # explore_bias_kbt = V / kbt0  →  V = 3.0
    explore_bias_kbt = np.array([1.5])
    u = np.array([10.0])
    replica_kbt = np.array([kbt0])
    log_w = thermal_tempering_log_weights(
        explore_bias_kbt, u, replica_kbt, kbt0=kbt0,
    )
    # β_i = β_0 → log w = β_0 V = V/kbt0 = explore_bias_kbt
    assert float(log_w[0]) == pytest.approx(1.5)
    w = thermal_tempering_weights(explore_bias_kbt, u, replica_kbt, kbt0=kbt0)
    assert float(w[0]) == pytest.approx(math.exp(1.5))


def test_thermal_tempering_weights_general_formula() -> None:
    kbt0 = 2.0
    lam = 2.0
    kbt_i = lam * kbt0
    explore_bias_kbt = np.array([1.0])  # V/kbt0 = 1 → V = 2
    u = np.array([4.0])
    replica_kbt = np.array([kbt_i])
    log_w = thermal_tempering_log_weights(
        explore_bias_kbt, u, replica_kbt, kbt0=kbt0,
    )
    beta_i = 1.0 / kbt_i
    beta_0 = 1.0 / kbt0
    v = 1.0 * kbt0
    expected = beta_i * v + (beta_i - beta_0) * 4.0
    assert float(log_w[0]) == pytest.approx(expected)
