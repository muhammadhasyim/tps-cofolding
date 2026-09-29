"""Pooled ESS/N replica-prefix selection for composite OPES FES."""

from __future__ import annotations

import numpy as np
import pytest

from tps_cofolding.evaluation.tps.oneopes_fes import (
    Replica0Sample,
    choose_replica_max_from_ess_curve,
    pooled_ess_curve_over_walker_prefix,
    pooled_ess_over_n_from_log_weights,
)


def test_choose_replica_max_from_ess_curve_picks_largest_prefix_above_floor() -> None:
    curve = [(0, 0.25), (1, 0.18), (2, 0.11), (3, 0.08), (4, 0.05)]
    assert choose_replica_max_from_ess_curve(curve, ess_min=0.1) == 2


def test_choose_replica_max_from_ess_curve_always_at_least_r0() -> None:
    curve = [(0, 0.05), (1, 0.03)]
    assert choose_replica_max_from_ess_curve(curve, ess_min=0.1) == 0


def test_pooled_ess_over_n_uniform_weights() -> None:
    log_w = np.zeros(100, dtype=np.float64)
    assert pooled_ess_over_n_from_log_weights(log_w) == pytest.approx(1.0)


def test_pooled_ess_over_n_ignores_non_finite() -> None:
    log_w = np.array([0.0, 0.0, -np.inf, np.nan], dtype=np.float64)
    assert pooled_ess_over_n_from_log_weights(log_w) == pytest.approx(1.0)


def test_pooled_ess_curve_over_walker_prefix_uniform_weights() -> None:
    samples = [
        Replica0Sample(
            mc_step=i,
            cv=(float(i), 0.0),
            explore_bias_kbt=0.0,
            walker_idx=i % 3,
        )
        for i in range(9)
    ]
    curve = pooled_ess_curve_over_walker_prefix(
        samples,
        kbt0=1.0,
        policy="opes_global",
        burnin_fraction=0.0,
        stride=1,
    )
    assert len(curve) >= 1
    assert curve[-1][0] == 2
    assert curve[-1][1] == pytest.approx(1.0)
