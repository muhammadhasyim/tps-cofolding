"""Eq. 3 cross-eval for paper-faithful composite (kernel + path-weight V_mt)."""

from __future__ import annotations

import math
import random

import pytest
import torch

from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig
from tps_cofolding.evaluation.tps.replica_exchange import (
    ReplicaState,
    _path_weight_surrogate,
    attempt_replica_swap,
    replica_total_bias,
)
from tps_cofolding.physics.bias.composite_kernel_expanded import CompositeOneOPESBias
from tps_cofolding.physics.bias.opes_expanded_gpu import TorchOPESExpanded
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias


def _path(*, linear: float, quadratic: float, x: float) -> TPSPath:
    return TPSPath(
        trajectory=torch.full((3, 1, 1, 3), float(x), dtype=torch.float64),
        sigmas=torch.linspace(1.0, 0.1, 3, dtype=torch.float64),
        step_score_linear=torch.full((2,), linear / 2.0, dtype=torch.float64),
        step_score_quadratic=torch.full((2,), quadratic / 2.0, dtype=torch.float64),
    )


def _kernel() -> TorchOPESBias:
    bias = TorchOPESBias(
        ndim=1,
        kbt=1.0,
        barrier=50.0,
        biasfactor=50.0,
        pace=1,
        explore=True,
        fixed_sigma=0.1,
        device="cpu",
    )
    bias.update(torch.tensor([0.2]), 1)
    return bias


def _hot_composite(*, score_scale: float) -> CompositeOneOPESBias:
    mt = TorchOPESExpanded(
        kbt=1.0,
        temp_max=400.0,
        pace=1,
        observation_steps=1,
        device="cpu",
    )
    mt.update(2.0, 1)
    mt.update(3.0, 2)
    return CompositeOneOPESBias(
        kernel=_kernel(),
        multithermal=mt,
        cv_names=("x",),
        score_scale=score_scale,
        noise_scale=1.0,
    )


def _cv_fn(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(-1)[:1]


def test_path_weight_surrogate_is_minus_log_w() -> None:
    path = _path(linear=2.0, quadratic=4.0, x=1.0)
    u = _path_weight_surrogate(path, score_scale=0.5, noise_scale=1.0)
    from tps_cofolding.physics.tilt import joint_tempering_log_weight_from_sums

    expected = -float(
        joint_tempering_log_weight_from_sums(
            path.stat_sums(), score_scale=0.5, noise_scale=1.0,
        ),
    )
    assert u == pytest.approx(expected)


def test_replica_total_bias_includes_multithermal_at_evaluating_rung() -> None:
    hot = _hot_composite(score_scale=0.5)
    path = _path(linear=2.0, quadratic=4.0, x=1.5)
    replica = ReplicaState(
        config=ReplicaConfig(kbt=1.0, score_scale=0.5),
        path=path,
        explore_bias=hot,
    )
    total = replica_total_bias(replica, path.terminal, cv_fn=_cv_fn, path=path)
    kernel = float(hot.kernel.evaluate(_cv_fn(path.terminal)).item())
    u = hot.surrogate_energy(path.stat_sums())
    mt = float(hot.multithermal.evaluate(u))
    assert total == pytest.approx(kernel + mt)


def test_swap_log_accept_uses_rescoring_path_weight() -> None:
    left_bias = _hot_composite(score_scale=1.0)
    right_bias = _hot_composite(score_scale=0.5)
    left = ReplicaState(
        config=ReplicaConfig(kbt=1.0, score_scale=1.0),
        path=_path(linear=1.0, quadratic=2.0, x=0.4),
        explore_bias=left_bias,
    )
    right = ReplicaState(
        config=ReplicaConfig(kbt=1.0, score_scale=0.5),
        path=_path(linear=3.0, quadratic=5.0, x=1.6),
        explore_bias=right_bias,
    )
    u_ll = replica_total_bias(left, left.path.terminal, cv_fn=_cv_fn, path=left.path)
    u_lr = replica_total_bias(left, right.path.terminal, cv_fn=_cv_fn, path=right.path)
    u_rl = replica_total_bias(right, left.path.terminal, cv_fn=_cv_fn, path=left.path)
    u_rr = replica_total_bias(right, right.path.terminal, cv_fn=_cv_fn, path=right.path)
    expected_bias = -u_lr + u_ll - u_rl + u_rr
    from tps_cofolding.evaluation.tps.replica_exchange import _tempering_swap_log_path

    path_term = _tempering_swap_log_path(left, right)
    _, log_accept = attempt_replica_swap(
        left,
        right,
        explore_bias=None,
        cv_fn=_cv_fn,
        rng=random.Random(0),
    )
    expected = expected_bias + path_term
    assert log_accept == pytest.approx(expected)
    assert math.isfinite(log_accept)
