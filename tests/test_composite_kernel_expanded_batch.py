"""Batched shoot acceptance for :class:`CompositeKernelExpandedScorePT`."""

from __future__ import annotations

import random

import torch

from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig
from tps_cofolding.evaluation.tps.replica_exchange import (
    advance_oneopes_round,
    can_batch_cross_replica_shoots,
    init_oneopes_state,
)
from tps_cofolding.physics.bias.composite_kernel_expanded import (
    CompositeKernelExpandedScorePT,
)
from tps_cofolding.physics.bias.opes_expanded_score_pt import TorchOPESExpandedScorePT
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias

from tests.test_opes_expanded_score_pt_loop import (
    _BatchedScoreTemperedSuffixKernel,
    _score_tempered_path,
)
from tests.test_tps_loop import LoopFakeKernel, _always_reactive, _terminal_x_cv


def _composite() -> CompositeKernelExpandedScorePT:
    kernel = TorchOPESBias(
        ndim=1,
        kbt=1.0,
        barrier=50.0,
        biasfactor=50.0,
        pace=1,
        explore=True,
        fixed_sigma=0.1,
        device="cpu",
    )
    expanded = TorchOPESExpandedScorePT(
        kbt=1.0,
        score_scales=[1.0, 0.5],
        noise_scales=[1.0, 1.0],
        pace=1,
        observation_steps=1,
        device="cpu",
    )
    return CompositeKernelExpandedScorePT(
        kernel=kernel,
        expanded=expanded,
        cv_names=("x",),
    )


def test_can_batch_cross_replica_shoots_shared_composite() -> None:
    kernel = LoopFakeKernel()
    shared = _composite()
    state = init_oneopes_state(
        kernel,
        _terminal_x_cv,
        (ReplicaConfig(kbt=1.0), ReplicaConfig(kbt=1.0)),
        explore_biases=(shared, shared),
    )
    assert can_batch_cross_replica_shoots(state, move_kind="shoot") is True
    assert can_batch_cross_replica_shoots(state, move_kind="reshuffle") is True


def test_advance_oneopes_round_batches_composite_shoot() -> None:
    kernel = _BatchedScoreTemperedSuffixKernel(
        suffix_linear=[5.0, 7.0],
        suffix_quadratic=[6.0, 8.0],
    )
    calls: list[tuple[int, int]] = []
    orig_generate_suffix = kernel.generate_suffix

    def tracking_suffix(x_k, *, start_step, **kwargs):
        calls.append((int(x_k.shape[0]), int(start_step)))
        return orig_generate_suffix(x_k, start_step=start_step, **kwargs)

    kernel.generate_suffix = tracking_suffix  # type: ignore[method-assign]

    shared = _composite()
    configs = (
        ReplicaConfig(kbt=1.0, score_scale=1.0),
        ReplicaConfig(kbt=1.0, score_scale=0.5),
    )
    init_paths = (
        _score_tempered_path(linear=2.0, quadratic=4.0),
        _score_tempered_path(linear=3.0, quadratic=5.0),
    )
    state = init_oneopes_state(
        kernel,
        _terminal_x_cv,
        configs,
        explore_biases=(shared, shared),
        init_paths=init_paths,
    )

    assert can_batch_cross_replica_shoots(state, move_kind="shoot") is True

    advance_oneopes_round(
        state,
        mc_step=1,
        kernel=kernel,
        cv_fn=_terminal_x_cv,
        exchange_interval=10,
        reactivity_fn=_always_reactive,
        rng=random.Random(0),
        collect_replica0_interval=1,
        leading_ndim=1,
    )

    assert calls == [(2, 1)]
    assert shared.kernel.counter >= 0
    assert shared.expanded._mc_step >= 0
