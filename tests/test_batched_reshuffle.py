"""Batched reshuffle must be one generate_path launch, not one per replica."""

from __future__ import annotations

import random

import torch

from tps_cofolding.evaluation.tps.phase_timing import (
    counting_host_reads,
    phase_timing_enabled,
    total_host_reads,
)
from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig
from tps_cofolding.evaluation.tps.replica_exchange import (
    ScaledExploreBias,
    advance_oneopes_round,
    init_oneopes_state,
)

from tests.test_replica_exchange import MockBias
from tests.test_tps_loop import LoopFakeKernel, _always_reactive, _terminal_x_cv


def _state(n_replicas: int, kernel: LoopFakeKernel):
    shared = MockBias(scale=0.0)
    return init_oneopes_state(
        kernel,
        _terminal_x_cv,
        tuple(ReplicaConfig(kbt=1.0, bias_scale=1.0) for _ in range(n_replicas)),
        explore_biases=tuple(
            ScaledExploreBias(shared, bias_scale=1.0) for _ in range(n_replicas)
        ),
    )


def _track_path_calls(kernel: LoopFakeKernel) -> list[int]:
    calls: list[int] = []
    original = kernel.generate_path

    def tracking(*, batch_size: int = 1, **kwargs):
        calls.append(int(batch_size))
        return original(batch_size=batch_size, **kwargs)

    kernel.generate_path = tracking  # type: ignore[method-assign]
    return calls


def _run_reshuffle_round(n_replicas: int, *, seed: int = 0):
    kernel = LoopFakeKernel()
    state = _state(n_replicas, kernel)
    calls = _track_path_calls(kernel)
    with phase_timing_enabled() as timer:
        advance_oneopes_round(
            state,
            mc_step=1,
            kernel=kernel,
            cv_fn=_terminal_x_cv,
            exchange_interval=0,
            reactivity_fn=_always_reactive,
            reshuffle_prob=1.0,
            rng=random.Random(seed),
            collect_replica0_interval=1,
        )
        record = timer.finish_round(1)
    assert record is not None
    return state, calls, record


def test_reshuffle_round_is_one_generate_path_at_ladder_size(monkeypatch) -> None:
    monkeypatch.setenv("TPS_CROSS_REPLICA_SHOOT_BATCH", "16")
    _state_out, calls, record = _run_reshuffle_round(4)
    assert calls == [4]
    assert record["move"] == "reshuffle"
    assert record["counters"].get("path_chunks", 1) == 1


def test_batched_reshuffle_matches_serial_paths(monkeypatch) -> None:
    """Same seed, same fake kernel: batched paths equal the serial-per-replica ones."""
    monkeypatch.setenv("TPS_CROSS_REPLICA_SHOOT_BATCH", "16")
    batched, _, _ = _run_reshuffle_round(4, seed=7)

    monkeypatch.setenv("TPS_CROSS_REPLICA_SHOOT_BATCH", "16")
    from tps_cofolding.evaluation.tps import replica_exchange as rex

    monkeypatch.setattr(rex, "can_batch_cross_replica_shoots", lambda *a, **k: False)
    serial, serial_calls, _ = _run_reshuffle_round(4, seed=7)
    assert serial_calls == [1, 1, 1, 1]
    for left, right in zip(batched.replicas, serial.replicas, strict=True):
        assert torch.equal(left.path.trajectory, right.path.trajectory)
        assert left.cv_committed is not None and right.cv_committed is not None
        assert torch.allclose(
            torch.as_tensor(left.cv_committed),
            torch.as_tensor(right.cv_committed),
        )


def test_batched_reshuffle_host_reads_do_not_scale_with_replica_count(monkeypatch) -> None:
    monkeypatch.setenv("TPS_CROSS_REPLICA_SHOOT_BATCH", "32")

    def _reads(n: int) -> int:
        kernel = LoopFakeKernel()
        state = _state(n, kernel)
        with counting_host_reads() as counts:
            advance_oneopes_round(
                state,
                mc_step=1,
                kernel=kernel,
                cv_fn=_terminal_x_cv,
                exchange_interval=0,
                reactivity_fn=_always_reactive,
                reshuffle_prob=1.0,
                rng=random.Random(0),
                collect_replica0_interval=1,
            )
        return total_host_reads(counts)

    small = _reads(4)
    large = _reads(16)
    assert small > 0
    assert large == small
