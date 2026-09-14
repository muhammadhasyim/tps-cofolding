"""The cross-replica shoot must issue one denoiser launch, not one per chunk."""

from __future__ import annotations

import random

import pytest
import torch

from tps_cofolding.evaluation.tps import replica_exchange as rex
from tps_cofolding.evaluation.tps.phase_timing import phase_timing_enabled
from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig
from tps_cofolding.evaluation.tps.replica_exchange import (
    ScaledExploreBias,
    advance_oneopes_round,
    cross_replica_shoot_batch_cap,
    init_oneopes_state,
    shoot_chunk_count,
)

from tests.test_replica_exchange import MockBias
from tests.test_tps_loop import LoopFakeKernel, _always_reactive, _terminal_x_cv


@pytest.fixture(autouse=True)
def _reset_chunk_warning(monkeypatch):
    monkeypatch.setattr(rex, "_SHOOT_CHUNKING_WARNED", False)


def test_default_cap_chunks_a_58_rung_ladder_eight_ways(monkeypatch) -> None:
    """The documented failure mode: an unset env splits the ladder into eight."""
    monkeypatch.delenv("TPS_CROSS_REPLICA_SHOOT_BATCH", raising=False)
    assert cross_replica_shoot_batch_cap() == 8
    assert shoot_chunk_count(58) == 8


def test_cap_at_ladder_size_is_one_chunk(monkeypatch) -> None:
    monkeypatch.setenv("TPS_CROSS_REPLICA_SHOOT_BATCH", "58")
    assert shoot_chunk_count(58) == 1
    assert shoot_chunk_count(59) == 2


def _count_suffix_calls(n_replicas: int) -> tuple[int, dict]:
    kernel = LoopFakeKernel()
    calls: list[int] = []
    original = kernel.generate_suffix

    def tracking(x_k, start_step, *, batch_size=None, **kwargs):
        calls.append(int(x_k.shape[0]))
        return original(x_k, start_step, batch_size=batch_size, **kwargs)

    kernel.generate_suffix = tracking  # type: ignore[method-assign]

    shared = MockBias(scale=0.1)
    state = init_oneopes_state(
        kernel,
        _terminal_x_cv,
        tuple(ReplicaConfig(kbt=1.0, bias_scale=float(i + 1)) for i in range(n_replicas)),
        explore_biases=tuple(
            ScaledExploreBias(shared, bias_scale=float(i + 1)) for i in range(n_replicas)
        ),
    )
    with phase_timing_enabled() as timer:
        advance_oneopes_round(
            state,
            mc_step=1,
            kernel=kernel,
            cv_fn=_terminal_x_cv,
            exchange_interval=0,
            reactivity_fn=_always_reactive,
            rng=random.Random(0),
            collect_replica0_interval=1,
        )
        record = timer.finish_round(1)
    assert record is not None
    return len(calls), record["counters"]


def test_round_shoots_the_whole_ladder_in_one_launch(monkeypatch) -> None:
    monkeypatch.setenv("TPS_CROSS_REPLICA_SHOOT_BATCH", "58")
    n_calls, counters = _count_suffix_calls(12)
    assert n_calls == 1
    assert counters["suffix_chunks"] == 1


def test_chunk_counter_reports_the_split_and_warns(monkeypatch, caplog) -> None:
    monkeypatch.setenv("TPS_CROSS_REPLICA_SHOOT_BATCH", "4")
    with caplog.at_level("WARNING"):
        n_calls, counters = _count_suffix_calls(12)
    assert n_calls == 3
    assert counters["suffix_chunks"] == 3
    assert "generate_suffix chunks" in caplog.text


def test_chunk_warning_fires_only_once(monkeypatch, caplog) -> None:
    monkeypatch.setenv("TPS_CROSS_REPLICA_SHOOT_BATCH", "4")
    with caplog.at_level("WARNING"):
        _count_suffix_calls(12)
        _count_suffix_calls(12)
    assert caplog.text.count("generate_suffix chunks") == 1


def test_chunked_suffix_uses_per_chunk_row_offset(monkeypatch) -> None:
    """Chunk i must draw from global_row_offset = i * cap, not reuse 0."""
    from tps_cofolding.evaluation.tps.kernel import TPSPath
    from tps_cofolding.evaluation.tps.replica_exchange import _generate_suffix_chunked
    from tps_cofolding.evaluation.tps.row_rng import current_row_rng_offset

    monkeypatch.setenv("TPS_CROSS_REPLICA_SHOOT_BATCH", "2")
    offsets: list[int | None] = []

    class _OffsetKernel:
        device = torch.device("cpu")

        def generate_suffix(self, x_k, start_step, **kwargs):
            del start_step, kwargs
            offsets.append(current_row_rng_offset())
            batch = int(x_k.shape[0])
            traj = torch.stack([x_k, x_k], dim=0)
            return TPSPath(trajectory=traj, sigmas=torch.tensor([1.0, 0.5]))

    x = torch.zeros(4, 1, 3)
    _generate_suffix_chunked(
        _OffsetKernel(),
        x,
        start_step=0,
        score_scale=torch.ones(4),
        noise_scale=torch.ones(4),
        mc_step=3,
        master_seed=99,
    )
    assert offsets == [0, 2]
