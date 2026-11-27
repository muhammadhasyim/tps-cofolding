"""Side-stream prefetch must not change chunked shoot numerics."""

from __future__ import annotations

import pytest
import torch

from tps_cofolding.tps.path import TPSPath
from tps_cofolding.tps.generation import _generate_path_local, _generate_suffix_local
from tps_cofolding.tps.recording import _maybe_collect_replica0, _prefetch_collect_payload
from tps_cofolding.tps.runner import init_oneopes_state
from tps_cofolding.tps.state import _stack_replica_terminals
from tps_cofolding.campaign.replicas import ReplicaConfig
from tests.test_replica_exchange import MockBias
from tests.test_tps_loop import LoopFakeKernel
from tps_cofolding.tps.stream_pool import StreamPool, chunk_bounds, stream_prefetch_enabled


class _RecordingKernel:
    """Records scale slices and returns a dummy path with those scores."""

    def __init__(self) -> None:
        self.calls: list[tuple[int, torch.Tensor, torch.Tensor]] = []
        self.device = torch.device("cpu")

    def generate_path(
        self,
        *,
        batch_size: int,
        score_scale: torch.Tensor,
        noise_scale: torch.Tensor,
    ) -> TPSPath:
        self.calls.append((int(batch_size), score_scale.clone(), noise_scale.clone()))
        n_atoms = 2
        traj = torch.zeros(2, batch_size, n_atoms, 3)
        return TPSPath(trajectory=traj, sigmas=torch.tensor([1.0, 0.5]))

    def generate_suffix(
        self,
        x_k: torch.Tensor,
        start_step: int,
        *,
        score_scale: torch.Tensor,
        noise_scale: torch.Tensor,
        **kwargs,
    ) -> TPSPath:
        del start_step, kwargs
        batch = int(x_k.shape[0])
        self.calls.append((batch, score_scale.clone(), noise_scale.clone()))
        traj = torch.stack([x_k, x_k + 1.0], dim=0)
        return TPSPath(trajectory=traj, sigmas=torch.tensor([1.0, 0.5]))


def test_chunk_bounds_cover_the_ladder() -> None:
    assert chunk_bounds(148, 8)[-1] == (144, 148)
    assert chunk_bounds(148, 8)[0] == (0, 8)
    assert len(chunk_bounds(148, 8)) == 19


def test_cpu_prefetch_is_immediate() -> None:
    pool = StreamPool(n_streams=1)
    handle = pool.prefetch(lambda: 7)
    assert pool.wait(handle) == 7


def test_slice_contiguous_is_dense() -> None:
    pool = StreamPool()
    src = torch.arange(12, dtype=torch.float64).reshape(4, 3)
    out = pool.slice_contiguous(src, 1, 3)
    assert out.shape == (2, 3)
    assert out.is_contiguous()
    assert torch.equal(out, src[1:3])


def test_stream_prefetch_env_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TPS_STREAM_PREFETCH", "0")
    assert stream_prefetch_enabled() is False
    monkeypatch.setenv("TPS_STREAM_PREFETCH", "1")
    assert stream_prefetch_enabled() is True


def test_chunked_path_prefetch_matches_serial(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TPS_CROSS_REPLICA_SHOOT_BATCH", "2")
    scores = torch.tensor([1.0, 0.9, 0.8, 0.7], dtype=torch.float64)
    noise = torch.ones(4, dtype=torch.float64)

    monkeypatch.setenv("TPS_STREAM_PREFETCH", "0")
    serial = _RecordingKernel()
    serial_path = _generate_path_local(
        serial, batch_size=4, score_scale=scores, noise_scale=noise,
    )

    monkeypatch.setenv("TPS_STREAM_PREFETCH", "1")
    pipelined = _RecordingKernel()
    pipelined_path = _generate_path_local(
        pipelined, batch_size=4, score_scale=scores, noise_scale=noise,
    )

    assert serial_path.trajectory.shape == pipelined_path.trajectory.shape
    assert len(serial.calls) == len(pipelined.calls) == 2
    for (b0, s0, n0), (b1, s1, n1) in zip(serial.calls, pipelined.calls, strict=True):
        assert b0 == b1
        assert torch.equal(s0, s1)
        assert torch.equal(n0, n1)


def test_chunked_suffix_prefetch_matches_serial(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TPS_CROSS_REPLICA_SHOOT_BATCH", "2")
    x = torch.arange(12, dtype=torch.float32).reshape(4, 1, 3)
    scores = torch.tensor([1.0, 0.8, 0.6, 0.4], dtype=torch.float64)
    noise = torch.ones(4, dtype=torch.float64)

    monkeypatch.setenv("TPS_STREAM_PREFETCH", "0")
    serial = _RecordingKernel()
    a = _generate_suffix_local(
        serial, x, start_step=0, score_scale=scores, noise_scale=noise,
    )
    monkeypatch.setenv("TPS_STREAM_PREFETCH", "1")
    pipelined = _RecordingKernel()
    b = _generate_suffix_local(
        pipelined, x, start_step=0, score_scale=scores, noise_scale=noise,
    )
    assert torch.equal(a.trajectory, b.trajectory)
    assert len(serial.calls) == 2
    assert len(pipelined.calls) == 2


def test_next_chunk_is_prefetched_before_current_generate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Side-stream contract: prep chunk i+1 before generate_path(i) returns."""
    order: list[str] = []
    real_prefetch = StreamPool.prefetch

    def tracing_prefetch(self, fn):
        order.append("prefetch")
        return real_prefetch(self, fn)

    class _OrderKernel(_RecordingKernel):
        def generate_path(self, *, batch_size, score_scale, noise_scale):
            order.append(f"generate:{batch_size}")
            return super().generate_path(
                batch_size=batch_size,
                score_scale=score_scale,
                noise_scale=noise_scale,
            )

    monkeypatch.setattr(StreamPool, "prefetch", tracing_prefetch)
    monkeypatch.setenv("TPS_CROSS_REPLICA_SHOOT_BATCH", "2")
    monkeypatch.setenv("TPS_STREAM_PREFETCH", "1")
    _generate_path_local(
        _OrderKernel(),
        batch_size=4,
        score_scale=torch.ones(4),
        noise_scale=torch.ones(4),
    )
    assert order == ["prefetch", "prefetch", "generate:2", "generate:2"]


def _batch_terminal_cv(x: torch.Tensor) -> torch.Tensor:
    """Leading-x CV that keeps a walker axis when ``x`` is ``(R, N, 3)``."""
    if x.ndim == 3:
        return x[:, 0, 0]
    return x[0, 0]


def test_collect_prefetch_matches_serial_cv_batch() -> None:
    kernel = LoopFakeKernel()
    state = init_oneopes_state(
        kernel,
        _batch_terminal_cv,
        tuple(ReplicaConfig(kbt=1.0) for _ in range(4)),
        explore_bias=MockBias(scale=0.1),
    )
    terminals = _stack_replica_terminals(state.replicas)
    serial = _batch_terminal_cv(terminals)
    calls = {"n": 0}

    def counting_cv(x):
        calls["n"] += 1
        return _batch_terminal_cv(x)

    pool, handle = _prefetch_collect_payload(
        state,
        counting_cv,
        mc_step=1,
        collect_replica0_interval=1,
    )
    assert pool is not None and handle is not None
    cvs_batch, terminals_host = pool.wait(handle)
    assert torch.allclose(cvs_batch.reshape(-1), serial.reshape(-1))
    assert terminals_host.shape[0] == 4
    _maybe_collect_replica0(
        state,
        counting_cv,
        mc_step=1,
        collect_replica0_interval=1,
        leading_ndim=None,
        cvs_batch=cvs_batch,
        terminals_host=terminals_host,
    )
    assert calls["n"] == 1
    assert len(state.replica0_samples) >= 1


def test_prefetch_waits_for_the_producing_stream(monkeypatch) -> None:
    """The side stream must wait for the stream that produced its inputs.

    Without it a prefetched CV batch can read terminals the default stream has
    not written yet: on a GPU shared with another job, whole rounds recorded a
    constant, NaN or noise-sized ligand RMSD while the saved structures were fine.
    """
    import contextlib

    import torch

    from tps_cofolding.tps import stream_pool as sp

    calls: list[str] = []

    class FakeStream:
        def wait_stream(self, other) -> None:
            calls.append(f"wait:{other}")

    class FakeEvent:
        def record(self, stream) -> None:
            calls.append("record")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "Stream", FakeStream)
    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: "producer")
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    pool = sp.StreamPool()
    handle = pool.prefetch(lambda: calls.append("fn") or 7)
    assert handle.value == 7
    assert calls == ["wait:producer", "fn", "record"]
