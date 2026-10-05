"""Side-stream prefetch for chunked cross-replica shoot launches.

A 148-rung ladder at ``TPS_CROSS_REPLICA_SHOOT_BATCH=8`` issues 19 sequential
``generate_suffix`` calls. Each call spends host time slicing tempering tensors
and syncing the previous launch. This pool copies the next chunk onto a CUDA
side stream while the current chunk occupies the default stream.

Without CUDA, or when ``TPS_STREAM_PREFETCH=0``, every helper is a no-op that
still returns contiguous slices so the shoot path stays identical.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

import torch

__all__ = [
    "PrefetchHandle",
    "StreamPool",
    "chunk_bounds",
    "stream_prefetch_enabled",
]

T = TypeVar("T")

_TRUTHY = frozenset({"1", "true", "yes", "on"})


def stream_prefetch_enabled() -> bool:
    """Default on; ``TPS_STREAM_PREFETCH=0`` restores serial chunk prep."""
    raw = os.environ.get("TPS_STREAM_PREFETCH", "1").strip().lower()
    return raw in _TRUTHY


def chunk_bounds(n: int, cap: int) -> list[tuple[int, int]]:
    """Inclusive-exclusive ``(start, end)`` ranges covering ``n`` rows."""
    if n < 1:
        raise ValueError(f"n must be >= 1; got {n}")
    if cap < 1:
        raise ValueError(f"cap must be >= 1; got {cap}")
    return [(start, min(start + cap, n)) for start in range(0, n, cap)]


@dataclass
class PrefetchHandle:
    """Value produced on a side stream, plus the event that retires it."""

    value: object
    event: torch.cuda.Event | None = None


class StreamPool:
    """One or more CUDA streams used only for host-side chunk preparation."""

    def __init__(self, n_streams: int = 1) -> None:
        if n_streams < 1:
            raise ValueError(f"n_streams must be >= 1; got {n_streams}")
        self._cuda = bool(torch.cuda.is_available())
        self._streams = (
            [torch.cuda.Stream() for _ in range(n_streams)] if self._cuda else []
        )
        self._index = 0

    def prefetch(self, fn: Callable[[], T]) -> PrefetchHandle:
        """Run ``fn`` on the next side stream (or immediately on CPU)."""
        if not self._cuda:
            return PrefetchHandle(value=fn(), event=None)
        stream = self._streams[self._index % len(self._streams)]
        self._index += 1
        # ``fn`` reads tensors the current stream produced. Streams are not ordered against each other, so
        # without this wait the side stream can read them before they are written (seen on a GPU shared with
        # another job: whole rounds of prefetched CVs computed from zeros, NaN or half-denoised coordinates).
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            value = fn()
            event = torch.cuda.Event()
            event.record(stream)
        return PrefetchHandle(value=value, event=event)

    def wait(self, handle: PrefetchHandle | None) -> object:
        """Block the current stream until ``handle`` is ready."""
        if handle is None:
            return None
        if handle.event is not None:
            torch.cuda.current_stream().wait_event(handle.event)
        return handle.value

    def slice_contiguous(
        self, tensor: torch.Tensor, start: int, end: int,
    ) -> torch.Tensor:
        """Return ``tensor[start:end]`` as a dense allocation."""
        return tensor[start:end].contiguous()


def prepare_scale_chunk(
    pool: StreamPool,
    score_scale: torch.Tensor,
    noise_scale: torch.Tensor,
    start: int,
    end: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Contiguous score/noise slices for one shoot chunk."""
    return (
        pool.slice_contiguous(score_scale, start, end),
        pool.slice_contiguous(noise_scale, start, end),
    )
