"""Random numbers keyed by round and row, for runs that must not depend on batching.

When ``TPS_DETERMINISTIC_ROW_RNG=1``, reverse-SDE steps draw each batch row's
noise from ``derive_row_seed(master_seed, mc_step, global_row_index)`` instead of
the global ``torch.randn`` stream. That makes a sharded multi-GPU rollout
bit-identical to a single-GPU run with the same master seed.
"""

from __future__ import annotations

import contextlib
import contextvars
import os
from collections.abc import Iterator

import torch

from tps_cofolding.diffusion.seeds import derive_row_seed

_CTX: contextvars.ContextVar[tuple[int, int, int, dict[int, int]] | None] = contextvars.ContextVar(
    "row_rng_ctx", default=None,
)
_TRUTHY = frozenset({"1", "true", "yes", "on"})


def deterministic_row_rng_enabled() -> bool:
    return os.environ.get("TPS_DETERMINISTIC_ROW_RNG", "").strip().lower() in _TRUTHY


@contextlib.contextmanager
def row_rng_context(
    master_seed: int,
    mc_step: int,
    global_row_offset: int = 0,
    *,
    _call_counts: dict[int, int] | None = None,
) -> Iterator[None]:
    """Set the row-RNG context for one batched ``generate_suffix`` call."""
    counts = {} if _call_counts is None else _call_counts
    token = _CTX.set((int(master_seed), int(mc_step), int(global_row_offset), counts))
    try:
        yield
    finally:
        _CTX.reset(token)


def current_row_rng_offset() -> int | None:
    """Global row offset for the active context, or ``None`` if unset."""
    ctx = _CTX.get()
    return None if ctx is None else int(ctx[2])


@contextlib.contextmanager
def row_rng_chunk_context(
    master_seed: int | None,
    mc_step: int | None,
    local_start: int,
) -> Iterator[None]:
    """Per-chunk context: ``existing_offset + local_start``.

    DDP wraps a shard in ``row_rng_context(..., shard.indices[0])``. Local
    chunks must add ``local_start`` to that base instead of resetting to 0, and
    share the per-row step draw counter so consecutive diffusion steps advance
    independently of local chunking.
    """
    if master_seed is None or mc_step is None:
        yield
        return
    outer = _CTX.get()
    base = 0 if outer is None else int(outer[2])
    counts = None if outer is None else outer[3]
    offset = base + int(local_start)
    with row_rng_context(int(master_seed), int(mc_step), offset, _call_counts=counts):
        yield


def fill_standard_normal(z: torch.Tensor) -> torch.Tensor:
    """Fill *z* in place with N(0,1), using per-row step-indexed seeds when context is set."""
    ctx = _CTX.get()
    if ctx is None or not deterministic_row_rng_enabled():
        z.copy_(torch.randn_like(z))
        return z
    master_seed, mc_step, offset, counts = ctx
    b = int(z.shape[0])
    for row in range(b):
        global_row = offset + row
        call_idx = counts.get(global_row, 0)
        counts[global_row] = call_idx + 1
        seed = derive_row_seed(master_seed, mc_step, global_row, call_idx)
        gen = torch.Generator(device=z.device)
        gen.manual_seed(seed)
        z[row] = torch.randn(z[row].shape, device=z.device, dtype=z.dtype, generator=gen)
    return z
