"""Deterministic per-row Brownian noise keyed by (round, global row index).

When ``TPS_DETERMINISTIC_ROW_RNG=1``, reverse-SDE steps draw each batch row's
noise from ``derive_row_seed(master_seed, mc_step, global_row_index)`` instead of
the global ``torch.randn`` stream. That makes a sharded multi-GPU rollout
bit-identical to a single-GPU run with the same master seed, which is the A/B
contract for Phase 2.
"""

from __future__ import annotations

import contextlib
import contextvars
import os
from collections.abc import Iterator

import torch

from tps_cofolding.utils.random_seeds import derive_row_seed

_CTX: contextvars.ContextVar[tuple[int, int, int] | None] = contextvars.ContextVar(
    "row_rng_ctx", default=None,
)
_TRUTHY = frozenset({"1", "true", "yes", "on"})


def deterministic_row_rng_enabled() -> bool:
    return os.environ.get("TPS_DETERMINISTIC_ROW_RNG", "").strip().lower() in _TRUTHY


@contextlib.contextmanager
def row_rng_context(
    master_seed: int, mc_step: int, global_row_offset: int = 0,
) -> Iterator[None]:
    """Set the row-RNG context for one batched ``generate_suffix`` call."""
    token = _CTX.set((int(master_seed), int(mc_step), int(global_row_offset)))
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
    chunks must add ``local_start`` to that base instead of resetting to 0.
    """
    if master_seed is None or mc_step is None:
        yield
        return
    base = current_row_rng_offset()
    offset = (0 if base is None else base) + int(local_start)
    with row_rng_context(int(master_seed), int(mc_step), offset):
        yield


def fill_standard_normal(z: torch.Tensor) -> torch.Tensor:
    """Fill *z* in place with N(0,1), using per-row seeds when context is set."""
    ctx = _CTX.get()
    if ctx is None or not deterministic_row_rng_enabled():
        z.copy_(torch.randn_like(z))
        return z
    master_seed, mc_step, offset = ctx
    b = int(z.shape[0])
    for row in range(b):
        seed = derive_row_seed(master_seed, mc_step, offset + row)
        gen = torch.Generator(device=z.device)
        gen.manual_seed(seed)
        z[row] = torch.randn(z[row].shape, device=z.device, dtype=z.dtype, generator=gen)
    return z
