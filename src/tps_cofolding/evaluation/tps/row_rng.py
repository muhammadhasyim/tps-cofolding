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
