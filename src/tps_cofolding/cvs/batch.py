"""A CV function over a batch of structures, in chunks; whether a call records a sample or decides a move."""

from __future__ import annotations

import logging
from collections.abc import Callable
import torch
import contextlib
import contextvars
from collections.abc import Iterator

logger = logging.getLogger(__name__)


def _cv_batch_chunked(
    cv_fn: Callable[[torch.Tensor], torch.Tensor],
    terminals: torch.Tensor,
    *,
    chunk_size: int,
) -> torch.Tensor:
    """Evaluate ``cv_fn`` in mini-batches, halving ``chunk_size`` on OOM."""
    n_walkers = int(terminals.shape[0])
    parts: list[torch.Tensor] = []
    start = 0
    current = max(1, int(chunk_size))
    while start < n_walkers:
        size = min(current, n_walkers - start)
        try:
            raw = cv_fn(terminals[start : start + size])
            val = raw if isinstance(raw, torch.Tensor) else torch.as_tensor(raw)
            if val.ndim == 0 or int(val.shape[0]) != size:
                if size == 1:
                    parts.append(val.reshape(1, -1))
                    start += 1
                    continue
                current = 1
                continue
            parts.append(val.reshape(size, -1))
            start += size
        except RuntimeError:
            if size <= 1:
                raise
            current = max(1, size // 2)
            logger.warning(
                "_cv_batch: chunk size %s raised; retrying with %s",
                size,
                current,
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return torch.cat(parts, dim=0)


def _cv_batch(
    cv_fn: Callable[[torch.Tensor], torch.Tensor],
    terminals: torch.Tensor,
) -> torch.Tensor:
    """Evaluate ``cv_fn`` on walker terminals ``(R, N, 3) -> (R, D)``.

    Uses one batched call when ``cv_fn`` returns a leading axis of size ``R``.
    On ``RuntimeError`` (typically CUDA OOM) or a non-batch-safe return,
    evaluates mini-batches of size ``min(16, R)``, halving on further OOM
    down to per-walker ``(1, N, 3)`` slices.
    """
    if terminals.ndim == 2:
        terminals = terminals.unsqueeze(0)
    n_walkers = int(terminals.shape[0])
    try:
        raw = cv_fn(terminals)
        batched = raw if isinstance(raw, torch.Tensor) else torch.as_tensor(raw)
    except RuntimeError:
        # Defense in depth: a CV that cannot hold the full walker batch
        # (e.g. confidence OOM) should not take down the run. Retry in
        # shrinking mini-batches before the serial per-walker path.
        if n_walkers <= 1:
            raise
        logger.warning(
            "_cv_batch: batched cv_fn(terminals) raised; falling back to "
            "chunked evaluation",
            exc_info=True,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return _cv_batch_chunked(
            cv_fn,
            terminals,
            chunk_size=min(16, n_walkers),
        )
    if n_walkers == 1:
        return batched.reshape(1, -1)
    if batched.ndim >= 1 and int(batched.shape[0]) == n_walkers:
        return batched.reshape(n_walkers, -1)
    return _cv_batch_chunked(
        cv_fn,
        terminals,
        chunk_size=min(16, n_walkers),
    )


_COLLECTING: contextvars.ContextVar[bool] = contextvars.ContextVar("tps_cv_collecting", default=False)


@contextlib.contextmanager
def collecting_samples() -> Iterator[None]:
    """Mark the enclosed CV evaluations as the ones whose values get dumped."""
    token = _COLLECTING.set(True)
    try:
        yield
    finally:
        _COLLECTING.reset(token)


def collecting() -> bool:
    """Whether the current CV evaluation feeds the sample dumps."""
    return _COLLECTING.get()
