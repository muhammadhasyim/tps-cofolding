"""Tell CVs whether the sampler is recording samples or just deciding moves.

A OneOPES round evaluates the CV vector many times -- on shooting candidates,
exchange partners and per-replica refreshes -- but only the once-per-round
collection call feeds the sample dumps. Dump-only CVs that are expensive and
never steer the sampler (AMARO forces and Laplacians) can skip the other
calls: they check :func:`collecting` and return NaN placeholders outside
:func:`collecting_samples`. Bias CVs are unaffected (they always compute).
"""

from __future__ import annotations

import contextlib
import contextvars
from collections.abc import Iterator

__all__ = ["collecting", "collecting_samples"]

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
