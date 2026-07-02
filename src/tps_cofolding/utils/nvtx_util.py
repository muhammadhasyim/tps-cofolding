"""Optional NVTX profiling ranges (no-op when NVTX is unavailable)."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator


@contextlib.contextmanager
def nvtx_range(name: str) -> Iterator[None]:
    """Context manager marking a named range for NVIDIA profilers."""
    del name
    yield
