"""Number of function evaluations (NFE) accounting for fair cross-method comparisons.

Counts denoiser forward passes (primary cost unit for diffusion TPS). Use
:func:`reset_nfe_counter` at run start and :func:`snapshot_nfe` after phases.
"""

from __future__ import annotations

import json
import time
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "ComputeCostRecord",
    "get_nfe_counter",
    "increment_nfe",
    "iid_nfe_from_config",
    "reset_nfe_counter",
    "snapshot_nfe",
    "write_compute_cost_json",
]

_nfe_counter: ContextVar[int] = ContextVar("nfe_counter", default=0)
_wall_start: ContextVar[float | None] = ContextVar("nfe_wall_start", default=None)


@dataclass(frozen=True)
class ComputeCostRecord:
    """Serializable compute budget for a sampling run."""

    wall_seconds: float
    n_model_forwards: int
    n_samples: int
    method: str
    gpu_seconds: float = 0.0
    n_mc_rounds: int = 0
    n_replicas: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def reset_nfe_counter() -> None:
    """Reset the thread-local NFE counter and wall-clock origin."""
    _nfe_counter.set(0)
    _wall_start.set(time.monotonic())


def increment_nfe(count: int = 1) -> None:
    """Record ``count`` denoiser forward passes."""
    if count <= 0:
        return
    _nfe_counter.set(get_nfe_counter() + int(count))


def get_nfe_counter() -> int:
    return int(_nfe_counter.get())


def snapshot_nfe(
    *,
    method: str,
    n_samples: int = 0,
    n_mc_rounds: int = 0,
    n_replicas: int = 1,
) -> ComputeCostRecord:
    """Return a compute-cost snapshot using the current counter."""
    start = _wall_start.get()
    wall = time.monotonic() - start if start is not None else 0.0
    return ComputeCostRecord(
        wall_seconds=float(wall),
        n_model_forwards=get_nfe_counter(),
        n_samples=int(n_samples),
        method=str(method),
        n_mc_rounds=int(n_mc_rounds),
        n_replicas=int(n_replicas),
    )


def iid_nfe_from_config(
    *,
    n_samples: int,
    n_diffusion_steps: int,
    recycling_steps: int = 0,
) -> int:
    """Expected NFE for independent full-path samples (Boltz-style)."""
    steps = max(1, int(n_diffusion_steps))
    recycle = max(0, int(recycling_steps))
    return int(n_samples) * steps * (1 + recycle)


def write_compute_cost_json(path: Path | str, record: ComputeCostRecord) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record.to_dict(), indent=2) + "\n", encoding="utf-8")
    return out
