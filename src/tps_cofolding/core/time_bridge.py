"""Time-diffusion schedule bridge helpers (partial port)."""
from __future__ import annotations
from typing import Any

def is_time_diffusion_schedule(schedule: Any) -> bool:
    """Return True when *schedule* is a t-native TimeDiffusionSchedule."""
    return type(schedule).__name__ == "TimeDiffusionSchedule" or bool(
        getattr(schedule, "is_time_diffusion", False)
    )

__all__ = ["is_time_diffusion_schedule"]
