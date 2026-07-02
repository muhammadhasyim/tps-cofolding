"""Self-conditioning configuration for Boltz endpoint rollouts."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SelfConditioningConfig:
    """Controls whether prior endpoint predictions feed back into the denoiser."""

    enabled: bool = False
    dropout: float = 0.5
