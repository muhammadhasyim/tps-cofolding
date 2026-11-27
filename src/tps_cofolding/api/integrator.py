"""TPSIntegrator: MCMC move policy (OpenMM Integrator analogue)."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["TPSIntegrator"]


@dataclass
class TPSIntegrator:
    temperature: float = 300.0  # kelvin
    reshuffle_prob: float = 0.20
    shoot_min_frac: float = 0.0
    seed: int | None = None
