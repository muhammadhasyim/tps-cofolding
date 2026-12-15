"""TPSIntegrator: MCMC move policy (OpenMM Integrator analogue)."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["TPSIntegrator"]


@dataclass
class TPSIntegrator:
    temperature: float = 300.0  # kelvin
    reshuffle_prob: float = 0.0
    pcn_prob: float | None = None
    pcn_rho: float = 0.8
    pcn_augmentation: str = "pcn"
    refresh_initial_at_zero: bool | None = None
    shoot_min_frac: float = 0.0
    shoot_index_mode: str = "edm"
    shoot_edm_sigma_data: float | None = None
    shoot_p_zero: float = 0.02
    independent_shoot_index: bool = True
    seed: int | None = None

    @property
    def resolved_pcn_prob(self) -> float:
        if self.pcn_prob is not None:
            return float(self.pcn_prob)
        return max(0.0, 1.0 - float(self.reshuffle_prob))
