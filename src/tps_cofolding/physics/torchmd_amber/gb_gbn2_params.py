"""GBNeck2 per-particle and global parameter caches for pure-torch GB99dms."""

from __future__ import annotations

import dataclasses

import torch


@dataclasses.dataclass
class GBNeck2ParticleCache:
    """Per-particle GBNeck2 parameters in Boltz order."""

    charge_e: torch.Tensor  # (N,) elementary charge (GB-effective)
    or_nm: torch.Tensor  # (N,) offset radius (nm)
    sr_nm: torch.Tensor  # (N,) scaled offset radius (nm)
    alpha: torch.Tensor  # (N,) Born tanh polynomial α
    beta: torch.Tensor  # (N,) Born tanh polynomial β
    gamma: torch.Tensor  # (N,) Born tanh polynomial γ
    radindex: torch.Tensor  # (N,) long, neck lookup index
    charge_scale: torch.Tensor  # (N,) GB99dms charge scaling vs nonbonded
    n_boltz: int

    @property
    def device(self) -> torch.device:
        return self.charge_e.device


@dataclasses.dataclass(frozen=True)
class GBNeck2GlobalCache:
    """Global GBNeck2 / ACE parameters."""

    solute_dielectric: float
    solvent_dielectric: float
    kappa_per_nm: float
    offset_nm: float
    neck_scale: float
    neck_cut_nm: float
    sa_factor: float
    probe_radius_nm: float
    m0_table: torch.Tensor  # (21, 21)
    d0_table: torch.Tensor  # (21, 21)


__all__ = [
    "GBNeck2GlobalCache",
    "GBNeck2ParticleCache",
]
