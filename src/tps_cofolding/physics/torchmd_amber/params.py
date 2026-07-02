"""Serializable TorchMD AMBER+OBC2 parameter artifact (Boltz order, eV/Å)."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tps_cofolding.physics.amber.bonded_energy import (
    BondedInteractionCache,
    NonbondedExceptionCache,
)


@dataclasses.dataclass
class NonbondedParticleCache:
    """Per-particle NonbondedForce parameters in Boltz order."""

    charge_e: torch.Tensor  # (N,) elementary charge
    sigma_nm: torch.Tensor  # (N,) nm
    epsilon_kj: torch.Tensor  # (N,) kJ/mol
    n_boltz: int

    @property
    def device(self) -> torch.device:
        return self.charge_e.device


@dataclasses.dataclass
class GBParticleCache:
    """Per-particle OBC2 GB parameters in Boltz order (OpenMM nm / e units)."""

    charge_e: torch.Tensor  # (N,)
    or_nm: torch.Tensor  # offset radius (nm)
    sr_nm: torch.Tensor  # scaled offset radius (nm)
    n_boltz: int

    @property
    def device(self) -> torch.device:
        return self.charge_e.device


@dataclasses.dataclass(frozen=True)
class GBGlobalCache:
    """Global GB / ACE parameters (dimensionless except kappa in 1/nm)."""

    solute_dielectric: float
    solvent_dielectric: float
    kappa_per_nm: float
    offset_nm: float
    ace_surface_tension: float
    gb_model: str = "OBC2"


def build_excl_mask(
    excl_i: torch.Tensor,
    excl_j: torch.Tensor,
    n_boltz: int,
    device: torch.device | str,
) -> torch.Tensor:
    """Symmetric ``(n, n)`` bool mask: ``True`` for OpenMM exception pairs."""
    dev = torch.device(device)
    mask = torch.zeros(n_boltz, n_boltz, dtype=torch.bool, device=dev)
    if excl_i.numel() > 0:
        mask[excl_i, excl_j] = True
        mask[excl_j, excl_i] = True
    return mask


@dataclasses.dataclass
class NonbondedExclusionCache:
    """All NonbondedForce exception index pairs (includes zero-energy 1-2/1-3)."""

    excl_i: torch.Tensor
    excl_j: torch.Tensor
    excl_mask: torch.Tensor  # (n, n) symmetric bool, baked for GPU lookup
    n_boltz: int

    @property
    def device(self) -> torch.device:
        return self.excl_i.device


@dataclasses.dataclass
class TorchAmberGBParams:
    """Complete baked AMBER+OBC2 system parameters for pure-torch scoring."""

    bonded: BondedInteractionCache
    exceptions: NonbondedExceptionCache
    exclusions: NonbondedExclusionCache
    nonbonded: NonbondedParticleCache
    gb_particles: GBParticleCache
    gb_globals: GBGlobalCache
    boltz_to_omm: np.ndarray
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)

    @property
    def n_boltz(self) -> int:
        return self.bonded.n_boltz

    @property
    def device(self) -> torch.device:
        return self.bonded.device

    def freeze_force_field(self) -> TorchAmberGBParams:
        """Ensure baked FF tensors never accumulate autograd history."""
        for cache in (
            self.bonded,
            self.exceptions,
            self.exclusions,
            self.nonbonded,
            self.gb_particles,
        ):
            for fld in dataclasses.fields(cache):
                val = getattr(cache, fld.name)
                if isinstance(val, torch.Tensor):
                    val.requires_grad_(False)
        return self

    def to(
        self,
        device: torch.device | str,
        *,
        dtype: torch.dtype | None = None,
    ) -> TorchAmberGBParams:
        """Move all tensor caches to ``device`` (optional dtype cast)."""
        dev = torch.device(device)

        def _mv(t: torch.Tensor) -> torch.Tensor:
            out = t.to(dev)
            return out.to(dtype) if dtype is not None else out

        bonded = BondedInteractionCache(
            bond_i=self.bonded.bond_i.to(dev),
            bond_j=self.bonded.bond_j.to(dev),
            bond_r0=_mv(self.bonded.bond_r0),
            bond_k=_mv(self.bonded.bond_k),
            ang_i=self.bonded.ang_i.to(dev),
            ang_j=self.bonded.ang_j.to(dev),
            ang_k=self.bonded.ang_k.to(dev),
            ang_theta0=_mv(self.bonded.ang_theta0),
            ang_k_force=_mv(self.bonded.ang_k_force),
            tor_i=self.bonded.tor_i.to(dev),
            tor_j=self.bonded.tor_j.to(dev),
            tor_k=self.bonded.tor_k.to(dev),
            tor_l=self.bonded.tor_l.to(dev),
            tor_per=_mv(self.bonded.tor_per),
            tor_phase=_mv(self.bonded.tor_phase),
            tor_k_force=_mv(self.bonded.tor_k_force),
            n_boltz=self.bonded.n_boltz,
        )
        exceptions = NonbondedExceptionCache(
            exc_i=self.exceptions.exc_i.to(dev),
            exc_j=self.exceptions.exc_j.to(dev),
            exc_chargeprod=_mv(self.exceptions.exc_chargeprod),
            exc_sigma_nm=_mv(self.exceptions.exc_sigma_nm),
            exc_epsilon=_mv(self.exceptions.exc_epsilon),
            n_boltz=self.exceptions.n_boltz,
        )
        exclusions = NonbondedExclusionCache(
            excl_i=self.exclusions.excl_i.to(dev),
            excl_j=self.exclusions.excl_j.to(dev),
            excl_mask=self.exclusions.excl_mask.to(dev),
            n_boltz=self.exclusions.n_boltz,
        )
        nonbonded = NonbondedParticleCache(
            charge_e=_mv(self.nonbonded.charge_e),
            sigma_nm=_mv(self.nonbonded.sigma_nm),
            epsilon_kj=_mv(self.nonbonded.epsilon_kj),
            n_boltz=self.nonbonded.n_boltz,
        )
        gb_particles = GBParticleCache(
            charge_e=_mv(self.gb_particles.charge_e),
            or_nm=_mv(self.gb_particles.or_nm),
            sr_nm=_mv(self.gb_particles.sr_nm),
            n_boltz=self.gb_particles.n_boltz,
        )
        return TorchAmberGBParams(
            bonded=bonded,
            exceptions=exceptions,
            exclusions=exclusions,
            nonbonded=nonbonded,
            gb_particles=gb_particles,
            gb_globals=self.gb_globals,
            boltz_to_omm=self.boltz_to_omm.copy(),
            metadata=dict(self.metadata),
        ).freeze_force_field()

    def save(self, path: Path | str) -> None:
        """Serialize to ``.pt`` (CPU tensors + numpy map)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "bonded": dataclasses.asdict(self._cache_to_cpu(self.bonded)),
            "exceptions": dataclasses.asdict(self._cache_to_cpu(self.exceptions)),
            "exclusions": dataclasses.asdict(self._cache_to_cpu(self.exclusions)),
            "nonbonded": dataclasses.asdict(self._cache_to_cpu(self.nonbonded)),
            "gb_particles": dataclasses.asdict(self._cache_to_cpu(self.gb_particles)),
            "gb_globals": dataclasses.asdict(self.gb_globals),
            "boltz_to_omm": self.boltz_to_omm,
            "metadata": self.metadata,
        }
        torch.save(payload, path)

    @classmethod
    def load(
        cls,
        path: Path | str,
        *,
        device: torch.device | str = "cpu",
    ) -> TorchAmberGBParams:
        """Load from ``.pt`` and place tensors on ``device``."""
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        dev = torch.device(device)

        def _t(x: Any) -> torch.Tensor:
            return torch.as_tensor(x, device=dev)

        bonded_d = payload["bonded"]
        bonded = BondedInteractionCache(
            bond_i=_t(bonded_d["bond_i"]).long(),
            bond_j=_t(bonded_d["bond_j"]).long(),
            bond_r0=_t(bonded_d["bond_r0"]),
            bond_k=_t(bonded_d["bond_k"]),
            ang_i=_t(bonded_d["ang_i"]).long(),
            ang_j=_t(bonded_d["ang_j"]).long(),
            ang_k=_t(bonded_d["ang_k"]).long(),
            ang_theta0=_t(bonded_d["ang_theta0"]),
            ang_k_force=_t(bonded_d["ang_k_force"]),
            tor_i=_t(bonded_d["tor_i"]).long(),
            tor_j=_t(bonded_d["tor_j"]).long(),
            tor_k=_t(bonded_d["tor_k"]).long(),
            tor_l=_t(bonded_d["tor_l"]).long(),
            tor_per=_t(bonded_d["tor_per"]),
            tor_phase=_t(bonded_d["tor_phase"]),
            tor_k_force=_t(bonded_d["tor_k_force"]),
            n_boltz=int(bonded_d["n_boltz"]),
        )
        exc_d = payload["exceptions"]
        exceptions = NonbondedExceptionCache(
            exc_i=_t(exc_d["exc_i"]).long(),
            exc_j=_t(exc_d["exc_j"]).long(),
            exc_chargeprod=_t(exc_d["exc_chargeprod"]),
            exc_sigma_nm=_t(exc_d["exc_sigma_nm"]),
            exc_epsilon=_t(exc_d["exc_epsilon"]),
            n_boltz=int(exc_d["n_boltz"]),
        )
        excl_d = payload["exclusions"]
        excl_i = _t(excl_d["excl_i"]).long()
        excl_j = _t(excl_d["excl_j"]).long()
        n_excl = int(excl_d["n_boltz"])
        if "excl_mask" in excl_d:
            excl_mask = _t(excl_d["excl_mask"]).bool()
        else:
            excl_mask = build_excl_mask(excl_i, excl_j, n_excl, dev)
        exclusions = NonbondedExclusionCache(
            excl_i=excl_i,
            excl_j=excl_j,
            excl_mask=excl_mask,
            n_boltz=n_excl,
        )
        nb_d = payload["nonbonded"]
        nonbonded = NonbondedParticleCache(
            charge_e=_t(nb_d["charge_e"]),
            sigma_nm=_t(nb_d["sigma_nm"]),
            epsilon_kj=_t(nb_d["epsilon_kj"]),
            n_boltz=int(nb_d["n_boltz"]),
        )
        gb_d = payload["gb_particles"]
        gb_particles = GBParticleCache(
            charge_e=_t(gb_d["charge_e"]),
            or_nm=_t(gb_d["or_nm"]),
            sr_nm=_t(gb_d["sr_nm"]),
            n_boltz=int(gb_d["n_boltz"]),
        )
        gb_globals = GBGlobalCache(
            **{
                **payload["gb_globals"],
                "gb_model": payload["gb_globals"].get("gb_model", "OBC2"),
            }
        )
        return cls(
            bonded=bonded,
            exceptions=exceptions,
            exclusions=exclusions,
            nonbonded=nonbonded,
            gb_particles=gb_particles,
            gb_globals=gb_globals,
            boltz_to_omm=np.asarray(payload["boltz_to_omm"], dtype=np.int64),
            metadata=dict(payload.get("metadata") or {}),
        ).freeze_force_field()

    @staticmethod
    def _cache_to_cpu(obj: Any) -> Any:
        if not dataclasses.is_dataclass(obj):
            raise TypeError(f"unsupported cache type: {type(obj)}")
        updates = {}
        for fld in dataclasses.fields(obj):
            val = getattr(obj, fld.name)
            if isinstance(val, torch.Tensor):
                updates[fld.name] = val.detach().cpu()
        return dataclasses.replace(obj, **updates)


__all__ = [
    "GBGlobalCache",
    "GBParticleCache",
    "NonbondedExclusionCache",
    "NonbondedParticleCache",
    "TorchAmberGBParams",
    "build_excl_mask",
]
