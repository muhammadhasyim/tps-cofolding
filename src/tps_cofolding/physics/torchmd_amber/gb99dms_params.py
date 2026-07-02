"""Serializable TorchMD GB99dms parameter artifact (Boltz order, eV/Å)."""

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
from tps_cofolding.physics.torchmd_amber.gb_gbn2_params import (
    GBNeck2GlobalCache,
    GBNeck2ParticleCache,
)
from tps_cofolding.physics.torchmd_amber.params import (
    NonbondedExclusionCache,
    NonbondedParticleCache,
    build_excl_mask,
)


@dataclasses.dataclass
class TorchGB99dmsParams:
    """Complete baked GB99dms system parameters for pure-torch scoring."""

    bonded: BondedInteractionCache
    exceptions: NonbondedExceptionCache
    exclusions: NonbondedExclusionCache
    nonbonded: NonbondedParticleCache
    gb_particles: GBNeck2ParticleCache
    gb_globals: GBNeck2GlobalCache
    boltz_to_omm: np.ndarray
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)

    @property
    def n_boltz(self) -> int:
        return self.bonded.n_boltz

    @property
    def device(self) -> torch.device:
        return self.bonded.device

    def freeze_force_field(self) -> TorchGB99dmsParams:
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
        for name in ("m0_table", "d0_table"):
            t = getattr(self.gb_globals, name)
            if isinstance(t, torch.Tensor):
                t.requires_grad_(False)
        return self

    def to(
        self,
        device: torch.device | str,
        *,
        dtype: torch.dtype | None = None,
    ) -> TorchGB99dmsParams:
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
        gb_particles = GBNeck2ParticleCache(
            charge_e=_mv(self.gb_particles.charge_e),
            or_nm=_mv(self.gb_particles.or_nm),
            sr_nm=_mv(self.gb_particles.sr_nm),
            alpha=_mv(self.gb_particles.alpha),
            beta=_mv(self.gb_particles.beta),
            gamma=_mv(self.gb_particles.gamma),
            radindex=self.gb_particles.radindex.to(dev),
            charge_scale=_mv(self.gb_particles.charge_scale),
            n_boltz=self.gb_particles.n_boltz,
        )
        gb_globals = GBNeck2GlobalCache(
            solute_dielectric=self.gb_globals.solute_dielectric,
            solvent_dielectric=self.gb_globals.solvent_dielectric,
            kappa_per_nm=self.gb_globals.kappa_per_nm,
            offset_nm=self.gb_globals.offset_nm,
            neck_scale=self.gb_globals.neck_scale,
            neck_cut_nm=self.gb_globals.neck_cut_nm,
            sa_factor=self.gb_globals.sa_factor,
            probe_radius_nm=self.gb_globals.probe_radius_nm,
            m0_table=_mv(self.gb_globals.m0_table),
            d0_table=_mv(self.gb_globals.d0_table),
        )
        return TorchGB99dmsParams(
            bonded=bonded,
            exceptions=exceptions,
            exclusions=exclusions,
            nonbonded=nonbonded,
            gb_particles=gb_particles,
            gb_globals=gb_globals,
            boltz_to_omm=self.boltz_to_omm.copy(),
            metadata=dict(self.metadata),
        ).freeze_force_field()

    def save(self, path: Path | str) -> None:
        """Serialize to ``.pt`` (CPU tensors + numpy map)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        gb_g = self.gb_globals
        payload = {
            "bonded": dataclasses.asdict(self._cache_to_cpu(self.bonded)),
            "exceptions": dataclasses.asdict(self._cache_to_cpu(self.exceptions)),
            "exclusions": dataclasses.asdict(self._cache_to_cpu(self.exclusions)),
            "nonbonded": dataclasses.asdict(self._cache_to_cpu(self.nonbonded)),
            "gb_particles": dataclasses.asdict(self._cache_to_cpu(self.gb_particles)),
            "gb_globals": {
                "solute_dielectric": gb_g.solute_dielectric,
                "solvent_dielectric": gb_g.solvent_dielectric,
                "kappa_per_nm": gb_g.kappa_per_nm,
                "offset_nm": gb_g.offset_nm,
                "neck_scale": gb_g.neck_scale,
                "neck_cut_nm": gb_g.neck_cut_nm,
                "sa_factor": gb_g.sa_factor,
                "probe_radius_nm": gb_g.probe_radius_nm,
                "m0_table": gb_g.m0_table.detach().cpu(),
                "d0_table": gb_g.d0_table.detach().cpu(),
            },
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
    ) -> TorchGB99dmsParams:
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
        gb_particles = GBNeck2ParticleCache(
            charge_e=_t(gb_d["charge_e"]),
            or_nm=_t(gb_d["or_nm"]),
            sr_nm=_t(gb_d["sr_nm"]),
            alpha=_t(gb_d["alpha"]),
            beta=_t(gb_d["beta"]),
            gamma=_t(gb_d["gamma"]),
            radindex=_t(gb_d["radindex"]).long(),
            charge_scale=_t(gb_d["charge_scale"]),
            n_boltz=int(gb_d["n_boltz"]),
        )
        gg_d = payload["gb_globals"]
        gb_globals = GBNeck2GlobalCache(
            solute_dielectric=float(gg_d["solute_dielectric"]),
            solvent_dielectric=float(gg_d["solvent_dielectric"]),
            kappa_per_nm=float(gg_d["kappa_per_nm"]),
            offset_nm=float(gg_d["offset_nm"]),
            neck_scale=float(gg_d["neck_scale"]),
            neck_cut_nm=float(gg_d["neck_cut_nm"]),
            sa_factor=float(gg_d["sa_factor"]),
            probe_radius_nm=float(gg_d["probe_radius_nm"]),
            m0_table=_t(gg_d["m0_table"]),
            d0_table=_t(gg_d["d0_table"]),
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


__all__ = ["TorchGB99dmsParams"]
