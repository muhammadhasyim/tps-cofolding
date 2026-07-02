"""Assembled pure-torch GB99dms (a99SB-disp + GBNeck2) force field."""

from __future__ import annotations

import torch

from tps_cofolding.physics.amber.bonded_energy import (
    _bonded_term_scalar_energies,
    bonded_forces_torch,
)
from tps_cofolding.physics.torchmd_amber.gb_gbn2 import (
    gb_gbn2_energy_torch,
    gb_gbn2_forces_torch,
)
from tps_cofolding.physics.torchmd_amber.gb99dms_params import TorchGB99dmsParams
from tps_cofolding.physics.torchmd_amber.nonbonded import (
    nonbonded_energy_torch,
    nonbonded_forces_torch,
)
from tps_cofolding.physics.torchmd_amber.pair_tiles import PairTileWorkspace

_ANGSTROM_TO_NM = 0.1


class TorchGB99dmsForceField:
    """Evaluate bonded + nonbonded + GBNeck2 energies/forces from baked parameters."""

    def __init__(
        self,
        params: TorchGB99dmsParams,
        *,
        dtype: torch.dtype = torch.float64,
        tile_size: int = 256,
    ) -> None:
        self.params = params
        self.dtype = dtype
        self.tile_size = tile_size

    def to(self, device: torch.device | str) -> TorchGB99dmsForceField:
        return TorchGB99dmsForceField(
            self.params.to(device, dtype=self.dtype),
            dtype=self.dtype,
            tile_size=self.tile_size,
        )

    def _cast_coords(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype != self.dtype:
            return x.to(dtype=self.dtype)
        return x

    def _pair_workspace(self, x: torch.Tensor) -> PairTileWorkspace:
        n = self.params.n_boltz
        coords_nm = x[:, :n, :] * _ANGSTROM_TO_NM
        return PairTileWorkspace(coords_nm=coords_nm, tile_size=self.tile_size)

    def energy_terms(
        self,
        x_boltz: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Per-term scalar energies ``(B,)`` in eV."""
        x = self._cast_coords(x_boltz)
        bonded = _bonded_term_scalar_energies(self.params.bonded, x)
        workspace = self._pair_workspace(x)
        nonbond = nonbonded_energy_torch(
            self.params.nonbonded,
            self.params.exceptions,
            self.params.exclusions,
            x,
            tile_size=self.tile_size,
            workspace=workspace,
        )
        gb = gb_gbn2_energy_torch(
            self.params.gb_particles,
            self.params.gb_globals,
            x,
            tile_size=self.tile_size,
            workspace=workspace,
        )
        total = bonded["bond"] + bonded["angle"] + bonded["torsion"] + nonbond + gb
        return {
            "bond": bonded["bond"],
            "angle": bonded["angle"],
            "torsion": bonded["torsion"],
            "nonbond": nonbond,
            "gb": gb,
            "total": total,
        }

    def total_energy(self, x_boltz: torch.Tensor) -> torch.Tensor:
        """Total scalar energy ``(B,)`` eV."""
        return self.energy_terms(x_boltz)["total"]

    def force_terms(
        self,
        x_boltz: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Per-term forces ``(B, N, 3)`` eV/Å (ASE sign)."""
        x = self._cast_coords(x_boltz)
        if x.requires_grad:
            terms_e = self.energy_terms(x)
            forces: dict[str, torch.Tensor] = {}
            for name, energy in terms_e.items():
                if name == "total":
                    continue
                grad = torch.autograd.grad(
                    energy.sum(),
                    x,
                    create_graph=True,
                    retain_graph=True,
                )[0]
                forces[name] = -grad
            forces["total"] = sum(forces.values())
            return forces

        bonded = bonded_forces_torch(self.params.bonded, x)
        workspace = self._pair_workspace(x) if not x.requires_grad else None
        nonbond = nonbonded_forces_torch(
            self.params.nonbonded,
            self.params.exceptions,
            self.params.exclusions,
            x,
            tile_size=self.tile_size,
            workspace=workspace,
        )
        gb = gb_gbn2_forces_torch(
            self.params.gb_particles,
            self.params.gb_globals,
            x,
            tile_size=self.tile_size,
        )
        total = bonded["bond"] + bonded["angle"] + bonded["torsion"] + nonbond + gb
        return {
            "bond": bonded["bond"],
            "angle": bonded["angle"],
            "torsion": bonded["torsion"],
            "nonbond": nonbond,
            "gb": gb,
            "total": total,
        }

    def total_forces(self, x_boltz: torch.Tensor) -> torch.Tensor:
        """Total forces ``(B, N, 3)`` eV/Å."""
        x = self._cast_coords(x_boltz)
        if x.requires_grad:
            energy = self.energy_terms(x)["total"]
            grad = torch.autograd.grad(
                energy.sum(),
                x,
                create_graph=True,
                retain_graph=True,
            )[0]
            return -grad
        return self.force_terms(x_boltz)["total"]


__all__ = ["TorchGB99dmsForceField"]
