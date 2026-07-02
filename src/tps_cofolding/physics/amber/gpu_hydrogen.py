"""AMBER teacher wrapper around GPU hydrogen placement helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from tps_cofolding.physics.gpu_hydrogen import (
    HydrogenTopology,
    build_hydrogen_topology,
    place_hydrogens,
)


@dataclass
class CachedHydrogenPlacer:
    """Cache OpenMM all-atom topology geometry and place H atoms on GPU."""

    topology: HydrogenTopology

    @classmethod
    def from_openmm(
        cls,
        positions_nm: np.ndarray,
        all_z: np.ndarray,
        heavy_mask: np.ndarray,
        *,
        device: torch.device | str,
    ) -> "CachedHydrogenPlacer":
        pos_angstrom = torch.as_tensor(positions_nm, dtype=torch.float32, device=device) * 10.0
        topology = build_hydrogen_topology(pos_angstrom, all_z, heavy_mask).to(device=device)
        return cls(topology=topology)

    @property
    def n_heavy(self) -> int:
        return self.topology.n_heavy

    @property
    def n_all(self) -> int:
        return self.topology.n_all

    @property
    def heavy_mask(self) -> torch.Tensor:
        return self.topology.heavy_mask

    @property
    def all_z(self) -> torch.Tensor:
        return self.topology.all_z

    def place(self, heavy_coords_angstrom: torch.Tensor) -> torch.Tensor:
        return place_hydrogens(heavy_coords_angstrom, self.topology)
