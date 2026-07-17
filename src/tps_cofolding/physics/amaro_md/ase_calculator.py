"""ASE calculator backed by :class:`~tps_cofolding.physics.forcefield.amaro.AmaroEnergyFunction`."""

from __future__ import annotations

import numpy as np
import torch
from ase.calculators.calculator import Calculator, all_changes

from tps_cofolding.physics.forcefield.amaro import AmaroEnergyFunction

KJ_PER_MOL_TO_EV = 1.0 / 96.4853321233100184

__all__ = ["AmaroCalculator"]


class AmaroCalculator(Calculator):
    """Evaluate AMARO energies and forces for heavy-atom coordinates in Å."""

    implemented_properties = ["energy", "forces"]

    def __init__(self, scorer: AmaroEnergyFunction, **kwargs) -> None:
        super().__init__(**kwargs)
        self.scorer = scorer

    def calculate(
        self,
        atoms=None,
        properties: list[str] | None = None,
        system_changes=all_changes,
    ) -> None:
        super().calculate(atoms, properties, system_changes)
        if atoms is None:
            raise ValueError("atoms is required")
        pos_ang = torch.tensor(
            atoms.get_positions(),
            dtype=torch.float32,
            device=self.scorer.device,
        ).unsqueeze(0)
        energy_kj, forces_kj = self.scorer.energy_and_forces(pos_ang)
        self.results["energy"] = float(energy_kj[0].detach().cpu()) * KJ_PER_MOL_TO_EV
        self.results["forces"] = (
            forces_kj.detach().cpu().numpy().astype(np.float64) * KJ_PER_MOL_TO_EV
        )
