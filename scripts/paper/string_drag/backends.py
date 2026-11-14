"""Energy functions on a model structure: ff14SB/GAFF with implicit solvent (OpenMM) and AMARO (PyTorch).

A backend exposes ``x0`` (all its atoms, Å), ``heavy`` (indices of the model's heavy atoms in the model's order) and
``energy_grad(x (n, 3) Å) -> (kcal/mol, kcal/mol/Å (n, 3))``.
"""
from __future__ import annotations

import numpy as np

KJ = 4.184


class AmberBackend:
    """ff14SB (GAFF for a ligand) in OBC2 implicit solvent; hydrogens are added by the existing energy code."""

    name = "amber"

    def __init__(self, cif: str, coords: np.ndarray, *, ligand: str | None = None, platform: str = "CPU"):
        import openmm.unit as unit

        from scripts.progress_report import amber_energy as AE

        self._unit = unit
        r = AE._relaxed(str(cif), np.asarray(coords, dtype=np.float64), with_ligand=ligand is not None, scored_ligand=ligand,
                        platform=platform, solvent="obc2")
        self.ctx = r["ctx"]
        self.forces = sorted({type(f).__name__ for f in r["system"].getForces()})
        self.heavy = np.array([r["source_map"][i] for i in range(len(coords))])
        pos = self.ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.angstrom)
        self.x0 = np.array(pos, dtype=np.float64)
        self.lig_in_ff = bool(r["lig_in_ff"])

    def energy_grad(self, x: np.ndarray):
        u = self._unit
        self.ctx.setPositions(np.asarray(x, dtype=np.float64) * 0.1)
        st = self.ctx.getState(getEnergy=True, getForces=True)
        e = st.getPotentialEnergy().value_in_unit(u.kilocalorie_per_mole)
        f = st.getForces(asNumpy=True).value_in_unit(u.kilocalorie_per_mole / u.angstrom)
        return float(e), -np.asarray(f, dtype=np.float64)


class AmaroBackend:
    """AMARO on the heavy atoms it scores (protein); other atoms feel no force."""

    name = "amaro"

    def __init__(self, cif: str, coords: np.ndarray, *, device: str = "cpu"):
        import torch

        from tps_cofolding.physics.cv import amaro_energy as ae
        from tps_cofolding.physics.cv.live_atoms import LiveAtomTable

        self._torch = torch
        from scripts.paper.string_drag.systems import read_cif

        # bead types depend on the topology only; the table is checked against the template's own coordinates
        table = LiveAtomTable.from_mmcif(str(cif), read_cif(cif)[1])
        z, mask = ae.amaro_bead_types(table)
        self.ev = ae.AmaroEvaluator(z, mask, device=device)
        self.idx = np.flatnonzero(np.asarray(mask, dtype=bool))
        self.x0 = np.array(coords, dtype=np.float64)
        self.heavy = np.arange(len(coords))
        self.device = device

    def energy_grad(self, x: np.ndarray):
        t = self._torch
        pos = t.as_tensor(np.asarray(x)[self.idx], dtype=t.float32, device=self.device)
        u, g = self.ev._grad(pos, 1)
        grad = np.zeros_like(np.asarray(x, dtype=np.float64))
        grad[self.idx] = g.double().cpu().numpy() / KJ
        return float(u[0]) / KJ, grad
