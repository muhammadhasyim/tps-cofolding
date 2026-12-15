"""AMARO, a machine-learned coarse-grained potential of proteins, as an energy function of a model structure.

AMARO scores the heavy atoms of the polypeptide; every other atom (a ligand, a nucleotide, an ion) contributes
nothing and feels no force. This is a thin layer over the evaluator the sampler uses for its AMARO collective
variables: it fixes the bead types from the topology of a model structure and exposes energy and gradient in
kcal/mol and kcal/mol/Å for one structure at a time.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from tps_cofolding.forcefields.structure import read_heavy_atoms

#: kJ per kcal
KJ_PER_KCAL = 4.184


class AmaroEnergy:
    """AMARO on the heavy atoms it scores (protein); other atoms feel no force.

    Parameters
    ----------
    structure
        mmCIF file of the model, which gives the topology (bead types depend on the topology only).
    coords
        (n, 3) Å, the model's heavy atoms in the order of ``structure``; they are also the force-field atoms.
    device
        Torch device of the evaluator.
    checkpoint
        AMARO weights; ``None`` takes the file named by the environment variable ``TPS_AMARO_CKPT``.

    Attributes
    ----------
    x0 : (n, 3) Å, the starting coordinates.
    heavy : (n,), the identity map (model atom i is force-field atom i).
    scored : indices of the atoms AMARO scores.
    """

    name = "amaro"

    def __init__(self, structure: str | Path, coords: np.ndarray, *, device: str = "cpu",
                 checkpoint: str | Path | None = None) -> None:
        import torch

        from tps_cofolding.cvs import energy as ae
        from tps_cofolding.cvs.live_atoms import LiveAtomTable

        self._torch = torch
        # bead types depend on the topology only; the table is checked against the template's own coordinates
        table = LiveAtomTable.from_mmcif(str(structure), read_heavy_atoms(structure)[1])
        z, mask = ae.amaro_bead_types(table, reference_coords=np.asarray(coords, dtype=np.float64))
        self.evaluator = ae.AmaroEvaluator(z, mask, device=device, checkpoint=checkpoint)
        self.scored = np.flatnonzero(np.asarray(mask, dtype=bool))
        self.x0 = np.array(coords, dtype=np.float64)
        self.heavy = np.arange(len(coords))
        self.device = device

    def energy_grad(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        """Energy (kcal/mol) and gradient (kcal/mol/Å, (n, 3)) at ``x`` (n, 3) Å. The model runs in single
        precision."""
        t = self._torch
        pos = t.as_tensor(np.asarray(x)[self.scored], dtype=t.float32, device=self.device)
        u, g = self.evaluator._grad(pos, 1)  # noqa: SLF001 - energy and first derivative of one structure
        grad = np.zeros_like(np.asarray(x, dtype=np.float64))
        grad[self.scored] = g.double().cpu().numpy() / KJ_PER_KCAL
        return float(u[0]) / KJ_PER_KCAL, grad
