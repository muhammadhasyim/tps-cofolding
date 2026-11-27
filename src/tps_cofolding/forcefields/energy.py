"""One interface for the physical energies a model structure is checked against.

An energy function is built on one model structure and exposes

    x0                    (n, 3) Å, all atoms of the force-field system at the start (hydrogens included)
    heavy                 (n_model,) index in ``x0`` of each heavy atom of the model, in the model's order;
                          -1 where the force field has no such atom
    energy_grad(x)        (n, 3) Å -> (energy in kcal/mol, gradient in kcal/mol/Å of shape (n, 3))

:class:`AmberEnergy` (ff14SB / OL3 / GAFF 2.11 in OBC2 implicit solvent, through OpenMM) and
:class:`~tps_cofolding.forcefields.amaro.AmaroEnergy` (AMARO, protein only, PyTorch) both provide it.
:class:`ModelAtoms` goes the other way: from the coordinates of the force field back to the model's heavy atoms,
on which collective variables are defined.
"""
from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from tps_cofolding.forcefields.amaro import AmaroEnergy
from tps_cofolding.forcefields.amber import AmberInputs

__all__ = ["AmaroEnergy", "AmberEnergy", "EnergyFunction", "ModelAtoms", "energy_function"]


@runtime_checkable
class EnergyFunction(Protocol):
    """What the adiabatic-mapping code needs from an energy, see the module documentation."""

    name: str
    x0: np.ndarray
    heavy: np.ndarray

    def energy_grad(self, x: np.ndarray) -> tuple[float, np.ndarray]: ...


class AmberEnergy:
    """ff14SB (OL3 for RNA, GAFF 2.11 with AM1-BCC charges for a ligand) in OBC2 implicit solvent.

    The system is built by :func:`tps_cofolding.forcefields.build.build_system` with ``solvent="obc2"``:
    hydrogens are added and relaxed with the heavy atoms fixed, and a methine hydrogen left on the wrong side of
    its carbon is put back (:func:`~tps_cofolding.forcefields.build.fix_methine_hydrogens`; the carbons concerned
    are listed in ``h_fixed``).

    Parameters
    ----------
    structure
        mmCIF file of the model (topology).
    coords
        (n_model, 3) Å, the model's heavy atoms in the order of ``structure``.
    ligand
        Residue name of the ligand of interest, or None for a structure that is scored as protein alone.
    platform
        OpenMM platform, ``"CPU"`` or ``"CUDA"``.
    inputs
        Ligand templates, parameter cache, RNA residue files and histidine variants.
    **build_options
        Passed to ``build_system`` (``scope``, ``nucleotide_state``, ``rna_5p_mode``, ``phe_ester_mode``, ...).
    """

    name = "amber"

    def __init__(self, structure: str | Path, coords: np.ndarray, *, ligand: str | None = None,
                 platform: str = "CPU", inputs: AmberInputs = AmberInputs(), **build_options) -> None:
        from tps_cofolding.forcefields._optional import require
        from tps_cofolding.forcefields.build import build_system, fix_methine_hydrogens

        self._unit = require("openmm").unit
        built = build_system(str(structure), np.asarray(coords, dtype=np.float64), with_ligand=ligand is not None,
                             scored_ligand=ligand, platform=platform, solvent="obc2", inputs=inputs, **build_options)
        self.built = built
        self.context = built.context
        self.forces = sorted({type(f).__name__ for f in built.system.getForces()})
        # -1: a model atom that the force-field system does not have (removed where the assembly forms a bond)
        self.heavy = np.array([built.source_map.get(i, -1) for i in range(len(coords))])
        pos = self.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(self._unit.angstrom)
        self.x0 = np.array(pos, dtype=np.float64)
        self.h_fixed = fix_methine_hydrogens(built.model.topology, self.x0)
        if self.h_fixed:
            self.context.setPositions(self.x0 * 0.1)
        self.ligand_in_force_field = bool(built.ligand_in_force_field)

    def energy_grad(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        """Potential energy (kcal/mol) and its gradient (kcal/mol/Å, (n, 3)) at ``x`` (n, 3) Å."""
        u = self._unit
        self.context.setPositions(np.asarray(x, dtype=np.float64) * 0.1)
        st = self.context.getState(getEnergy=True, getForces=True)
        e = st.getPotentialEnergy().value_in_unit(u.kilocalorie_per_mole)
        f = st.getForces(asNumpy=True).value_in_unit(u.kilocalorie_per_mole / u.angstrom)
        return float(e), -np.asarray(f, dtype=np.float64)


def energy_function(kind: str, structure: str | Path, coords: np.ndarray, **options) -> EnergyFunction:
    """``"amber"`` -> :class:`AmberEnergy`, ``"amaro"`` -> :class:`AmaroEnergy`, built on one model structure."""
    if kind == "amber":
        return AmberEnergy(structure, coords, **options)
    if kind == "amaro":
        return AmaroEnergy(structure, coords, **options)
    raise ValueError(f"unknown energy function {kind!r}; choose 'amber' or 'amaro'")


class ModelAtoms:
    """The model's heavy atoms read from the coordinates of a force-field system.

    ``heavy[i]`` is the force-field atom of model atom i, or -1 where the force field has none (for instance the
    carboxylate oxygen that an amino acid loses on forming an ester). Such an atom is carried at its starting
    offset from the nearest model atom that the force field does have, so bond checks and RMSDs still see it; a
    collective variable must not depend on it.

    Parameters
    ----------
    heavy
        (n_model,) the map of an energy function.
    xh0
        (n_model, 3) Å, the model's heavy atoms at the start.
    """

    def __init__(self, heavy: np.ndarray, xh0: np.ndarray) -> None:
        self.heavy = np.asarray(heavy)
        self.kept = self.heavy >= 0
        self.lost = np.nonzero(~self.kept)[0]
        kept_idx = np.nonzero(self.kept)[0]
        self.anchor = np.array([kept_idx[np.argmin(np.linalg.norm(xh0[kept_idx] - xh0[i], axis=1))] for i in self.lost], dtype=int)
        self.offset = xh0[self.lost] - xh0[self.anchor] if len(self.lost) else np.zeros((0, 3))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """(n, 3) coordinates of the force field -> (n_model, 3) heavy atoms of the model."""
        xh = np.empty((len(self.heavy), 3))
        xh[self.kept] = x[self.heavy[self.kept]]
        if len(self.lost):
            xh[self.lost] = xh[self.anchor] + self.offset
        return xh

    def jacobian(self, jh: np.ndarray, n: int) -> np.ndarray:
        """Derivatives with respect to model atoms (m, n_model, 3) -> with respect to force-field atoms (m, n, 3)."""
        if len(self.lost) and np.abs(jh[:, self.lost]).max() > 0.0:
            raise ValueError("a collective variable depends on a model atom that the force field does not have")
        jac = np.zeros((len(jh), n, 3))
        jac[:, self.heavy[self.kept]] = jh[:, self.kept]
        return jac
