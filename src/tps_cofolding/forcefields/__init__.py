"""Physical energies of model structures: AMBER force fields through OpenMM, and AMARO.

``amber``      ff14SB / OL3 / GAFF 2.11 + AM1-BCC / OBC2: force-field files, ligand templates, parameter cache
``amaro``      AMARO as an energy function
``build``      from a model structure to a system: hydrogens, terminal repair, ligand parameters, atom maps,
               completeness check
``energy``     one interface for both: ``x0``, heavy-atom map, ``energy_grad(x) -> (kcal/mol, kcal/mol/Å)``
``structure``  heavy atoms of a model mmCIF

OpenMM, openmmforcefields, the OpenFF toolkit, gemmi and RDKit are optional (``pip install
tps-cofolding[forcefields]``); they are imported by the functions that use them, and importing this package needs
none of them. The names below are loaded on first use.
"""
from __future__ import annotations

from typing import Any

_EXPORTS = {
    "AmberInputs": "tps_cofolding.forcefields.amber",
    "AmberParameterError": "tps_cofolding.forcefields.amber",
    "ChemistryValidationError": "tps_cofolding.forcefields.amber",
    "AmberSystem": "tps_cofolding.forcefields.build",
    "build_system": "tps_cofolding.forcefields.build",
    "validate_system_completeness": "tps_cofolding.forcefields.build",
    "AmaroEnergy": "tps_cofolding.forcefields.amaro",
    "AmberEnergy": "tps_cofolding.forcefields.energy",
    "EnergyFunction": "tps_cofolding.forcefields.energy",
    "ModelAtoms": "tps_cofolding.forcefields.energy",
    "energy_function": "tps_cofolding.forcefields.energy",
    "MissingForceFieldDependency": "tps_cofolding.forcefields._optional",
    "read_heavy_atoms": "tps_cofolding.forcefields.structure",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        import importlib

        return getattr(importlib.import_module(_EXPORTS[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
