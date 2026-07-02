"""Topology helpers for AMARO bead assignment (kept separate to avoid import cycles)."""

from __future__ import annotations

import numpy as np

from tps_cofolding.physics.forcefield.bead_types import (
    AmaroBeadAssignment,
    assign_amaro_bead_types,
)

_Z_TO_ELEMENT: dict[int, str] = {
    1: "H",
    6: "C",
    7: "N",
    8: "O",
    9: "F",
    15: "P",
    16: "S",
    17: "Cl",
    35: "Br",
    53: "I",
}


def assign_amaro_bead_types_from_all_atom_topology(topo: object) -> AmaroBeadAssignment:
    """Build AMARO bead types aligned with ``AllAtomTopology`` atom ordering."""
    atom_keys = getattr(topo, "atom_keys", None)
    atomic_numbers = getattr(topo, "atomic_numbers", None)
    heavy_atom_mask = getattr(topo, "heavy_atom_mask", None)
    if atom_keys is None or atomic_numbers is None or heavy_atom_mask is None:
        raise TypeError("topo must provide atom_keys, atomic_numbers, heavy_atom_mask")
    elements = np.array(
        [_Z_TO_ELEMENT.get(int(z), "C") for z in np.asarray(atomic_numbers, dtype=np.int64)],
        dtype=str,
    )
    atom_names = np.array([key[2] for key in atom_keys], dtype=str)
    residue_names = getattr(topo, "residue_names", {}) or {}
    resnames = np.array(
        [residue_names.get((key[0], key[1]), "UNK") for key in atom_keys],
        dtype=str,
    )
    bonds = getattr(topo, "bonds", None)
    bond_arr = np.asarray(bonds, dtype=np.int64) if bonds is not None and len(bonds) else None
    assignment = assign_amaro_bead_types(
        elements=elements,
        atom_names=atom_names,
        resnames=resnames,
        bonds=bond_arr,
    )
    heavy_mask = np.asarray(heavy_atom_mask, dtype=bool)
    if heavy_mask.shape != assignment.heavy_mask.shape:
        raise ValueError(
            f"topology heavy_atom_mask shape {heavy_mask.shape} != "
            f"assignment shape {assignment.heavy_mask.shape}"
        )
    return AmaroBeadAssignment(z=assignment.z, heavy_mask=heavy_mask)
