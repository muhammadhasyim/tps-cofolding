"""Heavy atoms of a model structure, in the order the model writes them."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from tps_cofolding.forcefields._optional import require

#: (residue number, residue name or "LIG", atom name, element) of one heavy atom
HeavyAtom = tuple[int, str, str, str]


def read_heavy_atoms(path: str | Path) -> tuple[list[HeavyAtom], np.ndarray]:
    """Heavy atoms of an mmCIF file in file order and their coordinates (n, 3) in Å.

    Every residue of a chain that holds no amino acid is named ``"LIG"`` (a small molecule, a nucleotide, an ion),
    so that code working on the atom list can tell the polypeptide from the rest without knowing residue names.
    """
    gemmi = require("gemmi", "reading model structures")
    st = gemmi.read_structure(str(path))
    st.remove_hydrogens()
    atoms: list[HeavyAtom] = []
    xyz: list[list[float]] = []
    for chain in st[0]:
        polymer = any(gemmi.find_tabulated_residue(r.name).is_amino_acid() for r in chain)
        for r in chain:
            for a in r:
                atoms.append((r.seqid.num, r.name if polymer else "LIG", a.name, a.element.name))
                xyz.append(a.pos.tolist())
    return atoms, np.array(xyz)


def residue_names(path: str | Path) -> list[str]:
    """The true residue name of every heavy atom, in the order of :func:`read_heavy_atoms`."""
    gemmi = require("gemmi", "reading model structures")
    st = gemmi.read_structure(str(path))
    st.remove_hydrogens()
    return [r.name for chain in st[0] for r in chain for _ in r]
