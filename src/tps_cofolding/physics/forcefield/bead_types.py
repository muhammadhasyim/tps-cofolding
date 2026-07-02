"""AMARO no-hydrogen bead-type assignment (12 learned embedding types)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "AMARO_BEAD_TYPE_MAP",
    "AmaroBeadAssignment",
    "assign_amaro_bead_types",
    "assign_amaro_bead_types_from_bonds",
    "amaro_bead_type_from_element_hcount",
]

# From third_party/amaro/data/mdcath_noh/utils.py (AMARO v1 training map).
AMARO_BEAD_TYPE_MAP: dict[str, int] = {
    "CH0": 1,
    "CH1": 2,
    "CH2": 3,
    "CH3": 4,
    "NH0": 5,
    "NH1": 6,
    "NH2": 7,
    "NH3": 8,
    "OH0": 9,
    "OH1": 10,
    "SH0": 11,
    "SH1": 12,
}

# Standard amino-acid heavy-atom H counts (template, protonation at pH 7).
_RESIDUE_HEAVY_H: dict[str, dict[str, int]] = {
    "ALA": {"N": 1, "CA": 1, "C": 0, "O": 0, "CB": 3},
    "ARG": {"N": 1, "CA": 1, "C": 0, "O": 0, "CB": 2, "CG": 2, "CD": 2, "NE": 2, "CZ": 0, "NH1": 2, "NH2": 2},
    "ASN": {"N": 1, "CA": 1, "C": 0, "O": 0, "CB": 2, "CG": 0, "OD1": 0, "ND2": 2},
    "ASP": {"N": 1, "CA": 1, "C": 0, "O": 0, "CB": 2, "CG": 0, "OD1": 0, "OD2": 0},
    "CYS": {"N": 1, "CA": 1, "C": 0, "O": 0, "CB": 2, "SG": 1},
    "GLN": {"N": 1, "CA": 1, "C": 0, "O": 0, "CB": 2, "CG": 2, "CD": 0, "OE1": 0, "NE2": 2},
    "GLU": {"N": 1, "CA": 1, "C": 0, "O": 0, "CB": 2, "CG": 2, "CD": 0, "OE1": 0, "OE2": 0},
    "GLY": {"N": 2, "CA": 2, "C": 0, "O": 0},
    "HIS": {"N": 1, "CA": 1, "C": 0, "O": 0, "CB": 2, "CG": 0, "ND1": 1, "CD2": 1, "CE1": 1, "NE2": 1},
    "HSD": {"N": 1, "CA": 1, "C": 0, "O": 0, "CB": 2, "CG": 0, "ND1": 1, "CD2": 1, "CE1": 1, "NE2": 0},
    "HSE": {"N": 1, "CA": 1, "C": 0, "O": 0, "CB": 2, "CG": 0, "ND1": 0, "CD2": 1, "CE1": 1, "NE2": 1},
    "HSP": {"N": 1, "CA": 1, "C": 0, "O": 0, "CB": 2, "CG": 0, "ND1": 1, "CD2": 1, "CE1": 1, "NE2": 1},
    "ILE": {"N": 1, "CA": 1, "C": 0, "O": 0, "CB": 1, "CG1": 2, "CG2": 3, "CD1": 3},
    "LEU": {"N": 1, "CA": 1, "C": 0, "O": 0, "CB": 2, "CG": 1, "CD1": 3, "CD2": 3},
    "LYS": {"N": 1, "CA": 1, "C": 0, "O": 0, "CB": 2, "CG": 2, "CD": 2, "CE": 2, "NZ": 3},
    "MET": {"N": 1, "CA": 1, "C": 0, "O": 0, "CB": 2, "CG": 2, "SD": 2, "CE": 3},
    "PHE": {"N": 1, "CA": 1, "C": 0, "O": 0, "CB": 2, "CG": 0, "CD1": 1, "CD2": 1, "CE1": 1, "CE2": 1, "CZ": 1},
    "PRO": {"N": 0, "CA": 1, "C": 0, "O": 0, "CB": 2, "CG": 2, "CD": 2},
    "SER": {"N": 1, "CA": 1, "C": 0, "O": 0, "CB": 2, "OG": 1},
    "THR": {"N": 1, "CA": 1, "C": 0, "O": 0, "CB": 1, "OG1": 1, "CG2": 3},
    "TRP": {"N": 1, "CA": 1, "C": 0, "O": 0, "CB": 2, "CG": 0, "CD1": 1, "CD2": 0, "NE1": 1, "CE2": 0, "CE3": 1, "CZ2": 1, "CZ3": 1, "CH2": 1},
    "TYR": {"N": 1, "CA": 1, "C": 0, "O": 0, "CB": 2, "CG": 0, "CD1": 1, "CD2": 1, "CE1": 1, "CE2": 1, "CZ": 0, "OH": 1},
    "VAL": {"N": 1, "CA": 1, "C": 0, "O": 0, "CB": 1, "CG1": 3, "CG2": 3},
    # N-terminal protonation (extra backbone amide H).
    "NTER": {"N": 2, "CA": 1, "C": 0, "O": 0},
    # C-terminal carboxylate.
    "CTER": {"C": 0, "O": 0, "OXT": 0},
    # ACE / NME caps (CHARMM naming in AMARO ff_proteins fixtures).
    "ACE": {"C": 0, "O": 0, "CH3": 3},
    "NME": {"N": 0, "C": 0, "H": 0},
    "NHE": {"N": 2, "HN1": 1, "HN2": 1},
}

# Atom-name aliases seen in capped peptides (map to template keys above).
_ATOM_NAME_ALIASES: dict[str, str] = {
    "CAY": "C",
    "CY": "C",
    "OY": "O",
    "NY": "N",
    "HY": "H",
    "CAT": "CA",
    "OXT": "OXT",
    "OT1": "O",
    "OT2": "OXT",
}


def amaro_bead_type_from_element_hcount(element: str, n_h: int) -> int:
    """Map heavy element + templated H count to AMARO embedding index (1..12)."""
    el = element.strip().upper()
    if el == "H":
        raise ValueError("hydrogen atoms are excluded from AMARO bead types")
    key = f"{el}H{n_h}"
    if key not in AMARO_BEAD_TYPE_MAP:
        # Fallback: treat unknown as CH0-like carbon or element-H0.
        if el == "C":
            return AMARO_BEAD_TYPE_MAP["CH0"]
        if el == "N":
            return AMARO_BEAD_TYPE_MAP["NH0"]
        if el == "O":
            return AMARO_BEAD_TYPE_MAP["OH0"]
        if el == "S":
            return AMARO_BEAD_TYPE_MAP["SH0"]
        return AMARO_BEAD_TYPE_MAP["CH0"]
    return AMARO_BEAD_TYPE_MAP[key]


@dataclass(frozen=True)
class AmaroBeadAssignment:
    """Per-atom AMARO bead types aligned with heavy-atom coordinates."""

    z: np.ndarray
    """``(N,)`` int64 AMARO bead types (not atomic numbers)."""

    heavy_mask: np.ndarray
    """``(N,)`` bool mask of heavy atoms included in ``z``."""


def _normalize_atom_name(atom_name: str) -> str:
    key = str(atom_name).strip().upper()
    return _ATOM_NAME_ALIASES.get(key, key)


def _template_h_count(res_key: str, atom_key: str) -> int:
    res_key = str(res_key).strip().upper()
    atom_key = _normalize_atom_name(atom_key)
    tmpl = _RESIDUE_HEAVY_H.get(res_key) or _RESIDUE_HEAVY_H.get(res_key[:3], {})
    return int(tmpl.get(atom_key, 0))


def assign_amaro_bead_types_from_bonds(
    *,
    elements: np.ndarray,
    bonds: np.ndarray,
) -> AmaroBeadAssignment:
    """Assign bead types by counting bonded hydrogens (AMARO ``noh_map`` logic)."""
    elements = np.asarray(elements, dtype=str)
    n = int(elements.size)
    heavy_mask = np.array([e.upper() not in {"H", "D"} for e in elements], dtype=bool)
    z = np.zeros(n, dtype=np.int64)
    bonds_arr = np.asarray(bonds, dtype=np.int64)
    if bonds_arr.ndim != 2 or bonds_arr.shape[1] != 2:
        raise ValueError("bonds must be (M, 2) integer pairs")
    for i in range(n):
        if not heavy_mask[i]:
            continue
        el = str(elements[i]).strip().upper()
        n_h = 0
        for bond in bonds_arr:
            if i not in bond:
                continue
            j = int(bond[0] if bond[1] == i else bond[1])
            if str(elements[j]).strip().upper() in {"H", "D"}:
                n_h += 1
        z[i] = amaro_bead_type_from_element_hcount(el, n_h)
    return AmaroBeadAssignment(z=z, heavy_mask=heavy_mask)


def assign_amaro_bead_types(
    *,
    elements: np.ndarray,
    atom_names: np.ndarray | None = None,
    resnames: np.ndarray | None = None,
    h_counts: np.ndarray | None = None,
    bonds: np.ndarray | None = None,
) -> AmaroBeadAssignment:
    """Assign AMARO bead types for a heavy-atom-only structure.

    Parameters
    ----------
    elements:
        Element symbols per atom (``(N,)``), hydrogens should already be absent.
    atom_names:
        Optional atom names (``(N,)``) for residue-template lookup.
    resnames:
        Optional residue names (``(N,)``) for template H-count lookup.
    h_counts:
        Optional explicit H-count per heavy atom; overrides template lookup.
    """
    elements = np.asarray(elements, dtype=str)
    n = int(elements.size)
    heavy_mask = np.array([e.upper() not in {"H", "D"} for e in elements], dtype=bool)
    z = np.zeros(n, dtype=np.int64)
    names = None if atom_names is None else np.asarray(atom_names, dtype=str)
    resn = None if resnames is None else np.asarray(resnames, dtype=str)
    hc = None if h_counts is None else np.asarray(h_counts, dtype=np.int64)

    for i in range(n):
        if not heavy_mask[i]:
            continue
        el = str(elements[i]).strip().upper()
        n_h = 0
        if hc is not None:
            n_h = int(hc[i])
        elif bonds is not None:
            n_h = 0
            for bond in np.asarray(bonds, dtype=np.int64):
                if i not in bond:
                    continue
                j = int(bond[0] if bond[1] == i else bond[1])
                if str(elements[j]).strip().upper() in {"H", "D"}:
                    n_h += 1
        elif names is not None and resn is not None:
            res_key = str(resn[i]).strip().upper()
            atom_key = str(names[i]).strip().upper()
            n_h = _template_h_count(res_key, atom_key)
        z[i] = amaro_bead_type_from_element_hcount(el, n_h)
    return AmaroBeadAssignment(z=z, heavy_mask=heavy_mask)
