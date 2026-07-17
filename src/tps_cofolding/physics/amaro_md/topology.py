"""Heavy-atom (no-H) topology helpers for AMARO MD."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ase import Atoms

from ase.data import atomic_numbers

from tps_cofolding.physics.forcefield.bead_types import (
    AmaroBeadAssignment,
    assign_amaro_bead_types,
)

__all__ = [
    "AlanineDipeptideNoh",
    "load_alanine_dipeptide_noh",
    "load_noh_pdb",
]


@dataclass(frozen=True)
class AlanineDipeptideNoh:
    """Capped ACE-ALA-NME heavy-atom bundle for AMARO dynamics."""

    atoms: Atoms
    bead_assignment: AmaroBeadAssignment
    atom_keys: list[tuple[str, int, str]]
    source_pdb: Path


def _ase_symbol(atom_name: str, element: str) -> str:
    """Map protein atom labels to ASE chemical symbols (CA -> C, not calcium)."""
    name = str(atom_name).strip().upper()
    el = str(element).strip().upper()
    if name in {"CA", "CB", "CG", "CD", "CE", "CZ", "CH3", "CAY", "CAT", "CY"} or name.startswith("C"):
        return "C"
    if name in {"N", "NZ", "NE", "NH1", "NH2", "ND1", "NE2", "NY"} or (
        name.startswith("N") and not name.startswith("NA")
    ):
        return "N"
    if name in {"O", "OT1", "OT2", "OY", "OE1", "OE2", "OD1", "OD2", "OG", "OG1", "OH"} or name.startswith("O"):
        return "O"
    if name in {"S", "SG"} or name.startswith("S"):
        return "S"
    if el in atomic_numbers:
        return el
    return "C"


def _is_hydrogen(element: str, atom_name: str) -> bool:
    el = str(element).strip().upper()
    if el in {"H", "D"}:
        return True
    name = str(atom_name).strip().upper()
    if not name:
        return False
    # Amber/CHARMM names: HA, HB2, 1HH3, H, HN, etc.
    stripped = name.lstrip("0123456789")
    return stripped.startswith("H") and not stripped.startswith(("HE",))


def load_noh_pdb(pdb_path: Path | str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse an all-atom or no-H PDB and return heavy-atom arrays."""
    path = Path(pdb_path)
    elements: list[str] = []
    names: list[str] = []
    resnames: list[str] = []
    coords: list[list[float]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.startswith("ATOM"):
                continue
            atom_name = line[12:16].strip()
            resname = line[17:20].strip()
            element = line[76:78].strip()
            if not element:
                # Infer element from atom name when the element column is blank.
                stripped = atom_name.lstrip("0123456789").upper()
                if stripped.startswith(("CL", "BR", "CA", "NA", "MG", "ZN", "FE")):
                    element = stripped[:2] if stripped[:2] in {"CL", "BR", "CA", "NA", "MG", "ZN", "FE"} else stripped[0]
                else:
                    element = stripped[0] if stripped else atom_name[0]
            if _is_hydrogen(element, atom_name):
                continue
            elements.append(element)
            names.append(atom_name)
            resnames.append(resname)
            coords.append(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])],
            )
    if not elements:
        raise ValueError(f"no heavy atoms found in {path}")
    return (
        np.asarray(elements, dtype=str),
        np.asarray(names, dtype=str),
        np.asarray(resnames, dtype=str),
        np.asarray(coords, dtype=np.float64),
    )


def load_alanine_dipeptide_noh(pdb_path: Path | str) -> AlanineDipeptideNoh:
    """Build ASE ``Atoms`` and AMARO bead assignment from a capped dipeptide PDB."""
    path = Path(pdb_path)
    elements, names, resnames, coords_ang = load_noh_pdb(path)
    bead_assignment = assign_amaro_bead_types(
        elements=elements,
        atom_names=names,
        resnames=resnames,
    )
    if int(bead_assignment.heavy_mask.sum()) != int(coords_ang.shape[0]):
        raise ValueError("heavy-atom mask does not match parsed coordinates")

    # Re-parse chain/resseq for atom keys (heavy atoms only).
    atom_keys: list[tuple[str, int, str]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.startswith("ATOM"):
                continue
            atom_name = line[12:16].strip()
            chain_id = (line[21:22].strip() or "A")
            try:
                resseq = int(line[22:26].strip())
            except ValueError:
                resseq = 0
            element = line[76:78].strip()
            if not element:
                stripped = atom_name.lstrip("0123456789").upper()
                element = stripped[0] if stripped else atom_name[0]
            if _is_hydrogen(element, atom_name):
                continue
            atom_keys.append((chain_id, resseq, atom_name.upper()))

    atoms = Atoms(
        symbols=[_ase_symbol(n, e) for n, e in zip(names, elements, strict=True)],
        positions=coords_ang,
    )
    atoms.info["resnames"] = list(resnames)
    atoms.info["atom_names"] = list(names)
    atoms.info["atom_keys"] = atom_keys
    return AlanineDipeptideNoh(
        atoms=atoms,
        bead_assignment=bead_assignment,
        atom_keys=atom_keys,
        source_pdb=path.resolve(),
    )
