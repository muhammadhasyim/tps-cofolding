"""PDB-style atom naming helpers.

Use :func:`is_hydrogen_atom_name` when parsing experimental structures (PDB, mmCIF)
to skip hydrogen records during heavy-atom alignment.

Do **not** use it to reclassify Boltz featurizer heavy slots in all-atom inventory:
ligand atoms may be named ``H10``, ``H01``, etc. while still occupying a Boltz
heavy-atom index.
"""

from __future__ import annotations

import re


def is_hydrogen_atom_name(atom_name: str) -> bool:
    """Return True if *atom_name* follows PDB hydrogen naming conventions."""
    name = atom_name.strip().upper()
    if not name:
        return False
    if name.startswith(("H", "D", "T")):
        return True
    if len(name) > 1 and not name[0].isalpha() and name[1:].startswith(("H", "D", "T")):
        return True
    return False


def hydrogen_name_aliases(name: str, *, residue_name: str | None = None) -> tuple[str, ...]:
    """Return hydrogen name variants (e.g. ``1HB`` vs ``HB1``) for OpenMM/CCD matching."""
    n = str(name).strip().upper()
    aliases = {n}
    if n in {"D", "T"}:
        aliases.add("H")
    elif n == "H":
        aliases.update({"D", "T"})
    digit_prefix = re.match(r"^(\d+)([A-Z0-9]+)$", n)
    if digit_prefix:
        aliases.add(f"{digit_prefix.group(2)}{digit_prefix.group(1)}")
    digit_suffix = re.match(r"^([A-Z]+)(\d+)$", n)
    if digit_suffix:
        aliases.add(f"{digit_suffix.group(2)}{digit_suffix.group(1)}")
    if residue_name is not None:
        rn = str(residue_name).strip().upper()
        cap_aliases = _CAP_RESIDUE_H_ALIASES.get(rn, {}).get(n)
        if cap_aliases:
            aliases.update(cap_aliases)
    return tuple(aliases)


# Boltz CCD cap-residue H names → AMBER/OpenMM PDB depositions (FAB alanine dipeptide).
_CAP_RESIDUE_H_ALIASES: dict[str, dict[str, tuple[str, ...]]] = {
    "ACE": {
        "H1": ("1HH3", "HH31"),
        "H2": ("2HH3", "HH32"),
        "H3": ("3HH3", "HH33"),
    },
    "NME": {
        "HN2": ("H",),
        "H1": ("1HH3", "HH31"),
        "H2": ("2HH3", "HH32"),
        "H3": ("3HH3", "HH33"),
    },
    "ALA": {
        "HB1": ("1HB", "HB1"),
        "HB2": ("2HB", "HB2"),
        "HB3": ("3HB", "HB3"),
    },
}


def heavy_atom_name_aliases(res_name: str, atom_name: str) -> tuple[str, ...]:
    """Return alternate heavy-atom names for cross force-field PDB matching.

    Maps Boltz/CCD inventory names to AMBER/GROMACS holo depositions and vice versa.
    """
    rn = str(res_name).strip().upper()
    an = str(atom_name).strip().upper()
    aliases = {an}
    if rn == "ILE":
        if an == "CD1":
            aliases.add("CD")
        elif an == "CD":
            aliases.add("CD1")
    if an == "O":
        aliases.add("OC1")
    elif an == "OC1":
        aliases.add("O")
    return tuple(aliases)


__all__ = ["heavy_atom_name_aliases", "hydrogen_name_aliases", "is_hydrogen_atom_name"]
