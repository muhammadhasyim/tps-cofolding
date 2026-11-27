"""Which atoms are compared and which are superposed when the representative structure of a mark is chosen.

Per target, by the name its products carry: the *focus*, the atoms over which structures are compared (what
moves between the states of the target), and the *core*, the atoms every structure is superposed on first.
Residues are numbered as in the model's structures. The grammar of a selection is that of
:func:`tps_cofolding.analysis.mark_structures.select_atoms`: ``"ligand"`` means every residue that is not a
standard amino acid, ``"near:R"`` the protein residues within ``R`` angstrom of it.
"""
from __future__ import annotations

from typing import Any

__all__ = ["ATOMS", "atoms_of"]

#: stored target name -> (focus, core)
ATOMS: dict[str, tuple[Any, Any]] = {
    "chignolin": ("all", "all"),
    "mek1": ("ligand+near:6", "near:12"),
    "1a9u": ("ligand+near:6", "near:12"),
    "p38_gg5": ("ligand", "protein"),
    "p38_sb2_gg5": ("ligand", "protein"),
    # apo p38alpha: the glycine-rich loop on the C-lobe
    "p38_apo": ((25, 40), (110, 300)),
    # Src: helix alphaC and the activation loop on the kinase core without them
    "kinase": (((216, 240), (338, 353)), ((186, 215), (241, 320), (354, 440))),
    # EF-Tu without nucleotide: all C-alpha atoms on domains II and III
    "cryptic": ("protein_ca", ((211, 403),)),
    "rnp_8a3a_kyr": ("ligand+near:6", "near:12"),
    "rnp_8c3u_t9c": ("ligand+near:6", "near:12"),
    "rnp_8cjg_uv3": ("ligand+near:6", "near:12"),
}


def atoms_of(stored_name: str) -> tuple[Any, Any]:
    """Focus and core of a target (by the name its products carry)."""
    if stored_name not in ATOMS:
        raise KeyError(f"no focus and core atoms are listed for {stored_name!r}")
    return ATOMS[stored_name]
