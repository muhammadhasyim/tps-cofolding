"""What is particular to chignolin in the analysis of its misfolded hairpin: atoms, regions, grids and names.

Chignolin (GYDPETGTWG) is drawn on two backbone distances, from the Asp3 nitrogen to the Gly7 oxygen and to the
Thr8 oxygen. Residues are numbered from one, as in the model's structures.
"""
from __future__ import annotations

import numpy as np

#: The target in the index of all cells; its cells are those of the landscape table.
TARGET = "chignolin"
#: Number of residues; a dumped structure with another number is skipped.
N_RESIDUES = 10
#: The six ring atoms whose centroid stands for an aromatic side chain: Tyr2 and the benzene ring of Trp9.
RINGS: dict[int, tuple[str, ...]] = {
    2: ("CG", "CD1", "CD2", "CE1", "CE2", "CZ"),
    9: ("CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2"),
}
#: The two stored collective variables of the plane (Asp3 N - Gly7 O, Asp3 N - Thr8 O).
PLANE = ("d_asp3n_gly7o", "d_asp3n_thr8o")

#: Key of the mark at the misfolded hairpin in the documents (drawn as "m").
MARK = "M"
#: The state the string is continued from.
MARK_STATE = 2
#: Name of the region of the dumped structures whose medoid is the mark.
MARK_REGION = "Gly7-bonded"
#: The readings on which the landscape at the mark is read (those that reach it); the mark's own value is that of
#: the first.
MARK_READINGS = ("iid", "opes_explore", "composite_explore")
#: Suffix of the products that carry the mark: ``chignolin_mis.json`` and so on.
MARK_TAG = "_mis"
MARK_NOTE = "misfolded hairpin of MD simulations; not a state of the pooled surface"
EDGE_NOTE = "not a string between two states: the line of steepest descent from the mark M into state 2"

#: The methods with a bias, in the order of the panels of the ring-distance figure.
BIASED = ("opes_metad", "opes_explore", "composite_metad", "composite_explore")

#: The plane with the ring distance: per-sample features in the order they are stored as columns of the cells of
#: the ring landscape, and the names those columns carry.
RING_COLUMNS = ("N3_O7", "ring_dist", "N3_O8", "O1_N9", "phi6", "phi7", "psi7", "same_side", "e2e_ca", "n_clash")
RING_NAMES = ("d_asp3n_gly7o", "ring_dist", "d_asp3n_thr8o", "d_gly1o_trp9n", "phi6", "phi7", "psi7", "same_side",
              "e2e_ca", "n_clash")
RING_TARGET = "chignolin_ring"
RING_PLANE = ("d_asp3n_gly7o", "ring_dist")

#: The section of the ring-distance figure: bins of 0.125 angstrom on (Asp3 N - Gly7 O, ring distance), the
#: samples with Asp3 N - Thr8 O inside the strip, and the boxes of state 2 and of the misfolded hairpin.
SECTION_BIN = 0.125
SECTION_X_EDGES = np.arange(2.0, 7.0 + SECTION_BIN / 2, SECTION_BIN)
SECTION_RING_EDGES = np.arange(3.0, 14.0 + SECTION_BIN / 2, SECTION_BIN)
SECTION_STRIP = (5.5, 7.5)
SECTION_BOXES = {"2": ((4.0, 5.6), (3.0, 6.5)), "m": ((2.0, 3.5), (7.5, 14.0))}

#: Energies of the AMARO potential are stored in kJ/mol and reported in kcal/mol.
KJ_PER_KCAL = 4.184
#: State 1 in the scored structures: Asp3 N - Thr8 O below 3.5 and Asp3 N - Gly7 O within 0.5 of 6.36 angstrom.
AMARO_STATE1 = {"thr8_below": 3.5, "gly7_at": 6.36, "gly7_within": 0.5}


def region(n3_o7: float, n3_o8: float) -> str:
    """The named region of a structure on the two backbone distances (angstrom)."""
    if n3_o8 < 3.5:
        return "native"
    if n3_o7 < 3.5 and n3_o8 > 4.5:
        return "Gly7-bonded"
    if 4.0 <= n3_o7 <= 5.6 and 6.0 <= n3_o8 <= 7.5:
        return "state 2"
    if 4.0 <= n3_o8 <= 6.2 and 5.8 <= n3_o7 <= 7.2:
        return "flat land"
    if n3_o7 > 9 and n3_o8 > 9:
        return "open"
    return "other"


def misfolded(n3_o7: np.ndarray, n3_o8: np.ndarray) -> np.ndarray:
    """The misfolded region on the two backbone distances: bonded to Gly7 O, away from Thr8 O."""
    return (np.asarray(n3_o7) < 3.5) & (np.asarray(n3_o8) > 4.5)


def open_chain(n3_o7: np.ndarray, n3_o8: np.ndarray) -> np.ndarray:
    """Open chains: both distances above 9 angstrom."""
    return (np.asarray(n3_o7) > 9) & (np.asarray(n3_o8) > 9)
