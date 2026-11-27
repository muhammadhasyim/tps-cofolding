"""Heavy atoms that lie too close, and the residues in contact with a partner.

A generated structure consists of heavy atoms. Two diagnostics are read from the coordinates alone:

* an *overlap* is a pair of heavy atoms of different residues closer than a distance at which no two atoms that
  are not bonded can lie (:func:`overlapping_pairs`; 1.80 angstrom by default). Atoms that the input bonds
  across residues (the peptide and phosphodiester links, a constraint between two chains) are named by the
  caller and left out;
* the residues *in contact* with a partner are those with a heavy atom within a distance of any atom of the
  partner (:func:`residues_in_contact`; 4 angstrom by default).

Atoms are given by their coordinates and, per atom, a key of the residue they belong to.
"""
from __future__ import annotations

from collections.abc import Hashable, Iterable, Sequence

import numpy as np
from scipy.spatial import cKDTree

from tps_cofolding.analysis.settings import OverlapSettings

__all__ = ["chain_links", "overlapping_pairs", "residues_in_contact"]


def chain_links(keys: Sequence[tuple[str, int, str]], link: tuple[str, str]) -> set[tuple[int, int]]:
    """The pairs of atoms that link consecutive residues of a chain.

    ``keys`` are ``(chain, residue number, atom name)`` of every atom and ``link`` the names of the two atoms of
    the link, the first in the earlier residue (``("C", "N")`` for a peptide, ``("O3'", "P")`` for a nucleic
    acid). Returns index pairs, the smaller index first.
    """
    at = {k: i for i, k in enumerate(keys)}
    out = set()
    for (c, r, a), i in at.items():
        if a == link[0] and (c, r + 1, link[1]) in at:
            j = at[(c, r + 1, link[1])]
            out.add((min(i, j), max(i, j)))
    return out


def overlapping_pairs(
    x: np.ndarray,
    residue: Sequence[Hashable],
    bonded: Iterable[tuple[int, int]] = (),
    settings: OverlapSettings = OverlapSettings(),
) -> list[tuple[int, int, float]]:
    """The pairs of atoms of different residues of one structure closer than ``overlap``.

    ``x`` is ``(atoms, 3)``, ``residue`` a key per atom; ``bonded`` are index pairs that are bonded across
    residues and are not counted. Returns ``(i, j, distance)`` with ``i < j``, the closest pair first.
    """
    skip = {(min(i, j), max(i, j)) for i, j in bonded}
    out = []
    for i, j in sorted(cKDTree(x).query_pairs(settings.overlap)):
        if residue[i] != residue[j] and (i, j) not in skip:
            out.append((int(i), int(j), float(np.linalg.norm(x[i] - x[j]))))
    return sorted(out, key=lambda p: p[2])


def residues_in_contact(
    x: np.ndarray,
    residue: Sequence[Hashable],
    partner: Sequence[int],
    among: Sequence[int] | None = None,
    settings: OverlapSettings = OverlapSettings(),
) -> list[Hashable]:
    """The residues with an atom within ``contact`` of an atom of the partner, in the order of their first atom.

    ``partner`` are the atoms of the partner and ``among`` the atoms searched (default: every atom that is not
    of the partner).
    """
    part = np.asarray(partner, dtype=int)
    rest = np.setdiff1d(np.arange(len(x)), part) if among is None else np.asarray(among, dtype=int)
    d, _ = cKDTree(x[part]).query(x[rest], distance_upper_bound=settings.contact)
    out: list[Hashable] = []
    for i in rest[np.isfinite(d) & (d <= settings.contact)]:
        if residue[i] not in out:
            out.append(residue[i])
    return out
