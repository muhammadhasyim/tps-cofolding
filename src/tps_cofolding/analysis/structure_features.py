"""Coordinates read off structures: distances, ring centroids, dihedrals, faces of a hairpin, steric clashes.

The landscape of a target is drawn on two collective variables that its runs store with every sample. A state
that those two variables project onto a neighbour can be told apart by a further coordinate computed from the
stored structures, for instance the distance between the centroids of two aromatic rings. The functions here
compute such coordinates for a whole ensemble at once: ``x`` is ``(n, atoms, 3)`` (or one structure,
``(atoms, 3)``), atoms are given by their column, and every result has one value per structure.

Nothing here knows a residue number or an atom name; which atoms make a ring or a hydrogen bond is the caller's
choice.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from tps_cofolding.analysis.settings import ContactSettings

__all__ = [
    "centroid_distance",
    "chain_break_share",
    "chain_handedness",
    "clash_pairs",
    "count_clashes",
    "dihedral",
    "distance",
    "kabsch_rmsd",
    "min_contact",
    "same_face",
]


def distance(x: np.ndarray, a: int, b: int) -> np.ndarray:
    """Distance between the atoms ``a`` and ``b`` of every structure."""
    return np.linalg.norm(x[..., a, :] - x[..., b, :], axis=-1)


def centroid_distance(x: np.ndarray, group_a: Sequence[int], group_b: Sequence[int]) -> np.ndarray:
    """Distance between the centroids of two groups of atoms (for instance the six ring atoms of two side
    chains) of every structure."""
    return np.linalg.norm(x[..., list(group_a), :].mean(-2) - x[..., list(group_b), :].mean(-2), axis=-1)


def dihedral(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> np.ndarray:
    """Dihedral angle in degrees of four points (each ``(..., 3)``), in ``(-180, 180]``."""
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1n = b1 / np.linalg.norm(b1, axis=-1, keepdims=True)
    v = b0 - (b0 * b1n).sum(-1, keepdims=True) * b1n
    w = b2 - (b2 * b1n).sum(-1, keepdims=True) * b1n
    return np.degrees(np.arctan2((np.cross(b1n, v) * w).sum(-1), (v * w).sum(-1)))


def same_face(x: np.ndarray, plane: tuple[int, int, int], side_a: tuple[int, int], side_b: tuple[int, int]) -> np.ndarray:
    """Whether two side chains point to the same face of a hairpin.

    ``plane`` names three atoms ``(o, p, q)`` that span the plane of the strands, with normal
    ``(p - o) x (q - o)``. ``side_a`` and ``side_b`` are ``(base, tip)`` pairs (C-alpha and C-beta). True where
    both ``tip - base`` vectors lie on the same side of the plane.
    """
    o, p, q = (x[..., k, :] for k in plane)
    normal = np.cross(p - o, q - o)
    a = ((x[..., side_a[1], :] - x[..., side_a[0], :]) * normal).sum(-1)
    b = ((x[..., side_b[1], :] - x[..., side_b[0], :]) * normal).sum(-1)
    return a * b > 0


def chain_handedness(n: np.ndarray, ca: np.ndarray, c: np.ndarray, cb: np.ndarray) -> np.ndarray:
    """Signed volume ``(N - CA) x (C - CA) . (CB - CA)`` of a residue: positive for an L amino acid."""
    return (np.cross(n - ca, c - ca) * (cb - ca)).sum(-1)


def chain_break_share(x: np.ndarray, calpha: Sequence[int], residue_number: Sequence[int], settings: ContactSettings = ContactSettings()) -> np.ndarray:
    """Share of the consecutive C-alpha pairs of every structure that lie farther apart than a peptide allows.

    ``calpha`` are the columns of the C-alpha atoms in chain order and ``residue_number`` the residue number of
    each; only pairs of residues that follow each other in number are compared. Consecutive C-alpha atoms of a
    trans peptide are 3.8 angstrom apart; a pair beyond ``chain_break`` is a torn chain.
    """
    ca, num = np.asarray(calpha), np.asarray(residue_number)
    keep = np.flatnonzero(np.diff(num) == 1)
    if keep.size == 0:
        return np.zeros(len(x))
    d = np.linalg.norm(x[:, ca[keep]] - x[:, ca[keep + 1]], axis=2)
    return (d > settings.chain_break).mean(1)


def clash_pairs(
    residue: Sequence[int],
    element: Sequence[str],
    settings: ContactSettings = ContactSettings(),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The pairs of heavy atoms that can clash, and the distance below which each pair does.

    A pair counts when its second atom lies ``min_separation`` or more residues before the first and at least
    one of the two is not polar (a nitrogen or an oxygen): polar pairs approach in hydrogen bonds. It clashes
    when the two atoms overlap by more than ``overlap``, that is, below the sum of their radii less ``overlap``.
    Returns the two index arrays and the limits (single precision).
    """
    res = np.asarray(residue)
    el = np.asarray(element)
    rad = np.array([settings.radii[e] for e in el], dtype=np.float32)
    polar = np.isin(el, list(settings.polar))
    ii, jj = np.nonzero(((res[:, None] - res[None]) >= settings.min_separation) & ~(polar[:, None] & polar[None]))
    return ii, jj, (rad[ii] + rad[jj] - settings.overlap).astype(np.float32)


def count_clashes(x: np.ndarray, pairs: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    """Number of clashing pairs (:func:`clash_pairs`) in every structure of ``x`` (``(n, atoms, 3)``)."""
    ii, jj, limit = pairs
    return (np.linalg.norm(x[:, ii] - x[:, jj], axis=2) < limit).sum(1)


def min_contact(x: np.ndarray, residue: Sequence[int], min_separation: int = 2) -> float:
    """Closest approach of two heavy atoms of one structure whose residues lie ``min_separation`` or more apart."""
    res = np.asarray(residue)
    D = np.linalg.norm(x[:, None] - x[None], axis=-1)
    return float(D[np.abs(res[:, None] - res[None]) >= min_separation].min())


def kabsch_rmsd(A: np.ndarray, B: np.ndarray) -> float:
    """RMSD of two sets of points after the best superposition (proper rotations only)."""
    A = A - A.mean(0)
    B = B - B.mean(0)
    U, _S, Vt = np.linalg.svd(A.T @ B)
    d = np.sign(np.linalg.det(U @ Vt))
    return float(np.sqrt(((A @ (U @ np.diag([1, 1, d]) @ Vt) - B) ** 2).sum() / len(A)))
