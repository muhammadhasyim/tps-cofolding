"""Handedness of the stereocentres of a generated ligand, read from its coordinates.

A generated structure carries no bond orders and no stereochemical labels, so the handedness of a ligand has to
be read from where its atoms are. For every stereocentre the signed volume of the tetrahedron of its heavy
neighbours is compared with the same volume in a reference copy of the ligand (its crystal pose): the volume
keeps its value under any rotation or translation and changes sign under a reflection, so a change of sign is a
*mirrored* centre. For every double bond outside a ring with a heavy substituent on each side, the dihedral of
the two substituents is compared with the reference: a change of side (cis against trans) is a *flipped* bond.

Two uses:

* an audit of draws against a reference with all centres and bonds of a molecule (:func:`stereo_geometry` finds
  them with RDKit; :func:`audit`, :func:`audit_draws`): the chance that each centre comes out mirrored and the
  number of mirrored centres per draw;
* the chance of each configuration of one centre in the states of a landscape, summed over the weights of a
  biased cell (:func:`signed_volumes`, :func:`sign_census`).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from tps_cofolding.analysis.settings import HandednessSettings
from tps_cofolding.analysis.structure_features import dihedral

__all__ = [
    "DoubleBond",
    "Stereocentre",
    "audit",
    "audit_draws",
    "bonded_neighbours",
    "reference_handedness",
    "sign_census",
    "signed_volume",
    "signed_volumes",
    "stereo_geometry",
]


@dataclass(frozen=True)
class Stereocentre:
    """A stereocentre: its atom, its name and its heavy neighbours in a fixed order (atom indices)."""

    index: int
    name: str
    neighbours: tuple[int, ...]


@dataclass(frozen=True)
class DoubleBond:
    """A double bond outside a ring: the four atoms of the dihedral across it (substituent, the two bonded
    atoms, substituent) and its name."""

    atoms: tuple[int, int, int, int]
    name: str


def stereo_geometry(mol: Any) -> tuple[list[Stereocentre], list[DoubleBond]]:
    """The stereocentres and the double bonds outside rings of an RDKit molecule with a conformer.

    The molecule must be without hydrogens and name its atoms in the property ``name``. Neighbours are sorted by
    atom index; of the substituents on either side of a double bond the one with the lowest index is taken.
    """
    from rdkit import Chem

    names = [a.GetProp("name") for a in mol.GetAtoms()]
    Chem.AssignStereochemistryFrom3D(mol)
    centres = []
    for idx, _ in Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False):
        centres.append(Stereocentre(idx, names[idx], tuple(sorted(n.GetIdx() for n in mol.GetAtomWithIdx(idx).GetNeighbors()))))
    bonds = []
    for b in mol.GetBonds():
        if b.GetBondType() != Chem.BondType.DOUBLE or b.IsInRing():
            continue
        u, v = b.GetBeginAtom(), b.GetEndAtom()
        nu = [n.GetIdx() for n in u.GetNeighbors() if n.GetIdx() != v.GetIdx() and n.GetAtomicNum() > 1]
        nv = [n.GetIdx() for n in v.GetNeighbors() if n.GetIdx() != u.GetIdx() and n.GetAtomicNum() > 1]
        if nu and nv:
            bonds.append(DoubleBond((min(nu), u.GetIdx(), v.GetIdx(), min(nv)), f"{names[u.GetIdx()]}={names[v.GetIdx()]}"))
    return centres, bonds


def bonded_neighbours(
    x: np.ndarray,
    centre: int,
    candidates: Sequence[int],
    names: Sequence[str],
    settings: HandednessSettings = HandednessSettings(),
    *,
    limit: int = 3,
) -> list[int]:
    """The heavy neighbours of an atom read from one structure: the ``candidates`` closer than a bond length,
    sorted by atom name, at most ``limit`` of them. ``names`` gives the name of every atom of ``x``."""
    near = (i for i in candidates if i != centre and np.linalg.norm(x[i] - x[centre]) < settings.bond_length)
    return sorted(near, key=lambda i: names[i])[:limit]


def signed_volume(x: np.ndarray, centre: Stereocentre) -> float:
    """Signed volume at a stereocentre of one structure ``x`` (``(atoms, 3)``).

    With four heavy neighbours ``a, b, c, e`` it is ``(a - e) . [(b - e) x (c - e)]``; with three the centre
    itself takes the place of ``e``.
    """
    nb = centre.neighbours
    origin = x[centre.index] if len(nb) == 3 else x[nb[3]]
    v = [x[n] - origin for n in nb[:3]]
    return float(np.dot(v[0], np.cross(v[1], v[2])))


def signed_volumes(x: np.ndarray, centre: int, neighbours: Sequence[int]) -> np.ndarray:
    """Signed volume ``(a - o) . [(b - o) x (c - o)]`` about the atom ``centre`` with three neighbours, for
    every structure of ``x`` (``(n, atoms, 3)``)."""
    a, b, c = (x[:, k].astype(float) - x[:, centre].astype(float) for k in neighbours)
    return np.einsum("ij,ij->i", a, np.cross(b, c))


def reference_handedness(
    x: np.ndarray,
    centres: Sequence[Stereocentre],
    bonds: Sequence[DoubleBond],
    settings: HandednessSettings = HandednessSettings(),
) -> tuple[dict[int, float], list[bool]]:
    """What the reference copy ``x`` fixes: the signed volume of every centre (by atom index) and whether every
    double bond is cis."""
    return ({c.index: signed_volume(x, c) for c in centres},
            [abs(float(dihedral(*(x[k] for k in b.atoms)))) < settings.cis_below for b in bonds])


def audit(
    x: np.ndarray,
    centres: Sequence[Stereocentre],
    bonds: Sequence[DoubleBond],
    reference: tuple[Mapping[int, float], Sequence[bool]],
    settings: HandednessSettings = HandednessSettings(),
) -> tuple[list[str], list[str]]:
    """Names of the mirrored centres and of the flipped bonds of one structure against the reference."""
    ref_v, ref_cis = reference
    mirrored = [c.name for c in centres if np.sign(signed_volume(x, c)) != np.sign(ref_v[c.index])]
    flipped = [b.name for b, cis in zip(bonds, ref_cis)
               if (abs(float(dihedral(*(x[k] for k in b.atoms)))) < settings.cis_below) != cis]
    return mirrored, flipped


def audit_draws(
    draws: Any,
    centres: Sequence[Stereocentre],
    bonds: Sequence[DoubleBond],
    reference: tuple[Mapping[int, float], Sequence[bool]],
    settings: HandednessSettings = HandednessSettings(),
) -> dict[str, Any]:
    """The audit of many draws.

    ``draws`` yields the ligand's coordinates of one draw at a time, in the atom order of the centres. Returned:
    the number of draws (``frames``), the chance that each centre is mirrored and each bond flipped, how many
    draws carry each number of mirrored centres and of flipped bonds, the median number of mirrored centres, and
    the share of draws with at least one mirrored centre or flipped bond.
    """
    nc, nb = np.zeros(len(centres)), np.zeros(len(bonds))
    per_c, per_b = [], []
    for x in draws:
        mirrored, flipped = audit(x, centres, bonds, reference, settings)
        per_c.append(len(mirrored))
        per_b.append(len(flipped))
        for j, c in enumerate(centres):
            nc[j] += c.name in mirrored
        for j, b in enumerate(bonds):
            nb[j] += b.name in flipped
    pc, pb = np.array(per_c), np.array(per_b)
    n = len(pc)
    return {
        "frames": int(n),
        "centre_mirrored": {c.name: float(nc[j] / n) for j, c in enumerate(centres)},
        "bond_flipped": {b.name: float(nb[j] / n) for j, b in enumerate(bonds)},
        "per_draw_centres": np.bincount(pc, minlength=len(centres) + 1).tolist(),
        "per_draw_bonds": np.bincount(pb, minlength=len(bonds) + 1).tolist(),
        "median_centres": float(np.median(pc)),
        "any_mirrored": float(np.mean((pc + pb) > 0)),
    }


def sign_census(
    sign: np.ndarray,
    weights: np.ndarray,
    value: np.ndarray,
    bands: Sequence[tuple[str, float, float]],
    reference_sign: float,
) -> dict[str, Any]:
    """The chance of each configuration of one centre in the states of a landscape.

    ``sign`` is the sign of the signed volume of every sample, ``weights`` the weights of the cell and ``value``
    the collective variable that tells the states apart: state ``name`` holds the samples with
    ``low <= value < high`` for ``(name, low, high)`` in ``bands``. ``reference_sign`` is the sign whose share
    is reported as ``chance_as_reference``. Samples whose value or weight is not finite, or whose weight is not
    positive, are left out. Per state: its chance, its samples and effective samples, the weighted share of
    either sign and the unweighted share of the reference sign.
    """
    ok = np.isfinite(value) & np.isfinite(weights) & (weights > 0)
    out: dict[str, Any] = {"samples": int(ok.sum()), "states": {}}
    for name, lo, hi in bands:
        m = ok & (value >= lo) & (value < hi)
        ww = weights[m]
        share = float(ww[sign[m] == reference_sign].sum() / ww.sum())
        out["states"][name] = {
            "chance_of_state": float(ww.sum() / weights[ok].sum()), "n": int(m.sum()),
            "ess": float(ww.sum() ** 2 / (ww ** 2).sum()), "chance_as_reference": share, "chance_other": 1 - share,
            "unweighted_as_reference": float(np.mean(sign[m] == reference_sign)),
        }
    return out
