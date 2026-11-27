# SPDX-License-Identifier: MIT AND BSD-3-Clause
# This file is a port of the per-molecule preparation of RDKit's MolAlign, FeatMaps and External/pubchem_shape wrapper.
# RDKit: Copyright (c) 2006-2015, Rational Discovery LLC, Greg Landrum, and Julie Penzotti and others. All rights
# reserved. Redistributed under the BSD 3-Clause License; the full notice and licence are in
# LICENSES/RDKit-BSD-3-Clause.txt at the root of the repository. The remainder of this file is MIT (LICENSE).
"""Coordinate-independent per-molecule data for the exact SuCOS ports (RDKit needed here only).

Everything the ports need besides coordinates is fixed by the molecular graph, so it is computed
once from an RDKit molecule and carried as plain arrays. Atom order is the RDKit atom order of the
molecule passed in; the ports index coordinates with the same order.

The sources these mirror:

* Bondi radii and the pharmacophore SMARTS: ``External/pubchem_shape/PubChemShape.cpp``
  (``vdw_radii``, ``smartsPatterns``, ``extractFeatures``).
* ``ShapeProtrudeDist`` radii: ``PeriodicTable::getRvdw`` (``ShapeEncoder.cpp``).
* O3A Crippen contributions: ``Descriptors::getCrippenAtomContribs`` (what
  ``rdMolAlign.GetCrippenO3A`` computes when none are passed).
* FeatMap features: ``BaseFeatures.fdef`` families used by the paper, with the per-atom weights
  RDKit uses to place each feature (recovered exactly, see :func:`featmap_features`).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "BONDI_RADII",
    "PUBCHEM_COLOR_RADIUS",
    "PUBCHEM_FEATURE_TYPES",
    "PUBCHEM_SMARTS",
    "FEATMAP_FAMILIES",
    "MolStatic",
    "mol_static",
    "heavy_coords",
    "pubchem_features",
    "featmap_features",
    "crippen_contribs",
]

#: ``PubChemShape.cpp`` ``vdw_radii`` (Bondi), keyed by atomic number. Hydrogens are never part of
#: a shape (``extractAtomRadii`` skips Z <= 1), the entry is kept for completeness.
BONDI_RADII: dict[int, float] = {
    1: 1.10, 2: 1.40, 3: 1.81, 4: 1.53, 5: 1.92, 6: 1.70, 7: 1.55, 8: 1.52, 9: 1.47, 10: 1.54,
    11: 2.27, 12: 1.73, 13: 1.84, 14: 2.10, 15: 1.80, 16: 1.80, 17: 1.75, 18: 1.88, 19: 2.75,
    20: 2.31, 31: 1.87, 32: 2.11, 33: 1.85, 34: 1.90, 35: 1.83, 36: 2.02, 37: 3.03, 38: 2.49,
    49: 1.93, 50: 2.17, 51: 2.06, 52: 2.06, 53: 1.98, 54: 2.16, 55: 3.43, 56: 2.68, 81: 1.96,
    82: 2.02, 83: 2.07, 84: 1.97, 85: 2.02, 86: 2.20, 87: 3.48, 88: 2.83,
}
#: ``PubChemShape.cpp`` ``radius_color``: one radius for every feature ("colour") point.
PUBCHEM_COLOR_RADIUS = 1.08265

#: ``PubChemShape.cpp`` ``smartsPatterns`` in order; the feature type is the 1-based group index
#: (``extractFeatures``: ``pattIdx`` starts at 1 and increments per group, not per pattern).
PUBCHEM_SMARTS: tuple[tuple[str, ...], ...] = (
    ("[$([N;!H0;v3,v4&+1]),$([O,S;H1;+0]),n&H1&+0]",),  # 1 donor
    (
        "[$([O,S;H1;v2;!$(*-*=[O,N,P,S])]),$([O,S;H0;v2]),$([O,S;-]),$([N;v3;!$(N-*=[O,N,P,S])]),"
        "n&H0&+0,$([o,s;+0;!$([o,s]:n);!$([o,s]:c:n)])]",
    ),  # 2 acceptor
    ("[r]1[r][r]1", "[r]1[r][r][r]1", "[r]1[r][r][r][r]1", "[r]1[r][r][r][r][r]1", "[r]1[r][r][r][r][r][r]1"),  # 3 rings
    (
        "[#7;+,$([N;H2&+0][$([C,a]);!$([C,a](=O))]),$([N;H1&+0]([$([C,a]);!$([C,a](=O))])[$([C,a]);!$([C,a](=O))]),"
        "$([N;H0&+0]([C;!$(C(=O))])([C;!$(C(=O))])[C;!$(C(=O))])]",
    ),  # 4 basic
    ("[$([C,S](=[O,S,P])-[O;H1,-1])]",),  # 5 acidic
)
PUBCHEM_FEATURE_TYPES = ("donor", "acceptor", "rings", "basic", "acidic")

#: The paper's ``PHARMACOPHORE_FEATURES`` (``similarity_scoring.py``), family id = position here.
FEATMAP_FAMILIES = ("Donor", "Acceptor", "NegIonizable", "PosIonizable", "ZnBinder", "Aromatic", "Hydrophobe", "LumpedHydrophobe")
_FAMILY_ID = {name: i for i, name in enumerate(FEATMAP_FAMILIES)}


@dataclass(frozen=True)
class MolStatic:
    """Graph-determined data of one molecule, RDKit atom order (``n`` atoms, hydrogens included if present).

    ``pubchem_features`` are ``(atom indices, type)`` in the order ``extractFeatures`` produces
    them; ``featmap_features`` are ``(family id, atom indices, weights)`` with the feature placed at
    ``sum(w_i * x_i)``.
    """

    atomic_num: np.ndarray  # (n,) int64
    bondi_radius: np.ndarray  # (n,) float64; nan where no Bondi radius (H, or an element outside the table)
    rdkit_rvdw: np.ndarray  # (n,) float64, PeriodicTable Rvdw (ShapeProtrudeDist)
    crippen_logp: np.ndarray  # (n,) float64
    crippen_mr: np.ndarray  # (n,) float64
    pubchem_features: tuple[tuple[tuple[int, ...], int], ...]
    featmap_features: tuple[tuple[int, tuple[int, ...], tuple[float, ...]], ...]

    @property
    def n_atoms(self) -> int:
        return int(self.atomic_num.shape[0])

    @property
    def heavy(self) -> np.ndarray:
        return self.atomic_num > 1

    def to_json(self) -> dict[str, Any]:
        return {
            "atomic_num": self.atomic_num.tolist(),
            "bondi_radius": [None if np.isnan(r) else float(r) for r in self.bondi_radius],
            "rdkit_rvdw": self.rdkit_rvdw.tolist(),
            "crippen_logp": self.crippen_logp.tolist(),
            "crippen_mr": self.crippen_mr.tolist(),
            "pubchem_features": [[list(a), int(t)] for a, t in self.pubchem_features],
            "featmap_features": [[int(f), list(a), list(w)] for f, a, w in self.featmap_features],
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> MolStatic:
        return cls(
            atomic_num=np.asarray(d["atomic_num"], dtype=np.int64),
            bondi_radius=np.asarray([np.nan if r is None else r for r in d["bondi_radius"]], dtype=np.float64),
            rdkit_rvdw=np.asarray(d["rdkit_rvdw"], dtype=np.float64),
            crippen_logp=np.asarray(d["crippen_logp"], dtype=np.float64),
            crippen_mr=np.asarray(d["crippen_mr"], dtype=np.float64),
            pubchem_features=tuple((tuple(int(i) for i in a), int(t)) for a, t in d["pubchem_features"]),
            featmap_features=tuple((int(f), tuple(int(i) for i in a), tuple(float(x) for x in w)) for f, a, w in d["featmap_features"]),
        )


def heavy_coords(mol: Any, conf_id: int = -1) -> np.ndarray:
    """``(n, 3)`` float64 conformer positions in RDKit atom order (all atoms)."""
    return np.asarray(mol.GetConformer(conf_id).GetPositions(), dtype=np.float64)


def pubchem_features(mol: Any) -> tuple[tuple[tuple[int, ...], int], ...]:
    """``extractFeatures`` without the ``PUBCHEM_PHARMACOPHORE_FEATURES`` property: SMARTS matches.

    ``SubstructMatch(mol, patt)`` with default parameters (unique matches) is what the C++ calls;
    ``GetSubstructMatches`` with its defaults is the same call.
    """
    from rdkit import Chem  # noqa: PLC0415

    out: list[tuple[tuple[int, ...], int]] = []
    for type_id, group in enumerate(PUBCHEM_SMARTS, start=1):
        for smarts in group:
            patt = Chem.MolFromSmarts(smarts)
            for match in mol.GetSubstructMatches(patt):
                out.append((tuple(int(i) for i in match), type_id))
    return tuple(out)


def featmap_features(mol: Any, conf_id: int = -1) -> tuple[tuple[int, tuple[int, ...], tuple[float, ...]], ...]:
    """RDKit ``BaseFeatures.fdef`` features of the paper's families as ``(family, atom ids, weights)``.

    RDKit places a feature at a fixed weighted mean of its atoms but does not expose the weights;
    as the position is linear in the coordinates, each weight is read off exactly by displacing
    the atom by 1 Å. Needs a 3-D conformer (any; only the weights are kept).
    """
    from rdkit import Chem, RDConfig  # noqa: PLC0415
    from rdkit.Chem import AllChem  # noqa: PLC0415
    from rdkit.Geometry import Point3D  # noqa: PLC0415

    factory = AllChem.BuildFeatureFactory(os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef"))
    base = [f for f in factory.GetFeaturesForMol(mol, confId=conf_id) if f.GetFamily() in _FAMILY_ID]
    pos0 = np.asarray(mol.GetConformer(conf_id).GetPositions(), dtype=np.float64)
    keys = [(f.GetFamily(), f.GetType(), tuple(f.GetAtomIds())) for f in base]
    weights: list[dict[int, float]] = [{} for _ in base]
    for atom in sorted({i for k in keys for i in k[2]}):
        moved = Chem.Mol(mol)
        conf = moved.GetConformer(conf_id)
        x = pos0[atom]
        conf.SetAtomPosition(atom, Point3D(float(x[0]) + 1.0, float(x[1]), float(x[2])))
        shifted = {
            (f.GetFamily(), f.GetType(), tuple(f.GetAtomIds())): f.GetPos().x
            for f in factory.GetFeaturesForMol(moved, confId=conf_id)
            if f.GetFamily() in _FAMILY_ID
        }
        for n, (key, f) in enumerate(zip(keys, base, strict=True)):
            if atom in key[2] and key in shifted:
                weights[n][atom] = shifted[key] - f.GetPos().x
    out = []
    for key, f, w in zip(keys, base, weights, strict=True):
        ids = tuple(int(i) for i in key[2])
        wv = tuple(_snap_weight(float(w.get(i, 0.0)), len(ids)) for i in ids)
        rebuilt = np.sum([pos0[i] * wi for i, wi in zip(ids, wv, strict=True)], axis=0)
        if float(np.linalg.norm(rebuilt - np.asarray(list(f.GetPos())))) > 1e-4:
            raise ValueError(f"{key[0]}/{key[1]}: could not recover feature weights")
        out.append((_FAMILY_ID[key[0]], ids, wv))
    return tuple(out)


def _snap_weight(w: float, n_atoms: int) -> float:
    """The exact rational the fdef uses (``k / n`` for the feature's ``n`` atoms, or 0/1), when the recovered value is within 1e-6 of one."""
    for n in (n_atoms, 1, 2):
        k = round(w * n)
        if abs(w * n - k) < 1e-6:
            return k / n
    return w


def crippen_contribs(mol: Any) -> tuple[np.ndarray, np.ndarray]:
    """``(logp, mr)`` per atom, what ``GetCrippenO3A`` computes when no contributions are passed."""
    from rdkit.Chem import rdMolDescriptors  # noqa: PLC0415

    pairs = rdMolDescriptors._CalcCrippenContribs(mol)
    return np.asarray([p[0] for p in pairs], dtype=np.float64), np.asarray([p[1] for p in pairs], dtype=np.float64)


def mol_static(mol: Any, conf_id: int = -1) -> MolStatic:
    """All static data of ``mol`` (needs a 3-D conformer only to enumerate FeatMap features)."""
    from rdkit import Chem  # noqa: PLC0415

    table = Chem.GetPeriodicTable()
    z = np.asarray([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=np.int64)
    logp, mr = crippen_contribs(mol)
    return MolStatic(
        atomic_num=z,
        bondi_radius=np.asarray([BONDI_RADII.get(int(k), np.nan) for k in z], dtype=np.float64),
        rdkit_rvdw=np.asarray([table.GetRvdw(int(k)) for k in z], dtype=np.float64),
        crippen_logp=logp,
        crippen_mr=mr,
        pubchem_features=pubchem_features(mol),
        featmap_features=featmap_features(mol, conf_id),
    )
