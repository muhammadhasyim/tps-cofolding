# SPDX-License-Identifier: MIT AND BSD-3-Clause
# This file is a port of RDKit's rdkit/Chem/FeatMaps.
# RDKit: Copyright (c) 2006-2015, Rational Discovery LLC, Greg Landrum, and Julie Penzotti and others. All rights
# reserved. Redistributed under the BSD 3-Clause License; the full notice and licence are in
# LICENSES/RDKit-BSD-3-Clause.txt at the root of the repository. The remainder of this file is MIT (LICENSE).
"""RDKit ``FeatMaps.FeatMap.ScoreFeats`` (score mode ``All``) as the paper's ``get_feature_map_score`` calls it, bitwise.

``rdkit/Chem/FeatMaps/FeatMaps.py`` with the default ``FeatMapParams`` (``radius = 2.5``,
``width = 1.0``, Gaussian profile) and unit weights: for every feature ``o`` of ``mol_2`` (in
order) and every feature ``s`` of ``mol_1`` of the same family (in order), ``d2 = (pos_s - pos_o).LengthSq()``
and, unless ``d2 > radius*radius``, ``math.exp(-d2 / width)`` is added to ``o``'s score; the total
is Python's ``sum`` over the per-``o`` scores. The paper divides it by
``min(n_features(mol_1), n_features(mol_2))`` and clips to [0, 1].

Feature positions are ``MolChemicalFeature::getPos``: the atom position for a one-atom feature,
otherwise the sequential sum of ``p_i * w_i`` over the feature's atoms in definition order
(``MolStatic.featmap_features`` keeps that order and the fdef's exact weights).
"""

from __future__ import annotations

import math

import numpy as np

from tps_cofolding.cvs.sucos.rdkit_exact.mol_prep import MolStatic
from tps_cofolding.cvs.sucos.rdkit_exact._numba_kernels import HAS_NUMBA, feature_map_score_nb

__all__ = ["FEATMAP_RADIUS", "FEATMAP_WIDTH", "feature_points", "feature_map_score", "feature_map_score_clipped"]

FEATMAP_RADIUS = 2.5
FEATMAP_WIDTH = 1.0


def feature_points(xyz: np.ndarray, static: MolStatic) -> tuple[np.ndarray, list[int]]:
    """``(F, 3)`` feature positions (``getPos`` arithmetic) and the family id of each, for ``xyz`` ``(n, 3)`` float64."""
    x = np.asarray(xyz, dtype=np.float64)
    pts = np.zeros((len(static.featmap_features), 3))
    fam: list[int] = []
    for f, (family, ids, weights) in enumerate(static.featmap_features):
        fam.append(int(family))
        if len(ids) == 1:
            pts[f] = x[ids[0]]
            continue
        rx = ry = rz = 0.0
        for i, w in zip(ids, weights, strict=True):
            px, py, pz = float(x[i, 0]) * w, float(x[i, 1]) * w, float(x[i, 2]) * w
            rx, ry, rz = rx + px, ry + py, rz + pz
        pts[f] = (rx, ry, rz)
    return pts, fam


def feature_map_score(
    xyz1: np.ndarray,
    static1: MolStatic,
    xyz2: np.ndarray,
    static2: MolStatic,
    *,
    feats1: tuple[np.ndarray, np.ndarray] | None = None,
) -> float:
    """``get_feature_map_score(mol_1, mol_2)``, unclipped; 0 when either molecule has no feature (the paper's call raises there and scores 0)."""
    if feats1 is not None:
        p1, f1_arr = feats1
    else:
        p1, f1 = feature_points(xyz1, static1)  # the map (mol_1)
        f1_arr = np.asarray(f1, dtype=np.int64)
    p2, f2 = feature_points(xyz2, static2)  # the features scored against it (mol_2)
    denom = min(int(f1_arr.shape[0]), len(f2))
    if denom == 0:
        return 0.0
    if HAS_NUMBA:
        return float(
            feature_map_score_nb(
                np.ascontiguousarray(p1, dtype=np.float64),
                np.ascontiguousarray(f1_arr, dtype=np.int64),
                np.ascontiguousarray(p2, dtype=np.float64),
                np.asarray(f2, dtype=np.int64),
            )
        )
    r2 = FEATMAP_RADIUS * FEATMAP_RADIUS
    per_o: list[float] = []
    f1_list = f1_arr.tolist()
    for o in range(len(f2)):
        acc = 0.0
        for s in range(len(f1_list)):
            if f1_list[s] != f2[o]:
                continue
            dx, dy, dz = float(p1[s, 0]) - float(p2[o, 0]), float(p1[s, 1]) - float(p2[o, 1]), float(p1[s, 2]) - float(p2[o, 2])
            d2 = dx * dx + dy * dy + dz * dz
            if d2 > r2:
                continue
            acc += math.exp(-d2 / FEATMAP_WIDTH)
        per_o.append(acc)
    return sum(per_o) / denom


def feature_map_score_clipped(xyz1: np.ndarray, static1: MolStatic, xyz2: np.ndarray, static2: MolStatic) -> float:
    return float(np.clip(feature_map_score(xyz1, static1, xyz2, static2), 0.0, 1.0))
