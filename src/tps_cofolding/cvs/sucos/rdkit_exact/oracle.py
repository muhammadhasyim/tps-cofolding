# SPDX-License-Identifier: Apache-2.0
# Derived from similarity_scoring.py of Runs N' Poses (get_sucos_score, align_molecules), Copyright 2024 Schwede Lab,
# licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
# with the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0 or in
# LICENSES/Apache-2.0.txt at the root of the repository. Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF
# ANY KIND, either express or implied. See the License for the specific language governing permissions and
# limitations under the License.
# Changes: reduced to the scoring functions (align_molecules_crippen, align_molecules, get_feature_map_score and
# get_sucos_score, renamed), with the pair scores returned as one record and a variant that applies a given rigid
# motion instead of the shape alignment; the dataset loops, file handling and parallel driver are left out.
"""The Runs N' Poses scoring pipeline run through RDKit itself (the ground truth for the ports).

This is ``similarity_scoring.py`` of the Runs N' Poses repository reduced to the calls that produce one
``sucos_shape`` / ``sucos_protein`` value for a (query ligand, training ligand) pair, kept
call-for-call identical to the paper: the same RDKit functions, the same defaults, the same order.
Tests compare every port against these functions; nothing in the sampler calls this module.

Vocabulary (the paper's): ``mol_1`` is the query ligand (for us: the walker's), ``mol_2`` the
training-set ligand. ``align_molecules(mol_1, mol_2)`` moves ``mol_2``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "PHARMACOPHORE_FEATURES",
    "PairScore",
    "crippen_o3a_align",
    "shape_align",
    "align_molecules",
    "feature_map_score",
    "shape_protrude_dist",
    "sucos_score",
    "score_pair_shape",
    "score_pair_protein",
]

# Feature types to keep for pharmacophore scoring (similarity_scoring.py)
PHARMACOPHORE_FEATURES = ("Donor", "Acceptor", "NegIonizable", "PosIonizable", "ZnBinder", "Aromatic", "Hydrophobe", "LumpedHydrophobe")

_FDEF = None
_FEAT_MAP_PARAMS = None


def _featmap_setup():
    global _FDEF, _FEAT_MAP_PARAMS  # noqa: PLW0603
    if _FDEF is None:
        from rdkit import RDConfig  # noqa: PLC0415
        from rdkit.Chem import AllChem  # noqa: PLC0415
        from rdkit.Chem.FeatMaps import FeatMaps  # noqa: PLC0415

        _FDEF = AllChem.BuildFeatureFactory(os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef"))
        _FEAT_MAP_PARAMS = {k: FeatMaps.FeatMapParams() for k in _FDEF.GetFeatureFamilies()}
    return _FDEF, _FEAT_MAP_PARAMS


@dataclass(frozen=True)
class PairScore:
    sucos: float
    feature_map: float  # clipped to [0, 1] as the paper does before combining
    protrude: float  # clipped to [0, 1]
    shape_tanimoto: float | None = None  # from rdShapeAlign.AlignMol (shape-aligned route only)
    color_tanimoto: float | None = None
    probe_xyz: np.ndarray | None = None  # mol_2 coordinates after alignment, RDKit atom order


def crippen_o3a_align(reference: Any, mobile: Any, iterations: int = 100) -> float:
    """``align_molecules_crippen``: ``GetCrippenO3A(mol_probe, mol_ref, maxIters=iterations).Align()``; moves ``mobile``."""
    from rdkit.Chem import rdMolAlign  # noqa: PLC0415

    o3a = rdMolAlign.GetCrippenO3A(mobile, reference, maxIters=iterations)
    return float(o3a.Align())


def shape_align(reference: Any, mobile: Any, max_preiters: int = 100, max_postiters: int = 100) -> tuple[float, float]:
    """``rdShapeAlign.AlignMol(reference, mobile, max_preiters=, max_postiters=)`` with the paper's (default) ``useColors=True, opt_param=1.0``."""
    from rdkit.Chem import rdShapeAlign  # noqa: PLC0415

    st, ct = rdShapeAlign.AlignMol(reference, mobile, max_preiters=max_preiters, max_postiters=max_postiters)
    return float(st), float(ct)


def align_molecules(reference: Any, mobile: Any, max_preiters: int = 100, max_postiters: int = 100) -> tuple[float, float]:
    """The paper's ``align_molecules``: Crippen O3A then PubChem shape alignment; moves ``mobile`` in place."""
    crippen_o3a_align(reference, mobile, iterations=max_preiters)
    return shape_align(reference, mobile, max_preiters=max_preiters, max_postiters=max_postiters)


def feature_map_score(mol_1: Any, mol_2: Any) -> float:
    """The paper's ``get_feature_map_score`` (score mode ``All``), unclipped."""
    from rdkit.Chem.FeatMaps import FeatMaps  # noqa: PLC0415

    fdef, params = _featmap_setup()
    feat_lists = []
    for molecule in (mol_1, mol_2):
        raw = fdef.GetFeaturesForMol(molecule)
        feat_lists.append([f for f in raw if f.GetFamily() in PHARMACOPHORE_FEATURES])
    maps = [FeatMaps.FeatMap(feats=x, weights=[1] * len(x), params=params) for x in feat_lists]
    maps[0].scoreMode = FeatMaps.FeatMapScoreMode.All
    score = maps[0].ScoreFeats(feat_lists[1])
    return score / min(maps[0].GetNumFeatures(), len(feat_lists[1]))


def shape_protrude_dist(mol_1: Any, mol_2: Any) -> float:
    """``rdShapeHelpers.ShapeProtrudeDist(mol_1, mol_2, allowReordering=False)``, unclipped."""
    from rdkit.Chem import rdShapeHelpers  # noqa: PLC0415

    return float(rdShapeHelpers.ShapeProtrudeDist(mol_1, mol_2, allowReordering=False))


def sucos_score(mol_1: Any, mol_2: Any) -> tuple[float, float, float]:
    """The paper's ``get_sucos_score``: ``(sucos, clipped feature-map score, clipped protrude distance)``."""
    fm = float(np.clip(feature_map_score(mol_1, mol_2), 0, 1))
    pd = float(np.clip(shape_protrude_dist(mol_1, mol_2), 0, 1))
    return 0.5 * fm + 0.5 * (1 - pd), fm, pd


def score_pair_shape(mol_1: Any, mol_2: Any, max_preiters: int = 100, max_postiters: int = 100) -> PairScore:
    """``sucos_shape`` of the paper for one pair: align ``mol_2`` onto ``mol_1``, then score. ``mol_2`` is copied."""
    from rdkit import Chem  # noqa: PLC0415

    probe = Chem.Mol(mol_2)
    st, ct = align_molecules(mol_1, probe, max_preiters=max_preiters, max_postiters=max_postiters)
    s, fm, pd = sucos_score(mol_1, probe)
    return PairScore(s, fm, pd, st, ct, np.asarray(probe.GetConformer().GetPositions(), dtype=np.float64))


def score_pair_protein(mol_1: Any, mol_2: Any, rotation: np.ndarray, translation: np.ndarray) -> PairScore:
    """``sucos_protein`` of the paper: ``mol_2`` placed by a protein-frame superposition ``x @ R.T + t``, no ligand alignment."""
    from rdkit import Chem  # noqa: PLC0415
    from rdkit.Geometry import Point3D  # noqa: PLC0415

    probe = Chem.Mol(mol_2)
    conf = probe.GetConformer()
    xyz = np.asarray(conf.GetPositions(), dtype=np.float64) @ np.asarray(rotation, dtype=np.float64).reshape(3, 3).T + np.asarray(translation, dtype=np.float64)
    for i in range(probe.GetNumAtoms()):
        conf.SetAtomPosition(i, Point3D(*map(float, xyz[i])))
    s, fm, pd = sucos_score(mol_1, probe)
    return PairScore(s, fm, pd, None, None, xyz)
