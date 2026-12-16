# SPDX-License-Identifier: Apache-2.0
# Derived from similarity_scoring.py of Runs N' Poses (get_sucos_score, align_molecules), Copyright 2024 Schwede Lab,
# licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
# with the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0 or in
# LICENSES/Apache-2.0.txt at the root of the repository. Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF
# ANY KIND, either express or implied. See the License for the specific language governing permissions and
# limitations under the License.
# Changes: the score of get_sucos_score composed from RDKit-free ports of each RDKit call (O3A alignment, the
# PubChem shape overlay, the feature-map score and the protrude distance), and evaluated for batches of walkers.
"""The paper's per-pair score composed from the exact ports (no RDKit), and its batched walker evaluator.

``score_pair_shape`` is ``oracle.score_pair_shape`` without RDKit: O3A moves the reference ligand
onto the query, the PubChem overlay refines it, then ``0.5 * clip(FeatMap) + 0.5 * (1 - clip(protrude))``.
``score_pair_protein`` places the reference by a given rigid transform instead (the pocket frame).
Everything is forward-only float64/float32 as the C++ is; nothing here is differentiable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tps_cofolding.cvs.sucos.rdkit_exact import featmap
from tps_cofolding.cvs.sucos.rdkit_exact.mol_prep import MolStatic

__all__ = ["PairResult", "score_pair_shape", "score_pair_protein", "sucos_from_placed"]


@dataclass(frozen=True)
class PairResult:
    sucos: float
    feature_map: float  # clipped
    protrude: float  # clipped
    shape_tanimoto: float | None
    color_tanimoto: float | None
    probe_xyz: np.ndarray  # the reference ligand where the pipeline left it (RDKit atom order)


def sucos_from_placed(
    query_xyz: np.ndarray,
    query_static: MolStatic,
    probe_xyz: np.ndarray,
    probe_static: MolStatic,
    *,
    query_feats: tuple[np.ndarray, np.ndarray] | None = None,
    query_canonical: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[float, float, float]:
    """``get_sucos_score(mol_1, mol_2)`` on already placed coordinates: ``(sucos, clipped FeatMap, clipped protrude)``."""
    from tps_cofolding.cvs.sucos.rdkit_exact.shape_protrude import shape_protrude_dist  # noqa: PLC0415

    q = np.asarray(query_xyz, dtype=np.float64)
    p = np.asarray(probe_xyz, dtype=np.float64)
    fm = float(np.clip(featmap.feature_map_score(q, query_static, p, probe_static, feats1=query_feats), 0.0, 1.0))
    pd = float(np.clip(shape_protrude_dist(
        q, query_static.atomic_num,
        p, probe_static.atomic_num,
        rvdw1=query_static.rdkit_rvdw, rvdw2=probe_static.rdkit_rvdw,
        allow_reordering=False, canonical1=query_canonical,
    ), 0.0, 1.0))
    return 0.5 * fm + 0.5 * (1.0 - pd), fm, pd


def score_pair_shape(
    query_xyz: np.ndarray,
    query_static: MolStatic,
    ref_xyz: np.ndarray,
    ref_static: MolStatic,
    *,
    max_preiters: int = 100,
    max_postiters: int = 100,
    query_hist: np.ndarray | None = None,
    ref_hist: np.ndarray | None = None,
    query_prepared: object | None = None,
    query_feats: tuple[np.ndarray, np.ndarray] | None = None,
    query_canonical: tuple[np.ndarray, np.ndarray] | None = None,
) -> PairResult:
    """The paper's ``sucos_shape`` of one pair (``align_molecules`` then ``get_sucos_score``), exact ports only."""
    from tps_cofolding.cvs.sucos.rdkit_exact.o3a_crippen import crippen_o3a_align  # noqa: PLC0415
    from tps_cofolding.cvs.sucos.rdkit_exact.pubchem_shape import align_mol  # noqa: PLC0415

    q = np.asarray(query_xyz, dtype=np.float64)
    moved, _rmsd = crippen_o3a_align(
        np.asarray(ref_xyz, dtype=np.float64),
        ref_static,
        q,
        query_static,
        max_iters=max_preiters,
        prb_hist=ref_hist,
        ref_hist=query_hist,
    )
    moved, st, ct = align_mol(
        q,
        query_static,
        np.asarray(moved, dtype=np.float64),
        ref_static,
        use_colors=True,
        opt_param=1.0,
        max_preiters=max_preiters,
        max_postiters=max_postiters,
        ref_canonical=query_canonical,
        ref_prepared=query_prepared,  # type: ignore[arg-type]
    )
    s, fm, pd = sucos_from_placed(
        q, query_static, moved, ref_static,
        query_feats=query_feats, query_canonical=query_canonical,
    )
    return PairResult(s, fm, pd, float(st), float(ct), np.asarray(moved, dtype=np.float64))


def score_pair_protein(
    query_xyz: np.ndarray,
    query_static: MolStatic,
    ref_xyz: np.ndarray,
    ref_static: MolStatic,
    rotation: np.ndarray,
    translation: np.ndarray,
    *,
    query_feats: tuple[np.ndarray, np.ndarray] | None = None,
    query_canonical: tuple[np.ndarray, np.ndarray] | None = None,
) -> PairResult:
    """The paper's ``sucos_protein``: the reference placed by ``x @ R.T + t`` (a protein-frame superposition), then scored."""
    placed = np.asarray(ref_xyz, dtype=np.float64) @ np.asarray(rotation, dtype=np.float64).reshape(3, 3).T + np.asarray(translation, dtype=np.float64)
    s, fm, pd = sucos_from_placed(
        query_xyz, query_static, placed, ref_static,
        query_feats=query_feats, query_canonical=query_canonical,
    )
    return PairResult(s, fm, pd, None, None, placed)
