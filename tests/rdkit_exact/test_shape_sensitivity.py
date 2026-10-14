"""The paper's score responds to the query ligand's internal conformation, not only to its placement.

The CV is the paper's ``sucos_shape`` of the walker's ligand against a fixed reference ligand; the
walker's ligand is ``mol_1``, so its torsions, ring puckers and bond geometry enter the shape
overlay, the feature map and the grid protrusion directly. Checked here on the RDKit oracle (the
ported pipeline is checked against the oracle elsewhere).
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("rdkit.Chem")

from tests.rdkit_exact.molecules import SMILES, conformers, embed, random_rigid_pose, with_coords  # noqa: E402
from tps_cofolding.physics.cv.rdkit_exact import oracle  # noqa: E402


def test_torsion_scan_changes_the_score():
    from rdkit import Chem
    from rdkit.Chem import rdMolTransforms as T

    query = embed(SMILES["flexible_ether"], seed=3)
    ref = embed(SMILES["flexible_ether"], seed=99)  # the same molecule, another conformer, far away
    rng = np.random.default_rng(0)
    ref = with_coords(ref, random_rigid_pose(ref.GetConformer().GetPositions(), rng, shift=8.0))
    from tps_cofolding.physics.cv.rdkit_exact import mol_prep, sucos_paper

    qs, rs = mol_prep.mol_static(query), mol_prep.mol_static(ref)
    rxyz = ref.GetConformer().GetPositions()

    def scan(dihedral: tuple[int, int, int, int]) -> list[float]:
        out = []
        for ang in range(0, 360, 60):
            m = Chem.Mol(query)
            T.SetDihedralDeg(m.GetConformer(), *dihedral, float(ang))
            s = oracle.score_pair_shape(m, ref).sucos
            # the RDKit-free port sees the same conformational change
            assert sucos_paper.score_pair_shape(m.GetConformer().GetPositions(), qs, rxyz, rs).sucos == s
            out.append(s)
        return out

    # CCCCOc1...: atoms 2-3-4-5 is the chain-to-ring torsion (swings the butyl group), 0-1-2-3 only turns the methyl.
    swing, methyl = scan((2, 3, 4, 5)), scan((0, 1, 2, 3))
    assert max(swing) - min(swing) > 0.05, swing
    assert max(methyl) - min(methyl) > 0.005, methyl


def test_rigid_motion_of_the_query_leaves_sucos_shape_unchanged_up_to_grid_noise():
    """The shape-aligned route re-places the reference, so moving the whole query is near-invariant;
    the only residual is the grid discretisation of the protrude term (sub-percent)."""
    query = embed(SMILES["ibuprofen"], seed=5)
    ref = with_coords(embed(SMILES["lidocaine"], seed=8), random_rigid_pose(embed(SMILES["lidocaine"], seed=8).GetConformer().GetPositions(), np.random.default_rng(1), shift=6.0))
    base = oracle.score_pair_shape(query, ref)
    rng = np.random.default_rng(2)
    for _ in range(5):
        moved = with_coords(query, random_rigid_pose(query.GetConformer().GetPositions(), rng, shift=5.0))
        s = oracle.score_pair_shape(moved, ref)
        assert abs(s.feature_map - base.feature_map) < 0.05
        assert abs(s.protrude - base.protrude) < 0.05
        assert s.shape_tanimoto == pytest.approx(base.shape_tanimoto, abs=0.02)


def test_different_conformers_of_the_query_give_different_scores():
    ref = embed(SMILES["propranolol_like"], seed=21)
    vals = {round(oracle.score_pair_shape(c, ref).sucos, 4) for c in conformers(SMILES["propranolol_like"], 6)}
    assert len(vals) >= 4
