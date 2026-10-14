"""The FeatMap port equals RDKit's ``FeatMap.ScoreFeats`` as the paper calls it, bit for bit."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("rdkit.Chem")

from tests.rdkit_exact.molecules import all_molecules, random_rigid_pose, with_coords  # noqa: E402
from tps_cofolding.physics.cv.rdkit_exact import featmap, mol_prep, oracle  # noqa: E402


@pytest.fixture(scope="module")
def mols():
    return all_molecules()


@pytest.fixture(scope="module")
def statics(mols):
    return {k: mol_prep.mol_static(m) for k, m in mols.items()}


def test_feature_points_equal_rdkit_positions_bitwise(mols, statics):
    import os

    from rdkit import RDConfig
    from rdkit.Chem import AllChem

    factory = AllChem.BuildFeatureFactory(os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef"))
    rng = np.random.default_rng(1)
    for name, mol in mols.items():
        xyz = random_rigid_pose(mol.GetConformer().GetPositions(), rng)
        moved = with_coords(mol, xyz)
        ref = [f for f in factory.GetFeaturesForMol(moved) if f.GetFamily() in oracle.PHARMACOPHORE_FEATURES]
        pts, fam = featmap.feature_points(xyz, statics[name])
        assert len(ref) == pts.shape[0]
        got = sorted((f, tuple(p)) for f, p in zip(fam, pts.tolist(), strict=True))
        want = sorted((mol_prep._FAMILY_ID[f.GetFamily()], tuple(list(f.GetPos()))) for f in ref)
        assert got == want, name  # exact: same weights, same summation order as getPos


def test_score_equals_rdkit_on_random_pairs(mols, statics):
    rng = np.random.default_rng(2)
    names = list(mols)
    n = 0
    for _ in range(150):
        a, b = rng.choice(names, 2, replace=True)
        xa = mols[a].GetConformer().GetPositions()
        xb = random_rigid_pose(mols[b].GetConformer().GetPositions(), rng, shift=rng.uniform(0.0, 4.0))
        xb += xa.mean(0) - mols[b].GetConformer().GetPositions().mean(0)  # overlapping placements score > 0
        want = oracle.feature_map_score(with_coords(mols[a], xa), with_coords(mols[b], xb))
        got = featmap.feature_map_score(xa, statics[a], xb, statics[b])
        assert got == want, (a, b)
        n += want > 0
    assert n > 50  # the test exercised non-trivial overlaps


def test_clip_and_empty_feature_sets(statics):
    s = statics["aspirin"]
    xyz = np.zeros((s.n_atoms, 3))
    empty = mol_prep.MolStatic(s.atomic_num, s.bondi_radius, s.rdkit_rvdw, s.crippen_logp, s.crippen_mr, s.pubchem_features, ())
    assert featmap.feature_map_score(xyz, s, xyz, empty) == 0.0
    assert 0.0 <= featmap.feature_map_score_clipped(xyz, s, xyz, s) <= 1.0
