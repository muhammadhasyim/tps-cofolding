"""The composed exact score equals the paper's pipeline run through RDKit, on random pairs and on real walkers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rdkit.Chem")
for _m in ("canonical_frame", "shape_protrude", "pubchem_shape", "o3a_crippen"):
    pytest.importorskip(f"tps_cofolding.physics.cv.rdkit_exact.{_m}")

from tests.rdkit_exact.molecules import all_molecules, random_rigid_pose, with_coords  # noqa: E402
from tps_cofolding.physics.cv.rdkit_exact import mol_prep, oracle, sucos_paper  # noqa: E402

FIXTURE = Path(__file__).with_name("data") / "walker_pairs.json"


@pytest.fixture(scope="module")
def mols():
    return all_molecules()


@pytest.fixture(scope="module")
def statics(mols):
    return {k: mol_prep.mol_static(m) for k, m in mols.items()}


def test_random_pairs_match_the_oracle(mols, statics):
    rng = np.random.default_rng(5)
    names = list(mols)
    worst = 0.0
    for _ in range(60):
        a, b = rng.choice(names, 2, replace=True)
        xa = mols[a].GetConformer().GetPositions()
        xb = random_rigid_pose(mols[b].GetConformer().GetPositions(), rng, shift=6.0)
        want = oracle.score_pair_shape(mols[a], with_coords(mols[b], xb))
        got = sucos_paper.score_pair_shape(xa, statics[a], xb, statics[b])
        assert got.shape_tanimoto == pytest.approx(want.shape_tanimoto, abs=1e-6), (a, b)
        assert got.color_tanimoto == pytest.approx(want.color_tanimoto, abs=1e-6), (a, b)
        assert got.feature_map == pytest.approx(want.feature_map, abs=1e-6), (a, b)
        assert got.protrude == pytest.approx(want.protrude, abs=1e-9), (a, b)  # integer grid arithmetic
        assert got.sucos == pytest.approx(want.sucos, abs=1e-6), (a, b)
        worst = max(worst, float(np.abs(got.probe_xyz - want.probe_xyz).max()))
    assert worst < 1e-4, worst


def test_real_walkers_match_the_recorded_exact_scores():
    fx = json.loads(FIXTURE.read_text())
    for sysname, d in fx["systems"].items():
        qs = mol_prep.MolStatic.from_json(d["query_static"])
        refs = [(mol_prep.MolStatic.from_json(r["rdkit"]["static"]), np.asarray(r["rdkit"]["xyz"], dtype=np.float64)) for r in d["references"]]
        for b, qxyz in enumerate(np.asarray(d["query_xyz"], dtype=np.float64)):
            for k, (rs, rxyz) in enumerate(refs):
                got = sucos_paper.score_pair_shape(qxyz, qs, rxyz, rs)
                assert got.sucos == pytest.approx(d["pairs"]["sucos_shape"][b][k], abs=1e-6), (sysname, b, k)
                assert got.shape_tanimoto == pytest.approx(d["pairs"]["shape_tanimoto"][b][k], abs=1e-6), (sysname, b, k)
                assert got.protrude == pytest.approx(d["pairs"]["protrude_shape"][b][k], abs=1e-9), (sysname, b, k)
