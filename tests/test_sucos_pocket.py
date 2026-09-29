"""SuCOS-pocket CV: kernel parity with RDKit, geometry and differentiability.

Molecules are built from SMILES with RDKit conformers, so nothing here needs
the network or the RCSB cache.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch

Chem = pytest.importorskip("rdkit.Chem")
from rdkit import RDConfig  # noqa: E402
from rdkit.Chem import AllChem, rdShapeHelpers  # noqa: E402
from rdkit.Chem.FeatMaps import FeatMaps  # noqa: E402

from tps_cofolding.physics.cv import sucos_reference as sr  # noqa: E402
from tps_cofolding.physics.cv.live_atoms import LiveAtomTable  # noqa: E402
from tps_cofolding.physics.cv.sucos_pocket import (  # noqa: E402
    SucosPocketEvaluator,
    _weighted_kabsch,
    make_sucos_cv_functions,
)


def _named_mol(smiles: str, seed: int) -> Chem.Mol:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=seed)
    mol = Chem.RemoveHs(mol)
    for a in mol.GetAtoms():
        a.SetProp("_Name", f"{a.GetSymbol()}{a.GetIdx()}")
    return mol


def _rdkit_feature_score(m1: Chem.Mol, m2: Chem.Mol) -> float:
    """Runs N' Poses ``get_feature_map_score`` (similarity_scoring.py L77-91)."""
    fdef = AllChem.BuildFeatureFactory(os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef"))
    params = {k: FeatMaps.FeatMapParams() for k in fdef.GetFeatureFamilies()}
    lists = [[f for f in fdef.GetFeaturesForMol(m) if f.GetFamily() in sr.FEATURE_FAMILIES] for m in (m1, m2)]
    maps = [FeatMaps.FeatMap(feats=x, weights=[1] * len(x), params=params) for x in lists]
    maps[0].scoreMode = FeatMaps.FeatMapScoreMode.All
    return maps[0].ScoreFeats(lists[1]) / min(maps[0].GetNumFeatures(), len(lists[1]))


def _system(query_smiles: str, ref_smiles: str, *, n_res: int = 6):
    """A toy complex: ``n_res`` Gly-like residues around a ligand, plus one reference.

    The protein is a ring of residues around the query ligand; the reference
    system is the same protein, so frame pairs are identity and every residue
    is covered.
    """
    q = _named_mol(query_smiles, 7)
    r = _named_mol(ref_smiles, 11)
    qxyz = q.GetConformer().GetPositions()
    rxyz = r.GetConformer().GetPositions()
    angles = np.linspace(0, 2 * np.pi, n_res, endpoint=False)
    keys, res, elem, xyz = [], [], [], []
    frame, covered = [], []
    for i, a in enumerate(angles, start=1):
        centre = np.array([5.5 * np.cos(a), 5.5 * np.sin(a), 0.5 * i])
        for name, e, off in (("N", "N", 0.0), ("CA", "C", 1.0), ("C", "C", 2.0), ("O", "O", 3.0)):
            keys.append(("A", i, name))
            res.append("GLY")
            elem.append(e)
            xyz.append((centre + np.array([0, 0, off * 0.5])).tolist())
        frame.append([["A", i], (centre + np.array([0, 0, 0.5])).tolist()])
        covered.append(["A", i])
    for a in q.GetAtoms():
        keys.append(("B", 1, a.GetProp("_Name")))
        res.append("LIG")
        elem.append(a.GetSymbol())
        xyz.append(qxyz[a.GetIdx()].tolist())
    table = LiveAtomTable.from_keys(keys, res_names=res, elements=elem)
    rpos = {a.GetProp("_Name"): rxyz[a.GetIdx()] for a in r.GetAtoms()}
    ref_feats = [
        (fam, np.sum([rpos[n] * wi for n, wi in zip(names, w, strict=True)], axis=0).tolist())
        for fam, names, w in sr.ligand_features(r)
    ]
    bundle = {
        "version": 1,
        "query_ligand": {
            "code": "LIG",
            "atom_names": [a.GetProp("_Name") for a in q.GetAtoms()],
            "elements": [a.GetSymbol().upper() for a in q.GetAtoms()],
            "features": [[f, n, w] for f, n, w in sr.ligand_features(q)],
        },
        "references": [{
            "id": "toy", "ligand_elements": [a.GetSymbol().upper() for a in r.GetAtoms()],
            "ligand_xyz": rxyz.tolist(), "features": ref_feats,
            "covered_query_residues": covered, "frame_pairs": frame,
        }],
    }
    return table, np.asarray(xyz), bundle, q, r


def test_horn_kabsch_matches_svd_kabsch() -> None:
    g = torch.Generator().manual_seed(0)
    a = torch.randn(5, 12, 3, generator=g, dtype=torch.float64)
    rot_true = torch.linalg.qr(torch.randn(5, 3, 3, generator=g, dtype=torch.float64))[0]
    rot_true = rot_true * torch.sign(torch.linalg.det(rot_true)).view(-1, 1, 1)
    b = a @ rot_true.transpose(-1, -2) + 3.0
    rot, c_m, c_t = _weighted_kabsch(a, b, torch.ones(5, 12, dtype=torch.float64))
    torch.testing.assert_close((a - c_m) @ rot.transpose(-1, -2) + c_t, b, atol=1e-9, rtol=0)


def test_horn_kabsch_stays_finite_on_degenerate_geometry() -> None:
    """Collinear or coincident pairs (e.g. heavily noised early states)."""
    line = torch.linspace(0, 1, 6, dtype=torch.float64).view(6, 1) * torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64)
    same = torch.zeros(6, 3, dtype=torch.float64)
    for a, b in ((line, line.flip(0)), (same, same), (line, same)):
        x = a.clone().requires_grad_(True)
        rot, _, _ = _weighted_kabsch(x.unsqueeze(0), b.unsqueeze(0), torch.ones(1, 6, dtype=torch.float64))
        rot.sum().backward()
        assert torch.isfinite(rot).all() and torch.isfinite(x.grad).all()
        torch.testing.assert_close(rot[0] @ rot[0].T, torch.eye(3, dtype=torch.float64), atol=1e-8, rtol=0)


@pytest.mark.parametrize("pair", [("NC(=O)c1ccccc1O", "NC(=O)c1ccccc1"), ("CC(=O)Oc1ccccc1C(=O)O", "OC(=O)c1ccccc1O")])
def test_feature_term_is_rdkit_featmap_exactly(pair) -> None:
    table, xyz, bundle, q, r = _system(*pair)
    query, refs = sr.sucos_tensors_for_live_table(bundle, table)
    ev = SucosPocketEvaluator(query, refs, device="cpu")
    x = torch.as_tensor(xyz)
    lig = x[ev.lig_idx].unsqueeze(0).unsqueeze(0)  # identity placement (B=1, K=1)
    ours = float(ev._feature_score(lig)[0, 0])
    assert ours == pytest.approx(min(1.0, max(0.0, _rdkit_feature_score(q, r))), abs=1e-9)


def test_shape_term_tracks_rdkit_protrude() -> None:
    from scipy.spatial.transform import Rotation  # noqa: PLC0415
    from scipy.stats import spearmanr  # noqa: PLC0415

    table, xyz, bundle, q, r = _system("CC(=O)Oc1ccccc1C(=O)O", "OC(=O)c1ccccc1O")
    query, refs = sr.sucos_tensors_for_live_table(bundle, table)
    ev = SucosPocketEvaluator(query, refs, device="cpu")
    qxyz = q.GetConformer().GetPositions()
    rc = r.GetConformer().GetPositions().mean(0)
    rng = np.random.default_rng(3)
    ours, rd = [], []
    for t in range(60):
        rot = Rotation.from_rotvec(rng.normal(0, 0.4 * (t % 5), 3)).as_matrix()
        placed = (qxyz - qxyz.mean(0)) @ rot.T + rc + rng.normal(0, 0.5 * (t % 4), 3)
        pm = sr.mol_with_coords(q, [a.GetProp("_Name") for a in q.GetAtoms()], placed)
        rd.append(1 - min(max(rdShapeHelpers.ShapeProtrudeDist(pm, r, allowReordering=False), 0), 1))
        lig = torch.as_tensor(placed)
        v = float(ev._cross_volume(lig.view(1, 1, -1, 3))[0, 0] / ev._self_volume(lig.unsqueeze(0))[0])
        ours.append(min(1.0, v))
    ours, rd = np.asarray(ours), np.asarray(rd)
    assert spearmanr(ours, rd).correlation > 0.95
    assert np.abs(ours - rd).mean() < 0.07


def test_self_similarity_is_one_and_moves_down_when_displaced() -> None:
    smi = "NC(=O)c1ccccc1O"
    table, xyz, bundle, q, _ = _system(smi, smi)
    # Make the reference the query's own pose.
    bundle["references"][0]["ligand_xyz"] = q.GetConformer().GetPositions().tolist()
    names = [a.GetProp("_Name") for a in q.GetAtoms()]
    pos = dict(zip(names, q.GetConformer().GetPositions(), strict=True))
    bundle["references"][0]["features"] = [
        (f, np.sum([pos[n] * wi for n, wi in zip(ns, w, strict=True)], axis=0).tolist())
        for f, ns, w in sr.ligand_features(q)
    ]
    query, refs = sr.sucos_tensors_for_live_table(bundle, table)
    ev = SucosPocketEvaluator(query, refs, device="cpu", pocket_width=0.05)
    x = torch.as_tensor(xyz)
    moved = x.clone()
    moved[ev.lig_idx] += torch.tensor([2.0, 0.0, 0.0], dtype=torch.float64)
    out = ev.evaluate(torch.stack([x, moved]))
    assert float(out["sucos_pocket_qcov"][0]) == pytest.approx(1.0, abs=1e-3)
    assert float(out["sucos_pocket_protein"][0]) == pytest.approx(1.0, abs=0.02)
    assert float(out["sucos_pocket_protein"][1]) < float(out["sucos_pocket_protein"][0]) - 0.1
    # Shape alignment recovers the displaced pose; the pocket frame does not.
    assert float(out["sucos_pocket_shape"][1]) > float(out["sucos_pocket_protein"][1])


def test_protein_frame_cv_gradcheck_and_batch_invariance() -> None:
    table, xyz, bundle, _, _ = _system("NC(=O)c1ccccc1O", "NC(=O)c1ccccc1")
    query, refs = sr.sucos_tensors_for_live_table(bundle, table)
    ev = SucosPocketEvaluator(query, refs, device="cpu", temperature=0.05)
    fns = make_sucos_cv_functions(ev, ["sucos_pocket_protein"])
    x = torch.as_tensor(xyz).unsqueeze(0).clone().requires_grad_(True)
    assert torch.autograd.gradcheck(lambda c: fns["sucos_pocket_protein"](c), (x,), eps=1e-6, atol=1e-5)
    g = torch.Generator().manual_seed(1)
    xs = torch.as_tensor(xyz).unsqueeze(0) + 0.3 * torch.randn(4, *xyz.shape, generator=g, dtype=torch.float64)
    full = fns["sucos_pocket_protein"](xs)
    one = fns["sucos_pocket_protein"](xs[2:3].clone())
    assert float(full[2]) == pytest.approx(float(one[0]), abs=1e-12)


def test_noisy_states_stay_finite_with_finite_gradients() -> None:
    table, xyz, bundle, _, _ = _system("NC(=O)c1ccccc1O", "NC(=O)c1ccccc1")
    query, refs = sr.sucos_tensors_for_live_table(bundle, table)
    ev = SucosPocketEvaluator(query, refs, device="cpu")
    g = torch.Generator().manual_seed(2)
    for sigma in (0.5, 5.0, 50.0, 160.0):
        x = (torch.as_tensor(xyz) + sigma * torch.randn(3, *xyz.shape, generator=g, dtype=torch.float64)).requires_grad_(True)
        out = ev.evaluate(x, need=("sucos_pocket_protein", "sucos_pocket_shape"))
        (out["sucos_pocket_protein"].sum() + out["sucos_pocket_shape"].sum()).backward()
        assert torch.isfinite(out["sucos_pocket_protein"]).all()
        assert torch.isfinite(x.grad).all()


def test_wrong_bundle_is_rejected() -> None:
    table, _, bundle, _, _ = _system("NC(=O)c1ccccc1O", "NC(=O)c1ccccc1")
    bundle["query_ligand"]["atom_names"][0] = "XX99"
    with pytest.raises(ValueError, match="not in the live"):
        sr.sucos_tensors_for_live_table(bundle, table)


def test_plinder_system_ids() -> None:
    assert sr.rnp_system_parts("7b33__1__1.A__1.F") == ("7b33", 1, ["A"], ["F"])
    assert sr.rnp_system_parts("7b34__1__1.A__1.E_1.I") == ("7b34", 1, ["A"], ["E", "I"])
    with pytest.raises(ValueError, match="symmetry-copy"):
        sr.rnp_system_parts("1abc__1__2.A__1.B")


def test_dp_alignment_recovers_a_shifted_diagonal() -> None:
    score = np.zeros((6, 8))
    for i in range(6):
        score[i, i + 2] = 1.0
    assert sr._dp_align(score, gap=0.1) == [(i, i + 2) for i in range(6)]
