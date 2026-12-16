"""Sampler CVs of the exact score: both backends agree with the paper's RDKit calls on a toy complex."""

from __future__ import annotations

import numpy as np
import pytest
import torch

pytest.importorskip("rdkit.Chem")

from tests.test_sucos_pocket import _system  # noqa: E402
from tps_cofolding.cvs.sucos import reference as sr  # noqa: E402
from tps_cofolding.cvs.sucos.rdkit_exact import exact_cpu, oracle  # noqa: E402
from tps_cofolding.cvs.sucos.rdkit_exact.session import (
    PAPER_SUCOS_CV_NAMES,
    PaperSucosEvaluator,
    make_paper_sucos_cv_functions,
)


@pytest.fixture(scope="module")
def toy():
    """The toy complex of test_sucos_pocket with version-2 ligand blocks; the reference is a shifted other molecule."""
    table, xyz, bundle, q, r = _system("CC(=O)Oc1ccccc1C(=O)O", "OC(=O)c1ccccc1O")
    qblock = sr.rdkit_ligand_block(q)
    bundle["query_ligand"]["static"], bundle["query_ligand"]["molblock"] = qblock["static"], qblock["molblock"]
    ref = bundle["references"][0]
    ref["ligand_code"] = "REF"
    ref["rdkit"] = sr.rdkit_ligand_block(r)
    bundle["version"] = 2
    return table, np.asarray(xyz, dtype=np.float64), bundle, q, r


def _walkers(xyz: np.ndarray, lig_idx: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """``n`` copies of the toy with the ligand rigidly jittered (the protein kept), so pockets and scores vary."""
    from tests.rdkit_exact.molecules import random_rigid_pose

    rng = np.random.default_rng(seed)
    out = np.repeat(xyz[None], n, axis=0)
    for b in range(1, n):
        out[b, lig_idx] = random_rigid_pose(xyz[lig_idx], rng, shift=1.5)
    return out


def test_rdkit_backend_matches_direct_oracle_calls(toy):
    table, xyz, bundle, q, r = toy
    ev = PaperSucosEvaluator(bundle, table, backend="rdkit", workers=1)
    x = _walkers(xyz, ev.geometry.lig_idx, 4)
    pairs = ev.evaluate_pairs(x)
    from tests.rdkit_exact.molecules import with_coords

    for b in range(x.shape[0]):
        want = oracle.score_pair_shape(with_coords(q, x[b, ev.geometry.lig_idx]), r)
        assert pairs["sucos_shape"][b, 0] == pytest.approx(want.sucos, abs=1e-12)
        assert pairs["shape_tanimoto"][b, 0] == pytest.approx(want.shape_tanimoto, abs=1e-12)
    vals = ev.evaluate(torch.as_tensor(x), need=PAPER_SUCOS_CV_NAMES)
    assert vals["sucos_shape_pocket_qcov"].shape == (4,)
    assert torch.allclose(vals["sucos_shape_pocket_qcov"], torch.as_tensor(pairs["pocket_qcov"][:, 0] * pairs["sucos_shape"][:, 0]))
    assert torch.all(vals["sucos_ref"] == 0)
    ev.close()


def test_cv_callables_share_one_evaluation_and_handle_single_walkers(toy):
    table, xyz, bundle, q, r = toy
    ev = PaperSucosEvaluator(bundle, table, backend="rdkit", workers=1)
    fns = make_paper_sucos_cv_functions(ev, ["sucos_shape", "pocket_qcov", "sucos_shape_pocket_qcov"])
    x = torch.as_tensor(_walkers(xyz, ev.geometry.lig_idx, 3))
    calls = {"n": 0}
    orig = ev.evaluate

    def counting(coords, *, need):
        calls["n"] += 1
        return orig(coords, need=need)

    ev.evaluate = counting  # type: ignore[method-assign]
    a, b, c = fns["sucos_shape"](x), fns["pocket_qcov"](x), fns["sucos_shape_pocket_qcov"](x)
    assert calls["n"] == 1 and a.shape == (3,) and torch.allclose(c, a * b)
    one = fns["sucos_shape"](x[0])
    assert one.dim() == 0 and one == a[0]
    with pytest.raises(ValueError):
        make_paper_sucos_cv_functions(ev, ["sucos_pocket_shape"])
    ev.close()


def test_torch_backend_equals_rdkit_backend(toy):
    for m in ("canonical_frame", "shape_protrude", "pubchem_shape", "o3a_crippen"):
        pytest.importorskip(f"tps_cofolding.cvs.sucos.rdkit_exact.{m}")
    table, xyz, bundle, q, r = toy
    x = torch.as_tensor(_walkers(xyz, exact_cpu.ExactSucosRDKit(bundle, table, workers=1).lig_idx, 4))
    a = PaperSucosEvaluator(bundle, table, backend="rdkit", workers=1).evaluate_pairs(x)
    b = PaperSucosEvaluator(bundle, table, backend="torch").evaluate_pairs(x)
    for n in exact_cpu.EXACT_PAIR_NAMES:
        np.testing.assert_array_equal(b[n], a[n], err_msg=n)  # the ports are bitwise RDKit's


@pytest.mark.parametrize("backend", ["torch", "rdkit"])
def test_exact_branch_and_bound_pruning_matches_unpruned_bitwise(toy, backend: str):
    """Multi-reference pruning on pocket_qcov matches unpruned max_k and argmax_k bit-for-bit."""
    import copy

    table, xyz, bundle_base, _q, _r = toy
    bundle = copy.deepcopy(bundle_base)
    ref0 = bundle["references"][0]
    cov_full = list(ref0["covered_query_residues"])
    r_zero = copy.deepcopy(ref0)
    r_zero["id"] = "ref_zero"
    r_zero["covered_query_residues"] = []
    r_low = copy.deepcopy(ref0)
    r_low["id"] = "ref_low"
    r_low["covered_query_residues"] = cov_full[: max(1, len(cov_full) // 4)]
    r_high_a = copy.deepcopy(ref0)
    r_high_a["id"] = "ref_high_a"
    r_high_b = copy.deepcopy(ref0)
    r_high_b["id"] = "ref_high_b"
    bundle["references"] = [r_zero, r_low, r_high_a, r_high_b]

    ev = PaperSucosEvaluator(bundle, table, backend=backend, workers=2)
    x = torch.as_tensor(_walkers(xyz, ev.geometry.lig_idx, 4, seed=7))
    full = ev.evaluate(x, need=PAPER_SUCOS_CV_NAMES)
    pruned_shape = ev.evaluate(x, need=("sucos_shape_pocket_qcov", "sucos_ref"))
    pruned_prot = ev.evaluate(x, need=("sucos_protein_pocket_qcov",))
    for k in ("sucos_shape_pocket_qcov", "sucos_ref"):
        np.testing.assert_array_equal(pruned_shape[k].numpy(), full[k].numpy(), err_msg=(backend, k))
    np.testing.assert_array_equal(
        pruned_prot["sucos_protein_pocket_qcov"].numpy(),
        full["sucos_protein_pocket_qcov"].numpy(),
        err_msg=(backend, "sucos_protein_pocket_qcov"),
    )
    ev.close()


def test_numba_and_pure_python_fallback_match_bitwise(toy, monkeypatch):
    """Disabling HAS_NUMBA falls back to pure-Python ports that match Numba bit-for-bit."""
    from tps_cofolding.cvs.sucos.rdkit_exact import featmap, o3a_crippen, pubchem_shape, shape_protrude

    table, xyz, bundle, _q, _r = toy
    ev = PaperSucosEvaluator(bundle, table, backend="torch", workers=2)
    x = torch.as_tensor(_walkers(xyz, ev.geometry.lig_idx, 3, seed=13))
    with_numba = ev.evaluate_pairs(x)

    for mod in (featmap, o3a_crippen, pubchem_shape, shape_protrude):
        monkeypatch.setattr(mod, "HAS_NUMBA", False)
    without_numba = ev.evaluate_pairs(x)
    for n in exact_cpu.EXACT_PAIR_NAMES:
        np.testing.assert_array_equal(without_numba[n], with_numba[n], err_msg=n)
    ev.close()


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_triton_shape_protrude_matches_rdkit_bitwise(toy):
    from rdkit.Chem import rdShapeHelpers
    from tests.rdkit_exact.molecules import with_coords
    from tps_cofolding.cvs.sucos.rdkit_exact._triton_protrude import (
        HAS_TRITON,
        protrude_distances_from_counts,
        shape_protrude_counts_triton,
    )
    from tps_cofolding.cvs.sucos.rdkit_exact.canonical_frame import (
        compute_canonical_transform,
        transform_points,
    )
    from tps_cofolding.cvs.sucos.rdkit_exact.mol_prep import MolStatic
    from tps_cofolding.cvs.sucos.rdkit_exact.shape_protrude import conf_box, grid_shape, union_box

    if not HAS_TRITON:
        pytest.skip("triton not installed")
    table, xyz, bundle, q, r = toy
    q_static = MolStatic.from_json(bundle["query_ligand"]["static"])
    r_static = MolStatic.from_json(bundle["references"][0]["rdkit"]["static"])
    r_xyz = np.asarray(bundle["references"][0]["rdkit"]["xyz"], dtype=np.float64)
    ev = PaperSucosEvaluator(bundle, table, backend="torch", workers=1)
    x = _walkers(xyz, ev.geometry.lig_idx, 4, seed=11)

    nums, offs, c1s, r1s, c2s, r2s, wants = [], [], [], [], [], [], []
    keep1 = np.asarray(q_static.atomic_num) != 1
    keep2 = np.asarray(r_static.atomic_num) != 1
    for b in range(x.shape[0]):
        q_xyz = x[b, ev.geometry.lig_idx]
        rot, trans = compute_canonical_transform(q_xyz, q_static.atomic_num)
        t1 = transform_points(rot, trans, q_xyz)
        t2 = transform_points(rot, trans, r_xyz)
        lb, rt = union_box(*conf_box(t1, 2.5), *conf_box(t2, 2.5))
        nums.append(grid_shape(rt - lb, 0.5))
        offs.append(lb)
        c1s.append(t1[keep1])
        r1s.append(0.8 * np.asarray(q_static.rdkit_rvdw, dtype=np.float64)[keep1])
        c2s.append(t2[keep2])
        r2s.append(0.8 * np.asarray(r_static.rdkit_rvdw, dtype=np.float64)[keep2])
        wants.append(float(rdShapeHelpers.ShapeProtrudeDist(with_coords(q, q_xyz), r, allowReordering=False)))

    counts = shape_protrude_counts_triton(
        np.asarray(nums, dtype=np.int64),
        np.asarray(offs, dtype=np.float64),
        c1s, r1s, c2s, r2s,
        device="cuda",
    )
    got = protrude_distances_from_counts(counts, allow_reordering=False)
    np.testing.assert_array_equal(got, np.asarray(wants, dtype=np.float64))
