"""Sampler CVs of the exact score: both backends agree with the paper's RDKit calls on a toy complex."""

from __future__ import annotations

import numpy as np
import pytest
import torch

pytest.importorskip("rdkit.Chem")

from tests.test_sucos_pocket import _system  # noqa: E402
from tps_cofolding.physics.cv import sucos_reference as sr  # noqa: E402
from tps_cofolding.physics.cv.rdkit_exact import exact_cpu, oracle  # noqa: E402
from tps_cofolding.physics.cv.rdkit_exact.session import (  # noqa: E402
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
        pytest.importorskip(f"tps_cofolding.physics.cv.rdkit_exact.{m}")
    table, xyz, bundle, q, r = toy
    x = torch.as_tensor(_walkers(xyz, exact_cpu.ExactSucosRDKit(bundle, table, workers=1).lig_idx, 4))
    a = PaperSucosEvaluator(bundle, table, backend="rdkit", workers=1).evaluate_pairs(x)
    b = PaperSucosEvaluator(bundle, table, backend="torch").evaluate_pairs(x)
    for n in exact_cpu.EXACT_PAIR_NAMES:
        np.testing.assert_array_equal(b[n], a[n], err_msg=n)  # the ports are bitwise RDKit's
