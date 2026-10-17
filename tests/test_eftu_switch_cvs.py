"""Crystal-pose CVs of the EF-Tu switch study: one ligand-pose RMSD per CCD code, and the tRNA pose."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tps_cofolding.physics.cv.session_cvs import _xtal_fns, session_cv_names
from tps_cofolding.physics.cv.trna_pose import (
    TRNA_CV_NAMES,
    TrnaPoseEvaluator,
    TrnaReference,
    load_trna_reference,
    make_trna_cv_functions,
    save_trna_reference,
)
from tps_cofolding.physics.cv.xtal_pose import XtalReference, coded_xtal_code, save_xtal_reference


def _rotation(seed: int) -> np.ndarray:
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def test_coded_xtal_names() -> None:
    assert coded_xtal_code("ligand_rmsd_gnp_xtal") == "gnp"
    assert coded_xtal_code("ligand_rmsd_mau_xtal") == "mau"
    assert coded_xtal_code("ligand_rmsd_site2_xtal") is None
    assert coded_xtal_code("ligand_rmsd_xtal") is None
    assert coded_xtal_code("lddt_pli_xtal") is None


def test_session_builds_coded_and_trna_names() -> None:
    names = ["rmsd_to_gtp_form", "ligand_rmsd_gdp_xtal", "trna_rmsd_xtal", "acceptor_rmsd_xtal"]
    assert session_cv_names(names) == names[1:]


def test_dump_cv_validation_accepts_the_new_names() -> None:
    from tps_cofolding.evaluation.tps.oneopes_cv_dump import validate_dump_cvs_known

    validate_dump_cvs_known(
        ["ligand_rmsd_gnp_xtal", "trna_rmsd_xtal", "acceptor_rmsd_xtal", "rmsd_to_gtp_form"],
        bias_cvs=["rmsd_to_gtp_form", "rmsd_to_gdp_form"], aux_names=[], benchmark="pilot",
    )


def _toy_trna_ref(n_live: int = 40) -> tuple[TrnaReference, np.ndarray]:
    rng = np.random.default_rng(0)
    x = rng.normal(scale=10.0, size=(n_live, 3))
    ref = TrnaReference(align_idx=np.arange(0, 20), align_ref=x[:20].copy(),
                        trna_idx=np.arange(20, 35), trna_ref=x[20:35].copy(),
                        acc_idx=np.arange(35, 40), acc_ref=x[35:40].copy(), n_live=n_live)
    return ref, x


def test_trna_rmsd_is_zero_on_the_reference_and_invariant_to_rigid_motion() -> None:
    ref, x = _toy_trna_ref()
    ev = TrnaPoseEvaluator(ref, device="cpu")
    moved = x @ _rotation(1).T + np.array([5.0, -3.0, 2.0])
    out = ev.evaluate(torch.as_tensor(np.stack([x, moved])))
    for name in TRNA_CV_NAMES:
        assert torch.allclose(out[name], torch.zeros(2, dtype=torch.float64), atol=1e-5), name  # sqrt(1e-12) floor


def test_trna_rmsd_reads_a_shift_of_the_rna_only() -> None:
    ref, x = _toy_trna_ref()
    y = x.copy()
    y[20:35] += np.array([2.0, 0.0, 0.0])  # the tRNA moves 2 A against the protein; the acceptor stays
    out = TrnaPoseEvaluator(ref, device="cpu").evaluate(torch.as_tensor(y))
    assert out["trna_rmsd_xtal"].item() == pytest.approx(2.0, abs=1e-6)
    assert out["acceptor_rmsd_xtal"].item() == pytest.approx(0.0, abs=1e-6)


def test_trna_reference_round_trip_and_functions(tmp_path) -> None:
    ref, x = _toy_trna_ref()
    p = save_trna_reference(tmp_path / "trna.npz", ref, source="toy")
    back = load_trna_reference(p)
    assert back.n_live == ref.n_live and np.array_equal(back.trna_idx, ref.trna_idx)
    fns = make_trna_cv_functions(TrnaPoseEvaluator(back, device="cpu"), list(TRNA_CV_NAMES))
    assert set(fns) == set(TRNA_CV_NAMES)
    assert fns["trna_rmsd_xtal"](torch.as_tensor(x)).item() == pytest.approx(0.0, abs=1e-6)


def test_coded_ligand_rmsd_reads_its_own_reference(tmp_path) -> None:
    rng = np.random.default_rng(3)
    n_live = 30
    x = rng.normal(scale=8.0, size=(n_live, 3))
    lig = np.arange(20, 26)
    site = np.arange(0, 12)
    ref = XtalReference(lig_idx=lig, lig_ref=x[lig], perms=np.arange(lig.size)[None, :], site_idx=site,
                        site_ref=x[site], prot_idx=np.arange(0, 20), prot_ref=x[:20], n_live=n_live)
    path = save_xtal_reference(tmp_path / "gnp.npz", ref)
    cfg = {"study": {"xtal": {"references": {"gnp": str(path)}}}}
    fns = _xtal_fns(["ligand_rmsd_gnp_xtal"], SimpleNamespace(n_live=n_live), cfg, torch.device("cpu"))
    assert set(fns) == {"ligand_rmsd_gnp_xtal"}
    assert fns["ligand_rmsd_gnp_xtal"](torch.as_tensor(x)).item() == pytest.approx(0.0, abs=0.05)
