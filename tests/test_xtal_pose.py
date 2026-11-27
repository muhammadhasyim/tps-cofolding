"""Ligand RMSD / LDDT-PLI against the crystal pose (``physics.cv.xtal_pose``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tps_cofolding.cvs.crystal_pose import XTAL_CV_NAMES, XtalPoseEvaluator, XtalReference, make_xtal_cv_functions


def _toy(n_site: int = 8, seed: int = 0) -> tuple[XtalReference, np.ndarray]:
    """Receptor ring around a 5-atom ligand; atoms 1 and 2 are symmetry mates."""
    rng = np.random.default_rng(seed)
    lig = np.array([[0.0, 0, 0], [1.4, 0.8, 0], [1.4, -0.8, 0], [-1.3, 0, 0.3], [-2.4, 0.6, 0.2]])
    ang = np.linspace(0, 2 * np.pi, n_site, endpoint=False)
    site = np.stack([4.5 * np.cos(ang), 4.5 * np.sin(ang), rng.normal(0, 0.8, n_site)], 1)
    far = site * 2.5
    prot = np.concatenate([site, far])
    x = np.concatenate([prot, lig])
    n_p = prot.shape[0]
    lig_idx = np.arange(n_p, n_p + 5)
    perms = np.array([[0, 1, 2, 3, 4], [0, 2, 1, 3, 4]])
    ref = XtalReference(
        lig_idx=lig_idx, lig_ref=lig, perms=perms,
        site_idx=np.arange(n_site), site_ref=site,
        prot_idx=np.arange(n_p), prot_ref=prot, n_live=x.shape[0],
    )
    return ref, x


def test_crystal_scores_itself_perfectly_and_symmetry_is_respected() -> None:
    ref, x = _toy()
    ev = XtalPoseEvaluator(ref, device="cpu")
    swapped = x.copy()
    swapped[ref.lig_idx[[1, 2]]] = x[ref.lig_idx[[2, 1]]]
    out = ev.evaluate(torch.as_tensor(np.stack([x, swapped])))
    # Softmin over symmetry mates (tau 0.1 Å) leaves a ~e^-10-weighted share of
    # the other ordering: ~4e-5 Å here.
    torch.testing.assert_close(out["ligand_rmsd_xtal"], torch.zeros(2, dtype=torch.float64), atol=1e-4, rtol=0)
    torch.testing.assert_close(out["lddt_pli_xtal"], torch.ones(2, dtype=torch.float64), atol=1e-12, rtol=0)


def test_rigid_motion_of_the_whole_complex_changes_nothing() -> None:
    ref, x = _toy()
    ev = XtalPoseEvaluator(ref, device="cpu")
    q, _ = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))
    q *= np.sign(np.linalg.det(q))
    moved = x @ q.T + np.array([5.0, -2.0, 7.0])
    out = ev.evaluate(torch.as_tensor(moved).unsqueeze(0))
    assert float(out["ligand_rmsd_xtal"][0]) == pytest.approx(0.0, abs=1e-4)
    assert float(out["lddt_pli_xtal"][0]) == pytest.approx(1.0, abs=1e-12)


def test_displacing_the_ligand_raises_rmsd_and_lowers_lddt_pli() -> None:
    ref, x = _toy()
    ev = XtalPoseEvaluator(ref, device="cpu")
    shifts = [0.0, 0.7, 1.5, 3.0, 8.0]
    batch = []
    for s in shifts:
        y = x.copy()
        y[ref.lig_idx] += np.array([s, 0.0, 0.0])
        batch.append(y)
    out = ev.evaluate(torch.as_tensor(np.stack(batch)))
    rmsd = out["ligand_rmsd_xtal"].numpy()
    lddt = out["lddt_pli_xtal"].numpy()
    # A pure translation gives RMSD = shift for the identity ordering; the
    # symmetry softmin can only sit above that, and by little.
    assert np.all(rmsd >= np.asarray(shifts) - 1e-6)
    np.testing.assert_allclose(rmsd, shifts, atol=0.05)
    assert np.all(np.diff(lddt) < 0) and lddt[-1] < 0.3


def test_batch_invariance_and_gradient() -> None:
    ref, x = _toy()
    ev = XtalPoseEvaluator(ref, device="cpu")
    g = torch.Generator().manual_seed(0)
    xs = torch.as_tensor(x).unsqueeze(0) + 0.5 * torch.randn(5, *x.shape, generator=g, dtype=torch.float64)
    full = ev.evaluate(xs)
    one = ev.evaluate(xs[3:4].clone())
    for k in full:
        assert float(full[k][3]) == pytest.approx(float(one[k][0]), abs=1e-12)
    fn = make_xtal_cv_functions(ev, ["ligand_rmsd_xtal"])["ligand_rmsd_xtal"]
    xr = xs.clone().requires_grad_(True)
    fn(xr).sum().backward()
    assert torch.isfinite(xr.grad).all() and float(xr.grad.abs().sum()) > 0


def test_cached_values_follow_the_coordinates_not_the_buffer() -> None:
    """New coordinates in the same buffer at the same version must not read as the old ones.

    The 1a9u i.i.d. cell handed the evaluator a fresh tensor each round that
    the allocator placed at the same address with version 0, so the cache
    returned round 1's RMSD for 1,250 rounds (143 distinct values over
    178,750 samples) while the uncached CVs varied normally.
    """
    ref, x = _toy()
    ev = XtalPoseEvaluator(ref, device="cpu")
    calls = {"n": 0}
    real = ev.evaluate

    def counting(coords, *, need=XTAL_CV_NAMES):
        calls["n"] += 1
        return real(coords, need=need)

    ev.evaluate = counting  # type: ignore[method-assign]
    a = torch.as_tensor(x).unsqueeze(0).clone()
    first = ev.cached(a, ("ligand_rmsd_xtal",))["ligand_rmsd_xtal"].clone()
    ev.cached(a, ("ligand_rmsd_xtal",))
    assert calls["n"] == 1  # the same tensor, untouched: served from the cache
    moved = a.clone()
    moved[:, ref.lig_idx] += 2.0
    # Same storage, same version counter: what the allocator reuse looks like to a key on the address.
    a.untyped_storage().copy_(moved.untyped_storage())
    second = ev.cached(a, ("ligand_rmsd_xtal",))["ligand_rmsd_xtal"]
    assert float(second[0]) > float(first[0]) + 1.0
    assert calls["n"] == 2


def test_second_site_cvs_read_their_own_reference(tmp_path: Path) -> None:
    """``*_site2_xtal`` CVs score the pose against ``study.xtal.reference_site2`` (a ligand with two crystal sites)."""
    from types import SimpleNamespace

    from tps_cofolding.cvs.model_chemistry import SESSION_CV_NAMES, _xtal_fns
    from tps_cofolding.cvs.crystal_pose import save_xtal_reference

    ref1, x1 = _toy()
    shift = np.array([0.0, 0.0, 12.0])
    ref2 = XtalReference(
        lig_idx=ref1.lig_idx, lig_ref=ref1.lig_ref + shift, perms=ref1.perms,
        site_idx=ref1.site_idx, site_ref=ref1.site_ref, prot_idx=ref1.prot_idx, prot_ref=ref1.prot_ref, n_live=ref1.n_live,
    )
    p1 = save_xtal_reference(tmp_path / "site1.npz", ref1)
    p2 = save_xtal_reference(tmp_path / "site2.npz", ref2)
    cfg = {"study": {"xtal": {"reference": str(p1), "reference_site2": str(p2)}}}
    names = ["ligand_rmsd_xtal", "ligand_rmsd_site2_xtal", "lddt_pli_site2_xtal"]
    assert set(names) <= set(SESSION_CV_NAMES)
    fns = _xtal_fns(names, SimpleNamespace(n_live=ref1.n_live), cfg, torch.device("cpu"))
    assert set(fns) == set(names)
    x2 = x1.copy()
    x2[ref1.lig_idx] += shift
    at1, at2 = torch.as_tensor(x1, dtype=torch.float32), torch.as_tensor(x2, dtype=torch.float32)
    assert float(fns["ligand_rmsd_xtal"](at1)) < 0.05 and float(fns["ligand_rmsd_site2_xtal"](at1)) == pytest.approx(12.0, abs=0.1)
    assert float(fns["ligand_rmsd_site2_xtal"](at2)) < 0.05 and float(fns["ligand_rmsd_xtal"](at2)) == pytest.approx(12.0, abs=0.1)
    with pytest.raises(ValueError, match="reference_site2"):
        _xtal_fns(["ligand_rmsd_site2_xtal"], SimpleNamespace(n_live=ref1.n_live), {"study": {"xtal": {"reference": str(p1)}}}, torch.device("cpu"))


def test_resonance_equivalent_oxygens_are_symmetry_mates(monkeypatch: pytest.MonkeyPatch) -> None:
    """A phosphate written as one P=O and two P-O counts its three terminal
    oxygens as equivalent (Runs N' Poses / OpenStructure match on elements and
    connectivity): GDP's beta-phosphate alone gives 3! orderings."""
    from rdkit import Chem

    from tps_cofolding.cvs.sucos import reference as sucos_reference
    from tps_cofolding.cvs.crystal_pose import _ligand_symmetries

    # methyl diphosphate in the CCD's form: PA(=O1A)(O2A)-O3A-PB(=O1B)(O2B)O3B
    mol = Chem.MolFromSmiles("CO[P](=O)(O)O[P](=O)(O)O")
    names = ["C", "O5", "PA", "O1A", "O2A", "O3A", "PB", "O1B", "O2B", "O3B"]
    for atom, name in zip(mol.GetAtoms(), names, strict=True):
        atom.SetProp("_Name", name)
    monkeypatch.setattr(sucos_reference, "ccd_mol", lambda code: Chem.Mol(mol))
    perms = _ligand_symmetries("XXX", names, max_perms=1000)
    assert perms.shape == (12, len(names))  # 3! on the beta oxygens x 2! on the alpha ones
    assert np.array_equal(perms[0], np.arange(len(names)))
    beta = [names.index(n) for n in ("O1B", "O2B", "O3B")]
    assert {tuple(p[beta]) for p in perms} == {
        tuple(q) for q in __import__("itertools").permutations(beta)
    }
    # every other atom stays put except the alpha pair
    fixed = [names.index(n) for n in ("C", "O5", "PA", "O3A", "PB")]
    assert (perms[:, fixed] == np.array(fixed)).all()
