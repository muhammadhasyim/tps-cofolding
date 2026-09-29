"""AMARO heavy-atom energy CV: bead typing, neighbour list and derivatives."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tps_cofolding.physics.cv import amaro_energy as ae
from tps_cofolding.physics.cv.live_atoms import LiveAtomTable

REPO = Path(__file__).resolve().parents[1]
NOH = REPO / "third_party" / "amaro" / "data" / "ff_proteins" / "noh"
_CAPS = {"CAY", "CY", "OY", "NT", "CAT"}


def _psf_types(path: Path) -> dict[tuple[int, str], str]:
    lines = path.read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if "!NATOM" in line)
    n = int(lines[start].split()[0])
    out = {}
    for line in lines[start + 1 : start + 1 + n]:
        _, _, resid, _resname, name, atype = line.split()[:6]
        out[(int(resid), name)] = atype
    return out


def _table_from_noh_pdb(name: str) -> tuple[LiveAtomTable, np.ndarray, list[str]]:
    gemmi = pytest.importorskip("gemmi")
    st = gemmi.read_structure(str(NOH / f"{name}_noh.pdb"))
    st.remove_hydrogens()
    types = _psf_types(NOH / f"{name}_noh.psf")
    keys, res, elem, xyz, want = [], [], [], [], []
    for ch in st[0]:
        for r in ch:
            for a in r:
                if a.name in _CAPS:
                    continue
                atom = "CD1" if (r.name == "ILE" and a.name == "CD") else a.name
                keys.append(("A", r.seqid.num, atom))
                res.append(r.name)
                elem.append(a.element.name)
                xyz.append(a.pos.tolist())
                want.append(types.get((r.seqid.num, a.name), "NULL"))
    return LiveAtomTable.from_keys(keys, res_names=res, elements=elem), np.asarray(xyz), want


@pytest.mark.skipif(not NOH.is_dir(), reason="third_party/amaro submodule not checked out")
@pytest.mark.parametrize("name", ["cln", "villin", "a3d", "trpcage_nopro"])
def test_bead_types_match_the_amaro_training_psfs(name: str) -> None:
    """Templates reproduce the bonded-H types of AMARO's own typed PSFs.

    The PSF N-termini are ACE-capped (NH1); ours are charged (NH3), so the
    first residue's N is excluded.
    """
    table, xyz, want = _table_from_noh_pdb(name)
    z, mask = ae.amaro_bead_types(table, reference_coords=xyz)
    inv = {v: k for k, v in ae.AMARO_BEAD_TYPE_MAP.items()}
    first = int(table.resseq.min())
    bad = [
        (table.res_name[i], table.atom_name[i], inv[int(z[i])], want[i])
        for i in np.flatnonzero(mask)
        if want[i] != "NULL"
        and not (int(table.resseq[i]) == first and table.atom_name[i] == "N")
        and inv[int(z[i])] != want[i]
    ]
    assert not bad, bad[:10]


def _peptide(res: list[str], atoms: dict[str, list[tuple[str, str]]]) -> LiveAtomTable:
    keys, rn, el = [], [], []
    for i, r in enumerate(res, start=1):
        for name, e in atoms[r]:
            keys.append(("A", i, name))
            rn.append(r)
            el.append(e)
    return LiveAtomTable.from_keys(keys, res_names=rn, elements=el)


_BB = [("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O")]
_ATOMS = {
    "GLY": _BB,
    "PRO": _BB + [("CB", "C"), ("CG", "C"), ("CD", "C")],
    "HIS": _BB + [("CB", "C"), ("CG", "C"), ("ND1", "N"), ("CD2", "C"), ("CE1", "C"), ("NE2", "N")],
    "CYS": _BB + [("CB", "C"), ("SG", "S")],
    "ALA": _BB + [("CB", "C"), ("OXT", "O")],
    "FZC": [("C1", "C"), ("N2", "N")],
}


def _types(table: LiveAtomTable, **kw) -> dict[tuple[int, str], str]:
    z, mask = ae.amaro_bead_types(table, **kw)
    inv = {v: k for k, v in ae.AMARO_BEAD_TYPE_MAP.items()}
    return {
        (int(table.resseq[i]), str(table.atom_name[i])): inv[int(z[i])]
        for i in np.flatnonzero(mask)
    }


def test_charged_termini_his_and_ligand_exclusion() -> None:
    table = _peptide(["GLY", "HIS", "ALA", "FZC"], _ATOMS)
    t = _types(table)
    assert t[(1, "N")] == "NH3"  # charged N-terminus
    assert t[(2, "N")] == "NH1"
    assert t[(2, "ND1")] == "NH1" and t[(2, "NE2")] == "NH0"  # HIS -> HSD
    assert t[(3, "OXT")] == "OH0" and t[(3, "O")] == "OH0"
    assert (4, "C1") not in t  # ligands are not scored
    assert t[(1, "CA")] == "CH2"


def test_proline_n_terminus_is_nh2() -> None:
    assert _types(_peptide(["PRO", "GLY"], _ATOMS))[(1, "N")] == "NH2"


def test_disulfide_sulfur_loses_its_hydrogen() -> None:
    table = _peptide(["CYS", "GLY", "CYS"], _ATOMS)
    xyz = np.arange(table.n_live * 3, dtype=float).reshape(-1, 3) * 10.0
    sg = [i for i in range(table.n_live) if table.atom_name[i] == "SG"]
    xyz[sg[1]] = xyz[sg[0]] + np.array([2.04, 0.0, 0.0])
    assert _types(table, reference_coords=xyz)[(1, "SG")] == "SH0"
    assert _types(table)[(1, "SG")] == "SH1"


def test_bonded_hydrogens_override_templates() -> None:
    table = _peptide(["GLY"], _ATOMS)
    counted = LiveAtomTable(
        chain=table.chain, resseq=table.resseq, atom_name=table.atom_name,
        res_name=table.res_name, element=table.element, real=table.real,
        bonded_h=np.asarray([2, 2, 0, 0]),
    )
    assert _types(counted)[(1, "N")] == "NH2"


def test_unknown_protein_atom_fails_loudly() -> None:
    table = _peptide(["GLY"], {"GLY": _BB + [("CX", "C")]})
    with pytest.raises(ValueError, match="do not cover"):
        ae.amaro_bead_types(table)


# ---- model ------------------------------------------------------------------------


def _have_model() -> bool:
    try:
        ae._import_torchmdnet()
    except ImportError:
        return False
    return ae.default_amaro_checkpoint().is_file()


needs_model = pytest.mark.skipif(not _have_model(), reason="torchmd-net or AMARO checkpoint missing")


@pytest.fixture(scope="module")
def chignolin() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    table, xyz, _ = _table_from_noh_pdb("cln")
    z, mask = ae.amaro_bead_types(table, reference_coords=xyz)
    return z, mask, xyz


@pytest.fixture(scope="module")
def model() -> torch.nn.Module:
    return ae.load_amaro_model(device="cpu")


@needs_model
@pytest.mark.skipif(not NOH.is_dir(), reason="third_party/amaro submodule not checked out")
def test_topk_neighbour_list_matches_torchmdnet(chignolin, model) -> None:
    from torchmdnet.models.model import load_model  # noqa: PLC0415

    z, mask, xyz = chignolin
    ev = ae.AmaroEvaluator(z, mask, device="cpu", model=model)
    x = torch.as_tensor(xyz, dtype=torch.float32)
    ref = load_model(str(ae.default_amaro_checkpoint()), derivative=False, static_shapes=False, check_errors=False).eval()
    zz = torch.as_tensor(z[mask])
    e_ref = float(ref(zz, x[torch.as_tensor(np.flatnonzero(mask))], torch.zeros(len(zz), dtype=torch.long))[0])
    e_ours = float(ev._energy_only(x.unsqueeze(0))[0]) / ae.KCAL_TO_KJ
    assert e_ours == pytest.approx(e_ref, abs=1e-3)
    assert not bool(ev.distance.overflow)


@needs_model
@pytest.mark.skipif(not NOH.is_dir(), reason="third_party/amaro submodule not checked out")
def test_batch_invariance_offset_and_nan_isolation(chignolin, model) -> None:
    z, mask, xyz = chignolin
    ev = ae.AmaroEvaluator(z, mask, device="cpu", model=model, reference_coords=xyz)
    x = torch.as_tensor(xyz, dtype=torch.float32)
    g = torch.Generator().manual_seed(0)
    batch = torch.stack([x, x + 0.2 * torch.randn(x.shape, generator=g), x.clone()])
    batch[2, 5, 0] = float("nan")
    out = ev.evaluate(batch, need=("amaro_energy",))["amaro_energy"]
    assert float(out[0]) == pytest.approx(0.0, abs=1e-4)  # U(native) is the zero
    single = ev.evaluate(batch[1:2], need=("amaro_energy",))["amaro_energy"]
    assert float(out[1]) == pytest.approx(float(single[0]), abs=1e-4)
    assert torch.isnan(out[2]) and torch.isfinite(out[:2]).all()


@needs_model
@pytest.mark.skipif(not NOH.is_dir(), reason="third_party/amaro submodule not checked out")
def test_force_and_laplacian_match_exact_autograd(chignolin, model) -> None:
    """|grad U|^2 is exact; each finite-difference Hessian-vector product matches
    double-backward autograd, so on the same Rademacher probes the Hutchinson
    Laplacian agrees to O(h^2) with the exact-HVP estimator (whose mean is the
    Hessian trace)."""
    z, mask, xyz = chignolin
    frag = np.flatnonzero(mask)[:8]
    fm = np.zeros_like(mask)
    fm[frag] = True
    probes, seed = 16, 1
    ev = ae.AmaroEvaluator(z, fm, device="cpu", model=model, hutchinson_probes=probes, seed=seed)
    x = torch.as_tensor(xyz, dtype=torch.float32)
    out = ev.evaluate(x.unsqueeze(0))
    pos = x[torch.as_tensor(frag)].clone().requires_grad_(True)
    u = ev._model_energy(pos, 1).sum()
    (g,) = torch.autograd.grad(u, pos, create_graph=True)
    assert float(out["amaro_force_sq"][0]) == pytest.approx(float((g.detach().double() ** 2).sum()), rel=1e-5)
    gen = torch.Generator().manual_seed(seed)
    exact = 0.0
    for _ in range(probes):
        v = torch.randint(0, 2, pos.shape, generator=gen).to(pos.dtype).mul_(2).sub_(1)
        (hv,) = torch.autograd.grad((g * v).sum(), pos, retain_graph=True)
        exact += float((hv * v).sum())
    exact /= probes
    # Central-difference truncation at h = 0.01 Å is ~0.3% (0.25% here).
    assert float(out["amaro_laplacian"][0]) == pytest.approx(exact, rel=5e-3)


@needs_model
@pytest.mark.skipif(not NOH.is_dir(), reason="third_party/amaro submodule not checked out")
def test_cv_functions_share_one_pass(chignolin, model, monkeypatch) -> None:
    z, mask, xyz = chignolin
    table, _, _ = _table_from_noh_pdb("cln")
    ev = ae.AmaroEvaluator(z, mask, device="cpu", model=model, hutchinson_probes=2)
    calls = []
    real = ev.evaluate
    monkeypatch.setattr(ev, "evaluate", lambda c, need: calls.append(tuple(need)) or real(c, need=need))
    fns = ae.make_amaro_cv_functions(table, list(ae.AMARO_CV_NAMES), device="cpu", evaluator=ev)
    x = torch.as_tensor(xyz, dtype=torch.float32).unsqueeze(0).repeat(2, 1, 1)
    vals = [fns[n](x) for n in ae.AMARO_CV_NAMES]
    assert len(calls) == 1 and all(v.shape == (2,) for v in vals)
    x.add_(0.1)  # in-place edit bumps the version counter: recompute
    fns["amaro_energy"](x)
    assert len(calls) == 2


@needs_model
@pytest.mark.skipif(not NOH.is_dir(), reason="third_party/amaro submodule not checked out")
def test_placeholder_native_falls_back_to_raw_energies(chignolin, model) -> None:
    """Cached natives can park unresolved atoms on one point (seen for mek1)."""
    z, mask, xyz = chignolin
    bad = xyz.copy()
    bad[np.flatnonzero(mask)[:5]] = bad[np.flatnonzero(mask)[0]]
    ev = ae.AmaroEvaluator(z, mask, device="cpu", model=model, reference_coords=bad)
    assert not ev.offset_is_native and float(ev.u_offset) == 0.0
    out = ev.evaluate(torch.as_tensor(xyz, dtype=torch.float32).unsqueeze(0), need=("amaro_energy",))
    assert torch.isfinite(out["amaro_energy"]).all()
    good = ae.AmaroEvaluator(z, mask, device="cpu", model=model, reference_coords=xyz)
    assert good.offset_is_native
