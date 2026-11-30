"""Tests for the nucleotide-free EF-Tu ('cryptic') string-drag system builder and CVs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from scripts.paper.string_drag.sys_eftu import (
    G_DOMAIN_RES,
    POCKET_RES,
    eftu_apo,
    kabsch_align_measure_rmsd,
    rg_cv,
    rmsd_to_apo_cv,
)
from scripts.paper.string_drag.systems import LS, chignolin, read_cif
from tests.local_data import needs_local

pytestmark = needs_local("outputs/analysis/landscape_states/structures/cryptic_S1.cif")


def _resolve_mark_cif(raw_path: str) -> Path:
    p = Path(raw_path)
    if p.is_file():
        return p
    marker = "outputs/analysis/landscape_states/"
    if marker in raw_path:
        rel = raw_path.split(marker, 1)[1]
        cand = LS / rel
        if cand.is_file():
            return cand
    return LS / "structures" / p.name


def test_eftu_apo_contract() -> None:
    sysd = eftu_apo()
    ref_keys = set(chignolin().keys())
    assert set(sysd.keys()) == ref_keys

    assert sysd["name"] == "eftu_apo"
    assert isinstance(sysd["template"], Path)
    assert sysd["template"] == LS / "structures/cryptic_S1.cif"
    assert sysd["template"].is_file()

    atoms = sysd["atoms"]
    medoid = sysd["medoid"]
    assert len(atoms) == 3127
    assert medoid.shape == (3127, 3)
    assert len(sysd["cv_names"]) == 2
    assert sysd["ligand"] is None
    assert sysd["backends"] == ("amber", "amaro")

    path = sysd["path"]
    marks = sysd["marks"]
    assert path.shape == (119, 2)
    assert marks == {"1": 0, "2": 59, "3": 118}

    s_med, J_med = sysd["cv"](medoid)
    assert s_med.shape == (2,)
    assert J_med.shape == (2, 3127, 3)
    # path[0] is the state-1 string endpoint; must lie close to CV(S1 medoid)
    assert np.linalg.norm(path[0] - s_med) < 0.01

    assert len(sysd["pool"]) > 0
    assert len(sysd["refs"]) >= 5
    for label, s_ref, x_ref in sysd["refs"]:
        assert isinstance(label, str) and label.startswith("cryptic_")
        assert s_ref.shape == (2,)
        assert x_ref.shape == (3127, 3)


def test_eftu_marks_validation() -> None:
    sysd = eftu_apo()
    cv = sysd["cv"]
    doc = json.loads((LS / "cryptic_structures.json").read_text())

    tested = 0
    max_err_ident = 0.0
    for m in doc["marks"]:
        cif_path = _resolve_mark_cif(m["cif"])
        if not cif_path.is_file():
            # T1-3-0 and I1-3-0 (from direct edge 1->3) are archived to HF cold storage (.cif.hf-archive.json)
            archive_stub = cif_path.with_name(cif_path.name + ".hf-archive.json")
            assert archive_stub.is_file(), f"Neither {cif_path} nor {archive_stub} exists"
            continue

        tested += 1
        atoms, x = read_cif(cif_path)
        assert len(atoms) == len(sysd["atoms"])
        s, _ = cv(x)

        ident_cv = m["ident"]["cv"]
        expected_ident_ang = np.array([ident_cv["rmsd_to_apo"] * 10.0, ident_cv["rg"] * 10.0], dtype=np.float64)
        err_ident = float(np.max(np.abs(s - expected_ident_ang)))
        max_err_ident = max(max_err_ident, err_ident)
        assert err_ident < 0.01, f"{m['key']}: |cv - 10*ident.cv| = {err_ident:.6f} Å >= 0.01 Å"

        xy = np.asarray(m["xy"], dtype=np.float64)
        err_xy = np.abs(s - xy)
        if m["key"] == "S1":
            assert float(np.max(err_xy)) < 0.01, f"S1: |cv - xy| = {err_xy} >= 0.01 Å"
        else:
            # Medoid structures are picked from draws within R_PICK=2.0 grid bins of xy;
            # their stored CVs (10*ident.cv) lie within ~0.042 Å of the grid station point xy.
            assert float(err_xy[0]) < 0.05
            assert float(err_xy[1]) < 0.02

    assert tested == 5
    assert max_err_ident < 0.01


def test_eftu_cv_jacobian_finite_differences() -> None:
    tpl = LS / "structures/cryptic_S1.cif"
    atoms, x0 = read_cif(tpl)
    fx = rmsd_to_apo_cv(atoms)
    fy = rg_cv(len(atoms), window_padded=True)
    cv = eftu_apo()["cv"]

    s, J = cv(x0)
    J_3d = J.reshape(2, len(atoms), 3)

    # Identify all C-alpha atoms in align or measure sets plus a sample of other heavy atoms
    active_res = set(G_DOMAIN_RES) | set(POCKET_RES)
    active_atoms = [i for i, (rnum, _rname, aname, _el) in enumerate(atoms) if aname == "CA" and rnum in active_res]
    inactive_atoms = [i for i in range(len(atoms)) if i not in set(active_atoms)]

    # Non-selected atoms must have zero Jacobian for rmsd_to_apo
    assert np.max(np.abs(J_3d[0, inactive_atoms, :])) == 0.0

    rng = np.random.default_rng(42)
    sample_inactive = rng.choice(inactive_atoms, size=60, replace=False).tolist()
    test_atoms = sorted(active_atoms + sample_inactive)

    eps = 1e-6
    x_base = torch.tensor(x0, dtype=torch.float64)
    fd_x = np.zeros((len(test_atoms), 3), dtype=np.float64)
    fd_y = np.zeros((len(test_atoms), 3), dtype=np.float64)

    with torch.no_grad():
        for idx_pos, atom_i in enumerate(test_atoms):
            for d in range(3):
                xp = x_base.clone()
                xm = x_base.clone()
                xp[atom_i, d] += eps
                xm[atom_i, d] -= eps
                fd_x[idx_pos, d] = float((fx(xp) - fx(xm)) / (2.0 * eps))
                fd_y[idx_pos, d] = float((fy(xp) - fy(xm)) / (2.0 * eps))

    ana_x = J_3d[0, test_atoms, :]
    ana_y = J_3d[1, test_atoms, :]

    rel_err_x = np.linalg.norm(ana_x - fd_x) / np.linalg.norm(fd_x)
    rel_err_y = np.linalg.norm(ana_y - fd_y) / np.linalg.norm(fd_y)
    assert rel_err_x < 1e-4, f"rmsd_to_apo Jacobian relative error {rel_err_x:.3e} >= 1e-4"
    assert rel_err_y < 1e-4, f"rg Jacobian relative error {rel_err_y:.3e} >= 1e-4"


def test_eftu_cv_se3_invariance_and_reflection() -> None:
    sysd = eftu_apo()
    cv = sysd["cv"]
    x0 = sysd["medoid"]
    s0, J0 = cv(x0)
    J0_3d = J0.reshape(2, -1, 3)

    rng = np.random.default_rng(123)
    for _ in range(5):
        q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
        if np.linalg.det(q) < 0:
            q[:, 0] = -q[:, 0]
        t = rng.uniform(-50.0, 50.0, size=(1, 3))
        x_rot = x0 @ q.T + t
        s_rot, J_rot = cv(x_rot)
        J_rot_3d = J_rot.reshape(2, -1, 3)

        assert np.max(np.abs(s_rot - s0)) < 1e-11
        # Gradients covary with rotation: grad f(x R^T + t) = grad f(x) R^T
        assert np.max(np.abs(J_rot_3d - (J0_3d @ q.T))) < 1e-9

    # Test improper reflection branch (det(V U^T) < 0) in differentiable Kabsch
    x_refl = torch.tensor(x0 * np.array([-1.0, 1.0, 1.0]), dtype=torch.float64, requires_grad=True)
    ref_t = torch.tensor(x0, dtype=torch.float64)
    idx = torch.arange(30, dtype=torch.long)
    val = kabsch_align_measure_rmsd(x_refl, ref_t, idx, idx)
    val.backward()
    assert float(val.detach()) > 0.0
    assert torch.isfinite(x_refl.grad).all()
