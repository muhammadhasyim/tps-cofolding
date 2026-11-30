"""Tests for scripts.paper.string_drag.sys_mek1 (MAP2K1–FZC system builder and CVs)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.paper.string_drag.sys_mek1 import make_mek1_cv_funcs, mek1
from scripts.paper.string_drag.systems import REPO, chignolin, read_cif
from tests.local_data import needs_local

pytestmark = needs_local("outputs/analysis/landscape_states/structures/mek1_S1.cif")


def _resolve_mark_cif(raw_path: str) -> Path:
    p = Path(raw_path)
    if p.is_file():
        return p
    marker = "outputs/analysis/landscape_states/"
    if marker in raw_path:
        rel = raw_path[raw_path.index(marker) :]
        return REPO / rel
    return REPO / "outputs/analysis/landscape_states/structures" / p.name


def test_mek1_dict_contract():
    S = mek1()
    C = chignolin()
    assert set(S.keys()) == set(C.keys())
    assert S["name"] == "mek1"
    assert isinstance(S["template"], Path)
    assert S["template"] == REPO / "outputs/analysis/landscape_states/structures/mek1_S1.cif"
    assert S["ligand"] == "FZC"
    assert S["backends"] == ("amber",)
    assert len(S["cv_names"]) == 2
    assert len(S["atoms"]) == 2759
    assert sum(1 for a in S["atoms"] if a[1] == "LIG") == 33
    assert S["medoid"].shape == (2759, 3)
    assert S["path"].shape == (60, 2)
    assert S["marks"] == {"1": 0, "2": 59}
    assert len(S["pool"]) > 0
    assert S["pool"] == sorted(S["pool"])
    assert len(S["refs"]) == 9

    s_med, jac_med = S["cv"](S["medoid"])
    assert s_med.shape == (2,)
    assert jac_med.shape == (2, 2759, 3)
    assert np.max(np.abs(s_med - S["path"][0])) < 1e-3


def test_mek1_cvs_reproduce_marks_xy_and_sampler_ident():
    S = mek1()
    marks_doc = json.loads((REPO / "outputs/analysis/landscape_states/mek1_structures.json").read_text())
    marks = {m["key"]: m for m in marks_doc["marks"]}
    assert {"S1", "S2", "T1-2-0"} <= set(marks.keys())

    max_err_xy = 0.0
    max_err_ident = 0.0
    for key in ("S1", "S2", "T1-2-0"):
        m = marks[key]
        cif_path = _resolve_mark_cif(m["cif"])
        atoms, coords = read_cif(cif_path)
        assert atoms == S["atoms"]
        s, _ = S["cv"](coords)

        xy = np.asarray(m["xy"], dtype=np.float64)
        ident_cv = np.array(
            [
                float(m["ident"]["cv"]["ligand_rmsd_xtal"]),
                10.0 * float(m["ident"]["cv"]["ligand_pocket_dist"]),
            ],
            dtype=np.float64,
        )
        err_xy = float(np.max(np.abs(s - xy)))
        err_ident = float(np.max(np.abs(s - ident_cv)))
        max_err_xy = max(max_err_xy, err_xy)
        max_err_ident = max(max_err_ident, err_ident)

        assert err_xy < 0.01, f"{key}: |s - xy| = {err_xy} >= 0.01"
        assert err_ident < 1e-5, f"{key}: |s - ident_cv_A| = {err_ident} >= 1e-5"


def test_mek1_cvs_match_sampler_evaluators():
    from tps_cofolding.backends.boltz.cv_pose import (
        _ligand_pocket_distance_from_coords,
        build_pose_cv_indexer,
    )
    from tps_cofolding.io.boltz_npz_export import load_topo
    from tps_cofolding.physics.cv.xtal_pose import XtalPoseEvaluator, load_xtal_reference

    S = mek1()
    ref = load_xtal_reference(REPO / "cache/xtal_refs/hero_mek1_fzc_7xlp/reference.npz")
    ev = XtalPoseEvaluator(ref, device="cpu", rmsd_softmin_angstrom=0.1)
    structure, _ = load_topo(
        REPO / "cache/boltz_prep/hero/boltz_prep_mek1_fzc_7xlp/processed/structures/mek1_fzc_7xlp.npz"
    )
    native_heavy = np.load(REPO / "cache/bm_targets/hero/mek1_fzc_7xlp_bound_heavy_native_x1.npz")["x1"][0]
    indexer = build_pose_cv_indexer(native_heavy, structure=structure, pocket_radius=6.0)

    for label, s_ref, coords in S["refs"][:4]:
        t = torch.tensor(coords, dtype=torch.float64)
        expected_x = float(ev._rmsd(t.unsqueeze(0))[0])
        expected_y = float(_ligand_pocket_distance_from_coords(t, indexer))
        assert s_ref[0] == pytest.approx(expected_x, abs=1e-11), f"Mismatch in ligand_rmsd_xtal on {label}"
        assert s_ref[1] == pytest.approx(expected_y, abs=1e-11), f"Mismatch in ligand_pocket_dist on {label}"


def test_mek1_autograd_jacobian_matches_central_finite_differences():
    S = mek1()
    x0 = S["medoid"].copy()
    _, jac = S["cv"](x0)
    f_x, f_y = make_mek1_cv_funcs(S["atoms"])

    # Active atoms (where gradient is non-zero) plus a sample of spectator atoms
    nonzero_atoms = np.flatnonzero(np.linalg.norm(jac, axis=(0, 2)) > 0)
    zero_atoms = np.flatnonzero(np.linalg.norm(jac, axis=(0, 2)) == 0)[:15]
    test_atoms = np.concatenate([nonzero_atoms, zero_atoms])

    eps = 1e-6
    fd = np.zeros((2, len(test_atoms), 3), dtype=np.float64)
    for k, atom_i in enumerate(test_atoms):
        for c in range(3):
            xp = x0.copy()
            xm = x0.copy()
            xp[atom_i, c] += eps
            xm[atom_i, c] -= eps
            tp = torch.tensor(xp, dtype=torch.float64)
            tm = torch.tensor(xm, dtype=torch.float64)
            fd[0, k, c] = (float(f_x(tp)) - float(f_x(tm))) / (2.0 * eps)
            fd[1, k, c] = (float(f_y(tp)) - float(f_y(tm))) / (2.0 * eps)

    ana = jac[:, test_atoms, :]
    for m in range(2):
        rel_err = float(np.linalg.norm(ana[m] - fd[m]) / np.linalg.norm(fd[m]))
        max_abs = float(np.max(np.abs(ana[m] - fd[m])))
        assert rel_err < 1e-4, f"CV {m} relative Jacobian error {rel_err} >= 1e-4"
        assert max_abs < 1e-7, f"CV {m} max absolute Jacobian error {max_abs} >= 1e-7"

    # Also check random full-system directional derivatives across all 2759 atoms
    rng = np.random.default_rng(20261113)
    for _ in range(5):
        u = rng.normal(size=x0.shape)
        u /= np.linalg.norm(u)
        sp, _ = S["cv"](x0 + eps * u)
        sm, _ = S["cv"](x0 - eps * u)
        dir_fd = (sp - sm) / (2.0 * eps)
        dir_ana = np.einsum("mij,ij->m", jac, u)
        rel = float(np.linalg.norm(dir_ana - dir_fd) / np.linalg.norm(dir_fd))
        assert rel < 1e-4


def test_mek1_cvs_invariance_under_rigid_rotation_and_translation():
    S = mek1()
    x0 = S["medoid"].copy()
    s0, j0 = S["cv"](x0)

    rng = np.random.default_rng(42)
    for _ in range(5):
        # Random proper rotation R in SO(3) via QR decomposition
        q, r = np.linalg.qr(rng.normal(size=(3, 3)))
        q = q @ np.diag(np.sign(np.diag(r)))
        if np.linalg.det(q) < 0:
            q[:, 0] = -q[:, 0]
        t = rng.normal(scale=25.0, size=(1, 3))

        x_rt = x0 @ q.T + t
        s_rt, j_rt = S["cv"](x_rt)

        assert np.max(np.abs(s_rt - s0)) < 1e-12
        assert np.max(np.abs(j_rt - j0 @ q.T)) < 1e-11
