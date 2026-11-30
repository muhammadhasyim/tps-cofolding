"""Tests for the ligand-free p38α (p38_apo) string-drag system builder and differentiable CVs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from scripts.paper.string_drag import sys_p38
from scripts.paper.string_drag.systems import REPO, chignolin, read_cif
from tests.local_data import needs_local

pytestmark = needs_local("outputs/analysis/landscape_states/structures/p38_apo_S1.cif")


def _resolve_repo_cif(raw_path: str) -> Path:
    p = Path(raw_path)
    if p.is_file():
        return p
    marker = "outputs/"
    if marker in raw_path:
        rel = raw_path[raw_path.index(marker) :]
        cand = REPO / rel
        if cand.is_file():
            return cand
    cand = REPO / "outputs/analysis/landscape_states/structures" / p.name
    if cand.is_file():
        return cand
    raise FileNotFoundError(raw_path)


def _random_rotation_matrix(rng: np.random.Generator) -> np.ndarray:
    """Generate a random proper rotation matrix R in SO(3) (det R = +1)."""
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def test_p38_apo_dict_contract():
    S = sys_p38.p38_apo()
    ref_keys = set(chignolin().keys())
    assert set(S.keys()) == ref_keys

    assert S["name"] == "p38_apo"
    assert isinstance(S["template"], Path) and S["template"].is_file()
    assert S["template"] == REPO / "outputs/analysis/landscape_states/structures/p38_apo_S1.cif"

    atoms, x1 = read_cif(S["template"])
    assert S["atoms"] == atoms
    assert len(S["atoms"]) == 2833
    assert np.allclose(S["medoid"], x1)

    assert len(S["cv_names"]) == 2
    assert all("Å" in name for name in S["cv_names"])

    path = S["path"]
    assert isinstance(path, np.ndarray) and path.shape == (60, 2)
    assert S["marks"] == {"1": 0, "2": 59}
    assert S["ligand"] is None
    assert S["backends"] == ("amber", "amaro")

    # Check path[0] and path[-1] match S1 and S2 CV values in Å
    s_medoid, jac_medoid = S["cv"](S["medoid"])
    assert s_medoid.shape == (2,)
    assert jac_medoid.shape == (2, len(atoms), 3)
    assert np.max(np.abs(s_medoid - path[0])) < 0.01

    # Pool and refs checks
    assert len(S["pool"]) > 0
    assert S["pool"] == sorted(S["pool"])
    assert all(Path(p).is_file() for p in (S["pool"][0], S["pool"][-1]))

    assert len(S["refs"]) >= 4
    ref_labels = [r[0] for r in S["refs"]]
    for expected in ("p38_apo_S1", "p38_apo_S2", "p38_apo_T1-2-0", "p38_apo_path_b1_b2_s100"):
        assert expected in ref_labels
    for label, cv_vals, coords in S["refs"]:
        assert isinstance(label, str)
        assert cv_vals.shape == (2,)
        assert coords.shape == x1.shape


def test_p38_apo_cvs_reproduce_stored_marks():
    S = sys_p38.p38_apo()
    doc = json.loads((REPO / "outputs/analysis/landscape_states/p38_apo_structures.json").read_text())
    marks = {m["key"]: m for m in doc["marks"]}
    assert set(marks) >= {"S1", "S2", "T1-2-0"}

    for key, m in marks.items():
        cif_path = _resolve_repo_cif(m["cif"])
        atoms, x = read_cif(cif_path)
        assert atoms == S["atoms"]
        cv_ang, _ = S["cv"](x)

        # Stored sampler CVs for the exact dumped medoid structure (nm -> Å)
        stored_ang = np.array(
            [
                10.0 * m["ident"]["cv"]["rmsd_to_lipid_open"],
                10.0 * m["ident"]["cv"]["rmsd_to_atp_holo"],
            ],
            dtype=np.float64,
        )
        err_stored = np.max(np.abs(cv_ang - stored_ang))
        assert err_stored < 0.01, f"{key}: max error vs 10*ident.cv is {err_stored:.6f} Å"
        assert err_stored < 0.002

        # Plane coordinates xy (Å): S1 and S2 are basin minima; T1-2-0 xy is the FES grid saddle
        # while the T1-2-0 CIF is the medoid draw picked within r_pick_bins=2.0 (~0.029 Å from xy).
        xy = np.asarray(m["xy"], dtype=np.float64)
        err_xy = np.max(np.abs(cv_ang - xy))
        if m["kind"] == "state":
            assert err_xy < 0.01, f"{key}: max error vs xy is {err_xy:.6f} Å"
        else:
            assert np.max(np.abs(cv_ang - xy)) < 0.03


def test_p38_apo_cv_rigid_body_invariance():
    S = sys_p38.p38_apo()
    x0 = S["medoid"]
    s0, _ = S["cv"](x0)
    chi0 = float(sys_p38.tyr35_chi1(torch.tensor(x0, dtype=torch.float64)))

    rng = np.random.default_rng(20261114)
    for _ in range(5):
        rot = _random_rotation_matrix(rng)
        trans = rng.uniform(-50.0, 50.0, size=(1, 3))
        x_transformed = x0 @ rot.T + trans
        s_tr, _ = S["cv"](x_transformed)
        chi_tr = float(sys_p38.tyr35_chi1(torch.tensor(x_transformed, dtype=torch.float64)))
        assert np.allclose(s_tr, s0, atol=1e-12, rtol=1e-12)
        assert abs(chi_tr - chi0) < 1e-10


def test_p38_apo_autograd_jacobian_matches_finite_differences():
    S = sys_p38.p38_apo()
    x0 = S["medoid"].copy()
    _, jac = S["cv"](x0)

    # Select atoms spanning all four regions (lipid align, lipid measure, atp align, atp measure)
    # plus unselected atoms (where gradient must be identically zero).
    atoms, _, f_lipid, f_atp, chi1_quad = sys_p38._cached_template_and_fns()
    lipid_a, lipid_m = sys_p38._residue_selection_indices(
        atoms, sys_p38.LIPID_ALIGN_RESIDUES, sys_p38.LIPID_MEASURE_RESIDUES
    )
    atp_a, atp_m = sys_p38._residue_selection_indices(
        atoms, sys_p38.ATP_ALIGN_RESIDUES, sys_p38.ATP_MEASURE_RESIDUES
    )

    rng = np.random.default_rng(42)
    sample_indices = np.unique(
        np.concatenate(
            [
                rng.choice(lipid_a.numpy(), size=15, replace=False),
                rng.choice(lipid_m.numpy(), size=15, replace=False),
                rng.choice(atp_a.numpy(), size=15, replace=False),
                rng.choice(atp_m.numpy(), size=15, replace=False),
            ]
        )
    )
    active_mask = np.zeros(len(atoms), dtype=bool)
    active_mask[np.concatenate([lipid_a.numpy(), lipid_m.numpy(), atp_a.numpy(), atp_m.numpy()])] = True
    inactive_indices = np.flatnonzero(~active_mask)
    assert np.all(jac[:, inactive_indices, :] == 0.0)

    eps = 1e-6
    x_t = torch.tensor(x0, dtype=torch.float64)
    fd_sub = np.zeros((2, len(sample_indices), 3), dtype=np.float64)
    with torch.no_grad():
        for k, idx in enumerate(sample_indices):
            for c in range(3):
                old = float(x_t[idx, c])
                x_t[idx, c] = old + eps
                vp = np.array([float(f_lipid(x_t)), float(f_atp(x_t))])
                x_t[idx, c] = old - eps
                vm = np.array([float(f_lipid(x_t)), float(f_atp(x_t))])
                x_t[idx, c] = old
                fd_sub[:, k, c] = (vp - vm) / (2.0 * eps)

    ag_sub = jac[:, sample_indices, :]
    rel_err = np.linalg.norm(ag_sub - fd_sub) / np.linalg.norm(fd_sub)
    assert rel_err < 1e-4, f"Relative Jacobian error {rel_err:.3e} >= 1e-4"
    assert rel_err < 1e-6
    for i in range(2):
        cv_rel_err = np.linalg.norm(ag_sub[i] - fd_sub[i]) / np.linalg.norm(fd_sub[i])
        assert cv_rel_err < 1e-4


def test_tyr35_chi1_values_and_gradient():
    S1_atoms, x_s1 = read_cif(REPO / "outputs/analysis/landscape_states/structures/p38_apo_S1.cif")
    S2_atoms, x_s2 = read_cif(REPO / "outputs/analysis/landscape_states/structures/p38_apo_S2.cif")
    assert S1_atoms == S2_atoms

    chi_s1 = float(sys_p38.tyr35_chi1(torch.tensor(x_s1, dtype=torch.float64)))
    chi_s2 = float(sys_p38.tyr35_chi1(torch.tensor(x_s2, dtype=torch.float64)))
    # S1 is closed (g+, ~ +60°), S2 is open (g-, ~ -55° ≡ 305°)
    assert 55.0 < chi_s1 < 65.0
    assert -60.0 < chi_s2 < -50.0

    # Check autograd gradient of tyr35_chi1 against central finite differences
    xt = torch.tensor(x_s1, dtype=torch.float64, requires_grad=True)
    v = sys_p38.tyr35_chi1(xt)
    (g,) = torch.autograd.grad(v, xt)
    g_np = g.numpy()

    _, _, _, _, chi1_quad = sys_p38._cached_template_and_fns()
    eps = 1e-6
    x_work = torch.tensor(x_s1, dtype=torch.float64)
    fd = np.zeros((4, 3), dtype=np.float64)
    with torch.no_grad():
        for k, idx in enumerate(chi1_quad):
            for c in range(3):
                old = float(x_work[idx, c])
                x_work[idx, c] = old + eps
                vp = float(sys_p38.tyr35_chi1(x_work))
                x_work[idx, c] = old - eps
                vm = float(sys_p38.tyr35_chi1(x_work))
                x_work[idx, c] = old
                fd[k, c] = (vp - vm) / (2.0 * eps)

    ag = g_np[list(chi1_quad)]
    rel_err = np.linalg.norm(ag - fd) / np.linalg.norm(fd)
    assert rel_err < 1e-4
    assert rel_err < 1e-7
