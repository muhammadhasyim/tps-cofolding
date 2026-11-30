"""Tests for EF-Tu complex ('eftu_ternary' and 'eftu_aurodox') string-drag system builders and CVs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.paper.string_drag.sys_eftu import kabsch_align_measure_rmsd
from scripts.paper.string_drag.sys_eftu_lig import (
    AURODOX_BRANCHES,
    EXPANDED_DIR,
    XTAL_MAU_1HA3_NPZ,
    _resolve_cif_path,
    dom_1exm_cv,
    eftu_aurodox,
    eftu_ternary,
    lig_mau_cv,
    pocket_holo_cv,
    trna_1ttt_cv,
)
from scripts.paper.string_drag.systems import chignolin, read_cif
from tests.local_data import needs_local


@needs_local("outputs/analysis/eftu_expanded_20261101/ternary-trna_structures.json", "outputs/analysis/eftu_expanded_20261101/aurodox-antibiotic_route.json")
def test_eftu_ternary_contract() -> None:
    sysd = eftu_ternary()
    req_keys = set(chignolin().keys())
    assert req_keys.issubset(sysd.keys())

    assert sysd["name"] == "eftu_ternary"
    assert isinstance(sysd["template"], Path)
    assert sysd["template"].name == "ternary-trna_S1.cif"
    assert sysd["template"].is_file()

    atoms = sysd["atoms"]
    medoid = sysd["medoid"]
    assert len(atoms) == 4797
    assert medoid.shape == (4797, 3)
    assert sysd["cv_names"] == ["domain I RMSD to 1EXM (Å)", "tRNA RMSD to 1TTT (Å)"]
    assert sysd["ligand"] == "GNP"
    assert sysd["backends"] == ("amber",)
    assert sysd.get("amber_kwargs") == {
        "scope": "assembly_amber",
        "nucleotide_state": "physiological",
        "rna_5p_mode": "monophosphate",
        "phe_ester_mode": "nh3",
    }

    path = sysd["path"]
    marks = sysd["marks"]
    assert path.shape == (60, 2)
    assert marks == {"1": 0, "2": 59}

    s_med, J_med = sysd["cv"](medoid)
    assert s_med.shape == (2,)
    assert J_med.shape == (2, 4797, 3)
    assert np.linalg.norm(path[0] - s_med) < 0.01

    assert len(sysd["pool"]) == 516
    assert len(sysd["refs"]) >= 2
    for label, s_ref, x_ref in sysd["refs"]:
        assert isinstance(label, str)
        assert s_ref.shape == (2,)
        assert x_ref.shape == (4797, 3)


@needs_local("outputs/analysis/eftu_expanded_20261101/ternary-trna_structures.json", "outputs/analysis/eftu_expanded_20261101/aurodox-antibiotic_route.json")
@pytest.mark.parametrize(
    ("branch", "expected_name", "expected_tpl", "expected_len", "expected_marks"),
    [
        (1, "eftu_aurodox", "aurodox-antibiotic_S2.cif", 237, {"1": 0, "2": 59, "3": 118, "4": 177, "5": 236}),
        (2, "eftu_aurodox_b2", "aurodox-antibiotic_S3.cif", 60, {"2": 0, "6": 59}),
        (3, "eftu_aurodox_b3", "aurodox-antibiotic_S4.cif", 60, {"3": 0, "7": 59}),
        (4, "eftu_aurodox_b4", "aurodox-antibiotic_S4.cif", 60, {"3": 0, "8": 59}),
        (5, "eftu_aurodox_b5", "aurodox-antibiotic_S4.cif", 60, {"3": 0, "9": 59}),
    ],
)
def test_eftu_aurodox_branches_contract(
    branch: int,
    expected_name: str,
    expected_tpl: str,
    expected_len: int,
    expected_marks: dict[str, int],
) -> None:
    assert AURODOX_BRANCHES == (1, 2, 3, 4, 5)
    sysd = eftu_aurodox() if branch == 1 else eftu_aurodox(branch=branch)
    req_keys = set(chignolin().keys())
    assert req_keys.issubset(sysd.keys())

    assert sysd["name"] == expected_name
    assert isinstance(sysd["template"], Path)
    assert sysd["template"].name == expected_tpl
    assert sysd["template"].is_file()

    atoms = sysd["atoms"]
    medoid = sysd["medoid"]
    assert len(atoms) == 3214
    assert medoid.shape == (3214, 3)
    assert sysd["cv_names"] == ["pocket RMSD to holo (Å)", "MAU RMSD to 1HA3 (Å)"]
    assert sysd["ligand"] == "MAU"
    assert sysd["backends"] == ("amber",)
    assert sysd.get("amber_kwargs") == {
        "scope": "assembly_amber",
        "nucleotide_state": "physiological",
    }

    path = sysd["path"]
    marks = sysd["marks"]
    assert path.shape == (expected_len, 2)
    assert marks == expected_marks

    s_med, J_med = sysd["cv"](medoid)
    assert s_med.shape == (2,)
    assert J_med.shape == (2, 3214, 3)
    assert np.linalg.norm(path[0] - s_med) < 0.1

    assert len(sysd["pool"]) == 1397
    assert len(sysd["refs"]) >= 24
    for label, s_ref, x_ref in sysd["refs"]:
        assert isinstance(label, str)
        assert s_ref.shape == (2,)
        assert x_ref.shape == (3214, 3)


def test_eftu_aurodox_invalid_branch() -> None:
    with pytest.raises(ValueError, match="Unknown aurodox branch"):
        eftu_aurodox(branch=99)


@needs_local("outputs/analysis/eftu_expanded_20261101/ternary-trna_structures.json", "outputs/analysis/eftu_expanded_20261101/aurodox-antibiotic_route.json")
@pytest.mark.parametrize(
    ("builder", "plane", "cv_keys", "expected_n_marks", "max_ident_tol"),
    [
        (eftu_ternary, "ternary-trna", ("dom_1exm", "trna_1ttt"), 2, 0.001),
        (eftu_aurodox, "aurodox-antibiotic", ("pocket_holo", "lig_mau"), 24, 0.006),
    ],
)
def test_eftu_lig_marks_validation(
    builder,
    plane: str,
    cv_keys: tuple[str, str],
    expected_n_marks: int,
    max_ident_tol: float,
) -> None:
    sysd = builder()
    cv = sysd["cv"]
    doc = json.loads((EXPANDED_DIR / f"{plane}_structures.json").read_text())

    tested = 0
    max_err_ident = 0.0
    for m in doc["marks"]:
        cif_path = _resolve_cif_path(m["cif"])
        assert cif_path.is_file(), f"Missing CIF {cif_path}"
        tested += 1
        atoms, x = read_cif(cif_path)
        assert atoms == sysd["atoms"]
        s, _ = cv(x)

        ident_cv = m["ident"]["cv"]
        expected_ident = np.array([ident_cv[cv_keys[0]], ident_cv[cv_keys[1]]], dtype=np.float64)
        err_ident = float(np.max(np.abs(s - expected_ident)))
        max_err_ident = max(max_err_ident, err_ident)
        assert err_ident < 0.02, f"{plane} {m['key']}: |cv - ident.cv| = {err_ident:.6f} Å >= 0.02 Å"

        xy = np.asarray(m["xy"], dtype=np.float64)
        ident_to_xy = float(np.max(np.abs(expected_ident - xy)))
        err_xy = float(np.max(np.abs(s - xy)))
        assert err_xy <= ident_to_xy + 0.006
        if plane == "ternary-trna" and m["key"] == "S1":
            assert err_xy < 0.02
        if plane == "aurodox-antibiotic" and m["key"] in ("S1", "S2", "S3"):
            assert err_xy < 0.02

    assert tested == expected_n_marks
    assert max_err_ident < max_ident_tol


@needs_local("outputs/analysis/eftu_expanded_20261101/ternary-trna_structures.json", "outputs/analysis/eftu_expanded_20261101/aurodox-antibiotic_route.json")
@pytest.mark.parametrize("builder", [eftu_ternary, eftu_aurodox])
def test_eftu_lig_cv_jacobian_finite_differences(builder) -> None:
    sysd = builder()
    atoms = sysd["atoms"]
    x0 = sysd["medoid"]
    cv = sysd["cv"]

    if sysd["name"] == "eftu_ternary":
        fx = dom_1exm_cv(atoms)
        fy = trna_1ttt_cv(atoms)
        active_x = [i for i in range(3127) if atoms[i][2] == "CA"]
        active_y = [i for i in range(3127) if atoms[i][2] == "CA"] + [
            i for i in range(3127, len(atoms)) if atoms[i][2] == "P"
        ]
        inactive_all = [i for i in range(len(atoms)) if i not in set(active_x) | set(active_y)]
    else:
        fx = pocket_holo_cv(atoms)
        fy = lig_mau_cv(atoms)
        with np.load(XTAL_MAU_1HA3_NPZ, allow_pickle=False) as z:
            site_idx = z["site_idx"].tolist()
            lig_idx = z["lig_idx"].tolist()
        active_x = [i for i in range(3127) if atoms[i][2] == "CA"]
        active_y = sorted(set(site_idx) | set(lig_idx))
        inactive_all = [i for i in range(len(atoms)) if i not in set(active_x) | set(active_y)]

    _s, J = cv(x0)
    J_3d = J.reshape(2, len(atoms), 3)

    # Inactive atoms (e.g. GNP/GDP, MG, sidechains not in CV selections) must have exact zero Jacobian
    assert np.max(np.abs(J_3d[:, inactive_all, :])) == 0.0

    rng = np.random.default_rng(17)
    sample_x = rng.choice(active_x, size=20, replace=False).tolist()
    sample_y = rng.choice(active_y, size=20, replace=False).tolist()
    sample_inact = rng.choice(inactive_all, size=10, replace=False).tolist()
    test_atoms = sorted(set(sample_x + sample_y + sample_inact))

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
    assert rel_err_x < 1e-4, f"{sysd['name']} fx Jacobian rel_err = {rel_err_x:.3e} >= 1e-4"
    assert rel_err_y < 1e-4, f"{sysd['name']} fy Jacobian rel_err = {rel_err_y:.3e} >= 1e-4"


@needs_local("outputs/analysis/eftu_expanded_20261101/ternary-trna_structures.json", "outputs/analysis/eftu_expanded_20261101/aurodox-antibiotic_route.json")
@pytest.mark.parametrize("builder", [eftu_ternary, eftu_aurodox])
def test_eftu_lig_se3_invariance_and_symmetry(builder) -> None:
    sysd = builder()
    cv = sysd["cv"]
    x0 = sysd["medoid"]
    s0, J0 = cv(x0)
    J0_3d = J0.reshape(2, -1, 3)

    rng = np.random.default_rng(123)
    for _ in range(4):
        q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
        if np.linalg.det(q) < 0:
            q[:, 0] = -q[:, 0]
        t = rng.uniform(-50.0, 50.0, size=(1, 3))
        x_rot = x0 @ q.T + t
        s_rot, J_rot = cv(x_rot)
        J_rot_3d = J_rot.reshape(2, -1, 3)

        assert np.max(np.abs(s_rot - s0)) < 1e-11
        assert np.max(np.abs(J_rot_3d - (J0_3d @ q.T))) < 1e-9

    # Reflection handling in Kabsch alignment
    x_refl = torch.tensor(x0 * np.array([-1.0, 1.0, 1.0]), dtype=torch.float64, requires_grad=True)
    ref_t = torch.tensor(x0, dtype=torch.float64)
    idx = torch.arange(30, dtype=torch.long)
    val = kabsch_align_measure_rmsd(x_refl, ref_t, idx, idx)
    val.backward()
    assert float(val.detach()) > 0.0
    assert torch.isfinite(x_refl.grad).all()

    # For aurodox, verify that applying the non-trivial MAU graph automorphism leaves lig_mau invariant
    if sysd["name"] == "eftu_aurodox":
        with np.load(XTAL_MAU_1HA3_NPZ, allow_pickle=False) as z:
            lig_idx = z["lig_idx"]
            perms = z["perms"]
        assert perms.shape == (2, 58)
        x_perm = x0.copy()
        x_perm[lig_idx] = x0[lig_idx[perms[1]]]
        s_perm, _ = cv(x_perm)
        assert abs(s_perm[1] - s0[1]) < 1e-12
