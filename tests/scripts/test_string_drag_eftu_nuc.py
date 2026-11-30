"""Tests for nucleotide-bound EF-Tu ('eftu_gnp_switch' and 'eftu_gdp_couple') string-drag system builders and CVs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.paper.string_drag.sys_eftu import kabsch_align_measure_rmsd
from scripts.paper.string_drag.sys_eftu_nuc import (
    EXPANDED_DIR,
    _resolve_cif_path,
    dom_1exm_cv,
    eftu_gdp_couple,
    eftu_gnp_switch,
    sw1_1exm_cv,
    sw1_1tui_cv,
)
from scripts.paper.string_drag.systems import chignolin, read_cif
from tests.local_data import needs_local

pytestmark = needs_local("outputs/analysis/eftu_expanded_20261101/gnp-switch_structures.json", "outputs/analysis/eftu_expanded_20261101/gdp-couple_structures.json")


def test_eftu_gnp_switch_contract() -> None:
    sysd = eftu_gnp_switch()
    req_keys = set(chignolin().keys())
    assert req_keys.issubset(sysd.keys())

    assert sysd["name"] == "eftu_gnp_switch"
    assert isinstance(sysd["template"], Path)
    assert sysd["template"].name == "gnp-switch_S2.cif"
    assert sysd["template"].is_file()

    atoms = sysd["atoms"]
    medoid = sysd["medoid"]
    assert len(atoms) == 3160
    assert medoid.shape == (3160, 3)
    assert sysd["cv_names"] == ["switch I, RMSD to 1TUI (Å)", "switch I, RMSD to 1EXM (Å)"]
    assert sysd["ligand"] == "GNP"
    assert sysd["backends"] == ("amber", "amaro")
    assert sysd.get("amber_kwargs") == {"scope": "assembly_amber", "nucleotide_state": "physiological"}

    path = sysd["path"]
    marks = sysd["marks"]
    assert path.shape == (60, 2)
    assert marks == {"2": 0, "3": 59}

    s_med, J_med = sysd["cv"](medoid)
    assert s_med.shape == (2,)
    assert J_med.shape == (2, 3160, 3)
    # path[0] is the S2 string endpoint; medoid is gnp-switch_S2.cif
    assert np.linalg.norm(path[0] - s_med) < 0.1

    assert len(sysd["pool"]) == 1820
    assert len(sysd["refs"]) >= 5
    for label, s_ref, x_ref in sysd["refs"]:
        assert isinstance(label, str)
        assert s_ref.shape == (2,)
        assert x_ref.shape == (3160, 3)


def test_eftu_gdp_couple_contract() -> None:
    sysd = eftu_gdp_couple()
    req_keys = set(chignolin().keys())
    assert req_keys.issubset(sysd.keys())

    assert sysd["name"] == "eftu_gdp_couple"
    assert isinstance(sysd["template"], Path)
    assert sysd["template"].name == "gdp-couple_S3.cif"
    assert sysd["template"].is_file()

    atoms = sysd["atoms"]
    medoid = sysd["medoid"]
    assert len(atoms) == 3156
    assert medoid.shape == (3156, 3)
    assert sysd["cv_names"] == ["domain I, RMSD to compact 1EXM (Å)", "switch I, RMSD to 1EXM (Å)"]
    assert sysd["ligand"] == "GDP"
    assert sysd["backends"] == ("amber", "amaro")
    assert sysd.get("amber_kwargs") == {"scope": "assembly_amber", "nucleotide_state": "physiological"}

    path = sysd["path"]
    marks = sysd["marks"]
    assert path.shape == (178, 2)
    assert marks == {"1": 0, "2": 59, "3": 118, "4": 177}

    s_med, J_med = sysd["cv"](medoid)
    assert s_med.shape == (2,)
    assert J_med.shape == (2, 3156, 3)
    # path[0] is the S3 string endpoint; medoid is gdp-couple_S3.cif
    assert np.linalg.norm(path[0] - s_med) < 0.06

    assert len(sysd["pool"]) == 1820
    assert len(sysd["refs"]) >= 7
    for label, s_ref, x_ref in sysd["refs"]:
        assert isinstance(label, str)
        assert s_ref.shape == (2,)
        assert x_ref.shape == (3156, 3)


@pytest.mark.parametrize(
    ("builder", "plane", "cv_keys", "expected_n_marks"),
    [
        (eftu_gnp_switch, "gnp-switch", ("sw1_1tui", "sw1_1exm"), 5),
        (eftu_gdp_couple, "gdp-couple", ("dom_1exm", "sw1_1exm"), 7),
    ],
)
def test_eftu_nuc_marks_validation(builder, plane: str, cv_keys: tuple[str, str], expected_n_marks: int) -> None:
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
        assert err_ident < 0.01, f"{plane} {m['key']}: |cv - ident.cv| = {err_ident:.6f} Å >= 0.01 Å"

        xy = np.asarray(m["xy"], dtype=np.float64)
        # Note: in *_structures.json, xy is the KDE grid station point while ident is the medoid draw
        # selected within R_PICK=2.0 grid bins; verify cv(cif) matches xy up to the medoid-to-grid offset.
        ident_to_xy = float(np.max(np.abs(expected_ident - xy)))
        err_xy = float(np.max(np.abs(s - xy)))
        assert err_xy <= ident_to_xy + 0.01
        if m["key"] in ("S1", "S2") and plane == "gdp-couple":
            assert err_xy < 0.02
        if m["key"] == "S1" and plane == "gnp-switch":
            assert err_xy < 0.02

    assert tested == expected_n_marks
    assert max_err_ident < 0.006


@pytest.mark.parametrize("builder", [eftu_gnp_switch, eftu_gdp_couple])
def test_eftu_nuc_cv_jacobian_finite_differences(builder) -> None:
    sysd = builder()
    atoms = sysd["atoms"]
    x0 = sysd["medoid"]
    cv = sysd["cv"]

    if sysd["name"] == "eftu_gnp_switch":
        fx = sw1_1tui_cv(atoms)
        fy = sw1_1exm_cv(atoms)
    else:
        fx = dom_1exm_cv(atoms)
        fy = sw1_1exm_cv(atoms)

    _s, J = cv(x0)
    J_3d = J.reshape(2, len(atoms), 3)

    # All non-protein atoms (GNP/GDP + MG) and all non-CA protein atoms must have zero Jacobian
    non_ca_or_lig = [i for i, a in enumerate(atoms) if a[1] == "LIG" or a[2] != "CA"]
    assert np.max(np.abs(J_3d[:, non_ca_or_lig, :])) == 0.0

    ca_atoms = [i for i, a in enumerate(atoms) if a[1] != "LIG" and a[2] == "CA"]
    rng = np.random.default_rng(7)
    sample_ca = rng.choice(ca_atoms, size=35, replace=False).tolist()
    sample_other = rng.choice(non_ca_or_lig, size=15, replace=False).tolist()
    test_atoms = sorted(sample_ca + sample_other)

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


@pytest.mark.parametrize("builder", [eftu_gnp_switch, eftu_gdp_couple])
def test_eftu_nuc_se3_invariance_and_reflection(builder) -> None:
    sysd = builder()
    cv = sysd["cv"]
    x0 = sysd["medoid"]
    s0, J0 = cv(x0)
    J0_3d = J0.reshape(2, -1, 3)

    rng = np.random.default_rng(99)
    for _ in range(4):
        q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
        if np.linalg.det(q) < 0:
            q[:, 0] = -q[:, 0]
        t = rng.uniform(-40.0, 40.0, size=(1, 3))
        x_rot = x0 @ q.T + t
        s_rot, J_rot = cv(x_rot)
        J_rot_3d = J_rot.reshape(2, -1, 3)

        assert np.max(np.abs(s_rot - s0)) < 1e-11
        assert np.max(np.abs(J_rot_3d - (J0_3d @ q.T))) < 1e-9

    x_refl = torch.tensor(x0 * np.array([-1.0, 1.0, 1.0]), dtype=torch.float64, requires_grad=True)
    ref_t = torch.tensor(x0, dtype=torch.float64)
    idx = torch.arange(25, dtype=torch.long)
    val = kabsch_align_measure_rmsd(x_refl, ref_t, idx, idx)
    val.backward()
    assert float(val.detach()) > 0.0
    assert torch.isfinite(x_refl.grad).all()
