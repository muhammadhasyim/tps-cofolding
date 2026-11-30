"""Tests for scripts.paper.string_drag.sys_p38_lig (p38alpha + SB203580 + 4-FPP system builder and CVs)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from scripts.paper.string_drag.geometry import Geometry
from scripts.paper.string_drag.sys_p38_lig import REF_ATP, REF_LIPID, make_rmsd_cv, p38_sb2_gg5
from scripts.paper.string_drag.systems import REPO, SYSTEMS, chignolin, read_cif
from tests.local_data import needs_local

pytestmark = needs_local("outputs/analysis/landscape_states/structures/p38_sb2_gg5_S1.cif")

LS = REPO / "outputs/analysis/landscape_states"


def test_dict_contract_and_registration():
    S = p38_sb2_gg5()
    assert set(S.keys()) == set(chignolin().keys())
    assert "p38_sb2_gg5" in SYSTEMS
    assert S["name"] == "p38_sb2_gg5"
    assert S["template"] == LS / "structures/p38_sb2_gg5_S1.cif"
    assert S["ligand"] == "GG5"
    assert S["backends"] == ("amber",)
    assert len(S["atoms"]) == 2878
    assert sum(1 for a in S["atoms"] if a[1] == "LIG") == 27 + 18
    assert S["medoid"].shape == (2878, 3)
    assert S["path"].shape == (60, 2)
    assert S["marks"] == {"1": 0, "T": 39, "3": 59}
    assert S["pool"] and S["pool"] == sorted(S["pool"])
    assert len(S["refs"]) >= 4


def test_cvs_reproduce_sampler_ident_at_the_marks():
    S = p38_sb2_gg5()
    marks = {m["key"]: m for m in json.loads((LS / "p38_sb2_gg5_structures.json").read_text())["marks"]}
    for key in ("S1", "S3", "T1-3-0"):
        m = marks[key]
        p = Path(m["cif"])
        p = p if p.is_file() else LS / "structures" / p.name
        atoms, x = read_cif(p)
        assert atoms == S["atoms"]
        s, _ = S["cv"](x)
        ident = np.array([m["ident"]["cv"]["ligand_rmsd_xtal"], m["ident"]["cv"]["ligand_rmsd_site2_xtal"]])
        assert np.max(np.abs(s - ident)) < 1e-4, key
        assert np.max(np.abs(s - np.asarray(m["xy"]))) < 0.3, key  # xy is a grid point of the landscape


def test_both_cvs_belong_to_4fpp_and_start_matches_string():
    S = p38_sb2_gg5()
    gg5 = np.flatnonzero(np.array([a[1] == "LIG" for a in S["atoms"]]))[-18:]
    for ref in (REF_ATP, REF_LIPID):
        z = np.load(ref)
        assert np.array_equal(z["lig_idx"], gg5)
    s0, _ = S["cv"](S["medoid"])
    assert np.max(np.abs(s0 - S["path"][0])) < 0.05


def test_jacobian_only_on_4fpp_and_site_backbone_and_matches_finite_differences():
    S = p38_sb2_gg5()
    x0 = S["medoid"].copy()
    s, jac = S["cv"](x0)
    f_x, _ = make_rmsd_cv(REF_ATP)
    f_y, _ = make_rmsd_cv(REF_LIPID)
    support = np.flatnonzero(np.linalg.norm(jac, axis=(0, 2)) > 0)
    assert len(support) < 120  # 18 ligand atoms and the binding-site backbones, not the protein
    rng = np.random.default_rng(1)
    eps = 1e-6
    for _ in range(3):
        u = rng.normal(size=x0.shape)
        u /= np.linalg.norm(u)
        sp = np.array([float(f(torch.tensor(x0 + eps * u))) for f in (f_x, f_y)])
        sm = np.array([float(f(torch.tensor(x0 - eps * u))) for f in (f_x, f_y)])
        ana = np.einsum("mij,ij->m", jac, u)
        assert np.linalg.norm(ana - (sp - sm) / (2 * eps)) / np.linalg.norm(ana) < 1e-4


def test_cvs_invariant_under_rigid_motion():
    S = p38_sb2_gg5()
    x0 = S["medoid"].copy()
    s0, _ = S["cv"](x0)
    rng = np.random.default_rng(3)
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    s1, _ = S["cv"](x0 @ q.T + rng.normal(scale=20.0, size=(1, 3)))
    assert np.max(np.abs(s1 - s0)) < 1e-9


def test_geometry_watches_the_sulfoxide_stereocentre():
    S = p38_sb2_gg5()
    G = Geometry(S["atoms"], S["medoid"], S["refs"], S["cv"])
    assert len(G.sulfoxide) == 1  # SB203580 only (4-FPP has no sulfur)
    assert G(S["medoid"])["chir_flips"] == 0
    x = S["medoid"].copy()
    s, a, b, c = G.sulfoxide[0]
    nb = x[[a, b, c]]
    n = np.cross(nb[1] - nb[0], nb[2] - nb[0])
    x[s] = x[s] - 2.0 * (x[s] - nb.mean(0)) @ n / (n @ n) * n  # reflect the sulfur through the plane of its neighbours
    assert G(x)["chir_flips"] >= 1
