"""The three Runs N' Poses complexes for string dragging, on the coordinates of their landscapes and strings.

The plane of each complex is the one the paper's Figure 13 draws: x = ``sucos_shape_pocket_qcov``, the Runs N' Poses
score computed exactly (RDKit's own calls, :mod:`tps_cofolding.physics.cv.rdkit_exact`), and y = ``ligand_rmsd_xtal``
(Å), the ligand's heavy-atom RMSD to the crystal pose after superposing the binding site, with the softmin over the
ligand's automorphisms that the sampler uses. y is smooth and is held by a Lagrange multiplier; x is piecewise constant
and is held as a band by :mod:`scripts.paper.string_drag.exact_band`.

Walks (one per independent path of each route): 8A3A-KYR S1 -> S2; 8C3U-T9C S1 -> S2 (branch 1) and S1 -> S3 (branch 2);
8CJG-UV3 S1 -> S2. The representative structures of the 8C3U and 8CJG end states carry the other stereoisomer of the
ligand (one centre R -> S), but both configurations occur in every state (scripts/paper/rnp_stereo_census.py, 22 Nov
2026); a force field with fixed bonds keeps the stereoisomer of its start.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import torch

from scripts.paper.string_drag.systems import LS, REPO, read_cif, walk

RMSD_SOFTMIN_TAU_A = 0.1
CELL = REPO / "outputs/rnp_duality_af3_exact"

#: name -> (target, ligand code, steps of the walk over the landscape document's edges)
WALKS = {"rnp_8a3a_kyr": ("rnp_8a3a_kyr", "KYR", [(1, 2)]),
         "rnp_8c3u_t9c_b1": ("rnp_8c3u_t9c", "T9C", [(1, 2)]),
         "rnp_8c3u_t9c_b2": ("rnp_8c3u_t9c", "T9C", [(1, 3)]),
         "rnp_8cjg_uv3": ("rnp_8cjg_uv3", "UV3", [(1, 2)])}


def ligand_rmsd_xtal(target: str):
    """torch (n, 3) heavy atoms in the model's order -> ligand RMSD to the crystal pose (Å), as the sampler stores it."""
    z = np.load(REPO / f"cache/xtal_refs/{target}/reference.npz")
    site_idx = torch.as_tensor(z["site_idx"], dtype=torch.long)
    site_ref = torch.as_tensor(z["site_ref"], dtype=torch.float64)
    lig_idx = torch.as_tensor(z["lig_idx"], dtype=torch.long)
    lig_ref = torch.as_tensor(z["lig_ref"][z["perms"]], dtype=torch.float64)  # (P, m, 3)

    def f(x: torch.Tensor) -> torch.Tensor:
        mob, tgt = x[site_idx], site_ref
        cm, ct = mob.mean(0), tgt.mean(0)
        u, _, vh = torch.linalg.svd((mob - cm).T @ (tgt - ct))
        d = torch.linalg.det(vh.T @ u.T).sign()
        corr = torch.diag(torch.stack([torch.ones((), dtype=x.dtype), torch.ones((), dtype=x.dtype), d]))
        rot = vh.T @ corr @ u.T
        lig = (x[lig_idx] - cm) @ rot.T + ct
        r = torch.sqrt((lig.unsqueeze(0) - lig_ref).square().sum(-1).mean(-1) + 1e-12)
        w = torch.softmax(-r / RMSD_SOFTMIN_TAU_A, dim=-1)
        return (w * r).sum()

    return f


def build(name: str) -> dict:
    target, code, steps = WALKS[name]
    tpl = LS / f"structures/{target}_S1.cif"
    atoms, x1 = read_cif(tpl)
    fy = ligand_rmsd_xtal(target)

    def ycv(xh: np.ndarray):
        x = torch.tensor(np.asarray(xh, dtype=np.float64), requires_grad=True)
        v = fy(x)
        (g,) = torch.autograd.grad(v, x)
        return float(v.detach()), g.numpy()

    score_holder: dict = {}

    def exact():
        if "s" not in score_holder:
            from scripts.paper.string_drag.exact_band import ExactScore

            score_holder["s"] = ExactScore(REPO / f"cache/sucos_refs/{target}/boltz2.json", tpl, x1)
        return score_holder["s"]

    def cv(xh: np.ndarray):
        """Plane coordinates (x exact, y) of heavy atoms; the Jacobian is not defined for x and is returned as zeros."""
        c = exact().value(xh)[0]
        y, _ = ycv(xh)
        return np.array([c, y]), np.zeros((2,) + np.shape(xh))

    path = walk(LS / f"{target}.json", steps)
    marks_doc = {m["key"]: m for m in json.load((LS / f"{target}_structures.json").open())["marks"]}
    refs = []
    for key, m in marks_doc.items():
        f = Path(m["cif"])
        if not f.exists():
            continue
        a, x = read_cif(f)
        if a == atoms:
            refs.append((f"{target}_{key}", np.array([m["ident"]["cv"]["sucos_shape_pocket_qcov"], m["ident"]["cv"]["ligand_rmsd_xtal"]]), x))
    end = f"S{steps[-1][1]}"
    marks = {"1": 0, end[1:]: len(path) - 1}
    d = json.load((LS / f"{target}.json").open())
    for a, b in steps:  # transition states on the walk, at their string index
        e = next(e for e in d["edges"] if str(e["from"]) == str(a) and str(e["to"]) == str(b))
        for ts in e.get("transition_states", []):
            k = ts.get("k", ts.get("index"))
            if k is not None:
                marks[f"T{a}-{b}"] = int(k)
    pool = sorted(glob.glob(str(CELL / target / "composite_metad/checkpoints/step_*/structures/r000_w*.cif")))
    return {"name": name, "target": target, "template": tpl, "atoms": atoms, "cv": cv, "ycv": ycv, "exact": exact,
            "cv_names": ["SuCOS × pocket coverage (exact)", "Ligand RMSD to crystal (Å)"], "path": path, "marks": marks,
            "medoid": x1, "pool": pool, "refs": refs, "ligand": code, "backends": ("amber",), "band": True}
