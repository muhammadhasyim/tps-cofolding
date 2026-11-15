"""Drag a Runs N' Poses complex along its string with the exact score held in a band (ff14SB/GAFF, OBC2).

    CUDA_VISIBLE_DEVICES=0 LD_PRELOAD=<libnvrtc.so.13> PYTHONPATH=src:. \
        /scratch/mh7373/envs/amber_ff/.pixi/envs/default/bin/python -P -m scripts.paper.string_drag.run_exact \
        rnp_8a3a_kyr --rep 0 [--stride 2] [--eps 1e-3] [--sweeps 3] [--points 0,5]

One start per process (``--rep``: 0 = the state-1 structure, k = the k-th dumped structure nearest the first string
point). Writes outputs/analysis/string_drag_20261113/<walk>/amber/rep<k>.npz and .json in the format of
:mod:`.run`, so :mod:`.report` and :mod:`.overview` read it; s = (exact score, ligand RMSD), lam = (band, y).
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from scripts.paper.string_drag.run import OUT, ModelAtoms


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("walk")
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--eps", type=float, default=1e-3, help="half-width of the band on the exact score")
    ap.add_argument("--gtol", type=float, default=0.1)
    ap.add_argument("--max-inner", type=int, default=3000)
    ap.add_argument("--sweeps", type=int, default=3)
    ap.add_argument("--points", default="", help="test: only these string indices, out only (a,b = range)")
    ap.add_argument("--platform", default="CUDA")
    ap.add_argument("--tag", default="")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()

    import torch

    torch.set_num_threads(1)
    from scripts.paper.string_drag import backends as B
    from scripts.paper.string_drag.exact_band import band_minimize, drag_band, refine_band, relax_holding_ligand
    from scripts.paper.string_drag.geometry import Geometry
    from scripts.paper.string_drag.systems import starts
    from scripts.paper.string_drag.sys_rnp import build

    S = build(a.walk)
    xh0 = starts(S, a.rep + 1)[a.rep]
    be = B.AmberBackend(S["template"], xh0, ligand=S["ligand"], platform=a.platform)
    n = len(be.x0)
    model = ModelAtoms(be.heavy, xh0)
    score = S["exact"]()
    geo = Geometry(S["atoms"], xh0, S["refs"], S["cv"])
    centres = stereo_centres(S, xh0)

    def to_heavy(rf):
        return model(rf.reshape(n, 3))

    def from_heavy_grad(G):
        return model.jacobian(np.asarray(G)[None], n)[0].ravel()

    def energy(rf):
        u, g = be.energy_grad(rf.reshape(n, 3))
        return u, g.ravel()

    say = print if a.verbose else (lambda *q, **k: None)

    def point(r, target, lam0):
        return band_minimize(energy, S["ycv"], score, to_heavy, from_heavy_grad, r, target, eps=a.eps, lam0=lam0,
                             gtol=a.gtol, max_inner=a.max_inner, log=lambda m: say(m, flush=True))

    def observe(rf):
        xh = to_heavy(rf)
        o = geo(xh)
        for j, (c, nb) in enumerate(centres):
            o[f"lig_chir{j}"] = float(np.sign(np.dot(xh[nb[0]] - xh[c], np.cross(xh[nb[1]] - xh[c], xh[nb[2]] - xh[c]))))
        return o

    path = np.asarray(S["path"])[:: a.stride]
    if a.stride > 1 and not np.allclose(path[-1], S["path"][-1]):
        path = np.vstack([path, S["path"][-1]])
    out = OUT / a.walk / ("amber" + a.tag)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    t_r = time.time()
    x_start = relax_holding_ligand(energy, to_heavy, from_heavy_grad, np.flatnonzero(score.watch(xh0).any(1)), be.x0)
    print(f"staged start: U {energy(be.x0.ravel())[0]:.1f} -> {energy(x_start)[0]:.1f} with the ligand and pocket held ({time.time() - t_r:.0f} s)", flush=True)
    c0, k0 = score.value(to_heavy(x_start))
    print(f"{a.walk} rep {a.rep}: {n} atoms, start score {c0:.5f} (ref {k0}), y {S['ycv'](to_heavy(x_start))[0]:.4f}, "
          f"path {len(path)} points from {np.round(path[0], 4)} to {np.round(path[-1], 4)}; stereocentres {len(centres)}", flush=True)

    if a.points:
        lo, hi = (int(v) for v in a.points.split(","))
        r, lam = x_start.copy(), None
        for i in range(lo, hi + 1):
            t1 = time.time()
            res = point(r, path[i], lam)
            r, lam = res.x, res.lam
            print(f"point {i}: target {np.round(path[i], 5)} reached {np.round(res.s, 5)} U {res.u:.2f} viol {res.viol:.2f} "
                  f"lam {np.round(res.lam, 1)} outer {res.outer} evals {res.n_eval} {'ok' if res.converged else 'NOT CONVERGED'} "
                  f"{time.time() - t1:.0f} s; shape evals {score.n_eval}", flush=True)
        return

    def log(leg, i, res):
        print(f"  rep {a.rep} leg {leg} point {i:3d} U {res.u:12.3f} s {res.s[0]:.5f} {res.s[1]:.4f} viol {res.viol:.2f} "
              f"lam {res.lam[0]:9.1f} {res.lam[1]:8.2f} outer {res.outer} evals {res.n_eval} "
              f"{'ok' if res.converged else 'NOT CONVERGED'} ({time.time() - t0:.0f} s)", flush=True)

    rec = drag_band(point, path, x_start, observe=observe, log=log)
    xh = np.stack([model(x) for x in rec["x"].reshape(len(rec), n, 3)]).astype(np.float32)
    extra = {}
    t1 = time.time()
    if a.sweeps > 0:
        o, b = rec[rec["leg"] == 0], rec[rec["leg"] == 1][::-1]
        low = o["u"] <= b["u"]
        rx, ru, rlam, rs, changed = refine_band(point, path, np.where(low[:, None], o["x"], b["x"]), np.minimum(o["u"], b["u"]),
                                                np.where(low[:, None], o["lam"], b["lam"]), np.where(low[:, None], o["s"], b["s"]),
                                                max_sweeps=a.sweeps, log=lambda sw, m: print(f"  rep {a.rep} sweep {sw}: {m} points lowered", flush=True))
        obs = [observe(xi) for xi in rx]
        extra = {"ref_u": ru, "ref_s": rs, "ref_lam": rlam, "ref_xh": np.stack([model(x) for x in rx.reshape(len(rx), n, 3)]).astype(np.float32),
                 "ref_changed": np.array(changed), **{"ref_" + q: np.array([ob[q] for ob in obs]) for q in obs[0]}}
    np.savez_compressed(out / f"rep{a.rep}.npz", xh=xh, path=path, **{k: rec[k] for k in rec.dtype.names if k != "x"}, **extra)
    res = {"rep": a.rep, "h_fixed": list(be.h_fixed), "seconds": round(time.time() - t0, 1), "seconds_refine": round(time.time() - t1, 1),
           "n_eval": int(rec["n_eval"].sum()), "not_converged": int((~rec["converged"]).sum()), "n_atoms": int(n),
           "sweeps_changed": [int(c) for c in extra.get("ref_changed", [])], "eps": a.eps, "stride": a.stride,
           "shape_evaluations": int(score.n_eval), "constraint": "exact score in a band (exact_band.py), ligand RMSD by multiplier"}
    (out / f"rep{a.rep}.json").write_text(json.dumps(res))
    meta = out / "meta.json"
    m = json.loads(meta.read_text()) if meta.exists() else {"system": a.walk, "backend": "amber", "runs": []}
    m["runs"] = sorted([r for r in m["runs"] if r["rep"] != a.rep] + [res], key=lambda r: r["rep"])
    m.update({"stride": a.stride, "n_points": int(len(path)), "units": "kcal/mol, Å; score dimensionless", "eps": a.eps})
    meta.write_text(json.dumps(m, indent=1))
    print(f"rep {a.rep} done in {res['seconds']:.0f} s", flush=True)


def stereo_centres(S, xh0):
    """[(centre, (three heavy neighbours))] of the ligand's stereocentres, in model atom indices."""
    from rdkit import Chem

    from tps_cofolding.physics.cv import sucos_reference as sr

    from scripts.paper.string_drag.sys_rnp import REPO

    q = sr.load_bundle(str(REPO / f"cache/sucos_refs/{S['target']}/boltz2.json"))["query_ligand"]
    from rdkit.Geometry import Point3D

    mol = sr.mol_from_rdkit_block(q)
    names = q["atom_names"]
    model_ix = {S["atoms"][i][2]: i for i in range(len(S["atoms"])) if S["atoms"][i][1] == "LIG"}
    conf = mol.GetConformer()  # stereo from the start's own 3-D coordinates (the bundle's block carries no flags)
    for i, nm in enumerate(names):
        conf.SetAtomPosition(i, Point3D(*map(float, xh0[model_ix[nm]])))
    Chem.AssignStereochemistryFrom3D(mol)
    out = []
    for c, _ in Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False):
        nb = [a.GetIdx() for a in mol.GetAtomWithIdx(c).GetNeighbors() if a.GetAtomicNum() > 1]
        if len(nb) == 3:
            out.append((model_ix[names[c]], tuple(model_ix[names[j]] for j in nb)))
    return out


if __name__ == "__main__":
    main()
