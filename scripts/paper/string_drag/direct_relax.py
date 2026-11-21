"""Relax the model's own structures at marked points of a string, with no dragging between the points.

A dragged string reports the energy of one structure forced from the first state to the last (``run.py``). It does not
say what the force field makes of the structures the model itself draws at the last state, because the dragged
structure need not arrive there: with GDP the dragged EF-Tu ends 6.8 A (C-alpha) from the model's open structures. This
script takes, for each mark of the string (the states), the generated structures nearest that point in the two
collective variables (``<system>/model_pool.npz``, written by ``discrepancy.py``) and minimizes the same potential
from each of them with the variables held at the values of the point: the first step of a drag, started from the
model's structure of that state. Absolute energies of one system are comparable between starts, so the medians over the
starts rank the states as the force field sees the model's own structures (21 Nov 2026, the user on the GDP drag: "The
experimental open form is the rarest state in both force-field and model. They weirdly agree, but why? Shouldn't the
force field also match with experiments?").

    LD_PRELOAD=<nvrtc> PYTHONPATH=src:. /scratch/mh7373/envs/amber_ff/.pixi/envs/default/bin/python -P -m \
        scripts.paper.string_drag.direct_relax eftu_gdp_couple --platform CUDA --per-mark 8 --workers 4

Writes ``outputs/analysis/string_drag_20261113/<system>/direct_amber/relax.json`` (one record per structure, written
as each finishes, so an interrupted run continues).
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from scripts.paper.string_drag.run import OUT, ModelAtoms


def _one(job: dict) -> dict:
    import torch

    torch.set_num_threads(1)
    from scripts.paper.string_drag import backends as B
    from scripts.paper.string_drag.geometry import Geometry
    from scripts.paper.string_drag.minimizer import constrained_minimize
    from scripts.paper.string_drag.systems import SYSTEMS

    S = SYSTEMS[job["system"]]()
    xh0 = np.asarray(job["start"], dtype=float)
    t0 = time.time()
    be = B.AmberBackend(S["template"], xh0, ligand=S["ligand"], platform=job["platform"], **S.get("amber_kwargs", {}))
    heavy, n = be.heavy, len(be.x0)
    model = ModelAtoms(heavy, xh0)
    geo = Geometry(S["atoms"], xh0, S["refs"], S["cv"])

    def energy(xf):
        u, g = be.energy_grad(xf.reshape(n, 3))
        return u, g.ravel()

    def cvs(xf):
        s, jh = S["cv"](model(xf.reshape(n, 3)))
        return s, model.jacobian(jh, n).reshape(len(s), -1)

    r = constrained_minimize(energy, cvs, np.array(be.x0, dtype=float).ravel(), np.asarray(job["target"], dtype=float),
                             k=job["k"], tol_cv=job["tol_cv"], gtol=job["gtol"], max_inner=job["max_inner"])
    ob = {k: float(v) for k, v in geo(model(r.x.reshape(n, 3))).items()}
    rec = {"mark": job["mark"], "pool_index": int(job["pool_index"]), "dist_bins": float(job["dist_bins"]),
           "cv_start": [float(v) for v in job["cv_start"]], "target": [float(v) for v in job["target"]],
           "u": float(r.u), "s": [float(v) for v in r.s], "viol": float(r.viol), "gmax": float(r.gmax),
           "n_eval": int(r.n_eval), "converged": bool(r.converged), "h_fixed": list(getattr(be, "h_fixed", [])),
           "seconds": round(time.time() - t0, 1), **ob}
    print(f"  mark {rec['mark']} pool {rec['pool_index']}: U {rec['u']:.1f} viol {rec['viol']:.4f} evals {rec['n_eval']} "
          f"{'ok' if rec['converged'] else 'NOT CONVERGED'} chir {ob.get('chir_flips')} bond {ob.get('bond_dev')} "
          f"moved {ob.get('rmsd_start')} A in {rec['seconds']:.0f} s", flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("system")
    ap.add_argument("--marks", default="", help="only these marks of the string, e.g. 1,4 (default: all)")
    ap.add_argument("--per-mark", type=int, default=8, help="generated structures per mark, the nearest to its point")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--platform", default="CPU")
    ap.add_argument("--k", type=float, default=200.0)
    ap.add_argument("--tol-cv", type=float, default=0.01)
    ap.add_argument("--gtol", type=float, default=0.1)
    ap.add_argument("--max-inner", type=int, default=3000)
    a = ap.parse_args()
    from scripts.paper.string_drag.systems import SYSTEMS

    S = SYSTEMS[a.system]()
    path = np.asarray(S["path"], dtype=float)
    over = json.loads((OUT / "overview.json").read_text())[a.system]
    marks = {str(k): int(v) for k, v in over["marks"].items()}
    if a.marks:
        marks = {k: v for k, v in marks.items() if k in set(a.marks.split(","))}
    disc = json.loads((OUT / a.system / "amber" / "discrepancy.json").read_text())
    bw = np.asarray(disc["bin_widths"], dtype=float)
    pool = np.load(OUT / a.system / "model_pool.npz")
    cv, coords = pool["cv"], pool["coords"]
    out = OUT / a.system / "direct_amber"
    out.mkdir(parents=True, exist_ok=True)
    f = out / "relax.json"
    done = json.loads(f.read_text()) if f.exists() else []
    have = {(r["mark"], r["pool_index"]) for r in done}
    jobs = []
    for mk, i in marks.items():
        d = np.hypot(*((cv - path[i]) / bw).T)
        for j in np.argsort(d)[: a.per_mark]:
            if (mk, int(j)) not in have:
                jobs.append({"system": a.system, "mark": mk, "pool_index": int(j), "dist_bins": float(d[j]), "cv_start": cv[j],
                             "start": coords[j].astype(float), "target": path[i], "platform": a.platform, "k": a.k,
                             "tol_cv": a.tol_cv, "gtol": a.gtol, "max_inner": a.max_inner})
    print(f"{a.system}: {len(done)} on disk, {len(jobs)} to run", flush=True)

    def keep(rec: dict) -> None:
        done.append(rec)
        f.write_text(json.dumps(done, indent=1))

    if a.workers > 1 and len(jobs) > 1:
        with get_context("spawn").Pool(a.workers) as p:
            for rec in p.imap_unordered(_one, jobs):
                keep(rec)
    else:
        for j in jobs:
            keep(_one(j))
    for mk in marks:
        u = np.array([r["u"] for r in done if r["mark"] == mk and r["converged"]])
        if len(u):
            print(f"mark {mk}: n {len(u)} median U {np.median(u):.1f} (min {u.min():.1f}, max {u.max():.1f})", flush=True)


if __name__ == "__main__":
    main()
