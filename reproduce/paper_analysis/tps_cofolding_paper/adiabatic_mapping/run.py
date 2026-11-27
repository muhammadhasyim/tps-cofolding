"""Drag a system along its model string, out and back, from several starting structures.

    python -m tps_cofolding_paper.adiabatic_mapping.run chignolin amaro [--replicates 8] [--workers 4] [--stride 1]
        [--platform CPU|CUDA] [--device cpu|cuda]

Start 0 is the representative structure of the first state, start k the k-th generated structure nearest the first
string point. Writes ``<output>/<system>/<backend>/rep<k>.npz`` (the arrays of
:func:`tps_cofolding.adiabatic_mapping.drag.drag_structure`), ``rep<k>.json`` and ``meta.json``; a start that is
already on disk is kept, so an interrupted run continues where it stopped. Data locations come from the environment
(:meth:`tps_cofolding_paper.settings.PaperPaths.from_env`).
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from tps_cofolding_paper.settings import PaperPaths


def _one(job: dict) -> dict:
    import torch

    torch.set_num_threads(1)
    from tps_cofolding.adiabatic_mapping.drag import drag_structure, subsample
    from tps_cofolding.adiabatic_mapping.structure_checks import Geometry
    from tps_cofolding.forcefields.energy import ModelAtoms
    from tps_cofolding_paper.adiabatic_mapping import systems

    paths: PaperPaths = job["paths"]
    S = systems.build(job["system"], paths)
    xh0 = job["start"]
    ef = systems.energy_function(S, job["backend"], xh0, paths, platform=job["platform"], device=job["device"])
    n = len(ef.x0)
    lost = ModelAtoms(ef.heavy, xh0).lost
    if len(lost):
        print(f"  rep {job['rep']}: model atoms without a force-field atom {[S.atoms[i] for i in lost]}", flush=True)
    if getattr(ef, "h_fixed", None):
        print(f"  rep {job['rep']}: hydrogens put back on {ef.h_fixed}", flush=True)
    geo = Geometry(S.atoms, xh0, S.refs, S.cv)
    path = subsample(S.path, job["stride"])
    t0 = time.time()
    clock = {"drag_end": t0}

    def log(leg, i, r):
        clock["drag_end"] = time.time()
        if job["verbose"]:
            print(f"  rep {job['rep']} leg {leg} point {i:3d} U {r.u:12.3f} viol {r.viol:.4f} gmax {r.gmax:.3f} "
                  f"evals {r.n_eval} {'ok' if r.converged else 'NOT CONVERGED'}", flush=True)

    rlog = (lambda sw, m: print(f"  rep {job['rep']} sweep {sw}: {m} points lowered", flush=True)) if job["verbose"] else None
    res = drag_structure(ef, S.cv, path, xh0, observe=geo, sweeps=job["sweeps"], k=job["k"], tol_cv=job["tol_cv"],
                         gtol=job["gtol"], max_inner=job["max_inner"], log=log, refine_log=rlog)
    out = Path(job["out"])
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"rep{job['rep']}.npz", **res)
    summary = {"rep": job["rep"], "h_fixed": list(getattr(ef, "h_fixed", [])), "seconds": round(time.time() - t0, 1),
               "seconds_refine": round(time.time() - clock["drag_end"], 1), "n_eval": int(res["n_eval"].sum()),
               "not_converged": int((~res["converged"]).sum()), "n_atoms": int(n),
               "sweeps_changed": [int(c) for c in res.get("ref_changed", [])]}
    (out / f"rep{job['rep']}.json").write_text(json.dumps(summary))  # written last: marks the start as complete
    print(f"rep {job['rep']} done in {summary['seconds']:.0f} s", flush=True)
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("system")
    ap.add_argument("backend", choices=["amaro", "amber"])
    ap.add_argument("--replicates", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--platform", default="CPU")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--k", type=float, default=200.0, help="spring constant, kcal/mol per squared CV unit")
    ap.add_argument("--tol-cv", type=float, default=0.01)
    ap.add_argument("--gtol", type=float, default=0.05, help="largest remaining force, kcal/mol/Å")
    ap.add_argument("--max-inner", type=int, default=5000)
    ap.add_argument("--sweeps", type=int, default=8, help="back-and-forth refinement sweeps after the round trip (0: none)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--fresh", action="store_true", help="redo the starts that are already on disk")
    ap.add_argument("--reps", default="", help="only these starts, e.g. 4,5,6,7 (of the first --replicates); for adding starts "
                    "beside a run in progress, or leaving out starts whose model structure cannot be relaxed")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)
    from tps_cofolding_paper.adiabatic_mapping import systems

    paths = PaperPaths.from_env()
    S = systems.build(a.system, paths)
    out = paths.output_dir / a.system / (a.backend + a.tag)
    st = systems.starts(S, a.replicates, paths)
    jobs = [{"system": a.system, "backend": a.backend, "rep": r, "start": st[r], "out": str(out), "stride": a.stride,
             "platform": a.platform, "device": a.device, "k": a.k, "tol_cv": a.tol_cv, "gtol": a.gtol,
             "max_inner": a.max_inner, "verbose": a.verbose, "sweeps": a.sweeps, "paths": paths} for r in range(len(st))]
    if a.reps:
        only = {int(r) for r in a.reps.split(",")}
        jobs = [j for j in jobs if j["rep"] in only]
    out.mkdir(parents=True, exist_ok=True)
    done = {}  # a start that is already on disk is kept, so an interrupted run continues where it stopped
    if not a.fresh:
        done = {j["rep"]: json.loads(f.read_text()) for j in jobs if (f := out / f"rep{j['rep']}.json").exists()
                and (out / f"rep{j['rep']}.npz").exists()}
        jobs = [j for j in jobs if j["rep"] not in done]
        if done:
            print(f"kept {sorted(done)} from an earlier run; running {[j['rep'] for j in jobs]}", flush=True)
    t0 = time.time()
    if a.workers > 1 and len(jobs) > 1:
        with get_context("spawn").Pool(a.workers) as pool:
            res = list(pool.imap_unordered(_one, jobs))
    else:
        res = [_one(j) for j in jobs]
    res = sorted(list(done.values()) + res, key=lambda r: r["rep"])
    meta = {k: v for k, v in vars(a).items()} | {"runs": res, "seconds": round(time.time() - t0, 1), "n_points": int(len(S.path[:: a.stride])),
                                                   "units": "kcal/mol, Å"}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta["runs"]), flush=True)


if __name__ == "__main__":
    main()
