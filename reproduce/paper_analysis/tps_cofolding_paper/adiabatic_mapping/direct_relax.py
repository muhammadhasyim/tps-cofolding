"""Relax the model's own structures at marked points of a string, with no dragging between the points.

    python -m tps_cofolding_paper.adiabatic_mapping.direct_relax eftu_gdp_couple --platform CUDA --per-mark 8 --workers 4

For each mark of the string (the states), the generated structures nearest that point in the two collective
variables (``<output>/<system>/model_pool.npz``, written by the ``discrepancy`` driver) are minimized in ff14SB/GAFF
with the variables held at the values of the point (:func:`tps_cofolding.adiabatic_mapping.relax.relax_structure`).
The medians over the starts rank the states as the force field sees the model's own structures. With GDP, for
instance, the dragged EF-Tu ends 6.8 Å (C-alpha) from the model's open structures, so the dragged energy at the last
state says little about them; this calculation does.

Reads the marks from ``<output>/overview.json`` and the bin widths from ``<output>/<system>/amber/discrepancy.json``.
Writes ``<output>/<system>/direct_amber/relax.json`` (one record per structure, written as each finishes, so an
interrupted run continues).
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import get_context

import numpy as np

from tps_cofolding_paper.settings import PaperPaths


def _one(job: dict) -> dict:
    import torch

    torch.set_num_threads(1)
    from tps_cofolding.adiabatic_mapping.structure_checks import Geometry
    from tps_cofolding.adiabatic_mapping.relax import relax_structure
    from tps_cofolding_paper.adiabatic_mapping import systems

    paths: PaperPaths = job["paths"]
    S = systems.build(job["system"], paths)
    xh0 = np.asarray(job["start"], dtype=float)
    t0 = time.time()
    ef = systems.energy_function(S, "amber", xh0, paths, platform=job["platform"])
    geo = Geometry(S.atoms, xh0, S.refs, S.cv)
    r = relax_structure(ef, S.cv, np.asarray(job["target"], dtype=float), xh0, observe=geo, k=job["k"],
                        tol_cv=job["tol_cv"], gtol=job["gtol"], max_inner=job["max_inner"])
    rec = {"mark": job["mark"], "pool_index": int(job["pool_index"]), "dist_bins": float(job["dist_bins"]),
           "cv_start": [float(v) for v in job["cv_start"]], **r.record(), "seconds": round(time.time() - t0, 1)}
    print(f"  mark {rec['mark']} pool {rec['pool_index']}: U {rec['u']:.1f} viol {rec['viol']:.4f} evals {rec['n_eval']} "
          f"{'ok' if rec['converged'] else 'NOT CONVERGED'} chir {rec.get('chir_flips')} bond {rec.get('bond_dev')} "
          f"moved {rec.get('rmsd_start')} A in {rec['seconds']:.0f} s", flush=True)
    return rec


def main(argv: list[str] | None = None) -> None:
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
    a = ap.parse_args(argv)
    from tps_cofolding.adiabatic_mapping.relax import nearest_structures
    from tps_cofolding.adiabatic_mapping.report import relax_medians
    from tps_cofolding_paper.adiabatic_mapping import systems

    paths = PaperPaths.from_env()
    root = paths.output_dir
    S = systems.build(a.system, paths)
    path = np.asarray(S.path, dtype=float)
    over = json.loads((root / "overview.json").read_text())[a.system]
    marks = {str(k): int(v) for k, v in over["marks"].items()}
    if a.marks:
        marks = {k: v for k, v in marks.items() if k in set(a.marks.split(","))}
    disc = json.loads((root / a.system / "amber" / "discrepancy.json").read_text())
    bw = np.asarray(disc["bin_widths"], dtype=float)
    pool = np.load(root / a.system / "model_pool.npz")
    cv, coords = pool["cv"], pool["coords"]
    out = root / a.system / "direct_amber"
    out.mkdir(parents=True, exist_ok=True)
    f = out / "relax.json"
    done = json.loads(f.read_text()) if f.exists() else []
    have = {(r["mark"], r["pool_index"]) for r in done}
    jobs = []
    for mk, i in marks.items():
        nearest, dist = nearest_structures(cv, path[i], bw, a.per_mark)
        for j, d in zip(nearest, dist):
            if (mk, int(j)) not in have:
                jobs.append({"system": a.system, "mark": mk, "pool_index": int(j), "dist_bins": float(d), "cv_start": cv[j],
                             "start": coords[j].astype(float), "target": path[i], "platform": a.platform, "k": a.k,
                             "tol_cv": a.tol_cv, "gtol": a.gtol, "max_inner": a.max_inner, "paths": paths})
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
    for mk, m in relax_medians(done, list(marks)).items():
        print(f"mark {mk}: n {m['n']} median U {m['median']:.1f} (min {m['min']:.1f}, max {m['max']:.1f})", flush=True)


if __name__ == "__main__":
    main()
