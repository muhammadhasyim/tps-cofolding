"""Drag a system along its model string, out and back, from several starting structures.

    PYTHONPATH=src:. nice pixi run python -m scripts.paper.string_drag.run chignolin --backend amaro [--replicates 8]
        [--workers 4] [--stride 1] [--platform CPU|CUDA] [--device cpu|cuda]
Writes outputs/analysis/string_drag_20261113/<system>/<backend>/rep<k>.npz and meta.json.
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "outputs/analysis/string_drag_20261113"


class ModelAtoms:
    """The model's heavy atoms read from the coordinates of a force-field system.

    ``heavy[i]`` is the force-field atom of model atom i, or -1 where the force field has none (the carboxylate oxygen
    that Phe loses on forming its ester with the tRNA). Such an atom is carried at its starting offset from the nearest
    model atom that the force field does have, so bond checks and RMSDs still see it; a collective variable must not
    depend on it.
    """

    def __init__(self, heavy: np.ndarray, xh0: np.ndarray):
        self.heavy = np.asarray(heavy)
        self.kept = self.heavy >= 0
        self.lost = np.nonzero(~self.kept)[0]
        kept_idx = np.nonzero(self.kept)[0]
        self.anchor = np.array([kept_idx[np.argmin(np.linalg.norm(xh0[kept_idx] - xh0[i], axis=1))] for i in self.lost], dtype=int)
        self.offset = xh0[self.lost] - xh0[self.anchor] if len(self.lost) else np.zeros((0, 3))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        xh = np.empty((len(self.heavy), 3))
        xh[self.kept] = x[self.heavy[self.kept]]
        if len(self.lost):
            xh[self.lost] = xh[self.anchor] + self.offset
        return xh

    def jacobian(self, jh: np.ndarray, n: int) -> np.ndarray:
        """(m, model atoms, 3) -> (m, force-field atoms, 3)."""
        if len(self.lost) and np.abs(jh[:, self.lost]).max() > 0.0:
            raise ValueError("a collective variable depends on a model atom that the force field does not have")
        jac = np.zeros((len(jh), n, 3))
        jac[:, self.heavy[self.kept]] = jh[:, self.kept]
        return jac


def _one(job: dict) -> dict:
    import torch

    torch.set_num_threads(1)
    from scripts.paper.string_drag import backends as B
    from scripts.paper.string_drag.drag import drag
    from scripts.paper.string_drag.geometry import Geometry
    from scripts.paper.string_drag.systems import SYSTEMS

    S = SYSTEMS[job["system"]]()
    xh0 = job["start"]
    if job["backend"] == "amber":
        be = B.AmberBackend(S["template"], xh0, ligand=S["ligand"], platform=job["platform"], **S.get("amber_kwargs", {}))
    else:
        be = B.AmaroBackend(S["template"], xh0, device=job["device"])
    heavy, n = be.heavy, len(be.x0)
    model = ModelAtoms(heavy, xh0)
    if len(model.lost):
        print(f"  rep {job['rep']}: model atoms without a force-field atom {[S['atoms'][i] for i in model.lost]}", flush=True)
    if getattr(be, "h_fixed", None):
        print(f"  rep {job['rep']}: hydrogens put back on {be.h_fixed}", flush=True)
    geo = Geometry(S["atoms"], xh0, S["refs"], S["cv"])

    def energy(xf):
        u, g = be.energy_grad(xf.reshape(n, 3))
        return u, g.ravel()

    def cvs(xf):
        s, jh = S["cv"](model(xf.reshape(n, 3)))
        return s, model.jacobian(jh, n).reshape(len(s), -1)

    path = S["path"][:: job["stride"]]
    if job["stride"] > 1 and not np.allclose(path[-1], S["path"][-1]):
        path = np.vstack([path, S["path"][-1]])
    t0 = time.time()
    log = (lambda leg, i, r: print(f"  rep {job['rep']} leg {leg} point {i:3d} U {r.u:12.3f} viol {r.viol:.4f} gmax {r.gmax:.3f} "
                                   f"evals {r.n_eval} {'ok' if r.converged else 'NOT CONVERGED'}", flush=True)) if job["verbose"] else None
    rec = drag(energy, cvs, path, be.x0, observe=lambda xf: geo(model(xf.reshape(n, 3))), log=log,
               k=job["k"], tol_cv=job["tol_cv"], gtol=job["gtol"], max_inner=job["max_inner"])
    xh = np.stack([model(x) for x in rec["x"].reshape(len(rec), n, 3)]).astype(np.float32)
    out = Path(job["out"])
    out.mkdir(parents=True, exist_ok=True)
    extra = {}
    t1 = time.time()
    if job["sweeps"] > 0:
        from scripts.paper.string_drag.drag import refine

        o, b = rec[rec["leg"] == 0], rec[rec["leg"] == 1][::-1]
        low = o["u"] <= b["u"]
        rlog = (lambda sw, m: print(f"  rep {job['rep']} sweep {sw}: {m} points lowered", flush=True)) if job["verbose"] else None
        rx, ru, rlam, rs, changed = refine(energy, cvs, path, np.where(low[:, None], o["x"], b["x"]), np.minimum(o["u"], b["u"]),
                                           np.where(low[:, None], o["lam"], b["lam"]), max_sweeps=job["sweeps"], log=rlog,
                                           k=job["k"], tol_cv=job["tol_cv"], gtol=job["gtol"], max_inner=job["max_inner"])
        obs = [geo(model(xi.reshape(n, 3))) for xi in rx]
        extra = {"ref_u": ru, "ref_s": rs, "ref_lam": rlam, "ref_xh": np.stack([model(x) for x in rx.reshape(len(rx), n, 3)]).astype(np.float32),
                 "ref_changed": np.array(changed), **{"ref_" + q: np.array([ob[q] for ob in obs]) for q in obs[0]}}
    np.savez_compressed(out / f"rep{job['rep']}.npz", xh=xh, path=path,
                        **{k: rec[k] for k in rec.dtype.names if k != "x"}, **extra)
    res = {"rep": job["rep"], "h_fixed": list(getattr(be, "h_fixed", [])), "seconds": round(time.time() - t0, 1), "seconds_refine": round(time.time() - t1, 1),
           "n_eval": int(rec["n_eval"].sum()), "not_converged": int((~rec["converged"]).sum()), "n_atoms": int(n),
           "sweeps_changed": [int(c) for c in extra.get("ref_changed", [])]}
    (out / f"rep{job['rep']}.json").write_text(json.dumps(res))  # written last: marks the start as complete
    print(f"rep {job['rep']} done in {res['seconds']:.0f} s", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("system")
    ap.add_argument("--backend", required=True, choices=["amaro", "amber"])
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
    a = ap.parse_args()
    from scripts.paper.string_drag.systems import SYSTEMS, starts

    S = SYSTEMS[a.system]()
    out = OUT / a.system / (a.backend + a.tag)
    st = starts(S, a.replicates)
    jobs = [{"system": a.system, "backend": a.backend, "rep": r, "start": st[r], "out": str(out), "stride": a.stride,
             "platform": a.platform, "device": a.device, "k": a.k, "tol_cv": a.tol_cv, "gtol": a.gtol,
             "max_inner": a.max_inner, "verbose": a.verbose, "sweeps": a.sweeps} for r in range(len(st))]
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
    meta = {k: v for k, v in vars(a).items()} | {"runs": res, "seconds": round(time.time() - t0, 1), "n_points": int(len(S["path"][:: a.stride])),
                                                   "units": "kcal/mol, Å"}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta["runs"]), flush=True)


if __name__ == "__main__":
    main()
