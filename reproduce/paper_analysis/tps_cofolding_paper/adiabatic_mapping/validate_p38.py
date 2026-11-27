"""Independent re-validation of the dragged p38alpha structures.

(A) Do the refined structures sit on the string? The two RMSDs are recomputed from the stored heavy-atom coordinates
    with the sampler's own function (``tps_cofolding.cvs.alignment.kabsch_rmsd_align_measure_torch``) and the residue
    lists of the run definition, not with the drag's own implementation, and compared with the string targets and the
    stored values.
(B) Is the energy right? Energy and gradient are re-evaluated from the stored coordinates by a fresh evaluator, and
    the structure is tested for being a constrained stationary point: grad U = sum_i lam_i grad s_i (lam stored by
    the drag).
    AMARO: heavy atoms only, so the stored coordinates give U exactly.
    ff14SB: the stored coordinates have no hydrogens, so the hydrogens are re-minimized with every heavy atom held,
    then the energy and the heavy-atom force residual are read.
A finite-difference test of each gradient is included.

    python -m tps_cofolding_paper.adiabatic_mapping.validate_p38 amaro
    python -m tps_cofolding_paper.adiabatic_mapping.validate_p38 amber

Writes ``<output>/p38_apo/validate_<backend>.json``.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import torch
import yaml

from tps_cofolding_paper.settings import PaperPaths

CAMPAIGN = ("p38_two_site", "oneopes_twosite_p38_apo_iid.yaml")
POINTS = (0, 20, 40, 59)


def production_cv(atoms, paths: PaperPaths):
    """The two CVs as the sampler computes them: its own RMSD function, the residue lists of the run definition,
    heavy atoms."""
    try:
        import opt_einsum  # noqa: F401
    except ModuleNotFoundError:  # an environment without opt_einsum; the RMSD function does not use it
        import types

        shim = types.ModuleType("opt_einsum")
        shim.contract = lambda eq, *ops, **kw: torch.einsum(eq, *ops)
        shim.contract_path = lambda *a, **kw: (None, None)
        sys.modules["opt_einsum"] = shim
    from tps_cofolding.cvs.alignment import kabsch_rmsd_align_measure_torch as K

    cfg = yaml.safe_load(paths.campaigns.joinpath(*CAMPAIGN).read_text())
    states = None
    for v in cfg.values():  # find the reference_states block wherever it sits
        if isinstance(v, dict) and "reference_states" in v:
            states = v["reference_states"]
    states = states or cfg["reference_states"]
    res = torch.tensor([a[0] for a in atoms])
    out = []
    for name in ("lipid_open", "atp_holo"):
        st = states[name]
        # the run definition names the reference as <...>/bm_targets/<kind>/<file>
        tail = st["native_x1_npz"].split("bm_targets/", 1)[1].split("/")
        ref = torch.tensor(np.load(paths.bm_target(*tail))["x1"][0], dtype=torch.float64)[None]

        def mask(ranges):
            m = torch.zeros(len(atoms), dtype=torch.bool)
            for lo, hi in ranges:
                m |= (res >= lo) & (res <= hi)
            return m[None]

        am, mm = mask(st["align_residues"]), mask(st["measure_residues"])
        out.append(lambda x, ref=ref, am=am, mm=mm: K(x[None] if x.dim() == 2 else x, ref, align_mask=am, measure_mask=mm)[0])
    return out


def cv_and_jac(fns, xh: np.ndarray):
    x = torch.tensor(xh, dtype=torch.float64, requires_grad=True)
    s, J = [], []
    for f in fns:
        v = f(x)
        (g,) = torch.autograd.grad(v, x)
        s.append(float(v))
        J.append(g.numpy())
    return np.array(s), np.stack(J)


def main(be: str) -> None:
    from scipy.optimize import minimize

    from tps_cofolding.forcefields.energy import ModelAtoms
    from tps_cofolding_paper.adiabatic_mapping import systems

    paths = PaperPaths.from_env()
    out = paths.output_dir / "p38_apo"
    S = systems.build("p38_apo", paths)
    atoms = S.atoms
    fns = production_cv(atoms, paths)
    reps = sorted(int(p.stem[3:]) for p in (out / be).glob("rep*.npz") if (out / be / f"{p.stem}.json").exists())
    rows, report = [], {"backend": be, "reps": reps}
    if be == "amaro":
        ev = systems.energy_function(S, "amaro", S.medoid, paths)
        eg = ev.energy_grad
    else:
        st = systems.starts(S, 8, paths)

    for rep in reps:
        z = np.load(out / be / f"rep{rep}.npz", allow_pickle=True)
        rx, ru, rlam, rs, path = z["ref_xh"].astype(np.float64), z["ref_u"], z["ref_lam"], z["ref_s"], z["path"]
        sp = np.array([cv_and_jac(fns, x)[0] for x in rx])
        rec = {"rep": rep,
               "A_prod_vs_target_max": float(np.abs(sp - path).max()), "A_prod_vs_stored_max": float(np.abs(sp - rs).max()),
               "A_stored_vs_target_max": float(np.abs(rs - path).max()),
               "A_legs_prod_vs_stored_max": float(max(np.abs(cv_and_jac(fns, x)[0] - s).max() for x, s in zip(z["xh"].astype(np.float64)[::6], z["s"][::6]))),
               "bond_dev_max": float(z["ref_bond_dev"].max()), "converged_all": bool(z["converged"].all())}
        pts = []
        if be == "amber":
            be_ = systems.energy_function(S, "amber", st[rep], paths, platform="CPU")
            model = ModelAtoms(be_.heavy, st[rep])
            n = len(be_.x0)
            kept = be_.heavy[be_.heavy >= 0]
            hmask = np.ones(n, dtype=bool)
            hmask[kept] = False
        for p in POINTS:
            x = rx[p]
            s, J = cv_and_jac(fns, x)
            if be == "amaro":
                u, g = eg(x)
                xx = x
            else:
                xf = be_.x0.copy()
                xf[be_.heavy[model.kept]] = x[model.kept]
                hi = np.flatnonzero(hmask)

                def f(h):
                    xf2 = xf.copy()
                    xf2[hi] = h.reshape(-1, 3)
                    e, gr = be_.energy_grad(xf2)
                    return e, gr[hi].ravel()

                res = minimize(f, xf[hi].ravel(), jac=True, method="L-BFGS-B", options={"maxiter": 3000, "gtol": 0.02, "maxcor": 20})
                xf[hi] = res.x.reshape(-1, 3)
                u, gfull = be_.energy_grad(xf)
                g = np.zeros((len(x), 3))
                g[model.kept] = gfull[be_.heavy[model.kept]]
                xx = xf
            resid = g - np.tensordot(rlam[p], J, axes=1)  # grad U - sum lam_i grad s_i, heavy atoms
            # finite-difference check of the gradient on the two heavy atoms with the largest force
            fd = []
            order = np.argsort(-np.abs(g).max(axis=1))[:2]
            for a in order:
                for c in range(3):
                    h = 0.1 if be == "amaro" else 0.01  # AMARO is float32: a short step drowns in rounding noise
                    if be == "amaro":
                        xp, xm = x.copy(), x.copy()
                        xp[a, c] += h
                        xm[a, c] -= h
                        d = (eg(xp)[0] - eg(xm)[0]) / (2 * h)
                    else:
                        xp, xm = xx.copy(), xx.copy()
                        ai = be_.heavy[a]
                        xp[ai, c] += h
                        xm[ai, c] -= h
                        d = (be_.energy_grad(xp)[0] - be_.energy_grad(xm)[0]) / (2 * h)
                    fd.append(abs(d - g[a, c]))
            pts.append({"p": p, "U_stored": float(ru[p]), "U_recomputed": float(u), "dU": float(u - ru[p]),
                        "resid_max": float(np.abs(resid).max()), "force_max": float(np.abs(g).max()),
                        "fd_err_max": float(max(fd)), "cv_err": float(np.abs(s - path[p]).max())})
            print(be, rep, pts[-1], flush=True)
        rec["points"] = pts
        rows.append(rec)
    report["rows"] = rows
    (out / f"validate_{be}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
