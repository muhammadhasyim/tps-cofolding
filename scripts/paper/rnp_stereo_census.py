"""Chance of each configuration of the flagged ligand stereocentre in the states of 8CJG-UV3 and 8C3U-T9C (22 Nov 2026).

The paper's Figure 14 prints the CIP label of one stereocentre for the representative structure of each state (state 1
R, the alternatives S, the reference S). This script asks the whole reweighted ensemble: for every sample of the
Composite MetaD cell, the sign of the centre is the signed volume of its three heavy neighbours, and the configuration
that a sign stands for is read off the representatives. States are told apart by the ligand RMSD to the crystal at the
ridges of the landscape. Chances are sums of the cell's own reweighting weights.

    PYTHONPATH=src:. python -P scripts/paper/rnp_stereo_census.py
"""
import json
from pathlib import Path

import numpy as np

from scripts.paper.string_drag.systems import LS, REPO, read_cif

CELL = REPO / "outputs/rnp_duality_af3_exact"
OUT = REPO / "outputs/analysis/rnp_stereo_20261122"
#: target -> (stereocentre, [(state, lower and upper ligand RMSD in A)]); the cuts are the ridges of the landscape
CASES = {"rnp_8cjg_uv3": ("C02", [("1", -np.inf, 3.82), ("2", 3.82, np.inf)]),
         "rnp_8c3u_t9c": ("C10", [("2", -np.inf, 22.55), ("1", 22.55, 26.75), ("3", 26.75, np.inf)])}


def main():
    out = {}
    for t, (centre, bands) in CASES.items():
        atoms, x1 = read_cif(LS / f"structures/{t}_S1.cif")
        lig = [i for i, a in enumerate(atoms) if a[1] == "LIG"]
        c = next(i for i in lig if atoms[i][2] == centre)
        nb = sorted((i for i in lig if i != c and np.linalg.norm(x1[i] - x1[c]) < 1.95), key=lambda i: atoms[i][2])[:3]
        marks = {m["key"]: m for m in json.load((LS / f"{t}_structures.json").open())["marks"]}
        z = np.load(CELL / t / "composite_metad/tps_terminal_ensemble.npz", allow_pickle=True)
        X, w, cvs = z["coords"], np.asarray(z["weights"], dtype=float), z["sample_cvs"]
        names = [str(n) for n in z["cv_names"]]
        y = np.asarray(cvs[:, names.index("ligand_rmsd_xtal")], dtype=float)
        # the atoms of the centre in the ensemble's own atom order: matched on the row of the state-1 representative
        row = int(marks["S1"]["ident"]["row"])
        idx = []
        for i in [c] + nb:
            d = np.linalg.norm(X[row].astype(float) - x1[i], axis=1)
            assert d.min() < 2e-2, (t, atoms[i], d.min())
            idx.append(int(d.argmin()))
        P = X[:, idx, :].astype(float)
        sign = np.sign(np.einsum("ij,ij->i", P[:, 1] - P[:, 0], np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 0])))
        ref = {}
        for k in ("S1", "S2", "S3"):
            if k in marks and Path(marks[k]["cif"]).exists():
                ref[k] = float(sign[int(marks[k]["ident"]["row"])])
        ok = np.isfinite(y) & np.isfinite(w) & (w > 0)
        rec = {"centre": centre, "neighbours": [atoms[i][2] for i in nb], "sign_of_representative": ref,
               "samples": int(ok.sum()), "states": {}}
        print(t, centre, rec["neighbours"], "representatives", ref, "samples", rec["samples"])
        for name, lo, hi in bands:
            m = ok & (y >= lo) & (y < hi)
            ww = w[m]
            r_frac = float(ww[sign[m] == ref["S1"]].sum() / ww.sum())
            ess = float(ww.sum() ** 2 / (ww ** 2).sum())
            rec["states"][name] = {"chance_of_state": float(ww.sum() / w[ok].sum()), "n": int(m.sum()), "ess": ess,
                                   "chance_R": r_frac, "chance_S": 1 - r_frac,
                                   "unweighted_R": float(np.mean(sign[m] == ref["S1"]))}
            print(f"   state {name}: chance of state {100 * ww.sum() / w[ok].sum():5.1f}% | n {m.sum():6d} ess {ess:8.0f} | "
                  f"R (as the state-1 representative) {100 * r_frac:5.1f}% | S {100 * (1 - r_frac):5.1f}% | unweighted R {100 * np.mean(sign[m] == ref['S1']):5.1f}%")
        out[t] = rec
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "census.json").write_text(json.dumps(out, indent=1))
    print("wrote", OUT / "census.json")


if __name__ == "__main__":
    main()
