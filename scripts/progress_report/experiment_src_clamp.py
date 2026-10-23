"""How often does the model's Src release its SH3-SH2 clamp? Every i.i.d. structure of the Src cell, superposed on the
kinase core of 2SRC, with the C-alpha RMSD of the SH3 domain, the SH2 domain and the SH2-kinase linker to their
2SRC positions (the assembled, autoinhibited arrangement).

The experimental counterpart is near-full-length Hck with Tyr527 unphosphorylated, as in our Src input: from SAXS
fitted to a basis of simulated structures it is assembled with probability 0.82 at 10 C (Yang et al. 2010, PNAS,
doi 10.1073/pnas.1004569107), i.e. the disassembled states lie about 1.5 kBT above it. The readout here is the
fraction of the model's distribution with SH3 or SH2 displaced, as a free energy, with a one-sided 95% bound when no
structure is displaced.

    python -m scripts.progress_report.experiment_src_clamp
Writes outputs/analysis/experiment_check/src_clamp.json.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from scripts.progress_report.experiment_ensembles import TARGETS, kabsch_batch, apply, residues

_REPO = Path(__file__).resolve().parents[2]
ENS = _REPO / "outputs/analysis/experiment_check/ensembles/kinase__iid.npz"
OUT = _REPO / "outputs/analysis/experiment_check/src_clamp.json"
#: model numbering (chicken c-Src = model + 81): SH3 84-145, SH2 146-247, SH2-kinase linker 248-259
ELEMENTS = {"SH3": [(3, 64)], "SH2": [(65, 166)], "linker": [(167, 178)]}
THRESHOLDS_A = (3.0, 5.0, 10.0)
CHUNK = 4096


def main() -> None:
    from scripts.progress_report.render_paper_insets import LIVE, Terminal

    t0 = time.time()
    z = np.load(ENS)
    resn = list(np.asarray(z["resn"]))
    ref = z["ref_2SRC"]  # C-alpha of 2SRC in the model's residue order
    term = Terminal(LIVE / "kinase/iid")
    idx = term.atom_index()
    ca = {r: i for (c, r, a), i in idx.items() if c == "A" and a == "CA"}
    core = [r for r in residues(TARGETS["kinase"]["core"]) if r in ca]
    core_cols = np.array([ca[r] for r in core])
    core_ref = np.array([ref[resn.index(r)] for r in core])
    el_cols = {k: np.array([ca[r] for r in residues(v) if r in ca]) for k, v in ELEMENTS.items()}
    el_ref = {k: np.array([ref[resn.index(r)] for r in residues(v) if r in ca]) for k, v in ELEMENTS.items()}
    n = len(term.round)
    rmsd = {k: np.empty(n) for k in ELEMENTS}
    for a in range(0, n, CHUNK):
        rows = np.arange(a, min(a + CHUNK, n))
        X = term.coords(rows)
        R, cp, cq = kabsch_batch(X[:, core_cols], core_ref)
        for k, cols in el_cols.items():
            Y = apply(X[:, cols], R, cp, cq)
            rmsd[k][rows] = np.sqrt(((Y - el_ref[k]) ** 2).sum(-1).mean(-1))
    out = {"cell": "outputs/ablation_5x11_af3/kinase/iid", "n_structures": int(n),
           "frame": "kinase-core C-alpha superposed on 2SRC", "seconds": round(time.time() - t0, 1),
           "elements": {}, "displaced": {}}
    for k, v in rmsd.items():
        out["elements"][k] = {"rmsd_A_q01_50_99_max": [float(x) for x in np.percentile(v, [1, 50, 99, 100])]}
    for k in ("SH3", "SH2"):  # each clamp half alone (the SH3 half is what the peptide-activation cycle measures)
        out["elements"][k]["displaced"] = {f">{thr:g}A": int((rmsd[k] > thr).sum()) for thr in THRESHOLDS_A}
    either = np.maximum(rmsd["SH3"], rmsd["SH2"])
    for thr in THRESHOLDS_A:
        k = int((either > thr).sum())
        p = k / n
        upper = (3.0 / n) if k == 0 else None  # rule of three, one-sided 95%
        out["displaced"][f">{thr:g}A"] = {
            "n": k, "fraction": p, "dF_kT": (-math.log(p / (1 - p)) if 0 < p < 1 else None),
            "dF_kT_lower_bound_95": (-math.log(upper) if upper else None)}
    out["hck_saxs"] = {"assembled_probability": 0.82, "dF_disassembled_kT": -math.log(0.18 / 0.82),
                       "doi": "10.1073/pnas.1004569107", "conditions": "near-full-length Hck, Tyr527 unphosphorylated, 10 C"}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
