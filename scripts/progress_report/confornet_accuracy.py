#!/usr/bin/env python
"""How well the ConforNet cells predict the two reference states, read from their basins.

For each of the six ConforNet targets, from the basin map (``selection.json``, pooled over every cell) and the
cells' CV dumps, writes ``outputs/analysis/confornet_accuracy/accuracy.json`` with:

``basins``   per basin: population, saved structures, and the RMSD of its representative structure (the saved
             structure nearest the basin minimum) to state 1 (inward-facing) and state 2 (outward-facing).
``best``     per state: the lowest RMSD of any basin representative (the model's prediction of that state, if
             one of its basins is that state) and of any saved structure.
``cells``    per method: the lowest RMSD to each state over every recorded sample, and the reweighted fraction of
             samples within ``TAU`` of each state after burn-in (f_1, f_2 of the diversity index).
``refs``     Cα RMSD between the two references (where the references sit on the RMSD plane).

The ConforNet biased cells read here are the first runs (bias deposited every 50 rounds), archived under
``outputs/ablation_5x11_af3_confornet_pace50`` when they were restarted with the Boltz-2 recipe on 7 Oct; their
samples are model samples whatever the bias, and their weights undo it.

    pixi run python -m scripts.progress_report.confornet_accuracy
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.progress_report.common import METHODS, OF3P_TARGETS  # noqa: E402

SEL = _REPO / "outputs/analysis/basin_structures/selection.json"
OUT = _REPO / "outputs/analysis/confornet_accuracy"
LIVE = _REPO / "outputs/ablation_5x11_af3"
PACE50 = _REPO / "outputs/ablation_5x11_af3_confornet_pace50"
NATIVE = _REPO / "cache/bm_targets/confornets/{t}_state{k}_native_x1.npz"
TAU = 0.25  # nm, the 2.5 Å success threshold of the diversity index
#: Needleman-Wunsch global identity to PF0708 (Table 1); references templated on PF0708 marked.
IDENTITY = {"PF0708": 1.000, "OCC_13226": 0.961, "TSIB_1728": 0.859, "TM_1701": 0.581, "mdfA": 0.314, "ptsG": 0.313}
TEMPLATED = {"OCC_13226", "TSIB_1728", "TM_1701"}
REF_PDB = {"PF0708": ("6FHZ", "3VVS"), "mdfA": ("6VS1", "6GV1"), "ptsG": ("6BVG", "5IWS"),
           "OCC_13226": ("PF0708IF", "PF0708OF"), "TSIB_1728": ("PF0708IF", "PF0708OF"), "TM_1701": ("PF0708IF", "PF0708OF")}


def relocate(path: str) -> str:
    """A structure path written before the 7 Oct restart, wherever it lives now."""
    p = Path(path)
    if p.is_file():
        return str(p)
    alt = Path(str(p).replace(str(LIVE), str(PACE50)))
    return str(alt) if alt.is_file() else str(p)


def kabsch_rmsd(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(0), b - b.mean(0)
    u, _s, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1, 1, d]) @ vt
    return float(np.sqrt(((a @ r - b) ** 2).sum(1).mean()))


def ref_separation(t: str) -> float | None:
    z1, z2 = (np.load(str(NATIVE).format(t=t, k=k)) for k in (1, 2))
    x1, x2 = z1["x1"][0], z2["x1"][0]
    if x1.shape != x2.shape:
        return None
    m = (z1["atom_mask"][0] > 0) & (z2["atom_mask"][0] > 0)
    return kabsch_rmsd(x1[m], x2[m]) / 10.0  # Å -> nm, the CV unit


def cell_stats(t: str, m: str, **est_kw: str) -> dict | None:
    from scripts.progress_report.convergence_basins import burnin_mask, load_rows

    cell = LIVE / t / m  # the 0-recycle restarts of 9 Oct 2026; PACE50 holds the 3-recycle runs
    d = load_rows(t, m, cell, **est_kw)
    if d is None:
        return None
    i1, i2 = d["names"].index("rmsd_to_state1"), d["names"].index("rmsd_to_state2")
    cv, raw = d["cv"], d["raw"]
    keep = burnin_mask(d["step"], d["ridx"], int(d["step"].max()), d["burnin"]) & np.isfinite(raw)
    w = np.exp(raw[keep] - raw[keep].max())
    w /= w.sum()
    c = cv[keep]
    f1, f2 = float(w[c[:, i1] <= TAU].sum()), float(w[c[:, i2] <= TAU].sum())
    return {"cell": str(cell), "round": int(d["step"].max()), "n": int(len(cv)),
            "min_rmsd1": float(np.nanmin(cv[:, i1])), "min_rmsd2": float(np.nanmin(cv[:, i2])),
            "f1": f1, "f2": f2, "D": (2 * min(f1, f2) / (f1 + f2)) if f1 + f2 > 0 else 0.0,
            "n_within1": int((cv[:, i1] <= TAU).sum()), "n_within2": int((cv[:, i2] <= TAU).sum())}


def main() -> None:
    import argparse

    from scripts.progress_report.mbar_weights import add_estimator_args, is_default

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_estimator_args(ap)
    args = ap.parse_args()
    est_kw = {} if is_default(args.estimator, args.normalization) else {
        "estimator": args.estimator, "normalization": args.normalization}
    sel = json.loads(SEL.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    out = {"tau_nm": TAU, "targets": {}}
    for t in OF3P_TARGETS:
        T = sel[t]
        basins = []
        for k, b in enumerate(T["basins"]):
            rep = b["rep"]
            mem = np.array([s["cv"] for s in b["members"]])
            basins.append({"k": k + 1, "pop": b["pop"], "n": b["n_structures"], "by_method": b["by_method"],
                           "rep_cv": rep["cv"], "rep_cif": relocate(rep["cif"]), "rep_method": rep["method"],
                           "best_member": [float(mem[:, 0].min()), float(mem[:, 1].min())]})
        allm = np.array([s["cv"] for b in T["basins"] for s in b["members"]])
        best = {f"state{s}": {"basin_rmsd": min(b["rep_cv"][s - 1] for b in basins),
                              "basin": min(basins, key=lambda b: b["rep_cv"][s - 1])["k"],
                              "structure_rmsd": float(allm[:, s - 1].min())} for s in (1, 2)}
        cells = {}
        for m in METHODS:
            st = cell_stats(t, m, **est_kw)
            if st is not None:
                cells[m] = st
        out["targets"][t] = {"identity": IDENTITY[t], "d": 1 - IDENTITY[t], "templated": t in TEMPLATED,
                             "refs": {"pdb": REF_PDB[t], "separation": ref_separation(t)},
                             "cv_x": T["cv_x"], "cv_y": T["cv_y"], "x": T["x"], "y": T["y"], "nb": T["nb"],
                             "f": T["f"], "labels": T["labels"], "basins": basins, "best": best, "cells": cells}
        print(f"{t:10s} refs {out['targets'][t]['refs']['separation']}  "
              + "  ".join(f"b{b['k']} {100 * b['pop']:.2f}% ({10 * b['rep_cv'][0]:.1f}, {10 * b['rep_cv'][1]:.1f}) Å" for b in basins)
              + "  | " + "  ".join(f"{m} f1 {c['f1']:.3f} f2 {c['f2']:.3f} min ({10 * c['min_rmsd1']:.1f}, {10 * c['min_rmsd2']:.1f})"
                                    for m, c in cells.items()), flush=True)
    (OUT / "accuracy.json").write_text(json.dumps(out))
    print("wrote", OUT / "accuracy.json")


if __name__ == "__main__":
    main()
