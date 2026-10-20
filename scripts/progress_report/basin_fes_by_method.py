#!/usr/bin/env python
"""Each cell's own free-energy surface on its target's basin map, and the best single surface per target.

The basin map (``selection.json``) pools every cell of a target. Here each cell is reweighted on its own, on the
same grid (burn-in per rung, the board's SNIS weights, untempered rung of composite cells), so the surfaces of a
target can be compared bin by bin and against the pooled basins. Per target the *best single surface* is the
cell that visits the most basins of the map (at least 3 samples in each); among those the i.i.d. cell if it is one
(its weights are exact, while a biased cell's weights on a rare basin can still be many kBT off), else the cell with
the largest Kish effective sample size.

Writes ``outputs/analysis/basin_fes/<target>.json``: grid, pooled labels and basins, and per method the surface
``f`` (kBT, NaN where empty), ESS, samples, the reweighted population of each basin and the samples in it.

    pixi run python -m scripts.progress_report.basin_fes_by_method [--targets mek1 cryptic ...]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.progress_report.basin_structures import ARCHIVE_ROOTS  # noqa: E402
from scripts.progress_report.common import METHODS  # noqa: E402

SEL = _REPO / "outputs/analysis/basin_structures/selection.json"
OUT = _REPO / "outputs/analysis/basin_fes"
LIVE = _REPO / "outputs/ablation_5x11_af3"
PACE50 = _REPO / "outputs/ablation_5x11_af3_confornet_pace50"
#: Fine grid for drawing: bins per axis, Gaussian smoothing in fine bins, and the highest free energy kept.
HI_NB = 120
HI_SIGMA = 2.0
HI_FMAX = 120.0
OF3P = ("PF0708", "OCC_13226", "TSIB_1728", "TM_1701", "mdfA", "ptsG")


def _rounds(cell: Path) -> int:
    occ = cell / "occupancy.json"
    return int(json.loads(occ.read_text()).get("completed_round") or 0) if occ.is_file() else -1


def cell_dir(t: str, m: str, archived: list[str]) -> Path:
    if m in archived:  # read whichever run has gone further: the archived one or its restart
        arch, live = Path(ARCHIVE_ROOTS[0]) / t / m, LIVE / t / m
        return arch if _rounds(arch) >= _rounds(live) else live
    # the OpenFold3p cells in LIVE are the 0-recycle restarts of 9 Oct 2026; PACE50 holds the earlier 3-recycle,
    # pace-50 runs and is no longer read
    return LIVE / t / m


def surface(t: str, m: str, T: dict, archived: list[str], **est_kw: str) -> dict | None:
    from scripts.progress_report.convergence_basins import basin_free_energy_errors, basin_of, burnin_mask, load_rows

    d = load_rows(t, m, cell_dir(t, m, archived), **est_kw)
    if d is None:
        return None
    nb, nbas = int(T["nb"]), len(T["basins"])
    keep = burnin_mask(d["step"], d["ridx"], int(d["step"].max()), d["burnin"]) & np.isfinite(d["raw"])
    raw, cv = d["raw"][keep], d["cv"][keep]
    w = np.exp(raw - raw.max())
    lab, flat = basin_of(cv, d["names"], T)
    ok = flat >= 0
    h = np.bincount(flat[ok], weights=w[ok], minlength=nb * nb).reshape(nb, nb)  # [ix, iy]
    with np.errstate(divide="ignore"):
        f = -np.log(h / h.max())
    pops = [float(w[lab == k].sum() / w.sum()) for k in range(1, nbas + 1)]
    # the same surface on a fine grid, the weighted density smoothed by a Gaussian of HI_SIGMA fine bins: what the
    # paper draws (the coarse grid stays the one the basins and their populations are defined on)
    from scipy.ndimage import gaussian_filter

    ix, iy = d["names"].index(T["cv_x"]), d["names"].index(T["cv_y"])
    hh, _, _ = np.histogram2d(cv[:, ix], cv[:, iy], bins=[np.linspace(*T["x"], HI_NB + 1), np.linspace(*T["y"], HI_NB + 1)],
                              weights=w)
    ph = gaussian_filter(hh, HI_SIGMA, mode="constant")
    with np.errstate(divide="ignore", invalid="ignore"):
        fh = -np.log(ph / ph.max())
    fh[ph < ph.max() * np.exp(-HI_FMAX)] = np.nan
    return {"round": int(d["step"].max()), "n": int(keep.sum()), "ess": float(w.sum() ** 2 / (w @ w)),
            "cell": str(cell_dir(t, m, archived)),
            "f_hi": [[None if not math.isfinite(v) else round(float(v), 2) for v in row] for row in fh.T],  # [iy][ix]
            "in_map": float(w[ok].sum() / w.sum()),
            "f": [[None if not math.isfinite(v) else round(float(v), 3) for v in row] for row in f.T],  # [iy][ix]
            "pop": pops, "n_basin": [int((lab == k).sum()) for k in range(1, nbas + 1)],
            # non-default estimator: which one ran, and dF_k = -log(p_k / p_1) with analytic / between-walker errors
            **({"estimator_used": d["estimator_used"], "normalization_used": d["normalization_used"],
                "dF_err": basin_free_energy_errors(d, keep, basin_of(d["cv"], d["names"], T)[0], nbas)}
               if "bin_errors" in d else {})}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", nargs="*", default=None)
    from scripts.progress_report.mbar_weights import add_estimator_args, is_default

    add_estimator_args(ap)
    args = ap.parse_args()
    est_kw = {} if is_default(args.estimator, args.normalization) else {
        "estimator": args.estimator, "normalization": args.normalization}
    sel = json.loads(SEL.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    for t, T in sel.items():
        if args.targets and t not in args.targets:
            continue
        cells = {}
        for m in METHODS:
            s = surface(t, m, T, T.get("archived") or [], **est_kw)
            if s is not None:
                cells[m] = s
        visited = {m: sum(1 for n in c["n_basin"] if n >= 3) for m, c in cells.items()}
        best = max(cells, key=lambda m: (visited[m], m == "iid", cells[m]["ess"])) if cells else None
        doc = {"target": t, "cv_x": T["cv_x"], "cv_y": T["cv_y"], "x": T["x"], "y": T["y"], "nb": T["nb"],
               "labels": T["labels"], "pooled_f": T["f"],
               "basins": [{"pop": b["pop"], "fmin": b["fmin"], "centre": b["centre"], "n_structures": b["n_structures"]}
                          for b in T["basins"]],
               "cells": cells, "visited": visited, "best": best}
        (OUT / f"{t}.json").write_text(json.dumps(doc))
        print(f"{t:14s} best {best}: " + "  ".join(f"{m} R{c['round']} ESS {c['ess']:.0f} basins {visited[m]} pop {np.round(c['pop'], 5).tolist()}"
                                                     for m, c in cells.items()), flush=True)


if __name__ == "__main__":
    main()
