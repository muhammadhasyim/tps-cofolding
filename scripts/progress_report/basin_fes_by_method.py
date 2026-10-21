#!/usr/bin/env python
"""Each cell's own free-energy surface on its target's basin map, and the best single surface per target.

The basin map (``selection.json``) pools every cell of a target. Here each cell is reweighted on its own, on the
same grid (burn-in per rung, the board's SNIS weights, untempered rung of composite cells), so the surfaces of a
target can be compared bin by bin and against the pooled basins. Per target the *best single surface* is the
cell that visits the most basins of the map (at least 3 samples in each); among those the i.i.d. cell if it is one
(its weights are exact, while a biased cell's weights on a rare basin can still be many kBT off), else the cell with
the largest Kish effective sample size.

Writes ``outputs/analysis/basin_fes/<target>.json``: grid, pooled labels and basins, and per method the surface
``f`` (kBT, NaN where empty), ESS, samples, the reweighted population of each basin and the samples in it, and for
the targets of REGIONS the same for each CV window (with the median and span of its samples).

    pixi run python -m scripts.progress_report.basin_fes_by_method [--targets mek1 cryptic ...] [--iid-burnin 0]

``--iid-burnin 0`` keeps every draw of the i.i.d. cell (independent draws need no burn-in; the paper's i.i.d. counts
are over all draws); without it the i.i.d. cell drops the campaign's burn-in like every other cell. The options a file
was built with are stored under ``options``, and each cell's burn-in under ``burnin``.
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
#: Regions of a target's CV plane counted directly in every cell, beside the map's basins: windows on the map's two
#: CVs (map units, ``[lo, hi)``; None = unbounded), for states the pooled map does not separate. EF-Tu: the domain-I
#: swing read on the pocket RMSD, compact below 0.6 nm, half-open 0.6-1.0 nm (the map merged it into the compact
#: basin), open 1.3-1.6 nm with Rg 2.31-2.39 nm (the GDP form; the three draws beyond 3 nm are excluded). p38alpha
#: with SB203580 and 4-FPP: 4-FPP within 3 A of its ATP-site crystal pose is the swap (SB203580 in the lipid
#: pocket), which has too few samples for a basin of the pooled map.
REGIONS = {
    "cryptic": {"compact": {"x": [None, 0.6]}, "half_open": {"x": [0.6, 1.0]},
                "open": {"x": [1.3, 1.6], "y": [2.31, 2.39]}},
    "p38_sb2_gg5": {"swap": {"x": [None, 3.0]}},
}


def in_region(cv: np.ndarray, r: dict) -> np.ndarray:
    """Rows of ``cv`` (n, 2: the map's x and y) inside region ``r``."""
    m = np.isfinite(cv).all(1)
    for j, ax in enumerate("xy"):
        lo, hi = (r.get(ax) or [None, None])
        if lo is not None:
            m &= cv[:, j] >= lo
        if hi is not None:
            m &= cv[:, j] < hi
    return m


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


def surface(t: str, m: str, T: dict, archived: list[str], iid_burnin: float | None = None, **est_kw: str) -> dict | None:
    """``iid_burnin``: the burn-in fraction of the i.i.d. cell instead of the campaign's (its draws are independent,
    so 0 keeps every draw); every other cell keeps its campaign burn-in."""
    from scripts.progress_report.convergence_basins import basin_free_energy_errors, basin_of, burnin_mask, load_rows

    if m == "iid":
        # No bias, so every estimator, normalisation and bias timing gives it the same uniform weights. Load it through
        # the original path: the alternative one (any non-default option, bias timing pre included) returns weights
        # already cut at the campaign's burn-in (-inf before it), which ``iid_burnin`` could not undo.
        est_kw = {"estimator": "snis", "normalization": "pooled", "bias_timing": "post"}
    d = load_rows(t, m, cell_dir(t, m, archived), **est_kw)
    if d is None:
        return None
    nb, nbas = int(T["nb"]), len(T["basins"])
    burnin = d["burnin"] if m != "iid" or iid_burnin is None else float(iid_burnin)
    keep = burnin_mask(d["step"], d["ridx"], int(d["step"].max()), burnin) & np.isfinite(d["raw"])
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
    regions = {}
    for name, r in REGIONS.get(t, {}).items():  # samples, reweighted population and median point of each region
        inr = in_region(cv[:, [ix, iy]], r)
        regions[name] = {"n": int(inr.sum()), "pop": float(w[inr].sum() / w.sum()),
                         "median": [float(np.median(cv[inr, ix])), float(np.median(cv[inr, iy]))] if inr.any() else None,
                         "range": [[float(cv[inr, ix].min()), float(cv[inr, ix].max())],
                                   [float(cv[inr, iy].min()), float(cv[inr, iy].max())]] if inr.any() else None}
    return {"round": int(d["step"].max()), "n": int(keep.sum()), "ess": float(w.sum() ** 2 / (w @ w)),
            **({"regions": regions} if regions else {}),
            "cell": str(cell_dir(t, m, archived)), "burnin": burnin,
            "f_hi": [[None if not math.isfinite(v) else round(float(v), 2) for v in row] for row in fh.T],  # [iy][ix]
            "in_map": float(w[ok].sum() / w.sum()),
            "f": [[None if not math.isfinite(v) else round(float(v), 3) for v in row] for row in f.T],  # [iy][ix]
            "pop": pops, "n_basin": [int((lab == k).sum()) for k in range(1, nbas + 1)],
            # non-default estimator: which one ran, and dF_k = -log(p_k / p_1) with analytic / between-walker errors
            **({"estimator_used": d["estimator_used"], "normalization_used": d["normalization_used"],
                "dF_err": basin_free_energy_errors(d, keep, basin_of(d["cv"], d["names"], T)[0], nbas)}
               if d.get("alt_estimator") else {})}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", nargs="*", default=None)
    ap.add_argument("--iid-burnin", type=float, default=None,
                    help="burn-in fraction of the i.i.d. cell (default: the campaign's, as every other cell); 0 keeps "
                         "every i.i.d. draw, which are independent (the paper's i.i.d. counts)")
    ap.add_argument("--out", type=Path, default=OUT, help=f"output directory (default {OUT})")
    ap.add_argument("--selection", type=Path, default=SEL, help=f"basin maps (default {SEL})")
    ap.add_argument("--mbar-opes", action="store_true",
                    help="epoch MBAR for OPES cells whose bias moved after burn-in (the paper's estimator)")
    from scripts.progress_report.convergence_basins import paper_estimator
    from scripts.progress_report.mbar_weights import add_estimator_args, estimator_kwargs
    from tps_cofolding.evaluation.tps.epoch_mbar import ReplayMismatchError

    add_estimator_args(ap)
    args = ap.parse_args()
    est_kw = estimator_kwargs(args)
    sel = json.loads(args.selection.read_text())
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    for t, T in sel.items():
        if args.targets and t not in args.targets:
            continue
        cells = {}
        for m in METHODS:
            archived = T.get("archived") or []
            kw = paper_estimator(t, m, cell_dir(t, m, archived), est_kw, args.mbar_opes)
            try:
                s = surface(t, m, T, archived, iid_burnin=args.iid_burnin, **kw)
            except ReplayMismatchError as e:
                print(f"{t:14s} {m}: epoch replay failed ({e}); SNIS with the bias before each draw", flush=True)
                s = surface(t, m, T, archived, iid_burnin=args.iid_burnin, **est_kw)
                if s is not None:
                    s["replay_failed"] = str(e)
            if s is not None:
                cells[m] = s
        visited = {m: sum(1 for n in c["n_basin"] if n >= 3) for m, c in cells.items()}
        best = max(cells, key=lambda m: (visited[m], m == "iid", cells[m]["ess"])) if cells else None
        doc = {"target": t, "cv_x": T["cv_x"], "cv_y": T["cv_y"], "x": T["x"], "y": T["y"], "nb": T["nb"],
               "labels": T["labels"], "pooled_f": T["f"],
               "basins": [{"pop": b["pop"], "fmin": b["fmin"], "centre": b["centre"], "n_structures": b["n_structures"]}
                          for b in T["basins"]],
               "cells": cells, "visited": visited, "best": best, **({"regions": REGIONS[t]} if t in REGIONS else {}),
               "options": {"iid_burnin": args.iid_burnin, "estimator": args.estimator,
                           "normalization": args.normalization, "bias_timing": args.bias_timing,
                           "mbar_opes": bool(args.mbar_opes)}}
        (out / f"{t}.json").write_text(json.dumps(doc))
        print(f"{t:14s} best {best}: " + "  ".join(f"{m} R{c['round']} ESS {c['ess']:.0f} basins {visited[m]} pop {np.round(c['pop'], 5).tolist()}"
                                                     for m, c in cells.items()), flush=True)


if __name__ == "__main__":
    main()
