#!/usr/bin/env python
"""Coverage and convergence of every cell in units that do not depend on the system, for pooling across targets.

For each target, on its basin map (``selection.json``; the grid the basins are defined on), and each cell:

``coverage(x)``     share of the target's *support*, the map bins visited by any sample of any cell, that the cell
                    has visited by compute x (all samples, burn-in included). Dimensionless, 0 to 1 for every target.
``js(x)``           Jensen–Shannon divergence (bits, 0 to 1) between the cell's reweighted distribution on the map
                    at x (samples after each rung's burn-in, the board's weights) and the reference distribution.
                    Both histograms are smoothed by one bin. It needs no basins and no CV units.
``err(x)``          free-energy error (kBT): the RMS difference between the cell's free energy and the
                    reference's over every map bin the reference resolves (at least ``MIN_REF`` reference samples),
                    after removing the arbitrary constant; a bin the cell has not reached counts as ``MISS_KBT``. It
                    weights every resolved bin equally, so errors in the tails and in rare basins count, where the
                    probability-weighted JS divergence is dominated by the main basin.
``x``               compute in i.i.d.-round equivalents: A100-equivalent GPU-hours divided by the GPU-hours of one
                    round of the target's i.i.d. cell, so one unit buys one i.i.d. round on any target.

The reference is i.i.d. sampling, whose weights are exact, from half of its walkers (even walker indices); the
"i.i.d." curve is the other half (odd indices) at half the cost per round, so i.i.d. is never scored against its
own samples. Where a cell's Slurm logs are missing (the ligand-free p38α cells ran as wrap steps), its round
times are those of the same method on p38α with 4-FPP, the same protein.

    pixi run python -m scripts.progress_report.convergence_agnostic [--targets mek1 ...] [--out DIR] [--mbar-opes]

``--mbar-opes`` weighs an OPES cell whose bias still moved after burn-in by epoch MBAR (the paper's estimator; a cell
whose bias froze before burn-in already has its MBAR weights under SNIS), and every other cell as before.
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

from scripts.progress_report.common import METHODS  # noqa: E402

SEL = _REPO / "outputs/analysis/basin_structures/selection.json"
OUT = _REPO / "outputs/analysis/convergence_agnostic"
TARGETS = ("chignolin", "mek1", "1a9u", "kinase", "cryptic", "p38_gg5", "p38_sb2_gg5", "p38_apo")
#: The ligand-free p38α cells ran as steps of wrap jobs whose logs are not indexed: borrow round times from here.
TIME_PROXY = {"p38_apo": "p38_gg5"}
#: Cells read from another root. The 1a9u OPES cells of the matrix froze their bias at round 33-35 (occupancy
#: freeze), after which their walkers left the main basin for good and the reweighting collapsed (ESS 20 / 8); the
#: same cells with the freeze off, otherwise identical, are the ones scored. A cell without round times of its own
#: (the nofreeze Explore cell ran on Lambda) borrows those of the matrix cell of the same target and method.
CELL_OVERRIDE = {("1a9u", "opes_metad"): _REPO / "outputs/ablation_5x11_af3_nofreeze/1a9u/opes_metad",
                 ("1a9u", "opes_explore"): _REPO / "outputs/ablation_5x11_af3_nofreeze/1a9u/opes_explore"}
N_POINTS = 36
MIN_REF = 20
MISS_KBT = 5.0
#: The error is evaluated on a fine grid over the same map (the coarse map grid spans where every method went,
#: which on some targets leaves the reference only a handful of bins); smoothing in fine bins.
NF = 120
SIG_F = 1.5
#: Absolute support thresholds (kBT): a map bin is in the support at T when the pooled free energy of the target
#: (each cell's reweighted histogram, weighted by its effective sample size, as in the paper's basin maps) is at most T
#: above the surface's minimum. No threshold is set by the i.i.d. cell, so i.i.d. sampling is not the reference point.
THRESHOLDS = (10.0, 15.0, 25.0)


def smooth(h: np.ndarray, sigma: float = 1.0, norm: bool = True) -> np.ndarray:
    from scipy.ndimage import gaussian_filter

    s = gaussian_filter(h, sigma, mode="constant")
    return s / s.sum() if norm and s.sum() > 0 else s


def js_bits(p: np.ndarray, q: np.ndarray) -> float:
    m = 0.5 * (p + q)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(p > 0, p * np.log2(p / m), 0.0).sum()
        b = np.where(q > 0, q * np.log2(q / m), 0.0).sum()
    return float(0.5 * (a + b))


def main() -> None:
    from scripts.progress_report import convergence_basins as cb
    from scripts.progress_report.basin_fes_by_method import cell_dir

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", nargs="*", default=list(TARGETS))
    ap.add_argument("--out", type=Path, default=OUT, help=f"output directory (default {OUT})")
    ap.add_argument("--mbar-opes", action="store_true",
                    help="epoch MBAR for OPES cells whose bias moved after burn-in (the paper's estimator)")
    ap.add_argument("--log-dirs", nargs="*", type=Path, default=None,
                    help="Slurm log directories for the round times (default: the repository's logs/slurm)")
    from scripts.progress_report.mbar_weights import add_estimator_args, estimator_kwargs
    from tps_cofolding.evaluation.tps.epoch_mbar import ReplayMismatchError

    add_estimator_args(ap)
    args = ap.parse_args()
    if args.log_dirs:
        cb.LOG_DIRS[:] = args.log_dirs
    est_kw = estimator_kwargs(args)
    out = args.out
    S = json.loads(SEL.read_text())
    out.mkdir(parents=True, exist_ok=True)
    index = cb._log_index()
    cb.FACTORS.update(cb.gpu_factors(index))
    summary = {}
    for t in args.targets:
        T = S[t]
        nb = int(T["nb"])
        rows, secs = {}, {}
        for m in METHODS:
            cell = CELL_OVERRIDE.get((t, m)) or cell_dir(t, m, T.get("archived") or [])
            kw = cb.paper_estimator(t, m, cell, est_kw, args.mbar_opes)
            try:
                d = cb.load_rows(t, m, cell, **kw)
            except ReplayMismatchError as e:
                print(f"{t:12s} {m:18s} epoch replay failed ({e}); SNIS with the bias before each draw", flush=True)
                d = cb.load_rows(t, m, cell, **est_kw)
                if d is not None:
                    d["replay_failed"] = str(e)
            if d is None:
                continue
            _lab, flat = cb.basin_of(d["cv"], d["names"], T)
            d["flat"] = flat
            ix, iy = d["names"].index(T["cv_x"]), d["names"].index(T["cv_y"])
            fx_ = np.floor((d["cv"][:, ix] - T["x"][0]) / (T["x"][1] - T["x"][0]) * NF).astype(int)
            fy_ = np.floor((d["cv"][:, iy] - T["y"][0]) / (T["y"][1] - T["y"][0]) * NF).astype(int)
            inside = (fx_ >= 0) & (fx_ < NF) & (fy_ >= 0) & (fy_ < NF) & np.isfinite(d["cv"][:, ix]) & np.isfinite(d["cv"][:, iy])
            d["fine"] = np.where(inside, fx_ * NF + fy_, -1)
            rows[m] = d
            times = cb.round_seconds(index, cell, None, cb.FACTORS)
            if not times and (t, m) in CELL_OVERRIDE:
                times = cb.round_seconds(index, cell_dir(t, m, T.get("archived") or []), None, cb.FACTORS)
            if not times and t in TIME_PROXY:
                times = cb.round_seconds(index, cell_dir(TIME_PROXY[t], m, S[TIME_PROXY[t]].get("archived") or []), None, cb.FACTORS)
            secs[m] = times
        if "iid" not in rows:
            continue
        # the support: every bin any sample of any cell reached
        support = np.zeros(nb * nb, dtype=bool)
        for d in rows.values():
            f = d["flat"]
            support[f[f >= 0]] = True
        n_support = int(support.sum())
        # absolute supports: the pooled free energy of the target, bins at or below each threshold
        pooled = np.zeros(nb * nb)
        for d in rows.values():
            keep_all = cb.burnin_mask(d["step"], d["ridx"], int(d["step"].max()), d["burnin"]) & np.isfinite(d["raw"])
            if keep_all.sum() < 50:
                continue
            w = np.exp(d["raw"][keep_all] - d["raw"][keep_all].max())
            fk = d["flat"][keep_all]
            h = np.bincount(fk[fk >= 0], weights=w[fk >= 0], minlength=nb * nb)
            if h.sum() <= 0:
                continue
            ess = w.sum() ** 2 / (w ** 2).sum()
            pooled += ess * h / h.sum()
        with np.errstate(divide="ignore"):
            F_pool = -np.log(pooled / pooled.max()) if pooled.max() > 0 else np.full(nb * nb, np.inf)
        supports = {T: (pooled > 0) & (F_pool <= T) for T in THRESHOLDS}
        n_support_T = {str(T): int(s.sum()) for T, s in supports.items()}
        # i.i.d. split by walker parity: even = reference, odd = the i.i.d. curve
        iid = rows["iid"]
        dump = json.loads(Path(iid["dump"]).read_text())
        walker = np.array([int(r.get("walker_idx", 0)) for r in dump["samples"]])
        if len(walker) != len(iid["step"]) or not np.array_equal(np.array([r["mc_step"] for r in dump["samples"]]), iid["step"]):
            raise RuntimeError(f"{t}: i.i.d. dump order does not match the loaded rows")
        even = walker % 2 == 0
        ref_keep = cb.burnin_mask(iid["step"][even], iid["ridx"][even], int(iid["step"].max()), iid["burnin"])
        fr = iid["flat"][even][ref_keep]
        p_ref = smooth(np.bincount(fr[fr >= 0], minlength=nb * nb).astype(float).reshape(nb, nb))
        gr = iid["fine"][even][ref_keep]
        counts_fine = smooth(np.bincount(gr[gr >= 0], minlength=NF * NF).astype(float).reshape(NF, NF), SIG_F, norm=False)
        omega = counts_fine >= MIN_REF  # bins the reference resolves (smoothed counts)
        with np.errstate(divide="ignore"):
            f_ref = -np.log(counts_fine / counts_fine.sum())
        # cost of one i.i.d. round (all walkers), A100-equivalent hours
        it = secs["iid"]
        u = float(np.median(list(it.values()))) / 3600.0 if it else float("nan")
        doc = {"target": t, "n_support": n_support, "n_support_T": n_support_T, "n_resolved": int(omega.sum()),
               "iid_round_gpu_h": u, "cells": {}, **est_kw, "mbar_opes": bool(args.mbar_opes)}
        for m, d in rows.items():
            sel = np.ones(len(d["step"]), dtype=bool) if m != "iid" else ~even
            step, ridx, raw, flat, fine = d["step"][sel], d["ridx"][sel], d["raw"][sel], d["flat"][sel], d["fine"][sel]
            usable = (d["valid"] if "reweight_at" in d else np.isfinite(d["raw"]))[sel]
            r_max = int(step.max())
            rounds = np.unique(np.geomspace(3, r_max, N_POINTS).astype(int))
            first = np.full(nb * nb, np.iinfo(np.int64).max)
            ok = flat >= 0
            np.minimum.at(first, flat[ok], step[ok])
            gh, _med = cb.gpu_hours(secs.get(m) or {}, rounds) if secs.get(m) else (np.full(len(rounds), np.nan), np.nan)
            if m == "iid":
                gh = gh / 2.0  # half the walkers
            cov, js, err = [], [], []
            cov_T = {str(T): [] for T in THRESHOLDS}
            for r in rounds:
                cov.append(float((first[support] <= r).mean()))
                for thr, s in supports.items():
                    cov_T[str(thr)].append(float((first[s] <= r).mean()) if s.any() else None)
                keep = cb.burnin_mask(step, ridx, int(r), d["burnin"]) & usable
                if keep.sum() < 50:
                    js.append(None)
                    err.append(None)
                    continue
                if "reweight_at" in d:  # non-default estimator: the weights of this selection (MBAR re-solved)
                    full = np.zeros(len(d["step"]), dtype=bool)
                    full[np.flatnonzero(sel)[keep]] = True
                    lw = d["reweight_at"](full)
                    w = np.exp(lw - lw.max())
                else:
                    w = np.exp(raw[keep] - raw[keep].max())
                fk = flat[keep]
                h = np.bincount(fk[fk >= 0], weights=w[fk >= 0], minlength=nb * nb).reshape(nb, nb)
                js.append(js_bits(smooth(h), p_ref))
                gk = fine[keep]
                hf = np.bincount(gk[gk >= 0], weights=w[gk >= 0], minlength=NF * NF).reshape(NF, NF)
                with np.errstate(divide="ignore"):
                    fx = -np.log(smooth(hf, SIG_F))
                seen = omega & np.isfinite(fx)
                dev = (fx - f_ref)[seen]
                dev = dev - dev.mean() if dev.size else dev
                e2 = np.concatenate([np.minimum(dev ** 2, MISS_KBT ** 2), np.full(int((omega & ~seen).sum()), MISS_KBT ** 2)])
                err.append(float(np.sqrt(e2.mean())) if e2.size else None)
            x = (gh / u).tolist() if math.isfinite(u) else [None] * len(rounds)
            doc["cells"][m] = {"rounds": rounds.tolist(), "gpu_h": gh.tolist(), "x": x, "coverage": cov, "coverage_T": cov_T,
                               "js": js, "err": err,
                               "cell": str(CELL_OVERRIDE.get((t, m)) or cell_dir(t, m, T.get("archived") or [])),
                               "time_proxy": t in TIME_PROXY, "dump": str(d["dump"]),
                               "estimator_used": d.get("estimator_used", "snis"),
                               "replay_failed": d.get("replay_failed")}
            print(f"{t:12s} {m:18s} R {r_max:6d} x_end {x[-1] if x[-1] is not None else float('nan'):8.0f} "
                  f"coverage {cov[-1]:.2f} JS {js[-1] if js[-1] is not None else float('nan'):.4f} "
                  f"err {err[-1] if err[-1] is not None else float('nan'):.2f} kBT (resolved bins {int(omega.sum())})", flush=True)
        (out / f"{t}.json").write_text(json.dumps(doc))
        summary[t] = {m: {"x_end": c["x"][-1], "coverage_end": c["coverage"][-1], "js_end": c["js"][-1], "err_end": c["err"][-1]}
                      for m, c in doc["cells"].items()}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
