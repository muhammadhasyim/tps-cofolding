#!/usr/bin/env python
"""Exploration against accuracy on absolute axes, both measured on the same support, against a reference that
favours no method.

For each target, on a fine 120 x 120 grid over its basin map (``selection.json``):

``support``      the bins within ``THRESHOLD`` of the minimum of the pooled landscape -ln p, where the pooled density
                 is every cell's reweighted histogram (after burn-in) weighted by its effective sample size, as in the
                 paper's basin maps.
``coverage(x)``  share of the support a cell has visited by compute x (all its samples; i.i.d. uses all its walkers).
``error(x)``     RMS difference of -ln p between the cell at x (reweighted, after burn-in, smoothed by one bin) and the
                 leave-one-out reference over the support bins the reference resolves, after removing the constant;
                 bins the cell has not reached are left out (they count against its coverage, not twice). The
                 reference for a cell is the pooled
                 density of all *other* cells of the target at their last round, so no method, i.i.d. included, is
                 scored against its own samples, and rare states that only biased cells reach are scored too.
``x``            compute in i.i.d.-round equivalents, as in ``convergence_agnostic``.

The frontier is read at ``X0``: per target one point per method (faded), per method a cloud (a kernel density estimate
over its targets, coloured by log density and fading out past the contour that closes around all of them), its
median (diamond), and the Pareto front of the medians (lower error and higher coverage are better).

    python -m scripts.progress_report.frontier_absolute [--targets ...] [--plot-only]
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
OUT = _REPO / "outputs/analysis/frontier_absolute"
TARGETS = ("chignolin", "mek1", "1a9u", "kinase", "cryptic", "p38_gg5", "p38_sb2_gg5", "p38_apo")
TIME_PROXY = {"p38_apo": "p38_gg5"}
CELL_OVERRIDE = {("1a9u", "opes_metad"): _REPO / "outputs/ablation_5x11_af3_nofreeze/1a9u/opes_metad",
                 ("1a9u", "opes_explore"): _REPO / "outputs/ablation_5x11_af3_nofreeze/1a9u/opes_explore"}
THRESHOLD = 25.0
MIN_REF = 20  # effective reference samples a support bin needs to be scored
MIN_CELL = 5  # effective samples of the cell's own a bin needs to be scored for that cell
CAP = 5.0  # cap on one bin's deviation in -ln p, so a few nearly empty bins cannot dominate the RMS
N_POINTS = 14
NF = 120  # fine grid over each target's basin map (the coarse map holds most of the mass in a bin or two)
X0 = 250.0


def smooth(h: np.ndarray, sigma: float = 1.5, norm: bool = True) -> np.ndarray:
    from scipy.ndimage import gaussian_filter

    s = gaussian_filter(h, sigma, mode="constant")
    return s / s.sum() if norm and s.sum() > 0 else s


def pool(dens: dict, weights: dict) -> np.ndarray:
    """Bin-wise inverse-variance pooling: each cell's density estimate weighted by its effective samples in the bin."""
    num = sum(weights[k] * dens[k] for k in dens)
    den = sum(weights[k] for k in dens)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / den, 0.0)


def density(d: dict, keep: np.ndarray, nb: int, lw: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """Smoothed reweighted histogram on the map and its effective sample size; ``lw`` are the log weights of the rows
    in ``keep`` (default: the cell's final weights)."""
    lw = d["raw"][keep] if lw is None else lw
    w = np.exp(lw - lw.max())
    f = d["flat"][keep]
    h = np.bincount(f[f >= 0], weights=w[f >= 0], minlength=nb * nb).reshape(nb, nb)
    return smooth(h).ravel(), float(w.sum() ** 2 / (w ** 2).sum())


def score_target(t: str, S: dict, index) -> dict | None:
    from scripts.progress_report import convergence_basins as cb
    from scripts.progress_report.basin_fes_by_method import cell_dir

    T = S[t]
    nb = NF
    rows, secs = {}, {}
    for m in METHODS:
        cell = CELL_OVERRIDE.get((t, m)) or cell_dir(t, m, T.get("archived") or [])
        d = cb.load_rows(t, m, cell)
        if d is None:
            continue
        ix, iy = d["names"].index(T["cv_x"]), d["names"].index(T["cv_y"])
        fx_ = np.floor((d["cv"][:, ix] - T["x"][0]) / (T["x"][1] - T["x"][0]) * NF).astype(int)
        fy_ = np.floor((d["cv"][:, iy] - T["y"][0]) / (T["y"][1] - T["y"][0]) * NF).astype(int)
        inside = (fx_ >= 0) & (fx_ < NF) & (fy_ >= 0) & (fy_ < NF) & np.isfinite(d["cv"][:, ix]) & np.isfinite(d["cv"][:, iy])
        d["flat"] = np.where(inside, fx_ * NF + fy_, -1)  # the fine grid over the basin map
        rows[m] = d
        times = cb.round_seconds(index, cell, None, cb.FACTORS)
        if not times and (t, m) in CELL_OVERRIDE:
            times = cb.round_seconds(index, cell_dir(t, m, T.get("archived") or []), None, cb.FACTORS)
        if not times and t in TIME_PROXY:
            times = cb.round_seconds(index, cell_dir(TIME_PROXY[t], m, S[TIME_PROXY[t]].get("archived") or []), None,
                                     cb.FACTORS)
        secs[m] = times
    if "iid" not in rows:
        return None
    final, ess, raw_pool, bin_ess = {}, {}, {}, {}
    for m, d in rows.items():
        keep = cb.burnin_mask(d["step"], d["ridx"], int(d["step"].max()), d["burnin"]) & np.isfinite(d["raw"])
        if keep.sum() >= 50:
            final[m], ess[m] = density(d, keep, nb)
            w = np.exp(d["raw"][keep] - d["raw"][keep].max())
            f = d["flat"][keep]
            h = np.bincount(f[f >= 0], weights=w[f >= 0], minlength=nb * nb)
            h2 = np.bincount(f[f >= 0], weights=w[f >= 0] ** 2, minlength=nb * nb)
            raw_pool[m] = h / h.sum()
            with np.errstate(divide="ignore", invalid="ignore"):
                bin_ess[m] = np.where(h2 > 0, h ** 2 / h2, 0.0)  # effective samples inside each bin
    # the support from the unsmoothed pooled histogram (smoothing would spread it into empty bins); cells are pooled
    # bin by bin, each weighted by its effective samples in that bin, so a region is anchored by the cells that
    # sampled it (a global weight per cell lets i.i.d. sampling swamp the rare bins it barely reached)
    pooled = pool({k: raw_pool[k] for k in raw_pool}, bin_ess)
    with np.errstate(divide="ignore"):
        F_pool = -np.log(pooled / pooled.max())
    support = (pooled > 0) & (F_pool <= THRESHOLD)
    it = secs["iid"]
    u = float(np.median(list(it.values()))) / 3600.0 if it else float("nan")
    doc = {"target": t, "threshold": THRESHOLD, "n_support": int(support.sum()), "iid_round_gpu_h": u, "cells": {}}
    for m, d in rows.items():
        others = [k for k in final if k != m]
        ref = pool({k: final[k] for k in others}, {k: smooth(bin_ess[k].reshape(nb, nb), norm=False).ravel()
                                                    for k in others})
        n_ref = sum(bin_ess[k] for k in others)  # effective reference samples per bin
        ref = ref / ref.sum()
        resolved = support & (ref > 0) & (n_ref >= MIN_REF)
        with np.errstate(divide="ignore"):
            f_ref = -np.log(ref)
        step, ridx, flat = d["step"], d["ridx"], d["flat"]
        r_max = int(step.max())
        rounds = np.unique(np.geomspace(3, r_max, N_POINTS).astype(int))
        first = np.full(nb * nb, np.iinfo(np.int64).max)
        ok = flat >= 0
        np.minimum.at(first, flat[ok], step[ok])
        gh, _ = cb.gpu_hours(secs.get(m) or {}, rounds) if secs.get(m) else (np.full(len(rounds), np.nan), np.nan)
        cov, err = [], []
        for r in rounds:
            cov.append(float((first[support] <= r).mean()))
            # the weights of the samples up to round r, after its own burn-in, re-solved for that selection
            keep = cb.burnin_mask(step, ridx, int(r), d["burnin"]) & d["valid"]
            if keep.sum() < 50:
                err.append(None)
                continue
            lw = np.asarray(d["reweight_at"](keep), dtype=float)
            h, _e = density(d, keep, nb, lw=lw)
            w = np.exp(lw - lw.max())
            f = flat[keep]
            c1 = np.bincount(f[f >= 0], weights=w[f >= 0], minlength=nb * nb)
            c2 = np.bincount(f[f >= 0], weights=w[f >= 0] ** 2, minlength=nb * nb)
            with np.errstate(divide="ignore", invalid="ignore"):
                fx = -np.log(h)
                own = np.where(c2 > 0, c1 ** 2 / c2, 0.0) >= MIN_CELL  # bins the cell has itself sampled
            seen = resolved & np.isfinite(fx) & own
            dev = (fx - f_ref)[seen]
            dev = dev - dev.mean() if dev.size else dev
            err.append(float(np.sqrt(np.mean(np.minimum(dev ** 2, CAP ** 2)))) if dev.size >= 3 else None)
        x = (gh / u).tolist() if math.isfinite(u) else [None] * len(rounds)
        doc["cells"][m] = {"rounds": rounds.tolist(), "x": x, "coverage": cov, "error": err,
                           "reference": others, "n_resolved": int(resolved.sum())}
        print(f"{t:12s} {m:18s} x_end {x[-1] if x[-1] is not None else float('nan'):8.0f} coverage {cov[-1]:.2f} "
              f"error {err[-1] if err[-1] is not None else float('nan'):.2f} (support {int(support.sum())}, "
              f"resolved {int(resolved.sum())})", flush=True)
    return doc


def at(cell: dict, key: str, x0: float) -> float | None:
    x = np.array([np.nan if v is None else v for v in cell["x"]], dtype=float)
    y = np.array([np.nan if v is None else v for v in cell[key]], dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 2 or x0 < x[ok].min() or x0 > x[ok].max():
        return None
    return float(np.interp(x0, x[ok], y[ok]))


def plot(docs: dict, x0: float = X0) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from scipy.stats import gaussian_kde

    from scripts.progress_report.paper_figures import MCOL, MNAME

    for f_ in sorted(Path.home().joinpath(".local/share/fonts/cmu").glob("cmun*.otf")):
        font_manager.fontManager.addfont(str(f_))
    plt.rcParams.update({"font.family": "serif", "font.serif": ["CMU Serif"], "mathtext.fontset": "cm",
                         "axes.formatter.use_mathtext": True, "font.size": 7})
    pts, med = {}, {}
    for m in MNAME:
        rows = []
        for t, d in docs.items():
            c = d["cells"].get(m)
            if c is None:
                continue
            cv, er = at(c, "coverage", x0), at(c, "error", x0)
            if cv is not None and er is not None and er > 0:
                rows.append((cv, np.log10(er)))
        if rows:
            pts[m] = np.array(rows)
            med[m] = (float(np.median(pts[m][:, 0])), float(np.median(pts[m][:, 1])))
    # better: more coverage and less error; the front is the medians no other median beats on both
    front = sorted((p for m, p in med.items() if not any(q[0] >= p[0] and q[1] <= p[1] and q != p
                                                        for k, q in med.items() if k != m)), key=lambda p: p[0])
    X0_, X1_ = 0.0, 1.05
    allY = np.vstack(list(pts.values()))[:, 1]
    Y0_, Y1_ = float(allY.min() - 0.35), float(allY.max() + 0.35)
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    xg, yg = np.meshgrid(np.linspace(X0_, X1_, 360), np.linspace(Y0_, Y1_, 360))
    for m, P in pts.items():
        col = MCOL[m]
        rgb = np.array(matplotlib.colors.to_rgb(col))
        if len(P) >= 3:
            kde = gaussian_kde(P.T, bw_method=0.9)
            lz = np.log(np.maximum(kde(np.vstack([xg.ravel(), yg.ravel()])).reshape(xg.shape), 1e-300))
            lout, lmax = float(np.log(kde(P.T).min())), float(lz.max())
            u = np.clip((lz - lout) / (lmax - lout), 0.0, 1.0)
            fade = np.clip((lz - (lout - 0.5 * (lmax - lout))) / (1.5 * (lmax - lout)), 0.0, 1.0)
            rgba = np.zeros(lz.shape + (4,))
            rgba[..., :3] = (1 - (0.35 + 0.65 * u))[..., None] + (0.35 + 0.65 * u)[..., None] * rgb
            rgba[..., 3] = 0.8 * fade ** 1.2
            ax.imshow(rgba, extent=(X0_, X1_, Y0_, Y1_), origin="lower", aspect="auto", interpolation="bilinear",
                      zorder=1)
            levs = np.linspace(lout, lmax, 7)[:-1]
            tint = [tuple((1 - w) + w * rgb) for w in 0.35 + 0.65 * (levs - lout) / (lmax - lout)]
            ax.contour(xg, yg, lz, levels=levs, colors=tint, linewidths=0.45, linestyles="solid", alpha=0.9, zorder=3)
        ax.scatter(P[:, 0], P[:, 1], s=7, color=col, alpha=0.45, lw=0, zorder=2)
        ax.scatter([med[m][0]], [med[m][1]], s=36, marker="D", color=col, edgecolor="#26332a", lw=0.5, zorder=6)
    # the median front as a rounded trade-off curve without kinks: in coverage and log error scaled to the span of
    # the front, v = u**k from the most accurate median (u = v = 0) to the widest one (u = v = 1), with k fitted to
    # the medians in between (a guide to where the front lies, not an interpolation through every median)
    fxs = np.array([p[0] for p in front])
    fys = np.array([p[1] for p in front])
    if len(front) >= 2:
        u_ = (fxs - fxs[0]) / (fxs[-1] - fxs[0])
        v_ = (fys - fys[0]) / (fys[-1] - fys[0])
        mid = (u_ > 0) & (u_ < 1) & (v_ > 0) & (v_ < 1)
        k = float(np.exp(np.mean(np.log(np.log(v_[mid]) / np.log(u_[mid]))))) if mid.any() else 1.0
        uu = np.linspace(0.0, 1.0, 300)
        ax.plot(fxs[0] + uu * (fxs[-1] - fxs[0]), fys[0] + uu ** k * (fys[-1] - fys[0]), color="#26332a", lw=1.0,
                ls=(0, (3, 1.5)), zorder=4.5)
    ax.set_xlim(X0_, X1_)
    ax.set_ylim(Y1_, Y0_)  # error falls upward, so better is up and to the right
    lo, hi = int(np.floor(Y0_)), int(np.ceil(Y1_))
    ax.set_yticks(list(range(lo, hi + 1)))
    ax.set_yticklabels([f"$10^{{{k}}}$" for k in range(lo, hi + 1)])
    ax.set_yticks([np.log10(k * 10.0 ** d) for d in range(lo - 1, hi + 1) for k in range(2, 10)
                   if Y0_ <= np.log10(k * 10.0 ** d) <= Y1_], minor=True)
    ax.set_ylim(Y1_, Y0_)
    ax.set_xlabel(f"coverage of the support (within {THRESHOLD:.0f} of the minimum of $-\\ln p$)")
    ax.set_ylabel(r"error in $-\ln p$ (lower is better)")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=6, length=2, width=0.4)
    ax.tick_params(which="minor", length=1.2, width=0.3)
    for i, m in enumerate(MNAME):
        ax.text(0.98, 0.97 - 0.065 * i, MNAME[m], transform=ax.transAxes, color=MCOL[m], fontsize=6.2, va="top",
                ha="right")
    ax.text(0.98, 0.6, f"at {x0:.0f} i.i.d.-round equivalents\ndashed: median front", transform=ax.transAxes,
            fontsize=5.6, color="#6b7169", ha="right", va="top", linespacing=1.2)
    fig.tight_layout()
    tag = "" if x0 == X0 else f"_{x0:.0f}"
    fig.savefig(OUT / f"frontier_absolute{tag}.png", dpi=240)
    fig.savefig(OUT / f"frontier_absolute{tag}.pdf")
    plt.close(fig)
    summary = {m: {"coverage": med[m][0], "error": 10 ** med[m][1], "n": int(len(pts[m]))} for m in med}
    res = {"x0": x0, "threshold": THRESHOLD, "medians": summary, "front": [m for m in med if med[m] in front]}
    (OUT / f"frontier_absolute{tag}.json").write_text(json.dumps(res, indent=1))
    print(f"at {x0:.0f}: front {res['front']}")
    for m, v in summary.items():
        print(f"  {m:18s} n={v['n']} coverage {v['coverage']:.3f} error {v['error']:.3f}")
    return res


def main() -> None:
    from scripts.progress_report import convergence_basins as cb

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", nargs="*", default=list(TARGETS))
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--x0", type=float, nargs="+", default=[X0], help="compute(s) at which to read the frontier")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.plot_only:
        S = json.loads(SEL.read_text())
        index = cb._log_index()
        cb.FACTORS.update(cb.gpu_factors(index))
        for t in args.targets:
            doc = score_target(t, S, index)
            if doc is not None:
                (OUT / f"{t}.json").write_text(json.dumps(doc))
    docs = {p.stem: json.loads(p.read_text()) for p in sorted(OUT.glob("*.json")) if p.stem in TARGETS}
    for x0 in args.x0 if docs else []:
        plot(docs, x0)


if __name__ == "__main__":
    main()
