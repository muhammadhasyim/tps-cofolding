#!/usr/bin/env python
"""The two parts of the local coverage exponent of a biased cell (Results, "Exploration vs. exploitation").

Writing the measured coverage as C(x) = rho(x) C_ceil(N), with C_ceil(N) = E_b[1 - exp(-N q_b)] the stationary
coverage law of the cell's converged bias (biased_coverage_law.py; q_b the biased density of support bin b on the
pooled landscape, N = walkers x rounds the draws of the exploring replica) and rho the share of that ceiling the
walkers have reached, the local exponent splits into

    d ln C / d ln x = d ln C_ceil / d ln N + d ln rho / d ln x,

a stationary part that depends only on N through u = N/|S| and is computed with no free parameter, and a catch-up
part that measures how fast the walkers close in on the ceiling and is read off from the data. The script tabulates
both parts point by point on every biased cell (central differences of ln C on the geometric round grid of the
frontier curves), the flat-density approximation u/(e^u - 1) of the stationary part, the effective number of
stationary draws N_eff with C_ceil(N_eff) = C(x), and the least-squares chords over x >= 30 that the Results quote
as "the exponent". It draws the two OPES cells of the four targets with broad maps: coverage against the ceiling
(top) and the measured exponent against its two parts (bottom). Writes
``outputs/analysis/scaling_laws/exponent_parts.json`` and ``fig_exponent_parts.{pdf,png}``.

    PYTHONPATH=src:. python -m scripts.paper.exponent_parts
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.paper.biased_coverage_law import (BARRIER_KJ, COMPOSITE_BASE_WALKERS, FA, GAMMA, IID_WALKERS, KBT_KJ,
                                               METHODS, TARGETS, THRESHOLD, arr, biased_density)

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs/analysis/scaling_laws"
BROAD = ("mek1", "1a9u", "kinase", "cryptic")
TN = {"mek1": "MAP2K1–FZC", "1a9u": "p38α–SB203580", "kinase": "Src kinase", "cryptic": "EF-Tu"}
MN = {"opes_metad": "OPES MetaD", "opes_explore": "OPES Explore", "composite_metad": "Composite MetaD",
      "composite_explore": "Composite Explore"}
MC = {"opes_metad": "#5b2a86", "opes_explore": "#2c6e9b", "composite_metad": "#b8860b", "composite_explore": "#c0392b"}
X_FIT = 30.0
X_MARKS = (3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)


def local_slope(lx: np.ndarray, ly: np.ndarray) -> np.ndarray:
    """Central-difference slope d ly / d lx on an irregular grid, one-sided at the ends; NaN where ly is."""
    s = np.full_like(ly, np.nan)
    n = len(lx)
    for i in range(n):
        a, b = (0, 1) if i == 0 else ((i - 1, i) if i == n - 1 else (i - 1, i + 1))
        s[i] = (ly[b] - ly[a]) / (lx[b] - lx[a])
    return s


def chord(lx: np.ndarray, ly: np.ndarray, mask: np.ndarray) -> float:
    mask = mask & np.isfinite(ly)
    if mask.sum() < 3:
        return float("nan")
    A = np.vstack([lx[mask], np.ones(int(mask.sum()))]).T
    return float(np.linalg.lstsq(A, ly[mask], rcond=None)[0][0])


def ceiling(N: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Stationary coverage E_b[1 - e^{-N q_b}] and its exact exponent E_b[N q e^{-N q}] / E_b[1 - e^{-N q}]."""
    C = np.array([np.mean(1.0 - np.exp(-n * q)) for n in N])
    eps = np.array([np.mean(n * q * np.exp(-n * q)) for n in N]) / C
    return C, eps


def effective_draws(cov: np.ndarray, q: np.ndarray) -> np.ndarray:
    """N_eff with C_ceil(N_eff) = C, by bisection in ln N; NaN where C is above the ceiling's reach."""
    out = np.full_like(cov, np.nan)
    for i, cv in enumerate(cov):
        if not cv > 0:
            continue
        f = lambda ln: float(np.mean(1.0 - np.exp(-np.exp(ln) * q))) - cv  # noqa: E731
        lo, hi = -5.0, 25.0
        if f(hi) < 0:
            continue
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
        out[i] = np.exp(0.5 * (lo + hi))
    return out


def at(xq: float, x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(y) & (x > 0)
    return float(np.interp(np.log(xq), np.log(x[ok]), y[ok])) if ok.sum() > 1 else float("nan")


def analyse() -> dict:
    from scripts.progress_report import frontier_absolute as fa

    res: dict = {"x_fit": X_FIT, "cells": {}}
    for t in TARGETS:
        d = json.loads((FA / f"{t}.json").read_text())
        G = fa.load_gathered(t)
        C = G["cells"]
        be = {m: c["bin_ess"] for m, c in C.items()}
        pooled = fa.pool({m: c["raw"] for m, c in C.items()}, be)
        with np.errstate(divide="ignore"):
            Fp = -np.log(pooled / pooled.max())
        S = (pooled > 0) & (Fp <= THRESHOLD)
        F = Fp[S]
        nS = int(S.sum())
        res["cells"][t] = {"n_support": nS}
        for m in METHODS:
            c = d["cells"].get(m)
            if not c:
                continue
            rounds, x, cov = np.array(c["rounds"], float), arr(c["x"]), arr(c["coverage"])
            w = COMPOSITE_BASE_WALKERS if m.startswith("composite") else IID_WALKERS[t]
            bde = BARRIER_KJ[(t, m)] / KBT_KJ
            q = biased_density(F, GAMMA, bde)
            N = w * rounds
            u = N / nS
            ceil, eps_ceil = ceiling(N, q)
            with np.errstate(over="ignore"):
                eps_flat = u / np.expm1(u)
            lx = np.log(x)
            lc = np.log(np.where(cov > 0, cov, np.nan))
            rho = cov / ceil
            lrho = np.log(np.where(rho > 0, rho, np.nan))
            neff = effective_draws(cov, q)
            eps_meas, eps_rho = local_slope(lx, lc), local_slope(lx, lrho)
            fit = (x >= X_FIT) & np.isfinite(lc)
            res["cells"][t][m] = {
                "walkers": w, "beta_dE": bde, "x_per_round": float(x[-1] / rounds[-1]),
                "rounds": rounds.tolist(), "x": x.tolist(), "N": N.tolist(), "u": u.tolist(),
                "measured": cov.tolist(), "ceiling": ceil.tolist(), "rho": rho.tolist(),
                "eps_measured": eps_meas.tolist(), "eps_ceiling": eps_ceil.tolist(), "eps_flat": eps_flat.tolist(),
                "eps_catchup": eps_rho.tolist(), "N_eff": neff.tolist(), "eta": (neff / N).tolist(),
                "chord": {"measured": chord(lx, lc, fit), "ceiling": chord(lx, np.log(ceil), fit),
                          "catchup": chord(lx, lrho, fit), "n": int(fit.sum())},
                "at": {f"{xq:g}": {k: at(xq, x, v) for k, v in (("measured", eps_meas), ("ceiling", eps_ceil),
                                                                    ("flat", eps_flat), ("catchup", eps_rho),
                                                                    ("rho", rho), ("u", u))} for xq in X_MARKS},
            }
    # medians over the four targets with broad maps, per method, of the parts at fixed compute and of the chords
    res["broad_medians"] = {}
    for m in METHODS[1:] if METHODS[0] == "iid" else METHODS:
        rows = [res["cells"][t][m] for t in BROAD if m in res["cells"][t]]
        if not rows:
            continue
        med = {"n": len(rows), "chord": {k: float(np.median([r["chord"][k] for r in rows]))
                                         for k in ("measured", "ceiling", "catchup")}, "at": {}}
        for xq in X_MARKS:
            key = f"{xq:g}"
            med["at"][key] = {k: {"median": float(np.median([r["at"][key][k] for r in rows])),
                                  "min": float(np.min([r["at"][key][k] for r in rows])),
                                  "max": float(np.max([r["at"][key][k] for r in rows]))}
                              for k in ("measured", "ceiling", "flat", "catchup", "rho", "u")}
        res["broad_medians"][m] = med
    return res


def spread(t: str) -> dict:
    """The spread of the walker cloud of every cell of ``t`` at the snapshot rounds of the frontier cache: the farthest
    occupied support bin from the pooled minimum, R_max (bins), with R_0 its value at the first snapshot."""
    from scripts.progress_report import frontier_absolute as fa

    G = fa.load_gathered(t)
    C = G["cells"]
    be = {m: c["bin_ess"] for m, c in C.items()}
    pooled = fa.pool({m: c["raw"] for m, c in C.items()}, be)
    nb = int(np.sqrt(pooled.size))
    P = pooled.reshape(nb, nb)
    with np.errstate(divide="ignore"):
        F = -np.log(P / P.max())
    S = (P > 0) & (F <= THRESHOLD)
    i0, j0 = np.unravel_index(np.argmin(np.where(S, F, np.inf)), F.shape)
    ii, jj = np.indices(F.shape)
    R = np.hypot(ii - i0, jj - j0)
    out = {}
    for m, c in C.items():
        H = np.asarray(c["H"])
        rounds = np.asarray(c["rounds"], float)
        rmax = np.array([R[(H[k].reshape(nb, nb) > 0) & S].max() if ((H[k].reshape(nb, nb) > 0) & S).any() else np.nan
                         for k in range(len(rounds))])
        out[m] = {"rounds": rounds.tolist(), "R_max": rmax.tolist(), "R_0": float(rmax[0])}
    return out


def draw(res: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.lines as ml
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for f_ in sorted(Path.home().joinpath(".local/share/fonts/cmu").glob("cmun*.otf")):
        font_manager.fontManager.addfont(str(f_))
    plt.rcParams.update({"font.family": "serif", "font.serif": ["CMU Serif"], "mathtext.fontset": "cm", "font.size": 7})
    fig, axs = plt.subplots(2, 4, figsize=(7.2, 4.0), sharex="col")
    res["spread"] = {}
    for j, t in enumerate(BROAD):
        top, bot = axs[0, j], axs[1, j]
        sp = spread(t)
        res["spread"][t] = sp
        for m in ("opes_metad", "opes_explore"):
            r = res["cells"][t].get(m)
            if not r:
                continue
            x = np.array(r["x"])
            top.plot(x, r["measured"], "o-", color=MC[m], ms=1.8, lw=0.9)
            top.plot(x, r["ceiling"], "--", color=MC[m], lw=0.8, alpha=0.85)
            rr, rm = np.array(sp[m]["rounds"]), np.array(sp[m]["R_max"])
            d2 = rm ** 2 - sp[m]["R_0"] ** 2
            ok = d2 > 0
            bot.plot(rr[ok] * r["x_per_round"], d2[ok], "o-", color=MC[m], ms=1.8, lw=0.9)
        rr, rm = np.array(sp["iid"]["rounds"]), np.array(sp["iid"]["R_max"])
        d2 = rm ** 2 - sp["iid"]["R_0"] ** 2
        ok = d2 > 0
        bot.plot(rr[ok], d2[ok], "o-", color="#3f8f6b", ms=1.8, lw=0.9)
        # guides: the barrier exponent on the coverage, diffusive growth on the spread
        xg = np.array([3.0, 300.0])
        top.plot(xg, 0.06 * (xg / 3.0) ** 0.56, color="0.45", lw=0.6, ls=(0, (3, 2)))
        top.text(xg[-1], 0.06 * 100 ** 0.56, r"$x^{0.56}$", fontsize=6, color="0.35", ha="left", va="center")
        bot.plot(xg, 300.0 * (xg / 3.0), color="0.45", lw=0.6, ls=(0, (3, 2)))
        bot.text(xg[-1], 300.0 * 100, r"$\propto r$", fontsize=6, color="0.35", ha="left", va="center")
        top.set_xscale("log")
        top.set_yscale("log")
        top.set_ylim(0.015, 1.3)
        top.set_title(TN[t], fontsize=7.5)
        bot.set_xscale("log")
        bot.set_yscale("log")
        bot.set_ylim(30, 3e4)
        bot.set_xlabel("compute (i.i.d.-round equivalents)", fontsize=6.5)
        for a in (top, bot):
            for xv in (X_FIT, 1000.0):
                a.axvline(xv, color="0.6", lw=0.5, ls=(0, (1, 2)))
            a.tick_params(labelsize=6)
            for sp_ in ("top", "right"):
                a.spines[sp_].set_visible(False)
        if j:
            top.tick_params(labelleft=False)
            bot.tick_params(labelleft=False)
    axs[0, 0].set_ylabel("coverage of the support", fontsize=6.5)
    axs[1, 0].set_ylabel(r"spread of the walkers, $R_{\max}^2-R_0^2$ (bins$^2$)", fontsize=6.5)
    h = [ml.Line2D([], [], color=MC[m], lw=0.9, marker="o", ms=1.8) for m in ("opes_metad", "opes_explore")]
    h.append(ml.Line2D([], [], color="#3f8f6b", lw=0.9, marker="o", ms=1.8))
    lab = [MN["opes_metad"], MN["opes_explore"], "i.i.d. (bottom)"]
    h += [ml.Line2D([], [], color="0.3", lw=0.9, marker="o", ms=1.8), ml.Line2D([], [], color="0.3", lw=0.8, ls="--")]
    lab += ["measured", "stationary ceiling (top)"]
    fig.legend(h, lab, fontsize=6, frameon=False, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0),
               handlelength=2.2, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "fig_exponent_parts.pdf")
    fig.savefig(OUT / "fig_exponent_parts.png", dpi=220)


def report(res: dict) -> None:
    print(f"{'target':12s}{'method':18s}{'|S|':>6s}" + "".join(f"{'x=' + k:>22s}" for k in res['broad_medians']['opes_metad']['at'])
          + "    chord (x>=30): measured = ceiling + catch-up")
    print(" " * 36 + "".join(f"{'meas ceil catch':>22s}" for _ in X_MARKS))
    for t in TARGETS:
        for m in METHODS:
            r = res["cells"][t].get(m)
            if not r or m == "iid":
                continue
            cells = "".join(f"{r['at'][k]['measured']:7.2f}{r['at'][k]['ceiling']:7.2f}{r['at'][k]['catchup']:8.2f}"
                            for k in r["at"])
            ch = r["chord"]
            print(f"{t:12s}{m:18s}{res['cells'][t]['n_support']:6d}{cells}    {ch['measured']:.2f} = {ch['ceiling']:.2f} + {ch['catchup']:.2f}")
    print("medians over MAP2K1-FZC, p38a-SB203580, Src kinase, EF-Tu (min-max in brackets):")
    for m, med in res["broad_medians"].items():
        print(f"  {MN[m]:18s} chord {med['chord']['measured']:.2f} = {med['chord']['ceiling']:.2f} + {med['chord']['catchup']:.2f}")
        for k in ("measured", "ceiling", "catchup", "rho", "u"):
            print(f"    {k:9s}" + "".join(f"  x={xq:>5g}: {v['median']:5.2f} [{v['min']:5.2f},{v['max']:5.2f}]"
                                          for xq, v in ((float(kk), med['at'][kk][k]) for kk in med['at'])))


def main() -> None:
    res = analyse()
    OUT.mkdir(parents=True, exist_ok=True)
    draw(res)
    (OUT / "exponent_parts.json").write_text(json.dumps(res, indent=1))
    report(res)


if __name__ == "__main__":
    main()
