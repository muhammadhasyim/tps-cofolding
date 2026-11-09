#!/usr/bin/env python
"""Appendix figure on the kinetics of coverage under a flattening bias (Results, "Exploration vs. exploitation").

(A) The filled height L = nu^{-1}(C) of the independent, OPES MetaD and OPES Explore cells on the four targets with
broad maps against rounds: nu(f) is the fraction of the support (pooled -ln p within 25 of its minimum) below the
height f, and C the coverage after each round, from the first-visit round of every bin
(``outputs/analysis/frontier_absolute/cache``). Dashed, the height-diffusion law (4 D_u r / pi)^{1/2} with
D_u = 0.3; dotted, the Gaussian model of the shooting move (kinetic_coverage_sim.py, no fitted parameter).
(B) The coverage exponent over rounds 10-70 when the same samples are counted along one biased CV, both biased CVs,
and both plus a tracked CV the bias does not act on (kinetic_coverage_counts.py, cells of 0.5 i.i.d. standard
deviations per axis), against d_s / 4.

    PYTHONPATH=. pixi run python scripts/paper/kinetic_coverage_figure.py [--paper-figures DIR]
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs/analysis/scaling_laws/kinetic_20261109"
BROAD = ("mek1", "1a9u", "kinase", "cryptic")
MC = {"iid": "#2e9e5b", "opes_metad": "#5b2a86", "opes_explore": "#2c6e9b"}
MN = {"iid": "i.i.d.", "opes_metad": "OPES MetaD", "opes_explore": "OPES Explore"}
D_U = 0.30
H = "h=0.5"


def filled_heights() -> dict:
    from scripts.progress_report import frontier_absolute as fa

    rr = np.geomspace(3, 6000, 60)
    res: dict = {"rounds": rr.tolist(), "cells": {}}
    for t in BROAD:
        G = fa.load_gathered(t); C = G["cells"]
        pooled = fa.pool({m: c["raw"] for m, c in C.items()}, {m: c["bin_ess"] for m, c in C.items()})
        with np.errstate(divide="ignore"):
            F = -np.log(pooled / pooled.max())
        sup = (pooled > 0) & (F <= 25)
        Fs = np.sort(F[sup]); n = Fs.size
        for m in MC:
            first = np.asarray(C[m]["first"])[sup]
            cov = np.array([((first > 0) & (first <= r)).sum() / n for r in rr])
            res["cells"][f"{t}:{m}"] = [float(Fs[max(0, min(n - 1, int(round(c * n)) - 1))]) for c in cov]
    return res


def exponents() -> dict:
    d = json.loads((OUT / "count_dimensions.json").read_text())
    rows: dict = {"OPES": {"1b": [], "2b": [], "2b1u": []}, "iid": {"1b": [], "2b": [], "2b1u": []}}
    seen: set = set()
    for case, c in d["cases"].items():  # the first tracked CV of each target
        t = case.split(":")[0]
        if t in seen:
            continue
        seen.add(t)
        for m, r in c["cells"].items():
            e = lambda k: r[H][k]["exp"][0]
            g = rows["iid" if m == "iid" else "OPES"]
            g["1b"].append(0.5 * (e("b1") + e("b2"))); g["2b"].append(e("b1+b2")); g["2b1u"].append(e("b1+b2+u"))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paper-figures", type=Path, default=None, help="also copy the PDF into the paper's figures folder")
    a = ap.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from scripts.paper import case_figure_draw as C

    for f_ in sorted(Path.home().joinpath(".local/share/fonts/cmu").glob("cmun*.otf")):
        font_manager.fontManager.addfont(str(f_))
    plt.rcParams.update({"font.family": "serif", "font.serif": ["CMU Serif"], "mathtext.fontset": "cm", "font.size": 7})
    sim = json.loads((OUT / "sim.json").read_text())
    rs = np.array(sim["edm_d2"]["rounds"], float); Ls = 25 * np.array(sim["edm_d2"]["coverage"])
    H_ = filled_heights(); rr = np.array(H_["rounds"])
    E = exponents()
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.28))
    ax = axs[0]
    seen: set = set()
    for key, L in H_["cells"].items():
        m = key.split(":")[1]
        ax.loglog(rr, L, color=MC[m], lw=0.9, alpha=0.85, label=None if m in seen else MN[m]); seen.add(m)
    ax.loglog(rr, np.sqrt(4 * D_U * rr / np.pi), color="0.1", lw=1.5, ls=(0, (4, 2)), label=r"$(4D_ur/\pi)^{1/2}$, $D_u=0.3$")
    ax.loglog(rs[rs >= 3], Ls[rs >= 3], color="0.45", lw=1.5, ls=(0, (1, 1.5)), label="Gaussian model, no fit")
    ax.set_xlim(3, 6000); ax.set_ylim(0.8, 40)
    ax.set_xlabel("rounds", fontsize=6.5); ax.set_ylabel(r"filled height $L=\nu^{-1}(C)$", fontsize=6.5)
    ax.legend(fontsize=6, frameon=False, loc="upper left", handlelength=2.2)
    ax = axs[1]
    xs = {"1b": 0, "2b": 1, "2b1u": 2}
    for g, col, dx, lab in (("iid", MC["iid"], -0.13, "i.i.d."), ("OPES", MC["opes_explore"], 0.13, "OPES")):
        for k, x0 in xs.items():
            v = np.array(E[g][k])
            ax.plot(np.full(v.size, x0 + dx) + np.linspace(-0.05, 0.05, v.size), v, "o", ms=2.6, color=col, alpha=0.55, mew=0)
            ax.plot([x0 + dx - 0.1, x0 + dx + 0.1], [np.median(v)] * 2, color=col, lw=1.8, label=lab if k == "1b" else None)
    for ds in (1, 2):
        ax.plot([xs["1b" if ds == 1 else "2b"] - 0.35, xs["1b" if ds == 1 else "2b"] + 0.35], [ds / 4] * 2, color="0.1", lw=1.0, ls=(0, (4, 2)))
        ax.text(xs["1b" if ds == 1 else "2b"] - 0.37, ds / 4, rf"$d_s/4$", fontsize=6, ha="right", va="center", color="0.1")
    ax.set_xticks(list(xs.values()))
    ax.set_xticklabels(["one biased CV", "two biased CVs", "two biased and\none unbiased CV"], fontsize=6.3)
    ax.set_xlim(-0.75, 2.5); ax.set_ylim(0, 0.72)
    ax.set_ylabel("coverage exponent, rounds 10–70", fontsize=6.5)
    ax.legend(fontsize=6, frameon=False, loc="upper left")
    for a_, l in zip(axs, "AB"):
        a_.text(-0.13, 1.03, l, transform=a_.transAxes, va="bottom", fontproperties=C.bold(9))
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
        a_.tick_params(labelsize=6, length=2)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.93, bottom=0.17)
    fig.savefig(OUT / "fig_height_diffusion.pdf"); fig.savefig(OUT / "fig_height_diffusion.png", dpi=220)
    summary = {"D_u": D_U, "L_law_at_100": float(np.sqrt(4 * D_U * 100 / np.pi)),
               "L_measured_at_100_opes_median": float(np.median([np.interp(np.log(100), np.log(rr), L) for k, L in H_["cells"].items() if "iid" not in k])),
               "L_model_at_100": float(np.interp(np.log(100), np.log(rs), Ls)),
               "exponent_medians": {g: {k: float(np.median(v)) for k, v in d.items()} for g, d in E.items()},
               "n_cells": {g: len(d["2b"]) for g, d in E.items()}}
    (OUT / "kinetic_coverage_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    if a.paper_figures is not None:
        shutil.copyfile(OUT / "fig_height_diffusion.pdf", a.paper_figures / "fig_height_diffusion.pdf")


if __name__ == "__main__":
    main()
