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

Default layout ``page`` (22 Nov 2026): the Supplementary Information is one column of 6.5 in, so A stands beside B on
a canvas of 6.5 in that is included at \\textwidth and prints as drawn, with text at the size of the main-text
figures (ticks 9.6 pt, labels 10.3 pt) and lines of 1.2 pt and more (the user: "make labels as legible as possible
and lines are not super thin"). ``--layout column`` draws the 3.25 in figure with A above B of the two-column
layout, ``--layout wide`` the first figure, side by side on a 7.2 in canvas with small text.

    PYTHONPATH=. pixi run python scripts/paper/kinetic_coverage_figure.py [--layout page|column|wide] [--out DIR] [--paper-figures DIR]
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
#: Text sizes (pt on the canvas) of the two layouts. The wide canvas of 7.2 in is included at 6.75 in, so its text
#: prints 0.94 times smaller (ticks and legends 5.6 pt, axis labels 6.1 pt); the column canvas prints as drawn.
#: ("cat", the size given to the category labels of B, is overridden by the tick size, as it always was.)
FS = {"wide": {"label": 6.5, "legend": 6.0, "tick": 6.0, "cat": 6.3, "note": 6.0, "letter": 9.0},
      "column": {"label": 7.5, "legend": 7.0, "tick": 7.0, "cat": 7.0, "note": 7.0, "letter": 9.0},
      "page": {"label": 10.3, "legend": 10.0, "tick": 9.6, "cat": 9.6, "note": 9.6, "letter": 11.0}}
#: Line widths and marker sizes (pt): curves of the cells, the two reference laws, dots and median bars of B, the
#: d_s/4 marks, and the length of the tick marks.
LW = {"wide": dict(cell=0.9, law=1.5, dot=2.6, bar=1.8, mark=1.0, tick=2.0),
      "column": dict(cell=0.9, law=1.5, dot=2.6, bar=1.8, mark=1.0, tick=2.0),
      "page": dict(cell=1.3, law=2.0, dot=4.2, bar=2.6, mark=1.3, tick=3.0)}
PAGE_W, PAGE_H = 6.5, 3.0  # in, the one-column SI page
COL_W = 3.25  # in, one column of the two-column page (text width 6.75 in, column gap 0.25 in)
#: Inches of the column layout, bottom to top: margin, panel B, gap (ticks and label of A, letter of B), panel A, margin.
LEFT, RIGHT, BOTTOM, TOP, GAP, PANEL_A, PANEL_B = 0.47, 0.05, 0.38, 0.19, 0.52, 1.85, 1.60
COL_H = BOTTOM + PANEL_B + GAP + PANEL_A + TOP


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
    ap.add_argument("--layout", choices=("page", "column", "wide"), default="page",
                    help="page: 6.5 in, A beside B at body-text size (default); column: 3.25 in, A above B; "
                         "wide: the first 7.2 in canvas, A beside B with small text")
    ap.add_argument("--out", type=Path, default=OUT, help="folder of the figure and its summary (inputs are read from %s)" % OUT.name)
    a = ap.parse_args()
    page = a.layout == "page"; wide = a.layout == "wide" or page; fs = FS[a.layout]; lw = LW[a.layout]
    a.out.mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from scripts.paper import case_figure_draw as C

    for f_ in sorted(Path.home().joinpath(".local/share/fonts/cmu").glob("cmun*.otf")):
        font_manager.fontManager.addfont(str(f_))
    plt.rcParams.update({"font.family": "serif", "font.serif": ["CMU Serif"], "mathtext.fontset": "cm", "font.size": 7})
    if page:
        plt.rcParams.update({"axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
                             "xtick.minor.width": 0.6, "ytick.minor.width": 0.6})
    sim = json.loads((OUT / "sim.json").read_text())
    rs = np.array(sim["edm_d2"]["rounds"], float); Ls = 25 * np.array(sim["edm_d2"]["coverage"])
    H_ = filled_heights(); rr = np.array(H_["rounds"])
    E = exponents()
    if page:
        fig, axs = plt.subplots(1, 2, figsize=(PAGE_W, PAGE_H), gridspec_kw=dict(width_ratios=[1.02, 1], wspace=0.40))
    elif wide:
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.28))
    else:
        fig = plt.figure(figsize=(COL_W, COL_H))
        w_ = (COL_W - LEFT - RIGHT) / COL_W
        axs = [fig.add_axes([LEFT / COL_W, (BOTTOM + PANEL_B + GAP) / COL_H, w_, PANEL_A / COL_H]),
               fig.add_axes([LEFT / COL_W, BOTTOM / COL_H, w_, PANEL_B / COL_H])]
    ax = axs[0]
    seen: set = set()
    for key, L in H_["cells"].items():
        m = key.split(":")[1]
        ax.loglog(rr, L, color=MC[m], lw=lw["cell"], alpha=0.85, label=None if m in seen else MN[m]); seen.add(m)
    ax.loglog(rr, np.sqrt(4 * D_U * rr / np.pi), color="0.1", lw=lw["law"], ls=(0, (4, 2)), label=r"$(4D_ur/\pi)^{1/2}$, $D_u=0.3$")
    ax.loglog(rs[rs >= 3], Ls[rs >= 3], color="0.45", lw=lw["law"], ls=(0, (1, 1.5)), label="Gaussian model, no fit")
    ax.set_xlim(3, 6000); ax.set_ylim(0.8, 40)
    ax.set_xlabel("rounds", fontsize=fs["label"]); ax.set_ylabel(r"filled height $L=\nu^{-1}(C)$", fontsize=fs["label"])
    # one column: the five entries no longer fit above the curves, the room is below them on the right
    if page:  # at 10 pt the five entries fit in no free corner: the methods above the curves, the two laws under them
        h_, l_ = ax.get_legend_handles_labels()
        kw = dict(fontsize=fs["legend"], frameon=False, handlelength=2.2, labelspacing=0.22, borderaxespad=0.15, handletextpad=0.5)
        ax.add_artist(ax.legend(h_[:3], l_[:3], loc="upper left", **kw))
        ax.legend(h_[3:], l_[3:], loc="lower right", **kw)
    else:
        ax.legend(fontsize=fs["legend"], frameon=False, loc="upper left" if wide else "lower right", handlelength=2.2)
    ax = axs[1]
    xs = {"1b": 0, "2b": 1, "2b1u": 2}
    for g, col, dx, lab in (("iid", MC["iid"], -0.13, "i.i.d."), ("OPES", MC["opes_explore"], 0.13, "OPES")):
        for k, x0 in xs.items():
            v = np.array(E[g][k])
            ax.plot(np.full(v.size, x0 + dx) + np.linspace(-0.05, 0.05, v.size), v, "o", ms=lw["dot"], color=col, alpha=0.55, mew=0)
            ax.plot([x0 + dx - 0.1, x0 + dx + 0.1], [np.median(v)] * 2, color=col, lw=lw["bar"], label=lab if k == "1b" else None)
    for ds in (1, 2):
        ax.plot([xs["1b" if ds == 1 else "2b"] - 0.35, xs["1b" if ds == 1 else "2b"] + 0.35], [ds / 4] * 2, color="0.1", lw=lw["mark"], ls=(0, (4, 2)))
        if page:  # over the left end of its mark (beside it, the 9.6 pt note would reach the axis)
            ax.text(xs["1b" if ds == 1 else "2b"] - 0.35, ds / 4 + 0.008, rf"$d_s/4$", fontsize=fs["note"], ha="left", va="bottom", color="0.1")
        else:
            ax.text(xs["1b" if ds == 1 else "2b"] - 0.37, ds / 4, rf"$d_s/4$", fontsize=fs["note"], ha="right", va="center", color="0.1")
    ax.set_xticks(list(xs.values()))
    cats = (["one biased", "two biased", "two biased,\none unbiased"] if page  # at 9.6 pt, with "CVs counted" as the axis label
            else ["one biased CV", "two biased CVs", "two biased and\none unbiased CV"])
    ax.set_xticklabels(cats, fontsize=fs["cat"])
    ax.set_xlim(-0.75, 2.62 if page else 2.5); ax.set_ylim(0, 0.72)
    if page:
        ax.set_xlabel("CVs counted", fontsize=fs["label"])
    ax.set_ylabel("coverage exponent,\nrounds 10–70" if page else "coverage exponent, rounds 10–70", fontsize=fs["label"])
    ax.legend(fontsize=fs["legend"], frameon=False, loc="upper left", **(dict(borderaxespad=0.1, labelspacing=0.25) if page else {}))
    for a_, l in zip(axs, "AB"):
        if page:  # over the y label of the panel
            a_.text(-0.21 if l == "A" else -0.27, 1.03, l, transform=a_.transAxes, va="bottom", fontproperties=C.bold(fs["letter"]))
        elif wide:
            a_.text(-0.13, 1.03, l, transform=a_.transAxes, va="bottom", fontproperties=C.bold(fs["letter"]))
        else:  # at the left edge of the column, above the panel
            fig.text(0.03 / COL_W, a_.get_position().y1 + 0.05 / COL_H, l, va="bottom", ha="left", fontproperties=C.bold(fs["letter"]))
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
        a_.tick_params(labelsize=fs["tick"], length=lw["tick"])
        if page:
            a_.tick_params(which="minor", length=1.8)
    if page:
        fig.subplots_adjust(left=0.085, right=0.985, top=0.915, bottom=0.225)
    elif wide:
        fig.subplots_adjust(left=0.07, right=0.99, top=0.93, bottom=0.17)
    fig.savefig(a.out / "fig_height_diffusion.pdf"); fig.savefig(a.out / "fig_height_diffusion.png", dpi=220)
    summary = {"D_u": D_U, "L_law_at_100": float(np.sqrt(4 * D_U * 100 / np.pi)),
               "L_measured_at_100_opes_median": float(np.median([np.interp(np.log(100), np.log(rr), L) for k, L in H_["cells"].items() if "iid" not in k])),
               "L_model_at_100": float(np.interp(np.log(100), np.log(rs), Ls)),
               "exponent_medians": {g: {k: float(np.median(v)) for k, v in d.items()} for g, d in E.items()},
               "n_cells": {g: len(d["2b"]) for g, d in E.items()}}
    (a.out / "kinetic_coverage_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    if a.paper_figures is not None:
        shutil.copyfile(a.out / "fig_height_diffusion.pdf", a.paper_figures / "fig_height_diffusion.pdf")


if __name__ == "__main__":
    main()
