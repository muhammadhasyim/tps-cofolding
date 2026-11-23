#!/usr/bin/env python
"""Supplement figure: the exploration curves on log-log axes against the two coverage laws.

Per target, the measured coverage of every cell against rounds (log-log) with, dashed in the same colour, the
coverage law it should follow: for independent generation the law on the pooled landscape (coverage_law_check.py),
for a biased cell the stationary law of its bias (biased_coverage_law.py). The two functional forms separate on
these axes: independent generation is concave and flattens, the (ln t)^{d/2} regime of a basin-shaped landscape,
whereas a biased chain runs straight and steep through the middle decades, near the t^1 regime of the stationary
law below the barrier, and bends over only as the support saturates. Guide lines show t^1 and the local i.i.d.
exponent. Reads the two JSONs of outputs/analysis/scaling_laws.

Drawn 6.5 in wide for the one-column Supplementary Information (22 Nov 2026), where it is included at \\textwidth,
so the sizes on the canvas are the printed sizes: tick labels 9.6 pt, axis labels 10.3 pt, titles and legend 10 pt,
measured curves 1.4-1.6 pt, laws 1.0-1.1 pt (the user: "make labels as legible as possible and lines are not super
thin"). The two rows share their axes, and the legend takes two rows above the panels.

    python -m scripts.paper.fig_coverage_law [--out DIR] [--paper-figures DIR]
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs/analysis/scaling_laws"
T = ("chignolin", "mek1", "1a9u", "kinase", "cryptic", "p38_gg5", "p38_sb2_gg5", "p38_apo")
TN = {"chignolin": "Chignolin", "mek1": "MAP2K1–FZC", "1a9u": "p38α–SB203580", "kinase": "Src kinase",
      "cryptic": "EF-Tu", "p38_gg5": "p38α + 4-FPP", "p38_sb2_gg5": "p38α + SB2 + 4-FPP", "p38_apo": "p38α, no ligand"}
M = ("opes_metad", "opes_explore", "composite_metad", "composite_explore")
MN = {"opes_metad": "OPES MetaD", "opes_explore": "OPES Explore", "composite_metad": "Composite MetaD",
      "composite_explore": "Composite Explore"}
MC = {"iid": "#3f8f6b", "opes_metad": "#5b2a86", "opes_explore": "#2c6e9b", "composite_metad": "#b8860b",
      "composite_explore": "#c0392b"}


#: Printed sizes (pt) and the canvas (in) of the one-column SI page.
FS = {"tick": 9.6, "label": 10.3, "title": 10.0, "legend": 10.0, "note": 9.2}
W, H = 6.5, 4.25


def main() -> None:
    import argparse
    import shutil

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT, help="folder of the figure (the two JSONs are read from %s)" % OUT.name)
    ap.add_argument("--paper-figures", type=Path, default=None, help="also copy the PDF into the paper's figures folder")
    # 23 Nov 2026: the figure shows independent generation alone. The main text cites it for the parameter-free
    # law of the i.i.d. curve; the dashed curves of the biased cells were the coverage under the converged bias, a
    # late-time limit that reads as a law the cells do not follow (the user: "why I feel there are coverage laws
    # that are truly not following what we state in the main text?"). --biased draws them again.
    ap.add_argument("--biased", action="store_true", help="also draw the biased cells with the stationary law of their converged bias")
    arg = ap.parse_args()
    arg.out.mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.lines as ml
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.ticker import FixedLocator, NullFormatter

    for f_ in sorted(Path.home().joinpath(".local/share/fonts/cmu").glob("cmun*.otf")):
        font_manager.fontManager.addfont(str(f_))
    plt.rcParams.update({"font.family": "serif", "font.serif": ["CMU Serif"], "mathtext.fontset": "cm", "font.size": FS["tick"],
                         "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
                         "xtick.minor.width": 0.6, "ytick.minor.width": 0.6})
    I = json.loads((OUT / "coverage_law.json").read_text())
    B = json.loads((OUT / "biased_coverage_law.json").read_text())
    fig, axs = plt.subplots(2, 4, figsize=(W, H if arg.biased else H - 0.25), sharex=True, sharey=True)
    for a, t in zip(axs.ravel(), T):
        r = I[t]
        x = np.array(r["rounds"], float)
        a.plot(x, r["measured"], "o-", color=MC["iid"], ms=3.8, mew=0, lw=1.6, zorder=5)
        a.plot(x, r["predicted"], "--", color=MC["iid"] if arg.biased else "0.1", lw=1.1 if arg.biased else 1.5, alpha=0.9, zorder=6)
        for m in (M if arg.biased else ()):
            if m not in B[t]:
                continue
            q = B[t][m]
            a.plot(q["rounds"], q["measured"], "o-", color=MC[m], ms=3.5, mew=0, lw=1.4)
            a.plot(q["rounds"], q["law_biased"], "--", color=MC[m], lw=1.0, alpha=0.8)
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_ylim(0.0045, 1.4)  # room under the curves for the two slope guides and their labels
        a.set_xlim(2.5, 1.3e4)
        a.xaxis.set_major_locator(FixedLocator([10, 100, 1000, 10000]))
        a.xaxis.set_minor_formatter(NullFormatter())
        a.set_title(TN[t], fontsize=FS["title"], pad=4)
        a.tick_params(labelsize=FS["tick"], length=3, pad=2)
        a.tick_params(which="minor", length=1.8)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        # slope guides: N^1 (stationary biased law below the barrier) and N^0.2 (the i.i.d. local exponent)
        if arg.biased:
            a.plot([20, 200], [0.012, 0.12], color="0.5", lw=0.9)
            a.text(70, 0.0102, "$t^{1}$", fontsize=FS["note"], color="0.35", ha="center", va="top")
        a.plot([400, 4000], [0.012, 0.012 * 10 ** 0.2], color="0.5", lw=0.9)
        a.text(1300, 0.0102, "$t^{0.2}$", fontsize=FS["note"], color="0.35", ha="center", va="top")
    fig.supxlabel("rounds", fontsize=FS["label"], y=0.004)
    fig.supylabel("coverage of the support", fontsize=FS["label"], x=0.008)
    if arg.biased:
        h = [ml.Line2D([], [], color=MC[m], marker="o", ms=3.8, mew=0, lw=1.5) for m in ("iid",) + M]
        h += [ml.Line2D([], [], color="0.3", ls="--", lw=1.1)]
        lab = ["i.i.d."] + [MN[m] for m in M] + ["coverage law (dashed)"]
    else:
        h = [ml.Line2D([], [], color=MC["iid"], marker="o", ms=3.8, mew=0, lw=1.6), ml.Line2D([], [], color="0.1", ls="--", lw=1.5)]
        lab = ["i.i.d., measured", "coverage law, no free parameter"]
    fig.legend(h, lab, fontsize=FS["legend"], frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.53, 1.005),
               handlelength=1.9, columnspacing=1.8, labelspacing=0.3, borderaxespad=0.1)
    fig.subplots_adjust(left=0.105, right=0.992, top=0.835 if arg.biased else 0.875, bottom=0.118, wspace=0.09, hspace=0.26)
    fig.savefig(arg.out / "fig_coverage_law.pdf")
    fig.savefig(arg.out / "fig_coverage_law.png", dpi=220)
    if arg.paper_figures is not None:
        shutil.copyfile(arg.out / "fig_coverage_law.pdf", arg.paper_figures / "fig_coverage_law.pdf")


if __name__ == "__main__":
    main()
