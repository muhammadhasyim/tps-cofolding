#!/usr/bin/env python
"""The three-threshold frontier (``frontier_thresholds.json``) on the axes of the paper's overview panel (c).

x is the coverage gained over i.i.d. sampling and y the accuracy, the i.i.d. error over the cell's error (log), so
better is up and to the right; dots are targets, diamonds the medians over targets, crosshairs span 25-75% (thick)
and 10-90% (thin) of the targets, the staircase is the Pareto front of the medians and the shaded region what it
dominates. One change from the paper's panel, so that the i.i.d. cells keep their spread: the reference is the
median i.i.d. cell over the targets at each threshold, not each target's own i.i.d. cell, so i.i.d. sampling is a
cloud of targets whose median sits at (0, 1). The thresholds bound the support on the model's landscape -ln p (no
units).

    python -m scripts.progress_report.frontier_thresholds_paper_axes
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
OUT = _REPO / "outputs/analysis/convergence_agnostic"


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    from scripts.progress_report.paper_figures import MCOL, MNAME

    for f_ in sorted(Path.home().joinpath(".local/share/fonts/cmu").glob("cmun*.otf")):
        font_manager.fontManager.addfont(str(f_))
    plt.rcParams.update({"font.family": "serif", "font.serif": ["CMU Serif"], "mathtext.fontset": "cm",
                         "axes.formatter.use_mathtext": True, "font.size": 7})
    R = json.loads((OUT / "frontier_thresholds.json").read_text())
    thrs = list(R["thresholds"])
    fig, axs = plt.subplots(1, len(thrs), figsize=(6.75, 2.35), sharey=True)
    summary = {}
    for ax, thr in zip(axs, thrs):
        meth = R["thresholds"][thr]["methods"]
        iid = np.array(list(meth["iid"]["targets"].values()))
        c0, e0 = float(np.median(iid[:, 0])), float(np.median(iid[:, 1]))
        med = {}
        for m in MNAME:
            if m not in meth:
                continue
            v = np.array(list(meth[m]["targets"].values()))
            gx, gy = v[:, 0] - c0, e0 / v[:, 1]
            col = MCOL[m]
            ax.scatter(gx, gy, s=6, color=col, alpha=0.4, lw=0, zorder=2)
            mx, my = float(np.median(gx)), float(np.exp(np.median(np.log(gy))))
            for lo, hi, lw in ((25, 75, 1.2), (10, 90, 0.5)):
                ax.plot(np.percentile(gx, [lo, hi]), [my, my], color=col, lw=lw, zorder=3)
                ax.plot([mx, mx], np.exp(np.percentile(np.log(gy), [lo, hi])), color=col, lw=lw, zorder=3)
            ax.scatter([mx], [my], s=30, marker="D", color=col, edgecolor="#26332a", lw=0.5, zorder=5)
            med[m] = (mx, my)
        # Pareto front of the medians: up and to the right is better
        front = [m for m, p in med.items() if not any(q[0] >= p[0] and q[1] >= p[1] and q != p
                                                      for k, q in med.items() if k != m)]
        pts = sorted((med[m] for m in front), key=lambda p: p[0])
        sx = [pts[0][0] - 1.0] + [p[0] for p in pts]
        sy = [pts[0][1]] + [p[1] for p in pts]
        ax.step(sx[1:], sy[1:], where="pre", color="#26332a", lw=0.7, zorder=4)
        lo_y = 0.05
        for i, (x_, y_) in enumerate(pts):
            x_prev = -1.0 if i == 0 else pts[i - 1][0]
            ax.fill_between([x_prev, x_], lo_y, y_, color="#e9ebe6", lw=0, zorder=0)
        ax.axhline(1, color="#a3a8a0", lw=0.4, ls=(0, (2, 1.5)), zorder=1)
        ax.axvline(0, color="#a3a8a0", lw=0.4, ls=(0, (2, 1.5)), zorder=1)
        ax.set_yscale("log")
        ax.set_ylim(lo_y, 20)
        ax.set_xlim(-0.6, 0.85)
        ax.set_title(f"support: within {float(thr):.0f} of the minimum of $-\\ln p$", fontsize=7)
        ax.set_xlabel("coverage gained over i.i.d.", fontsize=7)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(labelsize=6, length=2, width=0.4)
        summary[thr] = {"reference_iid": {"coverage": c0, "error": e0}, "medians": med, "front": front}
    axs[0].set_ylabel("accuracy (i.i.d. error / error)", fontsize=7)
    handles = [plt.Line2D([], [], marker="D", ls="", color=MCOL[m], markeredgecolor="#26332a", markeredgewidth=0.5,
                          markersize=4, label=MNAME[m]) for m in MNAME]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "frontier_thresholds_paper_axes.png", dpi=220)
    fig.savefig(OUT / "frontier_thresholds_paper_axes.pdf")
    (OUT / "frontier_thresholds_paper_axes.json").write_text(json.dumps(summary, indent=1))
    for thr, s in summary.items():
        print(thr, "front:", s["front"], {m: (round(p[0], 3), round(p[1], 3)) for m, p in s["medians"].items()})


if __name__ == "__main__":
    main()
