#!/usr/bin/env python
"""The three-threshold frontier in one panel: each method as a cloud, the median front at each threshold.

Axes as the paper's overview panel (c): coverage gained over i.i.d. sampling against accuracy (the i.i.d. error over
the cell's error, log), better up and to the right, against the median i.i.d. cell over the targets at each threshold
(so the i.i.d. targets keep their spread). For every method the targets at all three thresholds are faded points; its
clouds are nested highest-density regions holding 25, 50 and 75% of them, inside an outer one that closes around all of them (a Gaussian kernel density estimate in coverage and log
accuracy), its centre the median of the points, and a short track joins its medians at the three thresholds. The
median Pareto front is drawn once per threshold, light to dark from the tightest support to the widest, so the front
is seen to move as the support grows. Reads ``frontier_thresholds.json``.

    python -m scripts.progress_report.frontier_clouds
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
OUT = _REPO / "outputs/analysis/convergence_agnostic"
MASS = 0.5  # share of the points inside the filled core of each cloud
THRESHOLD = "25.0"  # support: bins within this of the minimum of -ln p


def hdr_level(kde, pts: np.ndarray, mass: float) -> float:
    """Density level whose super-level set holds ``mass`` of the points (sample-based HDR)."""
    d = np.sort(kde(pts.T))[::-1]
    return float(d[max(int(np.ceil(mass * len(d))) - 1, 0)])


def main() -> None:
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
    from scipy.interpolate import PchipInterpolator

    R = json.loads((OUT / "frontier_thresholds.json").read_text())
    meth = R["thresholds"][THRESHOLD]["methods"]
    iid = np.array(list(meth["iid"]["targets"].values()))
    c0, e0 = float(np.median(iid[:, 0])), float(np.median(iid[:, 1]))
    pts, med = {}, {}
    for m in MNAME:
        if m in meth:
            v = np.array(list(meth[m]["targets"].values()))
            pts[m] = np.column_stack([v[:, 0] - c0, np.log10(e0 / v[:, 1])])
            med[m] = (float(np.median(pts[m][:, 0])), float(np.median(pts[m][:, 1])))
    front = sorted((p for m, p in med.items() if not any(q[0] >= p[0] and q[1] >= p[1] and q != p
                                                        for k, q in med.items() if k != m)), key=lambda p: p[0])

    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    xg, yg = np.meshgrid(np.linspace(-0.7, 1.0, 240), np.linspace(-1.6, 2.0, 260))
    for m, P in pts.items():
        col = MCOL[m]
        kde = gaussian_kde(P.T, bw_method=0.9)
        z = kde(np.vstack([xg.ravel(), yg.ravel()])).reshape(xg.shape)
        core = hdr_level(kde, P, MASS)
        outer = 0.97 * float(kde(P.T).min())  # closes around every point of the method
        # the cloud fades from the method's colour at its densest to transparent at the outline that closes around
        # every point: stacked fills between log-spaced density levels, each adding a little opacity
        levels = np.geomspace(outer, z.max(), 28)[:-1]
        for lev in levels:
            ax.contourf(xg, 10 ** yg, z, levels=[lev, z.max() + 1], colors=[col], alpha=0.028, zorder=1,
                        antialiased=True)
        ax.contour(xg, 10 ** yg, z, levels=[outer], colors=[col], linewidths=0.4, alpha=0.45, zorder=3)
        del core
        ax.scatter(P[:, 0], 10 ** P[:, 1], s=7, color=col, alpha=0.4, lw=0, zorder=2)
        ax.scatter([med[m][0]], [10 ** med[m][1]], s=36, marker="D", color=col, edgecolor="#26332a", lw=0.5,
                   zorder=6)
    # the median front: a smooth monotone curve through the front medians, flat to the left of the first and
    # turning down to the axis after the last (the exact front is the staircase these medians span)
    x_ = [front[0][0] - 0.5] + [p[0] for p in front] + [front[-1][0] + 0.1]
    y_ = [front[0][1] + 1e-3] + [p[1] for p in front] + [-1.6]
    t = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x_), np.diff(y_)))])
    tt = np.linspace(0.0, t[-1], 400)
    ax.plot(PchipInterpolator(t, x_)(tt), 10 ** PchipInterpolator(t, y_)(tt), color="#26332a", lw=1.0,
            ls=(0, (3, 1.5)), zorder=4.5)
    ax.text(0.02, 0.98, f"support: within {float(THRESHOLD):.0f} of the minimum of $-\\ln p$\ndashed: median front",
            transform=ax.transAxes, fontsize=5.6, color="#6b7169", va="top", linespacing=1.2)
    ax.axhline(1, color="#a3a8a0", lw=0.4, ls=(0, (1, 1.5)), zorder=0)
    ax.axvline(0, color="#a3a8a0", lw=0.4, ls=(0, (1, 1.5)), zorder=0)
    ax.set_yscale("log")
    ax.set_xlim(-0.7, 0.85)
    ax.set_ylim(10 ** -1.4, 10 ** 1.8)
    ax.set_xlabel("coverage gained over i.i.d.")
    ax.set_ylabel("accuracy (i.i.d. error / error)")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=6, length=2, width=0.4)
    for i, m in enumerate(MNAME):
        ax.text(0.02, 0.84 - 0.065 * i, MNAME[m], transform=ax.transAxes, color=MCOL[m], fontsize=6.2, va="top",
                ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "frontier_clouds.png", dpi=240)
    fig.savefig(OUT / "frontier_clouds.pdf")
    print("medians:", {m: (round(a, 3), round(10 ** b, 3)) for m, (a, b) in med.items()})


if __name__ == "__main__":
    main()
