#!/usr/bin/env python
"""Appendix figure on the error as an occupation-time fluctuation of the walk (Results, "Exploration vs. exploitation").

(A) Per bin of the exploitation domain (blocks of 5 x 5 fine bins), the first-passage prediction
2 E[tau_b] + 1 - 1/pi_b against the variance of the occupation numbers across walkers, t Var n_b / <n_b>^2 (t rounds per walker), for the
independent, OPES MetaD and OPES Explore cells with restored walker tables; grey, the value 1/pi_b - 1 of draws
without memory from the same distribution.
(B) Mean first-passage time of each bin against its memoryless value 1/pi_b - 1; lines, the memoryless value plus
the memory time T_mem = sum_k [prod_i (1 - C_{i,k}^2)^(-1/2) - 1] from the autocorrelation C_k of the CVs of each
OPES cell (scripts/paper/error_walk/memory_time.py).
(C) Measured error (Figure 3B) over the last decade of compute of the five OPES cells against the first-passage prediction
(walk watched on the domain, plus the floor of the target's independent cell) and against draws without memory.

Inputs are written by scripts/paper/error_walk/{occupation_walk,error_curves,height_first_passage,model_levels,memory_time}.py
into outputs/analysis/scaling_laws/error_walk_20261110.

Default layout ``page`` (22 Nov 2026): the Supplementary Information is one column of 6.5 in, so the canvas is 6.5 in
wide, is included at \\textwidth and prints as drawn, with A beside B and C centred under them. Text is at the size of
the main-text figures (ticks 9.6 pt, labels 10.3 pt) and lines are 1.0 pt and more (the user: "make labels as legible
as possible and lines are not super thin"); three panels in one row do not hold that text. The colours of the three
methods are named once, above the panels, and each panel names only its own marks. ``--layout column`` draws the
3.25 in figure with A, B and C stacked of the two-column layout, ``--layout wide`` the first figure, three panels
side by side on a 7.2 in canvas with small text.

    PYTHONPATH=. pixi run python scripts/paper/error_walk_figure.py [--layout page|column|wide] [--out DIR] [--paper-figures DIR]
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs/analysis/scaling_laws/error_walk_20261110"
MC = {"iid": "#2e9e5b", "opes_metad": "#5b2a86", "opes_explore": "#2c6e9b"}
MN = {"iid": "i.i.d.", "opes_metad": "OPES MetaD", "opes_explore": "OPES Explore"}
GAMMA, D_U = 10.0, 0.30
#: Text sizes (pt on the canvas) of the two layouts. The wide canvas of 7.2 in is included at 6.75 in, so its text
#: prints 0.94 times smaller (ticks 5.6 pt, legends 5.3 pt, axis labels 6.1 pt); the column canvas prints as drawn.
FS = {"wide": {"label": 6.5, "legend": 5.6, "tick": 6.0, "letter": 9.0},
      "column": {"label": 7.5, "legend": 7.0, "tick": 7.0, "letter": 9.0},
      "page": {"label": 10.3, "legend": 10.0, "tick": 9.6, "letter": 11.0}}
#: Marker sizes and line widths (pt): points of A and B, the memoryless points of A, the points of C and the edge of
#: its open ones, the identity lines, the memory-time lines of B, and the length of the tick marks.
LW = {"wide": dict(pt=2.2, grey=1.8, c=3.0, edge=0.6, ident=0.8, mem=0.9, tick=2.0),
      "column": dict(pt=2.2, grey=1.8, c=3.0, edge=0.6, ident=0.8, mem=0.9, tick=2.0),
      "page": dict(pt=3.8, grey=3.5, c=4.8, edge=1.0, ident=1.1, mem=1.4, tick=3.0)}
#: Inches of the page layout: canvas, margins, the room between A and B (ticks and two-line label of B), the row
#: of the methods above the panels, the room between the rows, and the panel heights (C is a square).
PAGE_W, P_LEFT, P_MID, P_RIGHT, P_TOP, P_ROWGAP, P_BOTTOM, P_H = 6.5, 0.80, 0.92, 0.08, 0.47, 0.74, 0.45, 1.38
PAGE_H = P_TOP + 2 * P_H + P_ROWGAP + P_BOTTOM
COL_W = 3.25  # in, one column of the two-column page (text width 6.75 in, column gap 0.25 in)
#: Inches of the column layout: margins, the gap between panels (ticks and label of the upper panel, letter of the
#: lower one) and the heights of A, B, C.
LEFT, RIGHT, BOTTOM, TOP, GAP = 0.50, 0.09, 0.36, 0.19, 0.52
PANEL_H = (1.75, 1.75, 1.75)
COL_H = BOTTOM + sum(PANEL_H) + 2 * GAP + TOP


def floors(curves: dict) -> dict:
    """Reference floor of each target from the two-term law fitted to its independent cell (rounds >= 300)."""
    from scipy.optimize import nnls

    out = {}
    for k, r in curves.items():
        if not k.endswith(":iid"):
            continue
        c = [q for q in r["curve"] if q["eps_paper"] and q["round"] >= 300]
        N = np.array([q["N"] for q in c], float); e = np.array([q["eps_paper"] for q in c]); w = 1 / e ** 2
        sol, _ = nnls(np.c_[1 / N, np.ones(len(N))] * w[:, None], e ** 2 * w)
        out[k.split(":")[0]] = float(np.sqrt(sol[1]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paper-figures", type=Path, default=None, help="also copy the PDF into the paper's figures folder")
    ap.add_argument("--layout", choices=("page", "column", "wide"), default="page",
                    help="page: 6.5 in, A beside B over C at body-text size (default); column: 3.25 in, A above B "
                         "above C; wide: the first 7.2 in canvas, side by side with small text")
    ap.add_argument("--out", type=Path, default=OUT, help="folder of the figure and its summary (inputs are read from %s)" % OUT.name)
    a = ap.parse_args()
    page = a.layout == "page"; wide = a.layout == "wide"; fs = FS[a.layout]; lw = LW[a.layout]
    a.out.mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib import font_manager
    from scripts.paper import case_figure_draw as C

    for f_ in sorted(Path.home().joinpath(".local/share/fonts/cmu").glob("cmun*.otf")):
        font_manager.fontManager.addfont(str(f_))
    plt.rcParams.update({"font.family": "serif", "font.serif": ["CMU Serif"], "mathtext.fontset": "cm", "font.size": 7})
    if page:
        plt.rcParams.update({"axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
                             "xtick.minor.width": 0.6, "ytick.minor.width": 0.6})
    occ = json.loads((OUT / "occupation_walk.json").read_text())
    curves = json.loads((OUT / "error_curves.json").read_text())
    heights = json.loads((OUT / "height_first_passage.json").read_text())
    model = json.loads((OUT / "model_levels.json").read_text())
    memj = json.loads((OUT / "memory_time.json").read_text())
    fl = floors(curves)
    cap = model["gamma10_cap16"]["levels"]

    if page:
        fig = plt.figure(figsize=(PAGE_W, PAGE_H))
        pw = (PAGE_W - P_LEFT - P_MID - P_RIGHT) / 2
        y1 = PAGE_H - P_TOP - P_H
        xc = (PAGE_W - P_H) / 2 + 0.30  # C with its labels stands in the middle of the page
        axs = [fig.add_axes([P_LEFT / PAGE_W, y1 / PAGE_H, pw / PAGE_W, P_H / PAGE_H]),
               fig.add_axes([(P_LEFT + pw + P_MID) / PAGE_W, y1 / PAGE_H, pw / PAGE_W, P_H / PAGE_H]),
               fig.add_axes([xc / PAGE_W, P_BOTTOM / PAGE_H, P_H / PAGE_W, P_H / PAGE_H])]
    elif wide:
        fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.55), gridspec_kw=dict(wspace=0.36))
    else:
        fig = plt.figure(figsize=(COL_W, COL_H))
        axs, y_ = [], COL_H - TOP
        for h_ in PANEL_H:
            axs.append(fig.add_axes([LEFT / COL_W, (y_ - h_) / COL_H, (COL_W - LEFT - RIGHT) / COL_W, h_ / COL_H]))
            y_ -= h_ + GAP
    # (A) identity on the walkers
    ax = axs[0]
    seen: set = set(); ratios: dict = {}
    for key in occ:
        t, m = key.split(":")
        D = pd.read_csv(OUT / f"blocks_{t}__{m}.csv")
        D = D[(D.v_walkers > 0) & (D.v_fp > 0)]
        if m != "iid":
            ax.loglog(D.v_walkers, D.inv_pi - 1, "o", ms=lw["grey"], color="0.72", mew=0, alpha=0.8,
                      label=None if "mem" in seen else "without memory, $1/\\pi_b-1$", zorder=1); seen.add("mem")
        ax.loglog(D.v_walkers, D.v_fp, "o", ms=lw["pt"], color=MC[m], mew=0, alpha=0.75, label=None if m in seen else MN[m], zorder=2)
        seen.add(m); ratios[key] = float((D.v_fp / D.v_walkers).median())
    lim = (30, 6e4)
    ax.plot(lim, lim, color="0.1", lw=lw["ident"], ls=(0, (4, 2)), zorder=0)
    ax.set_xlim(*lim); ax.set_ylim(8, 6e4)
    ax.set_xlabel(r"across walkers, $t\,\mathrm{Var}\,n_b/\langle n_b\rangle^2$", fontsize=fs["label"])
    ax.set_ylabel(("first passage,\n" if page else "first passage, ") + r"$2\,\mathrm{E}[\tau_b]+1-1/\pi_b$", fontsize=fs["label"])
    if page:  # the three colours are named above the panels; here only the grey points
        h_, l_ = ax.get_legend_handles_labels()
        methods = {l: h for h, l in zip(h_, l_) if l in MN.values()}
        fig.legend([methods[MN[m]] for m in MC], [MN[m] for m in MC], fontsize=fs["legend"], frameon=False, loc="upper center",
                   bbox_to_anchor=(0.5, 1.0), ncol=3, handletextpad=0.2, columnspacing=2.0, borderaxespad=0.25, markerscale=1.5)
        g = [(h, "without memory") for h, l in zip(h_, l_) if l not in MN.values()]
        ax.legend([g[0][0]], [g[0][1]], fontsize=fs["legend"], frameon=False, loc="upper left", handletextpad=0.2, borderaxespad=0.1, markerscale=1.4)
    else:
        ax.legend(fontsize=fs["legend"], frameon=False, loc="upper left", handletextpad=0.2, borderaxespad=0.1)
    # (B) memory time: first-passage time against its memoryless value, bin by bin
    ax = axs[1]
    seen = set()
    for key in occ:
        t, m = key.split(":")
        D = pd.read_csv(OUT / f"blocks_{t}__{m}.csv")
        ax.loglog(D.inv_pi - 1, D.E_tau, "o", ms=lw["pt"], color=MC[m], mew=0, alpha=0.75, label=None if m in seen else MN[m]); seen.add(m)
    xx = np.geomspace(8, 1500, 80)
    ax.loglog(xx, xx, color="0.1", lw=lw["ident"], ls=(0, (4, 2)), label="without memory" if page else r"without memory, $1/\pi_b-1$")
    for i, (key, r) in enumerate(memj.items()):
        m = key.split(":")[1]
        if m == "iid":
            continue
        ax.loglog(xx, xx + r["T_gaussian_closure"], color=MC[m], lw=lw["mem"], alpha=0.9,
                  label=None if ("T", m) in seen else None)
    ax.plot([], [], color="0.3", lw=lw["mem"], label=r"with $T_{\rm mem}$" if page else r"$1/\pi_b-1+T_{\rm mem}$ from $C_k$")
    ax.set_xlim(8, 1500); ax.set_ylim(5 if page else 8, 8e3)  # page: room under the diagonal for the two 10 pt entries
    ax.set_xlabel(r"without memory, $1/\pi_b-1$ (rounds)", fontsize=fs["label"])
    ax.set_ylabel(("rounds to enter bin $b$,\n" if page else "rounds to enter bin $b$, ") + r"$\mathrm{E}[\tau_b]$", fontsize=fs["label"])
    kw = dict(fontsize=fs["legend"], frameon=False, handlelength=1.8, handletextpad=0.3, borderaxespad=0.1)
    if page:  # the two lines, under the diagonal (the axis label gives the value without memory)
        h_, l_ = ax.get_legend_handles_labels()
        ax.legend([h for h, l in zip(h_, l_) if l not in MN.values()], [l for l in l_ if l not in MN.values()], loc="lower right", labelspacing=0.25, **kw)
    elif wide:
        ax.legend(loc="lower right", **kw)
    else:  # one column: the five entries no longer fit under the diagonal, so the three of the points sit left of it
        h_, l_ = ax.get_legend_handles_labels()
        ax.add_artist(ax.legend(h_[:3], l_[:3], loc="center left", bbox_to_anchor=(0.01, 0.50), **kw))
        ax.legend(h_[3:], l_[3:], loc="lower right", **kw)
    # (C) errors of Figure 3B
    ax = axs[2]
    seen = set(); rat = []; rat_mem = []
    for key, r in curves.items():
        t, m = key.split(":")
        if m == "iid":
            continue
        xend = max(q["x"] for q in r["curve"])
        for q in r["curve"]:
            if q["x"] < xend / 10 or not q["eps_paper"]:
                continue
            pred = float(np.hypot(q["eps_fp_trace"], fl[t])); mem = float(np.hypot(q["eps_memoryless"], fl[t]))
            ax.loglog(q["eps_paper"], mem, "o", ms=lw["c"], mfc="none", mec=MC[m], mew=lw["edge"], alpha=0.8,
                      label=None if ("o", m) in seen else None)
            ax.loglog(q["eps_paper"], pred, "o", ms=lw["c"], color=MC[m], mew=0, alpha=0.9, label=None if m in seen else MN[m])
            seen.add(m); rat.append(pred / q["eps_paper"]); rat_mem.append(mem / q["eps_paper"])
    lim = (0.03, 0.4)
    xx = np.array(lim)
    ax.fill_between(xx, xx * 0.75, xx * 1.25, color="0.88", lw=0, zorder=0)
    ax.plot(lim, lim, color="0.1", lw=lw["ident"], ls=(0, (4, 2)), zorder=1)
    ax.plot([], [], "o", ms=lw["c"], mfc="none", mec="0.3", mew=lw["edge"], label="without memory")
    ax.set_xlim(*lim); ax.set_ylim(*lim)
    from matplotlib.ticker import FixedLocator, NullFormatter, FuncFormatter
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(FixedLocator([0.03, 0.05, 0.1, 0.2, 0.4])); axis.set_minor_formatter(NullFormatter())
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel(r"measured error $\varepsilon$", fontsize=fs["label"])
    ax.set_ylabel("error from\nfirst-passage times" if page else "error from first-passage times", fontsize=fs["label"])
    if page:  # beside the square panel
        h_, l_ = ax.get_legend_handles_labels()
        ax.legend([h for h, l in zip(h_, l_) if l not in MN.values()], [l for l in l_ if l not in MN.values()], fontsize=fs["legend"],
                  frameon=False, loc="upper left", bbox_to_anchor=(1.04, 1.0), handletextpad=0.2, borderaxespad=0.0)
    else:
        ax.legend(fontsize=fs["legend"], frameon=False, loc="upper left", handletextpad=0.2, borderaxespad=0.1)
    for a_, l in zip(axs, "ABC"):
        if page:  # over the y label of the panel
            a_.text(-(P_LEFT - 0.05) / (a_.get_position().width * PAGE_W), 1.04, l, transform=a_.transAxes, va="bottom", ha="left",
                    fontproperties=C.bold(fs["letter"]))
        elif wide:
            a_.text(-0.2, 1.03, l, transform=a_.transAxes, va="bottom", fontproperties=C.bold(fs["letter"]))
        else:  # at the left edge of the column, above the panel
            fig.text(0.03 / COL_W, a_.get_position().y1 + 0.05 / COL_H, l, va="bottom", ha="left", fontproperties=C.bold(fs["letter"]))
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
        a_.tick_params(labelsize=fs["tick"], length=lw["tick"], which="both")
        if page:
            a_.tick_params(which="minor", length=1.8)
    if wide:
        fig.subplots_adjust(left=0.075, right=0.99, top=0.92, bottom=0.165)
    fig.savefig(a.out / "fig_error_walk.pdf"); fig.savefig(a.out / "fig_error_walk.png", dpi=220)
    rat = np.array(rat); rat_mem = np.array(rat_mem)
    opes = {k: v for k, v in occ.items() if not k.endswith(":iid")}
    summary = {
        "identity_median_ratio": ratios,
        "E_tau_rounds": {k: v["mean_E_tau"] for k, v in occ.items()},
        "memoryless_first_passage_rounds": {k: v["mean_inv_pi"] - 1 for k, v in occ.items()},
        "A2_first_passage": {k: v["mean_v_fp"] for k, v in occ.items()},
        "A2_walkers": {k: v["mean_v_walkers"] for k, v in occ.items()},
        "E_tau_opes_range": [min(v["mean_E_tau"] for v in opes.values()), max(v["mean_E_tau"] for v in opes.values())],
        "memoryless_opes_range": [min(v["mean_inv_pi"] for v in opes.values()), max(v["mean_inv_pi"] for v in opes.values())],
        "walk_on_domain": {k: {"A2": v["A2_trace"], "memoryless": v["A2_trace_memoryless"], "share_of_rounds": v["pi_domain"],
                               "E_tau": 0.5 * (v["A2_trace"] + v["A2_trace_memoryless"])} for k, v in curves.items()},
        "floors_iid": fl,
        "closed_form_range_u_0_to_8": [float(GAMMA ** 2 / D_U * (np.exp(u / GAMMA) - 2 * u / GAMMA)) for u in (0.0, 6.93, 8.0)],
        "height_passage_measured_range_u_le_6": [float(min(q["measured"] for r in heights.values() for a_, q in r["levels"].items() if float(a_) <= 6 and q["censored"] <= 0.5)),
                                                 float(max(q["measured"] for r in heights.values() for a_, q in r["levels"].items() if float(a_) <= 6 and q["censored"] <= 0.5))],
        "memory_time": {k: {"gaussian_closure": r["T_gaussian_closure"], "return_counts": r["T_from_return_ratio"], "excess_first_passage": r["excess_mean"],
                            "excess_sd_over_mean": r["excess_sd_over_mean"], "tau_int_cv": r["tau_int_cv"],
                            "A2_closure": occ[k]["mean_inv_pi"] - 1 + 2 * r["T_gaussian_closure"], "A2_walkers": occ[k]["mean_v_walkers"]}
                        for k, r in memj.items()},
        "tau_c_estimate": 2 * GAMMA ** 2 / D_U,
        "model_with_barrier_range": [min(v["measured"] for v in cap.values()), max(v["measured"] for v in cap.values())],
        "fig3b_last_decade": {"n": int(rat.size), "median_ratio": float(np.median(rat)), "median_abs_dev": float(np.median(abs(rat - 1))),
                              "within_25pct": int((abs(rat - 1) <= 0.25).sum()), "min": float(rat.min()), "max": float(rat.max()),
                              "memoryless_median_ratio": float(np.median(rat_mem)), "memoryless_range": [float(rat_mem.min()), float(rat_mem.max())]},
    }
    (a.out / "error_walk_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    if a.paper_figures is not None:
        shutil.copyfile(a.out / "fig_error_walk.pdf", a.paper_figures / "fig_error_walk.pdf")


if __name__ == "__main__":
    main()
