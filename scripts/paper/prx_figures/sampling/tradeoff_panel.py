#!/usr/bin/env python3
"""Figure 2G: the exploration-exploitation trade-off, with interquartile error bars instead of density clouds.

The preserved statistics strip (figures/fig_cell_sampling_statistics.pdf, from upstream
``frontier_absolute.draw_frontier`` at 1cc53cc) has per-target points as vector markers, so they are read back from
that PDF exactly (their medians reproduce the plotted diamonds). The panel is redrawn from those points at the same
axes box, with each method's median (diamond) and the interquartile range over its targets as horizontal (coverage)
and vertical (error) bars.
"""
from pathlib import Path
import numpy as np
import pymupdf as pdf
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager

MNAME = {"iid": "i.i.d.", "opes_metad": "OPES MetaD", "opes_explore": "OPES Explore",
         "composite_metad": "Composite MetaD", "composite_explore": "Composite Explore"}
MCOL = {"iid": "#1f9d63", "opes_metad": "#5b2a86", "opes_explore": "#2f6f9f",
        "composite_metad": "#b57a00", "composite_explore": "#c0392b"}
INK = "#26332a"
BUDGET = 1000
SCALE = 1.15  # font_scale of the composed strip
# The strip's panel-G axes box (pt, top-left origin) and the tick positions that fix its data transform.
FRAME = (360.21, 36.43, 491.83, 139.28)
X_TICKS = (360.21, 485.56)  # coverage 0 and 1
Y_TICKS = (36.96, 120.7)  # log10 error -3 and 0
LINEAR = True  # exploitation error on a plain axis: 0 at the top, 0.25 at the bottom, so the median front fills the frame
LINEAR_LIMITS = (0.0, 1.18, 0.0, 0.25)  # coverage, error


def extract_points(path):
    """Per-method (coverage, log10 error) of the faded target markers in the strip's panel G."""
    page = pdf.open(path)[0]
    ax_ = lambda u: (u-X_TICKS[0])/(X_TICKS[1]-X_TICKS[0])
    ay_ = lambda v: -3+3*(v-Y_TICKS[0])/(Y_TICKS[1]-Y_TICKS[0])
    pts = {m: [] for m in MNAME}
    for d in page.get_drawings():
        r = d['rect']
        if r.x0 < FRAME[0]-5 or d['type'] != 'f' or len(d['items']) != 8 or not d.get('fill'):
            continue
        for m, c in MCOL.items():
            if np.allclose(d['fill'], matplotlib.colors.to_rgb(c), atol=2e-3):
                pts[m].append((ax_((r.x0+r.x1)/2), ay_((r.y0+r.y1)/2)))
    return {m: np.array(v) for m, v in pts.items() if v}


def draw(pts, out, size, frame=FRAME, font_scale=SCALE):
    """Panel G on a transparent page of ``size`` (pt) with its axes box at ``frame``, over ``LINEAR_LIMITS``.

    Each method is drawn as its target markers, its median (diamond) and the interquartile range of coverage
    (horizontal bar) and of error (vertical bar) over the targets.
    """
    plt.rcParams.update({"font.family": "serif", "font.serif": ["CMU Serif"], "mathtext.fontset": "cm",
                         "axes.unicode_minus": False, "axes.linewidth": 0.5, "pdf.fonttype": 42,
                         "savefig.bbox": "standard", "savefig.pad_inches": 0})
    W, H = size
    fig = plt.figure(figsize=(W/72, H/72))
    fig.patch.set_alpha(0)
    ax = fig.add_axes([frame[0]/W, 1-frame[3]/H, (frame[2]-frame[0])/W, (frame[3]-frame[1])/H])
    X0_, X1_, Y0_, Y1_ = LINEAR_LIMITS
    pts = {m: np.column_stack([P[:, 0], 10**P[:, 1]]) for m, P in pts.items()}
    med ={m: (float(np.median(P[:, 0])), float(np.median(P[:, 1]))) for m, P in pts.items()}
    front = sorted((p for m, p in med.items() if not any(q[0] >= p[0] and q[1] <= p[1] and q != p
                                                        for k, q in med.items() if k != m)), key=lambda p: p[0])
    q25 = {m: np.percentile(P, 25, axis=0) for m, P in pts.items()}
    q75 = {m: np.percentile(P, 75, axis=0) for m, P in pts.items()}
    for m, P in pts.items():
        ax.scatter(P[:, 0], P[:, 1], s=7, color=MCOL[m], alpha=0.45, lw=0, zorder=2)
        # interquartile range over the targets: horizontal for coverage, vertical for error
        mx, me = med[m]
        ax.errorbar([mx], [me], xerr=[[mx-q25[m][0]], [q75[m][0]-mx]], yerr=[[me-q25[m][1]], [q75[m][1]-me]],
                    fmt="none", ecolor=MCOL[m], elinewidth=0.9, capsize=1.8, capthick=0.9, zorder=5)
        ax.scatter([mx], [me], s=36, marker="D", color=MCOL[m], edgecolor=INK, lw=0.5, zorder=6)
    xs, ys = [X0_], [front[0][1]]
    for i, (fx, fy) in enumerate(front):
        xs += [fx, fx]
        ys += [ys[-1], front[i+1][1] if i+1 < len(front) else Y1_]
    ax.fill_between(xs, ys, Y1_, color="#e9ebe6", lw=0, zorder=0)
    ax.plot(xs, ys, color=INK, lw=0.9, ls=(0, (3, 1.5)), zorder=4.5)
    if LINEAR:
        ticks = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25]
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{v:.2f}" for v in ticks])
    else:
        lo, hi = int(np.ceil(Y0_)), int(np.floor(Y1_))
        ax.set_yticks(list(range(lo, hi+1)))
        ax.set_yticklabels([f"$10^{{{k}}}$" for k in range(lo, hi+1)])
        ax.set_yticks([np.log10(k*10.0**d) for d in range(lo-1, hi+1) for k in range(2, 10)
                       if Y0_ <= np.log10(k*10.0**d) <= Y1_], minor=True)
    ax.set_xticks([0, .2, .4, .6, .8, 1.])
    ax.set_xlim(X0_, X1_)
    ax.set_ylim(Y1_, Y0_)  # error falls upward, so better is up and to the right
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=5.8*font_scale, length=2, width=0.4)
    ax.tick_params(which="minor", length=1.2, width=0.3)
    ax.set_xlabel(f"coverage of the support at {BUDGET}", fontsize=6.4*font_scale, labelpad=1.5)
    ax.set_ylabel(r"exploitation error (in $-\ln p$)", fontsize=6.6*font_scale)
    ax.set_title("trade-off", fontsize=6.6*font_scale, pad=2)
    ax.annotate("better", xy=(0.47, 0.96), xytext=(0.36, 0.84), xycoords="axes fraction", fontsize=5.8*font_scale,
                color="0.35", ha="center", va="center", arrowprops=dict(arrowstyle="-|>", color="0.45", lw=0.7))
    fig.savefig(out, transparent=True)
    plt.close(fig)
    return {"limits": {"coverage": (X0_, X1_), ("error" if LINEAR else "log10_error"): (Y0_, Y1_)},
            "error_scale": "linear" if LINEAR else "log10",
            "medians": {m: {"coverage": med[m][0], "error": med[m][1] if LINEAR else 10**med[m][1], "n": int(len(pts[m]))} for m in med},
            "points": {m: np.round(P, 5).tolist() for m, P in pts.items()}}


def draw_statistics_strip(out_pdf):
    """Redraw fig_cell_sampling_statistics.pdf with non-overlapping theory labels in Panels A and B."""
    import json, warnings
    import matplotlib.patheffects as pe
    from scripts.paper import case_figure_draw as C
    from scripts.progress_report import paper_results as PR
    from scripts.progress_report.frontier_absolute import THRESHOLD, draw_frontier

    plt.rcParams.update({"text.usetex": False, "font.family": "serif", "font.serif": ["CMU Serif"],
                         "mathtext.fontset": "cm", "axes.unicode_minus": False, "axes.linewidth": 0.5,
                         "pdf.fonttype": 42, "savefig.bbox": "standard", "savefig.pad_inches": 0})
    D = {t: json.loads((PR.AGN / f"{t}.json").read_text()) for t in PR.AGN_TARGETS if (PR.AGN / f"{t}.json").is_file()}
    grid = np.geomspace(1, 3000, 100)
    height, top, font_scale = 2.3, 0.78, 1.15
    bold_font = C.bold(11)
    fig, axs = plt.subplots(1, 3, figsize=(6.9, height), gridspec_kw=dict(width_ratios=[1, 1, 1.12], wspace=0.38))
    th = PR._theory_curves(D, grid)
    meds, errs = {}, {}
    for key, ax, log in (("coverage", axs[0], False), ("error", axs[1], True)):
        for m in PR.METHODS:
            Y = np.array([PR._agn_at(d["cells"][m], key, grid, log) for d in D.values() if m in d["cells"]])
            ok = np.isfinite(Y).all(0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                q1, med, q3 = (np.nanpercentile(Y, q, axis=0) for q in (25, 50, 75))
            ax.fill_between(grid[ok], q1[ok], q3[ok], color=MCOL[m], alpha=0.13, lw=0)
            ax.plot(grid[ok], med[ok], color=MCOL[m], lw=1.1)
            (meds if key == "coverage" else errs)[m] = np.where(ok, med, np.nan)
            if key == "coverage" and m == "iid" and m in th["coverage"]:
                y = th["coverage"][m]
                ax.plot(grid[ok], y[ok], color=MCOL[m], lw=1.6, ls=(0, (3, 1.5)), alpha=1.0, zorder=6)
        ax.set_xscale("log")
        ax.set_xlim(3, 2000)
        ax.set_xlabel("compute (i.i.d.-round equivalents)", fontsize=6.4, labelpad=1.5)
        ax.tick_params(labelsize=5.8, length=2)
        ax.axvline(PR.AGN_BUDGET, color="0.55", lw=0.5, ls=(0, (3, 2)), zorder=0)
    axs[0].set_yscale("log")
    axs[0].set_ylim(0.03, 1.05)
    axs[0].set_yticks([0.05, 0.1, 0.2, 0.5, 1.0])
    axs[0].set_yticklabels(["0.05", "0.1", "0.2", "0.5", "1"])
    axs[0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axs[0].set_ylabel("coverage of the support", fontsize=6.6)
    # Place \propto (\ln N)^{d_s/2} below the i.i.d. band and strictly left of the x=1000 vertical budget line.
    axs[0].text(780.0, 0.088, r"$\boldsymbol{\propto(\ln N)^{d_s/2}}$", fontsize=7.2, color=MCOL["iid"], ha="right",
                va="top", zorder=8, path_effects=[pe.withStroke(linewidth=2.0, foreground="white")])
    xs_fit = grid[(grid >= 30) & (grid <= 300)]
    ys = np.array([np.interp(np.log(xs_fit), np.log(grid), np.nan_to_num(meds[m], nan=np.nan)) for m in PR.METHODS if m != "iid"])
    keep = np.isfinite(ys).all(0)
    lx = np.tile(np.log(xs_fit[keep]), ys.shape[0]); ly = np.log(ys[:, keep]).ravel()
    p_th = 2 / 4
    a_fit = float(np.exp(np.mean(ly - p_th * lx)))
    xs_draw = np.geomspace(20, 600, 60)
    axs[0].plot(xs_draw, a_fit * xs_draw ** p_th, color="0.1", lw=1.6, ls=(0, (4, 2)), zorder=7)
    axs[0].text(32.0, a_fit * 32.0 ** p_th * 1.55, r"$\boldsymbol{\propto N^{d_s/4}}$", fontsize=7.2, color="0.1",
                ha="right", va="bottom", zorder=8, path_effects=[pe.withStroke(linewidth=2.0, foreground="white")])
    axs[0].set_title("exploration", fontsize=6.6, pad=2)
    axs[1].set_title("exploitation", fontsize=6.6, pad=2)
    axs[2].set_title("trade-off", fontsize=6.6, pad=2)
    axs[1].set_yscale("log")
    axs[1].set_ylim(0.003, 8)
    axs[1].set_ylabel(r"exploitation error (in $-\ln p$)", fontsize=6.6)
    xs_fit = grid[(grid >= 30) & (grid <= 2000)]
    ys = np.array([np.interp(np.log(xs_fit), np.log(grid), np.nan_to_num(errs[m], nan=np.nan)) for m in PR.METHODS])
    keep = np.isfinite(ys).all(0) & (ys > 0).all(0)
    b_fit = float(np.exp(np.mean(np.log(ys[:, keep]) + 0.5 * np.log(xs_fit[keep]))))
    xs_draw = np.geomspace(5, 2000, 60)
    axs[1].plot(xs_draw, b_fit / np.sqrt(xs_draw), color="0.1", lw=1.6, ls=(0, (4, 2)), zorder=7)
    # Place \propto N^{-1/2} in the clear lower-left region well below all IQR bands and the dashed guide.
    axs[1].text(8.0, 0.022, r"$\boldsymbol{\propto N^{-1/2}}$", fontsize=7.2, color="0.1", ha="left", va="top",
                zorder=8, path_effects=[pe.withStroke(linewidth=2.0, foreground="white")])
    ax = axs[2]
    draw_frontier(ax, D, PR.AGN_BUDGET, labels=False, fs=6.0)
    ax.set_xlabel(f"coverage of the support at {PR.AGN_BUDGET:.0f}", fontsize=6.4, labelpad=1.5)
    ax.set_ylabel(r"exploitation error (in $-\ln p$)", fontsize=6.6)
    ax.annotate("better", xy=(0.47, 0.96), xytext=(0.36, 0.84), xycoords="axes fraction", fontsize=5.8, color="0.35",
                ha="center", va="center", arrowprops=dict(arrowstyle="-|>", color="0.45", lw=0.7))
    for a, l in zip(axs, "DEF"):
        a.text(-0.2, 1.04, l, transform=a.transAxes, va="bottom", fontproperties=bold_font)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    handles = [plt.Line2D([], [], color=MCOL[m], lw=1.4, label=MNAME[m]) for m in PR.METHODS]
    handles.append(plt.Line2D([], [], color="#26332a", lw=0.9, ls=(0, (3, 1.5)), label="Pareto front (medians)"))
    fig.legend(handles=handles, loc="upper center", ncol=6, fontsize=6.0, frameon=False, bbox_to_anchor=(0.5, 1.02),
               handlelength=1.6, columnspacing=1.2)
    fig.subplots_adjust(left=0.065, right=0.99, top=top, bottom=0.17 * 2.15 / height)
    for t_ in fig.findobj(matplotlib.text.Text):
        t_.set_fontsize(t_.get_fontsize() * font_scale)
    fig.savefig(out_pdf, dpi=300)
    plt.close(fig)


def replace_panel(page, panel):
    """Remove the strip's panel G (right of panel F's frame, below the legend) and place ``panel`` over the page."""
    page.add_redact_annot(pdf.Rect(320, 12, page.rect.width, page.rect.height))
    page.apply_redactions(images=pdf.PDF_REDACT_IMAGE_REMOVE, graphics=pdf.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED)
    with pdf.open(panel) as s:
        page.show_pdf_page(page.rect, s, 0)
