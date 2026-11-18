#!/usr/bin/env python3
"""Figure 3 of the paper (``figures/fig_cell_tradeoff.pdf``), drawn in one pass from the frozen trade-off data.

Earlier versions were composed from a statistics strip with a panel pasted over it (``tradeoff_panel.py``). This script
draws the three panels on one page from ``outputs/analysis/frontier_absolute/<target>.json`` and the coverage laws of
``outputs/analysis/scaling_laws``, so one constant (``FS``) sets every font size:

A  coverage C of the pooled support against compute in i.i.d.-round equivalents (median and interquartile range over
   targets), with the parameter-free coverage law of independent generation (dashed, its colour) and the kinetic
   scaling C = a N^(d_s/4), d_s = 2, with a by least squares over the four biased medians at 30-300 round equivalents;
B  landscape error eps on the region shared by all methods, with eps = b N^(-1/2), b by least squares over the five
   medians at 30 round equivalents and more;
C  coverage against error at 1,000 round equivalents: targets (faded discs of the medians' size), medians (diamonds)
   with interquartile bars, and the staircase front of the medians over the region it dominates.

    PYTHONPATH=src:. python -P -m scripts.paper.prx_figures.sampling.tradeoff_figure OUT.pdf [--check]

``--check`` prints the text boxes that overlap another text box or a drawn curve (none expected).
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from scripts.paper import case_figure_draw as C  # noqa: E402
from scripts.progress_report import paper_results as PR  # noqa: E402
from scripts.progress_report.frontier_absolute import at  # noqa: E402

MCOL, MNAME, METHODS = PR.MCOL, PR.MNAME, PR.METHODS
INK = "#26332a"
#: Font sizes in pt on the 504-pt page: 1.5 times those of the figure as it stood on 13 Nov 2026 (ticks 6.8, axis
#: labels 7.5-7.7, legend 7.0, scaling labels 8.4). Panel letters keep the 11-pt bold of every figure. The panels
#: carry no titles (user, 18 Nov 2026), which leaves the row above the axes to the letters and the legend.
SCALE = 1.5
FS = {"tick": 6.8 * SCALE, "label": 7.5 * SCALE, "legend": 7.0 * SCALE, "law": 8.4 * SCALE, "letter": 11.0}
W, H = 504.0, 176.0  # page, pt
#: axes boxes (left, right) in pt and the common bottom/top
BOXES = {"A": (45.0, 160.0), "B": (209.0, 324.0), "C": (372.0, 497.0)}
BOTTOM, TOP = 34.0, 142.0
LIMITS_C = (0.0, 1.18, -0.012, 0.25)  # coverage, error; five p38-4-FPP points with errors of 1.2-2.1 lie below the frame
MARK = 40.0  # area (pt^2) of a median diamond and of a target disc


def _fonts() -> None:
    for f_ in sorted(Path.home().joinpath(".local/share/fonts/cmu").glob("cmun*.otf")):
        font_manager.fontManager.addfont(str(f_))
    C.style(plt)
    plt.rcParams.update({"text.usetex": False, "font.family": "serif", "font.serif": ["CMU Serif"],
                         "mathtext.fontset": "cm", "axes.unicode_minus": False, "axes.linewidth": 0.6,
                         "pdf.fonttype": 42, "savefig.bbox": "standard", "savefig.pad_inches": 0})


def _axes(fig, key: str):
    x0, x1 = BOXES[key]
    return fig.add_axes([x0 / W, BOTTOM / H, (x1 - x0) / W, (TOP - BOTTOM) / H])


def draw(out: Path) -> dict:
    _fonts()
    D = {t: json.loads((PR.AGN / f"{t}.json").read_text()) for t in PR.AGN_TARGETS if (PR.AGN / f"{t}.json").is_file()}
    grid = np.geomspace(1, 3000, 100)
    fig = plt.figure(figsize=(W / 72, H / 72))
    axs = {k: _axes(fig, k) for k in "ABC"}
    th = PR._theory_curves(D, grid)
    halo = [pe.withStroke(linewidth=2.4, foreground="white")]
    info: dict = {"targets": list(D), "budget": PR.AGN_BUDGET}
    meds, errs, curves = {}, {}, {"A": [], "B": []}
    for key, k, log in (("coverage", "A", False), ("error", "B", True)):
        ax = axs[k]
        for m in METHODS:
            Y = np.array([PR._agn_at(d["cells"][m], key, grid, log) for d in D.values() if m in d["cells"]])
            ok = np.isfinite(Y).all(0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns, outside the drawn range
                q1, med, q3 = (np.nanpercentile(Y, q, axis=0) for q in (25, 50, 75))
            ax.fill_between(grid[ok], q1[ok], q3[ok], color=MCOL[m], alpha=0.13, lw=0)
            ax.plot(grid[ok], med[ok], color=MCOL[m], lw=1.3)
            (meds if key == "coverage" else errs)[m] = np.where(ok, med, np.nan)
            curves[k] += [(grid[ok], q1[ok]), (grid[ok], q3[ok]), (grid[ok], med[ok])]
            if key == "coverage" and m == "iid" and m in th["coverage"]:
                y = th["coverage"][m]
                ax.plot(grid[ok], y[ok], color=MCOL[m], lw=1.8, ls=(0, (3, 1.5)), zorder=6)
                curves[k].append((grid[ok], y[ok]))
        ax.set_xscale("log")
        ax.set_xlim(3, 2000)
        ax.set_xlabel(r"round equivalents $t$", fontsize=FS["label"], labelpad=1.5)
        ax.axvline(PR.AGN_BUDGET, color="0.55", lw=0.6, ls=(0, (3, 2)), zorder=0)
    a = axs["A"]
    a.set_yscale("log")
    a.set_ylim(0.025, 1.05)
    a.set_yticks([0.05, 0.1, 0.2, 0.5, 1.0])
    a.set_yticklabels(["0.05", "0.1", "0.2", "0.5", "1"])
    a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.set_ylabel(r"coverage $C$", fontsize=FS["label"], labelpad=2)
    # the kinetic scaling of the Results, one constant by least squares over the biased medians at 30-300
    xs_fit = grid[(grid >= 30) & (grid <= 300)]
    ys = np.array([np.interp(np.log(xs_fit), np.log(grid), meds[m]) for m in METHODS if m != "iid"])
    keep = np.isfinite(ys).all(0)
    lx = np.tile(np.log(xs_fit[keep]), ys.shape[0]); ly = np.log(ys[:, keep]).ravel()
    p_th = 2 / 4
    a_fit = float(np.exp(np.mean(ly - p_th * lx)))
    info["coverage_guide"] = {"exponent": p_th, "prefactor": a_fit, "free_exponent": float(np.polyfit(lx, ly, 1)[0])}
    xs_draw = np.geomspace(20, 600, 60)
    a.plot(xs_draw, a_fit * xs_draw ** p_th, color="0.1", lw=1.8, ls=(0, (4, 2)), zorder=7)
    curves["A"].append((xs_draw, a_fit * xs_draw ** p_th))
    laws = [a.text(52.0, 0.40, r"$\boldsymbol{\propto N^{d_s/4}}$", fontsize=FS["law"], color="0.1", ha="right",
                   va="bottom", zorder=8, path_effects=halo),
            a.text(850.0, 0.049, r"$\boldsymbol{\propto(\ln N)^{d_s/2}}$", fontsize=FS["law"], color=MCOL["iid"],
                   ha="right", va="top", zorder=8, path_effects=halo)]
    b = axs["B"]
    b.set_yscale("log")
    b.set_ylim(0.003, 8)
    b.set_ylabel(r"exploitation error $\varepsilon$", fontsize=FS["label"], labelpad=1)
    xs_fit = grid[(grid >= 30) & (grid <= 2000)]
    ys = np.array([np.interp(np.log(xs_fit), np.log(grid), errs[m]) for m in METHODS])
    keep = np.isfinite(ys).all(0) & (ys > 0).all(0)
    b_fit = float(np.exp(np.mean(np.log(ys[:, keep]) + 0.5 * np.log(xs_fit[keep]))))
    info["error_guide"] = {"exponent": -0.5, "prefactor": b_fit}
    xs_draw = np.geomspace(5, 2000, 60)
    b.plot(xs_draw, b_fit / np.sqrt(xs_draw), color="0.1", lw=1.8, ls=(0, (4, 2)), zorder=7)
    curves["B"].append((xs_draw, b_fit / np.sqrt(xs_draw)))
    laws.append(b.text(4.2, 0.03, r"$\boldsymbol{\propto N^{-1/2}}$", fontsize=FS["law"], color="0.1", ha="left",
                       va="top", zorder=8, path_effects=halo))

    # C: every cell at the budget; the error on a plain axis with zero at the top, so better is up and to the right
    c = axs["C"]
    X0_, X1_, Y0_, Y1_ = LIMITS_C
    pts = {}
    for m in MNAME:
        rows = [(at(d["cells"][m], "coverage", PR.AGN_BUDGET), at(d["cells"][m], "error", PR.AGN_BUDGET))
                for d in D.values() if m in d["cells"]]
        rows = [r for r in rows if r[0] is not None and r[1] is not None and r[1] > 0]
        if rows:
            pts[m] = np.array(rows)
    med = {m: (float(np.median(P[:, 0])), float(np.median(P[:, 1]))) for m, P in pts.items()}
    front = sorted((p for m, p in med.items() if not any(q[0] >= p[0] and q[1] <= p[1] and q != p
                                                        for k, q in med.items() if k != m)), key=lambda p: p[0])
    for m, P in pts.items():
        q25, q75 = np.percentile(P, 25, axis=0), np.percentile(P, 75, axis=0)
        mx, me = med[m]
        c.scatter(P[:, 0], P[:, 1], s=MARK, color=MCOL[m], alpha=0.38, lw=0, zorder=2)
        c.errorbar([mx], [me], xerr=[[mx - q25[0]], [q75[0] - mx]], yerr=[[me - q25[1]], [q75[1] - me]], fmt="none",
                   ecolor=MCOL[m], elinewidth=1.1, capsize=2.4, capthick=1.1, zorder=5)
        c.scatter([mx], [me], s=MARK, marker="D", color=MCOL[m], edgecolor=INK, lw=0.6, zorder=6)
    xs, ys_ = [X0_], [front[0][1]]
    for i, (fx, _fy) in enumerate(front):
        xs += [fx, fx]
        ys_ += [ys_[-1], front[i + 1][1] if i + 1 < len(front) else Y1_]
    c.fill_between(xs, ys_, Y1_, color="#e9ebe6", lw=0, zorder=0)
    c.plot(xs, ys_, color=INK, lw=1.1, ls=(0, (3, 1.5)), zorder=4.5)
    c.set_xlim(X0_, X1_)
    c.set_ylim(Y1_, Y0_)
    c.set_xticks([0, 0.5, 1.0])
    c.set_xticklabels(["0", "0.5", "1"])
    c.set_xticks(np.arange(0.1, 1.15, 0.1), minor=True)
    c.set_yticks([0.0, 0.1, 0.2])
    c.set_yticklabels(["0", "0.1", "0.2"])
    c.set_yticks([0.05, 0.15, 0.25], minor=True)
    c.spines["left"].set_bounds(0.0, Y1_)
    c.set_xlabel(r"coverage $C$ at $t=1{,}000$", fontsize=FS["label"], labelpad=1.5)
    c.set_ylabel(r"exploitation error $\varepsilon$", fontsize=FS["label"], labelpad=2)
    better = c.annotate("better", xy=(0.60, 0.945), xytext=(0.43, 0.845), xycoords="axes fraction", fontsize=FS["tick"],
                        color="0.35", ha="center", va="center",
                        arrowprops=dict(arrowstyle="-|>", color="0.45", lw=0.8, shrinkA=1.5, shrinkB=0))
    info["medians"] = {m: {"coverage": med[m][0], "error": med[m][1], "n": int(len(pts[m]))} for m in med}
    info["front"] = [m for m in med if med[m] in front]
    info["below_frame"] = {m: int((P[:, 1] > Y1_).sum()) for m, P in pts.items() if (P[:, 1] > Y1_).any()}

    heads = []
    for k, ax in axs.items():
        ax.tick_params(labelsize=FS["tick"], length=2.6, width=0.6, pad=2)
        ax.tick_params(which="minor", length=1.5, width=0.45)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        x0, _x1 = BOXES[k]
        heads.append(fig.text((x0 - 41.0) / W, (TOP + 4.0) / H, k, fontproperties=C.bold(FS["letter"]), ha="left",
                              va="bottom"))
    handles = [plt.Line2D([], [], color=MCOL[m], lw=1.8, label=MNAME[m]) for m in METHODS]
    leg = fig.legend(handles=handles, loc="upper center", ncol=5, fontsize=FS["legend"], frameon=False,
                     bbox_to_anchor=(0.5, 1.0), borderaxespad=0.1, handlelength=1.3, handletextpad=0.45,
                     columnspacing=1.1)
    fig.savefig(out)
    info["overlaps"] = _overlaps(fig, axs, curves, laws + [better], heads, leg)
    plt.close(fig)
    return info


def _overlaps(fig, axs, curves, in_axes_texts, heads, leg) -> list[str]:
    """Text boxes (display px) that meet another text box, a drawn curve or the budget line of their panel."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    box = lambda t: t.get_window_extent(r)  # noqa: E731
    out = []
    every = list(in_axes_texts) + list(heads) + list(leg.get_texts())
    for ax in axs.values():
        inside = lambda tl, lim: min(lim) - 1e-9 <= tl <= max(lim) + 1e-9  # noqa: E731
        every += [ax.xaxis.label, ax.yaxis.label]
        every += [t for t, v in zip(ax.get_xticklabels(), ax.get_xticks()) if t.get_text() and inside(v, ax.get_xlim())]
        every += [t for t, v in zip(ax.get_yticklabels(), ax.get_yticks()) if t.get_text() and inside(v, ax.get_ylim())]
    boxes = [(t.get_text(), box(t)) for t in every]
    for i, (ta, ba) in enumerate(boxes):
        if not (ba.x0 >= -0.5 and ba.y0 >= -0.5 and ba.x1 <= fig.bbox.x1 + 0.5 and ba.y1 <= fig.bbox.y1 + 0.5):
            out.append(f"off the page: {ta!r}")
        for tb, bb in boxes[i + 1:]:
            if ba.overlaps(bb):
                out.append(f"text on text: {ta!r} / {tb!r}")
    for k in "AB":
        ax = axs[k]
        own = [t for t in in_axes_texts if t.axes is ax]
        lines = list(curves[k]) + [(np.array([PR.AGN_BUDGET] * 2), np.array(ax.get_ylim()))]
        for t in own:
            bb = box(t)
            for xs, ys in lines:
                # dense sampling of the polyline in display coordinates
                xy = ax.transData.transform(np.column_stack([xs, ys]))
                for p, q in zip(xy[:-1], xy[1:]):
                    seg = p + np.linspace(0, 1, 12)[:, None] * (q - p)
                    if ((seg[:, 0] >= bb.x0) & (seg[:, 0] <= bb.x1) & (seg[:, 1] >= bb.y0) & (seg[:, 1] <= bb.y1)).any():
                        out.append(f"curve through text: {t.get_text()!r} in {k}")
                        break
                else:
                    continue
                break
    return sorted(set(out))


def main() -> None:
    out = Path(sys.argv[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    info = draw(out)
    from scripts.paper.prx_figures.evals import truetype_fonts

    print("fonts re-embedded as TrueType:", truetype_fonts.fix(str(out)))
    print(json.dumps({k: v for k, v in info.items() if k != "overlaps"}, indent=1))
    print("overlaps:", info["overlaps"] or "none")


if __name__ == "__main__":
    main()
