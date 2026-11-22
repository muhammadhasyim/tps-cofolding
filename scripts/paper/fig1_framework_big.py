#!/usr/bin/env python
"""Figure 1 of the paper (``fig_framework.pdf``), compact, with every label at least at the caption size.

The caption is ``\\small`` in a 10-pt document (9 pt). This builder draws the six panels of ``fig1_realdata.py``
(whose data stages and constants it imports, unchanged) on 6.75 in x 4.45 in (half the text height), printed at
scale 1.0: tick labels 9 pt, axis labels, annotations and titles 9.5 pt, panel letters 10.5 pt bold. Three rows:

    A shooting move | B replica exchange
    C path sampling with OPES | D against experiment and training data (two plots)
    E case studies (three targets, surface + structure each) | F trade-off (with the method key)

22 Nov 2026, the user's comments on the caption: panel D loses its third plot (minor-state free energy) and the room
goes to the four plots of C and D ("Drop the panel D(right) ... make more room for Panel C and D as a whole"); the
reference states of E are drawn so that they show ("dots, I can't see the dots??": they were 10-pt ink dots on the
dark floor of each basin); and F keeps the trade-off of the methods alone ("No need to visualize the push by better
compute and CVs"): the outer arc and its arrow are gone, and the front is dashed like the Pareto front of Figure 3.

    PYTHONPATH=src:. python -m scripts.paper.fig1_framework_big plot --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.paper.fig1_realdata import (  # noqa: F401  (data and constants of the original builder)
    BANDS, CASE_INSET_RENDER, CASE_LIMITS, CASE_PATH, CASE_SURFACE, CASES, CV_X, DATA, DOM_I, DOM_REST, FES_CELL,
    INSET_ARROWS, INSETS, RENDERS, REPO, SADDLES, STATES, THERMO, kabsch_onto, log,
)

FW = 6.75
TK, LB, AN, TT, LT = 9.0, 9.5, 9.5, 9.5, 10.5  # tick, axis label, annotation, title, panel letter (pt)
#: tops of the three rows (inches from the top of the figure) and the figure height
ROW = (0.0, 1.45, 3.0)
#: 22 Nov 2026 (the user: "Update Figure 1 panels as well for their structure visualizations!"): the structure images
#: in the perfect_viz look. Panel A: ``fig1_renders.py`` re-run by ``perfect_rerender_fig1.py`` (same frames as the
#: stored renders). Panel E: the state panels of the case-study figures (chignolin state 2, MAP2K1 state 2, the
#: half-open state of EF-Tu), since the old thumbnails cannot be rendered again (their structure dumps are pruned).
PERFECT = REPO / "outputs/analysis/perfect_look_20261122"
RENDERS = PERFECT / "fig1/renders_perfect"
CASE_PANEL = {"chignolin": PERFECT / "cases/insets/path_chignolin_mis_S2", "mek1": PERFECT / "cases/insets/path_mek1_S2",
              "cryptic": PERFECT / "eftu/apo/path_cryptic_S2"}
FH = 4.30
#: breathing room: the layout above is drawn on a canvas KX wider and KY taller with the fonts unchanged, so printed at
#: \textwidth every font shrinks by 1/KX (ticks 8.5 pt, labels 9.0 pt) and the figure prints FH*KY/KX tall (4.75 in)
KX, KY = 1.06, 1.17
#: the motion each case's basin change captures, printed under its structure
MOTION = {"chignolin": "C-strand\nfrays", "mek1": "amine\nturns 54°", "cryptic": "domain I\nswings"}


def plot(out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch

    from scripts.progress_report import paper_target_panels as ptp
    from scripts.progress_report.paper_figures import MCOL, MNAME

    for f_ in sorted(Path.home().joinpath(".local/share/fonts/cmu").glob("cmun*.otf")):
        font_manager.fontManager.addfont(str(f_))
    plt.rcParams.update({"font.family": "serif", "font.serif": ["CMU Serif"], "mathtext.fontset": "cm",
                         "axes.formatter.use_mathtext": True, "axes.linewidth": 0.6, "pdf.fonttype": 42})
    BOLD = font_manager.FontProperties(fname=str(Path.home() / ".local/share/fonts/cmu/cmunbx.otf"), size=LT)
    ink, grey, muted = ptp.INK, "#a3a8a0", "#6b7169"
    fig = plt.figure(figsize=(FW * KX, FH * KY))  # positions below are fractions of the FW x FH layout

    def ax_at(x, top, w, h):
        """Axes ``w`` x ``h`` inches whose top-left corner lies ``x`` in from the left and ``top`` in from the top."""
        return fig.add_axes([x / FW, (FH - top - h) / FH, w / FW, h / FH])

    def ftext(x, top, s, **kw):
        """Figure text at ``x`` in from the left, ``top`` in from the top."""
        return fig.text(x / FW, (FH - top) / FH, s, **kw)

    def head(x, top, letter, title=""):
        ftext(x, top + 0.15, letter, va="baseline", fontproperties=BOLD, color="black")
        if title:
            ftext(x + 0.18, top + 0.15, title, fontsize=TT, va="baseline", color=ink)

    def tidy(ax, xl="", yl="", xpad=1.0, ypad=1.0):
        ax.tick_params(labelsize=TK, length=2.2, pad=1.2, width=0.6)
        ax.tick_params(which="minor", length=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if xl:
            ax.set_xlabel(xl, fontsize=LB, labelpad=xpad)
        if yl:
            ax.set_ylabel(yl, fontsize=LB, labelpad=ypad)

    def show_render(ax_, name):
        ax_.imshow(plt.imread(RENDERS / f"{name}.png"))
        ax_.set_aspect("equal", adjustable="box")
        ax_.axis("off")

    def bands(ax, vertical=True):
        for lo, hi, col in BANDS:
            (ax.axvspan if vertical else ax.axhspan)(lo, hi, color=col, lw=0, zorder=0)

    # ================================================================== A  a shooting move
    R = ROW[0]
    head(0.0, R, "A", "A shooting move")
    Z = {"early_k": 76, "middle_k": 114, "early_V_old_kT": -10.0979, "early_V_new_kT": 2.581,
         "early_acceptance": 0.0, "middle_V_old_kT": -10.0979, "middle_V_new_kT": -10.389, "middle_acceptance": 1.0}
    try:  # the run's own numbers when shoot.npz is a real archive (it may be a restored tar shard, or absent)
        z_ = np.load(DATA / "shoot.npz")
        Z = {k: float(z_[k]) for k in Z}
    except Exception:  # noqa: BLE001  (the values fig1_realdata.py logs for the renders)
        pass
    cols = json.loads((RENDERS / "renders.json").read_text())["cols"]
    moves = [("middle", "accept"), ("early", "reject")]  # the later shoot first, so no branch crosses a frame
    AW = 2.6                        # width of panel A
    LW_ = 0.5                       # label column
    cw_ = (AW - LW_) / len(cols)    # column pitch
    bw, rh = cw_ - 0.09, 0.26       # frame size; the gap carries the step arrow
    rows_y = [R + 0.35, R + 0.63, R + 1.05]

    def box(col, row):
        return ax_at(LW_ + col * cw_, rows_y[row], bw, rh)

    def squiggle(pts, col, amp=0.007, wl=0.022, lw=0.6):
        """A wavy arrow along the polyline ``pts`` (inches from the left and from the top), with a head at the end."""
        pts = np.asarray(pts, float) * [1, -1] + [0, FH]
        seg = np.diff(pts, axis=0)
        lens = np.hypot(*seg.T)
        s_ = np.linspace(0.0, lens.sum() - 0.026, max(int(lens.sum() / 0.002), 20))
        cum = np.concatenate([[0], np.cumsum(lens)])
        i = np.clip(np.searchsorted(cum, s_, side="right") - 1, 0, len(seg) - 1)
        u = seg[i] / lens[i, None]
        base = pts[i] + u * (s_ - cum[i])[:, None]
        off = amp * np.sin(2 * np.pi * s_ / wl) * np.minimum(1.0, np.minimum(s_, s_[-1] - s_) / wl)
        xy = base + np.stack([-u[:, 1], u[:, 0]], 1) * off[:, None]
        fig.add_artist(Line2D(xy[:, 0] / FW, xy[:, 1] / FH, color=col, lw=lw, solid_capstyle="round"))
        tip, ue = pts[-1], seg[-1] / lens[-1]
        nrm = np.array([-ue[1], ue[0]])
        hd = np.array([tip, tip - 0.03 * ue + 0.013 * nrm, tip - 0.03 * ue - 0.013 * nrm])
        fig.add_artist(plt.Polygon(hd / [FW, FH], closed=True, color=col, lw=0, transform=fig.transFigure))

    def step_arrows(row, c_from):
        y = rows_y[row] + rh / 2
        for c in range(c_from, len(cols) - 1):
            squiggle([(LW_ + c * cw_ + bw + 0.008, y), (LW_ + (c + 1) * cw_ - 0.006, y)], muted)

    for c, k in enumerate(cols):
        show_render(box(c, 0), f"A_path_{k}")
        lab = r"$\mathbf{x}_0$" if k == 0 else (r"$\mathbf{x}_L$" if k == cols[-1] else rf"$\mathbf{{x}}_{{{k}}}$")
        ftext(LW_ + c * cw_ + bw / 2, R + 0.315, lab, fontsize=AN, ha="center", va="baseline")
    step_arrows(0, 0)
    ftext(0.0, rows_y[0] + rh / 2, "path", fontsize=AN, color=ink, va="center")
    for r, (name, verdict) in enumerate(moves, start=1):
        k = int(Z[f"{name}_k"])
        c0 = cols.index(k)
        for c in range(c0 + 1, len(cols)):
            show_render(box(c, r), f"A_{name}_{cols[c]}")
        xa_ = LW_ + c0 * cw_ + bw / 2
        yb_ = rows_y[r] + rh / 2
        squiggle([(xa_, rows_y[0] + rh + 0.01), (xa_, yb_), (LW_ + (c0 + 1) * cw_ - 0.006, yb_)], DOM_I, lw=0.7)
        step_arrows(r, c0 + 1)
        ftext(0.0, yb_, f"shoot\n$k$ = {k}", fontsize=AN, color=DOM_I, va="center", linespacing=1.0)
        dv = float(Z[f"{name}_V_new_kT"] - Z[f"{name}_V_old_kT"])
        col_ = "#1f9d63" if verdict == "accept" else "#b8452c"
        ftext(AW, rows_y[r] + rh + 0.005, f"$\\Delta V$ = {dv:+.1f}".replace("-", "−") + f", {verdict}",
              fontsize=AN, color=col_, ha="right", va="top")

    # ================================================================== C  replica exchange
    xC = 2.78
    head(xC, R, "B", "Replica exchange")
    L = np.load(DATA / "ladder.npz")
    gam, sacc, nwalk = L["gamma"], L["swap_acc"], L["walkers"]
    al = ax_at(xC, R + 0.2, 1.02, 1.22)
    al.axis("off")
    al.set_xlim(0, 1)
    al.set_ylim(-1.6, 6.7)
    r0, r1 = 0.38, 0.62
    for y, rung in ((0, 0), (1, 1), (2, 2), (4, len(gam) - 2), (5, len(gam) - 1)):
        al.plot([r0, r1], [y, y], color=ink, lw=0.8)
        n = int(min(nwalk[rung], 5))
        al.scatter(np.linspace(r0 + 0.03, r1 - 0.03, n) if n > 1 else [0.5 * (r0 + r1)], [y + 0.25] * n, s=5,
                   color=DOM_I, lw=0, zorder=3)
        if y in (0, 1, 4):
            al.annotate("", xy=(r1 + 0.06, y + 0.9), xytext=(r1 + 0.06, y + 0.1),
                        arrowprops=dict(arrowstyle="<->", color=DOM_REST, lw=0.7, mutation_scale=5,
                                        shrinkA=0, shrinkB=0))
    al.scatter([0.5 * (r0 + r1)] * 3, [2.7, 3.0, 3.3], s=2, color=muted, lw=0)
    al.text(r0 - 0.04, 0, "γ = 1", fontsize=AN, color=ink, ha="right", va="center")
    al.text(r0 - 0.04, 5, f"{gam[-1]:.1f}", fontsize=AN, color=ink, ha="right", va="center")
    al.text(0.5 * (r0 + r1), -1.15, "the model", fontsize=AN, color=muted, ha="center", va="center")
    al.text(0.5 * (r0 + r1), 6.2, f"{len(gam)} replicas", fontsize=AN, color=muted, ha="center", va="center")
    al.text(r1 + 0.11, 1.0, f"swap\n{np.median(sacc):.2f}", fontsize=AN, color=DOM_REST, va="center",
            linespacing=1.0)
    V = np.load(DATA / "visits.npz")
    exv = V["ex"] * 10
    xcv = 0.5 * (exv[1:] + exv[:-1])
    ptop, ph = R + 0.27, 0.72
    px, pw = xC + 1.5, 0.95
    ax = ax_at(px, ptop, pw, ph)
    bands(ax)
    for m, ls_ in (("iid", "-"), ("opes_explore", (0, (2.6, 1.6))), ("composite_explore", "-")):
        h = V[f"h_{m}"] / float(V[f"n_{m}"])
        ax.semilogy(xcv, np.where(h > 0, h, np.nan), color=MCOL[m], lw=0.9, ls=ls_)
    ax.set_xlim(0, 16.5)
    ax.set_ylim(1e-6, 0.3)
    ax.set_yticks([1e-5, 1e-3, 1e-1])
    ax.set_xticks([0, 8, 16])
    tidy(ax, "", "samples")
    # the key, on the heading line
    for xk, (lab_, m_) in zip((4.25, 4.83, 5.85), (("i.i.d.", "iid"), ("replica exch.", "composite_explore"),
                                                    ("OPES only", "opes_explore"))):
        ftext(xk, R + 0.15, ("– – " if m_ == "opes_explore" else "— ") + lab_, fontsize=AN, color=MCOL[m_],
              va="baseline")
    fx = px + pw + 0.36
    ax2 = ax_at(fx, ptop, FW - fx - 0.03, ph)
    bands(ax2)
    F = np.load(DATA / "fes.npz")
    xcf = 0.5 * (F["gx"][1:] + F["gx"][:-1]) * 10

    def marginal(f2):
        with np.errstate(divide="ignore", invalid="ignore"):
            p_ = np.nansum(np.where(np.isfinite(f2), np.exp(-f2), 0.0), axis=0)
            f1 = -np.log(p_)
        return f1 - np.nanmin(f1[np.isfinite(f1)])

    ax2.plot(xcf, marginal(F["f_iid"]), color=MCOL["iid"], lw=0.9, zorder=3)
    f_rw, col_rw = marginal(np.load(DATA / "fes_ladder.npz")["f"]), MCOL["composite_explore"]
    ax2.plot(xcf, f_rw, color=col_rw, lw=0.9, zorder=2)
    ax2.text(0.6, 27.5, "MBAR", fontsize=AN, color=col_rw, ha="left", va="top")
    ax2.set_xlim(0, 16.5)
    ax2.set_ylim(0, 28)
    ax2.set_xticks([0, 8, 16])
    ax2.set_yticks([0, 10, 20])
    tidy(ax2, "", r"$F_\theta$")
    # one x label for the two plots
    ftext(0.5 * (px + FW - 0.03), ptop + ph + 0.36, "pocket RMSD (Å)", fontsize=LB, color="black", ha="center",
          va="baseline")

    # ================================================================== E  case studies
    R = ROW[2]
    head(0.0, R, "E")
    cw = 1.585

    def mark_xy(P_, B, key):
        if not isinstance(key, str):
            return tuple(key)
        at = next(m for m in P_["marks"] if m["key"] == key)["at"]
        sx, sy = ptp.sc(B["cv_x"]), ptp.sc(B["cv_y"])
        if at[0] == "basin":
            c = B["basins"][at[1] - 1]["centre"]
            return (c[0] * sx, c[1] * sy)
        if at[0] == "region":
            c = B["cells"]["iid"]["regions"][at[1]]["median"]
            return (c[0] * sx, c[1] * sy)
        if at[0] == "stop":
            return tuple(ptp.notes(at[1])["stops"][at[2]]["map_point_A"])
        nn = ptp.notes(at[1])
        return (nn[at[2]], nn[at[3]])

    ticks = {"chignolin": ([5, 7], [2, 5, 8]), "mek1": ([0.5, 1.0], [0.7, 0.9]), "cryptic": ([0, 10], [22, 24])}
    for j, (t, title, key, (xl, yl)) in enumerate(CASES):
        P_ = ptp.PANELS[t]
        x0 = j * cw
        sx0, sw, stop, sh = x0 + 0.43, 0.6, R + 0.22, 0.68   # surface
        ix0 = sx0 + sw + 0.03
        iw = x0 + cw - ix0 - 0.02                            # structure
        ftext(0.5 * (sx0 + ix0 + iw), R + 0.15, title, fontsize=TT, ha="center", va="baseline", color=ink)
        spec = P_["insets"][key]
        B = json.loads((ptp.BFES / f"{t}.json").read_text())
        d_ins = json.loads((INSETS / f"{spec['stem']}.json").read_text())
        img = plt.imread(INSETS / d_ins["png"])
        if t in CASE_PANEL:  # the case-study figure's panel of this state, in the perfect_viz look
            d_ins = json.loads(CASE_PANEL[t].with_suffix(".json").read_text())
            img = plt.imread(CASE_PANEL[t].parent / d_ins["png"])
            # cut to what is drawn (the panel shares its frame with the other states of its figure), arrows moved with it
            ys_, xs_ = np.nonzero(img[..., 3] > 0.03)
            x0_, y0_ = max(xs_.min() - 6, 0), max(ys_.min() - 6, 0)
            img = img[y0_:ys_.max() + 7, x0_:xs_.max() + 7]
            d_ins = {"arrows": [{**a, "from": [a["from"][0] - x0_, a["from"][1] - y0_], "to": [a["to"][0] - x0_, a["to"][1] - y0_]}
                                for a in d_ins.get("arrows", []) if a.get("kind") != "axis"]}
        elif t in CASE_INSET_RENDER:
            img = plt.imread(SADDLES / "renders" / CASE_INSET_RENDER[t])
            d_ins = {"arrows": []}
        ih, iw_px = img.shape[:2]
        ai = ax_at(ix0, R + 0.22, iw, 0.68)
        ai.imshow(img)
        ai.set_xlim(0, iw_px)
        ai.set_ylim(ih, 0)
        ai.set_aspect("equal", adjustable="datalim")
        ai.axis("off")
        extra = [] if t in CASE_INSET_RENDER or t in CASE_PANEL else \
            [{"from": a0, "to": a1, "rad": rr_} for a0, a1, rr_ in INSET_ARROWS.get(spec["stem"], [])]
        for arw in d_ins["arrows"] + extra:
            f0, f1 = np.array(arw["from"]), np.array(arw["to"])
            if arw.get("kind") == "spin":
                c_ = f0 + 0.75 * (f1 - f0)
                n_ = np.array([-(f1 - f0)[1], (f1 - f0)[0]]) / np.linalg.norm(f1 - f0)
                f0, f1 = c_ - 0.09 * iw_px * n_, c_ + 0.09 * iw_px * n_
                rad = 0.9
            else:
                rad = float(arw.get("rad", 0.0))
            ai.add_patch(FancyArrowPatch(tuple(f0), tuple(f1), arrowstyle="-|>,head_length=2.8,head_width=1.5",
                                         connectionstyle=f"arc3,rad={rad}", lw=0.9, color=ptp.ARROW, shrinkA=0,
                                         shrinkB=0, zorder=5))
        ax = ax_at(sx0, stop, sw, sh)
        method, cap = CASE_SURFACE.get(t, (P_["method"], P_.get("cap", ptp.CAP)))
        f2 = ptp.arr(B["cells"][method]["f_hi"])
        bx, by = ptp.sc(B["cv_x"]), ptp.sc(B["cv_y"])
        nh = f2.shape[0]
        gxs = np.linspace(B["x"][0] * bx, B["x"][1] * bx, nh + 1)
        gys = np.linspace(B["y"][0] * by, B["y"][1] * by, nh + 1)
        gxc, gyc = 0.5 * (gxs[1:] + gxs[:-1]), 0.5 * (gys[1:] + gys[:-1])
        tidy(ax, xl, {"mek1": "ligand–\npocket (Å)", "chignolin": "D3 N–T8\nO (Å)"}.get(t, yl), ypad=2.5)
        ax.yaxis.label.set_linespacing(1.0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(True)
        doc_, route_ = (json.loads((STATES / f"{t}{s_}.json").read_text()) for s_ in ("", "_route"))
        steps_ = []
        for st in route_["steps"]:
            e = next(e for e in doc_["edges"] if [e["from"], e["to"]] == st["edge"])
            path_ = np.array(e["string_xy"])[:: 1 if st["forward"] else -1]
            steps_.append({"path": path_.tolist(), "ts": [x_["xy"] for x_ in e["transition_states"]]})
        if steps_:
            pts = [tuple(steps_[0]["path"][0])] + [tuple(st["path"][-1]) for st in steps_]
        else:
            pts = [mark_xy(P_, B, k_) for k_ in CASE_PATH[t]]
        q = pts[-1] if t in CASE_INSET_RENDER and steps_ else mark_xy(P_, B, spec["mark"])
        low = np.isfinite(f2) & (f2 <= cap)
        ax.contourf(gxc, gyc, np.where(low, f2, np.nan), levels=np.linspace(0, cap, 25), cmap=ptp.FES_CMAP, zorder=1)
        ax.contour(gxc, gyc, np.where(low, f2, np.nan), levels=np.arange(2.0, cap + 1e-6, 2.0 if cap <= 16 else 4.0),
                   colors=[ink], linewidths=0.25, alpha=0.45, zorder=2)
        jj, ii = np.nonzero(low)
        allx = [gxc[ii].min(), gxc[ii].max()] + [p_[0] for p_ in pts]
        ally = [gyc[jj].min(), gyc[jj].max()] + [p_[1] for p_ in pts]
        mx, my = 0.08 * (max(allx) - min(allx)), 0.08 * (max(ally) - min(ally))
        xlim_, ylim_ = (min(allx) - mx, max(allx) + mx), (min(ally) - my, max(ally) + my)
        if t in CASE_LIMITS:
            xlim_, ylim_ = CASE_LIMITS[t][0], (1.5, 9.0)
        ax.set_xticks([v for v in ticks[t][0] if xlim_[0] <= v <= xlim_[1]])
        ax.set_yticks([v for v in ticks[t][1] if ylim_[0] <= v <= ylim_[1]])
        ax.set_xlim(*xlim_)
        ax.set_ylim(*ylim_)
        for st in steps_:
            P = np.array(st["path"])
            ax.plot(P[:-2, 0], P[:-2, 1], color=ptp.ARROW, lw=0.8, zorder=7, solid_capstyle="round")
            ax.add_patch(FancyArrowPatch(tuple(P[-4]), tuple(P[-1]), arrowstyle="-|>,head_length=3.0,head_width=1.7",
                                         lw=0.8, color=ptp.ARROW, shrinkA=0, shrinkB=1.5, zorder=7))
            for sx_, sy_ in st["ts"]:
                ax.text(sx_, sy_, "‡", ha="center", va="center", fontsize=AN, color="#c0392b", zorder=9,
                        bbox=dict(boxstyle="round,pad=0.02", fc="white", ec="none", alpha=0.85),
                        path_effects=[pe.withStroke(linewidth=1.6, foreground="white")])
        if not steps_:
            for p0, p1 in zip(pts[:-1], pts[1:]):
                ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>,head_length=3.0,head_width=1.7",
                                             connectionstyle="arc3,rad=0.25", lw=0.8, color=ptp.ARROW, shrinkA=2.5,
                                             shrinkB=3.0, zorder=7))
        # the reference state: an ink dot inside a white ring, which shows on the dark floor of the basin
        ax.scatter([pts[0][0]], [pts[0][1]], s=20, facecolor=ink, edgecolor="white", lw=0.9, zorder=9, clip_on=False)
        ax.scatter([q[0]], [q[1]], s=16, facecolor="white", edgecolor=ptp.ARROW, lw=0.8, zorder=8, clip_on=False)

    # ================================================================== D  the trade-off (schematic) and the key
    xD = 3 * cw + 0.03
    head(xD, R, "F", "Trade-off")
    dx0 = xD + 0.2
    ax = ax_at(dx0, R + 0.24, 0.72, 0.72)
    th = np.linspace(0.0, np.pi / 2, 200)
    RF = 0.92  # radius of the front; the methods keep their places relative to it (the front was at 0.78)
    ax.plot(RF * np.cos(th), RF * np.sin(th), color=grey, lw=0.9, ls=(0, (2.6, 1.8)), zorder=1)
    #: where each method sits on the trade-off, in the order of the measured medians over the eight targets
    spots = {"iid": (1.42, 0.78), "opes_metad": (0.98, 0.78), "composite_metad": (0.72, 0.68),
             "opes_explore": (0.45, 0.78), "composite_explore": (0.18, 0.70)}
    for m, (t_, r_) in spots.items():
        r_ = r_ * RF / 0.78
        ax.scatter(r_ * np.cos(t_), r_ * np.sin(t_), s=22, color=MCOL[m], edgecolor="white", lw=0.5, zorder=3)
    ax.set_xlim(0, 1.08)
    ax.set_ylim(0, 1.08)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for xy in ((1.08, 0), (0, 1.08)):
        ax.annotate("", xy=xy, xytext=(0, 0), annotation_clip=False,
                    arrowprops=dict(arrowstyle="-|>", color=ink, lw=0.6, mutation_scale=6))
    ax.set_xlabel("exploration", fontsize=LB, labelpad=1.5)
    ax.set_ylabel("exploitation", fontsize=LB, labelpad=1.5)
    # the key of the methods (shared with C: replica exch. = Comp. Explore, OPES only = OPES Explore)
    kx = dx0 + 0.78
    for i, m in enumerate(spots):
        y_ = R + 0.3 + 0.168 * i
        fig.add_artist(Line2D([(kx + 0.03) / FW], [(FH - y_) / FH], marker="o", ms=4.2, color=MCOL[m], lw=0))
        ftext(kx + 0.09, y_, MNAME[m].replace("Composite", "Comp."), fontsize=AN, color=MCOL[m], va="center")

    # ================================================================== B  path sampling with OPES
    R = ROW[1]
    head(0.0, R, "C", "Path sampling with OPES")
    C = np.load(DATA / "chain.npz")
    steps, cv, rounds = C["steps"], C["cv"].astype(float), C["rounds"]
    btop, bh = R + 0.26, 0.9
    tx, tw = 0.50, 1.08
    ax = ax_at(tx, btop, tw, bh)
    ax.plot(steps, cv[:, CV_X] * 10.0, color=ink, lw=0.35)
    bands(ax, vertical=False)
    pts = [(r_, cv[steps == r_][0, CV_X] * 10.0) for r_ in rounds]
    ax.scatter(*zip(*pts), s=10, color=DOM_I, zorder=3, lw=0)
    ax.set_xlim(0, steps[-1])
    ax.set_xticks([0, 3000, 6000])
    ax.set_ylim(0, 18)
    ax.set_yticks([0, 8, 16])
    tidy(ax, "MC round", "pocket\nRMSD (Å)")
    ax.yaxis.label.set_linespacing(1.0)
    U = np.load(DATA / "buildup.npz")
    x, fv, rr, vv = U["x"] * 10, U["f"], U["rounds"], U["v"]
    show = [i for i, r_ in enumerate(rr) if int(r_) in (150, 325, 975, 1500, 3575) or i == len(rr) - 1]
    bx0, bw0 = 1.92, 1.20
    ax = ax_at(bx0, btop, bw0, bh)
    bands(ax)
    tcm = LinearSegmentedColormap.from_list("t", ["#e2c98f", "#b07a22", "#4f3209"])
    for j, i in enumerate(show):
        ax.plot(x, fv + vv[i], color=tcm(j / (len(show) - 1)), lw=0.8)
    ax.plot(x, fv, color=ink, lw=1.1)
    i0 = int(np.argmin(np.abs(x - 3.0)))
    ax.annotate("", xy=(x[i0], (fv + vv[show[-1]])[i0] - 1.0), xytext=(x[i0], fv[i0] + 0.8),
                arrowprops=dict(arrowstyle="-|>", color=tcm(0.75), lw=0.9, mutation_scale=7))
    ax.text(0.4, 47.0, "deposit $V_t$", fontsize=AN, color=tcm(0.75), va="top", ha="left")
    at = int(np.argmin(np.abs(x - 11.0)))
    ax.text(x[at], fv[at] - 2.0, r"$F_\theta$", fontsize=AN, color=ink, va="top", ha="center")
    ax.text(16.3, 38.5, r"$F_\theta+V_t$", fontsize=AN, color=tcm(1.0), va="top", ha="right")
    ax.set_xlim(0, 16.5)
    ax.set_ylim(0, 47)
    ax.set_xticks([0, 8, 16])
    ax.set_yticks([0, 20, 40])
    tidy(ax, "pocket RMSD (Å)")

    # ================================================================== F  against experiment and the training set
    xF = 3.32
    head(xF, R, "D")
    ftop, fh = btop, bh
    M = np.load(DATA / "motions.npz")
    domI = M["moving"].astype(bool)
    sx0, sw = xF + 0.50, 1.04
    ax = ax_at(sx0, ftop, sw, fh)
    ftext(sx0 + sw / 2, R + 0.15, "domain motion", fontsize=AN, color=muted, ha="center", va="baseline",
          style="italic")
    ok = M["ok"]
    ax.scatter(M["crystal_A"][ok & ~domI], M["model_A"][ok & ~domI], s=2.5, color=DOM_REST, lw=0)
    ax.scatter(M["crystal_A"][domI], M["model_A"][domI], s=2.5, color=DOM_I, lw=0)
    lim = 65.0
    ax.plot([0, lim], [0, lim], color=grey, lw=0.5, ls=(0, (2.5, 1.8)))
    ax.set_xticks([0, 60])
    ax.set_yticks([0, 60])
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.text(3, 63, rf"$\rho$ = {float(M['spearman_moving']):.2f}", fontsize=AN, color=DOM_I, va="top")
    tidy(ax, "crystal shift (Å)", "model shift (Å)")

    E = json.loads((REPO / "outputs/analysis/experiment_check/fig_experiment.json").read_text())
    #: (label, colour, offset in points, ha, va, anchor) of each EF-Tu state
    short = {"EF-Tu compact": ("compact", DOM_REST, (2, 2), "left", "bottom", "centre"),
             "EF-Tu half-open": ("half-open", ptp.ARROW, (-3, 2.5), "right", "center", "left"),
             "EF-Tu open": ("open", "#5b2a86", (0, -2), "center", "top", "bottom")}
    tx0 = sx0 + sw + 0.50
    tw0 = FW - tx0 - 0.03
    ax = ax_at(tx0, ftop, tw0, fh)
    ftext(tx0 + tw0 / 2, R + 0.15, "EF-Tu vs training", fontsize=AN, color=muted, ha="center", va="baseline",
          style="italic")
    ax.axvspan(0.8, 3.0, color="#f1f2ee", lw=0, zorder=0)
    ax.text(0.85, 46, "memorized", fontsize=AN, color=muted, va="top")
    for ptn in E["points"]:
        if ptn["label"] not in short:
            continue
        tr, cr = ptn["train"], ptn["crystal"]
        name, col, off, ha_, va_, where = short[ptn["label"]]
        ax.errorbar([tr[1]], [cr[1]], xerr=[[tr[1] - tr[0]], [tr[2] - tr[1]]], yerr=[[cr[1] - cr[0]], [cr[2] - cr[1]]],
                    fmt="o", ms=3.5, color=col, lw=0.7, capsize=0)
        anchor = {"left": (tr[0], cr[1]), "centre": (tr[1], cr[1]), "bottom": (tr[1], cr[0])}[where]
        ax.annotate(name, anchor, xytext=off, textcoords="offset points", fontsize=AN, color=col, ha=ha_, va=va_)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([1, 3, 10])
    ax.set_xticklabels(["1", "3", "10"])
    ax.set_yticks([1, 10])
    ax.set_yticklabels(["1", "10"])
    ax.minorticks_off()
    ax.set_xlim(0.8, 15)
    ax.set_ylim(0.55, 50)
    tidy(ax, "to training (Å)", "to crystal (Å)")

    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig_framework.pdf", dpi=400)
    fig.savefig(out / "fig_framework.png", dpi=200)
    plt.close(fig)
    log(f"wrote {out / 'fig_framework.pdf'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("plot")
    pl.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    plot(args.out)


if __name__ == "__main__":
    main()
