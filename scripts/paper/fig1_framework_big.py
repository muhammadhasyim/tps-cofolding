#!/usr/bin/env python
"""Figure 1 of the paper (``fig_framework.pdf``) re-laid out so every label prints at least at the caption size.

The caption is ``\\small`` in a 10-pt document (9 pt). This builder draws the same six panels as
``fig1_realdata.py`` (whose data stages and constants it imports, unchanged) at the house sizes of the other Results
figures: tick labels 9.7 pt, axis labels 10.5 pt, annotations, legends, structure labels and panel titles 10 pt,
panel letters 11 pt bold. The figure is 6.75 in wide (``\\textwidth``) and prints at scale 1.0, in four rows:

    A shooting move | B path sampling with OPES
    C replica exchange | D trade-off
    E case studies (three targets, surface + structure each)
    F against experiment and training data (structures + three plots)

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
TK, LB, AN, TT, LT = 9.7, 10.5, 10.0, 10.0, 11.0  # tick, axis label, annotation, title, panel letter (pt)
#: tops of the four rows (inches from the top of the figure) and the figure height
ROW = (0.0, 2.15, 3.93, 5.55)
FH = 7.25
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
    fig = plt.figure(figsize=(FW, FH))

    def ax_at(x, top, w, h):
        """Axes ``w`` x ``h`` inches whose top-left corner lies ``x`` in from the left and ``top`` in from the top."""
        return fig.add_axes([x / FW, (FH - top - h) / FH, w / FW, h / FH])

    def ftext(x, top, s, **kw):
        """Figure text at ``x`` in from the left, ``top`` in from the top."""
        return fig.text(x / FW, (FH - top) / FH, s, **kw)

    def head(x, top, letter, title):
        ftext(x, top + 0.17, letter, va="baseline", fontproperties=BOLD, color="black")
        ftext(x + 0.2, top + 0.17, title, fontsize=TT, va="baseline", color=ink)

    def tidy(ax, xl="", yl="", xpad=1.5, ypad=2.0):
        ax.tick_params(labelsize=TK, length=2.5, pad=1.5, width=0.6)
        ax.tick_params(which="minor", length=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if xl:
            ax.set_xlabel(xl, fontsize=LB, labelpad=xpad)
        if yl:
            ax.set_ylabel(yl, fontsize=LB, labelpad=ypad)

    def leader(ax_from, xy, x_to, top_to, col):
        a = fig.transFigure.inverted().transform(ax_from.transData.transform(xy))
        fig.add_artist(Line2D([a[0], x_to / FW], [a[1], (FH - top_to) / FH], color=col, lw=0.5, ls=(0, (2.5, 1.5))))

    def show_render(ax_, name):
        f = RENDERS / f"{name}.png"
        ax_.imshow(plt.imread(f))
        ax_.set_aspect("equal", adjustable="box")
        ax_.axis("off")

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
    LW_ = 0.72                      # label column
    cw_ = (3.36 - LW_) / len(cols)  # column pitch
    bw, rh = cw_ - 0.1, 0.37        # frame size; the gap carries the step arrow
    rows_y = [R + 0.47, R + 0.96, R + 1.53]

    def box(col, row):
        return ax_at(LW_ + col * cw_, rows_y[row], bw, rh)

    def squiggle(pts, col, amp=0.009, wl=0.026, lw=0.7):
        """A wavy arrow along the polyline ``pts`` (inches from the left and from the top), with a head at the end."""
        pts = np.asarray(pts, float) * [1, -1] + [0, FH]
        seg = np.diff(pts, axis=0)
        lens = np.hypot(*seg.T)
        s_ = np.linspace(0.0, lens.sum() - 0.03, max(int(lens.sum() / 0.002), 20))
        cum = np.concatenate([[0], np.cumsum(lens)])
        i = np.clip(np.searchsorted(cum, s_, side="right") - 1, 0, len(seg) - 1)
        u = seg[i] / lens[i, None]
        base = pts[i] + u * (s_ - cum[i])[:, None]
        off = amp * np.sin(2 * np.pi * s_ / wl) * np.minimum(1.0, np.minimum(s_, s_[-1] - s_) / wl)
        xy = base + np.stack([-u[:, 1], u[:, 0]], 1) * off[:, None]
        fig.add_artist(Line2D(xy[:, 0] / FW, xy[:, 1] / FH, color=col, lw=lw, solid_capstyle="round"))
        tip, ue = pts[-1], seg[-1] / lens[-1]
        nrm = np.array([-ue[1], ue[0]])
        hd = np.array([tip, tip - 0.036 * ue + 0.015 * nrm, tip - 0.036 * ue - 0.015 * nrm])
        fig.add_artist(plt.Polygon(hd / [FW, FH], closed=True, color=col, lw=0, transform=fig.transFigure))

    def step_arrows(row, c_from):
        y = rows_y[row] + rh / 2
        for c in range(c_from, len(cols) - 1):
            squiggle([(LW_ + c * cw_ + bw + 0.01, y), (LW_ + (c + 1) * cw_ - 0.008, y)], muted)

    for c, k in enumerate(cols):
        show_render(box(c, 0), f"A_path_{k}")
        lab = r"$\mathbf{x}_0$" if k == 0 else (r"$\mathbf{x}_L$" if k == cols[-1] else rf"$\mathbf{{x}}_{{{k}}}$")
        ftext(LW_ + c * cw_ + bw / 2, R + 0.43, lab, fontsize=AN, ha="center", va="baseline")
    step_arrows(0, 0)
    ftext(0.02, rows_y[0] + rh / 2, "path", fontsize=AN, color=ink, va="center")
    for r, (name, verdict) in enumerate(moves, start=1):
        k = int(Z[f"{name}_k"])
        c0 = cols.index(k)
        for c in range(c0 + 1, len(cols)):
            show_render(box(c, r), f"A_{name}_{cols[c]}")
        xa_ = LW_ + c0 * cw_ + bw / 2
        yb_ = rows_y[r] + rh / 2
        squiggle([(xa_, rows_y[0] + rh + 0.01), (xa_, yb_), (LW_ + (c0 + 1) * cw_ - 0.008, yb_)], DOM_I, lw=0.8)
        step_arrows(r, c0 + 1)
        ftext(0.02, yb_, f"shoot\n$k$ = {k}", fontsize=AN, color=DOM_I, va="center", linespacing=1.0)
        dv = float(Z[f"{name}_V_new_kT"] - Z[f"{name}_V_old_kT"])
        col_ = "#1f9d63" if verdict == "accept" else "#b8452c"
        ftext(LW_ + (len(cols) - 1) * cw_ + bw, rows_y[r] + rh + 0.03,
              f"$\\Delta V$ = {dv:+.1f}".replace("-", "−") + f", {verdict}", fontsize=AN, color=col_,
              ha="right", va="top")

    # ================================================================== B  path sampling with OPES
    xB = 3.52
    head(xB, R, "B", "Path sampling with OPES")
    C = np.load(DATA / "chain.npz")
    steps, cv, rounds = C["steps"], C["cv"].astype(float), C["rounds"]
    tx, tw, ttop, th_ = xB + 0.5, 1.2, R + 0.86, 0.72
    ax = ax_at(tx, ttop, tw, th_)
    ax.plot(steps, cv[:, CV_X] * 10.0, color=ink, lw=0.4)
    for lo, hi, col in BANDS:
        ax.axhspan(lo, hi, color=col, lw=0, zorder=0)
    pts = [(r_, cv[steps == r_][0, CV_X] * 10.0) for r_ in rounds]
    ax.scatter(*zip(*pts), s=16, color=DOM_I, zorder=3, lw=0)
    ax.set_xlim(0, steps[-1])
    ax.set_xticks([0, 3000, 6000])
    ax.set_ylim(0, 18)
    ax.set_yticks([0, 8, 16])
    tidy(ax, "MC round", "pocket\nRMSD (Å)")
    ax.yaxis.label.set_linespacing(1.0)
    for i, (r_, yv) in enumerate(pts):
        cx = tx + tw * (0.17 + 0.33 * i)
        a2 = ax_at(cx - 0.2, R + 0.29, 0.4, 0.46)
        show_render(a2, f"B_state_{i}")
        leader(ax, (r_, yv), cx, R + 0.75, DOM_I)
    U = np.load(DATA / "buildup.npz")
    x, fv, rr, vv = U["x"] * 10, U["f"], U["rounds"], U["v"]
    show = [i for i, r_ in enumerate(rr) if int(r_) in (150, 325, 975, 1500, 3575) or i == len(rr) - 1]
    bx0 = xB + 2.0
    ax = ax_at(bx0, R + 0.32, FW - bx0 - 0.03, ttop + th_ - R - 0.32)
    for lo, hi, col in BANDS:
        ax.axvspan(lo, hi, color=col, lw=0, zorder=0)
    tcm = LinearSegmentedColormap.from_list("t", ["#e2c98f", "#b07a22", "#4f3209"])
    for j, i in enumerate(show):
        ax.plot(x, fv + vv[i], color=tcm(j / (len(show) - 1)), lw=0.9)
    ax.plot(x, fv, color=ink, lw=1.3)
    i0 = int(np.argmin(np.abs(x - 3.0)))
    ax.annotate("", xy=(x[i0], (fv + vv[show[-1]])[i0] - 1.0), xytext=(x[i0], fv[i0] + 0.8),
                arrowprops=dict(arrowstyle="-|>", color=tcm(0.75), lw=1.0, mutation_scale=8))
    ax.text(0.4, 36.0, "deposit $V_t$", fontsize=AN, color=tcm(0.75), va="top", ha="left")
    at = int(np.argmin(np.abs(x - 11.0)))
    ax.text(x[at], fv[at] - 2.0, r"$F_\theta$", fontsize=AN, color=ink, va="top", ha="center")
    ax.text(0.98, 0.985, r"$F_\theta+V_t$", transform=ax.transAxes, fontsize=AN, color=tcm(1.0), va="top", ha="right")
    ax.text(0.98, 0.03, f"{int(rr[show[0]])} → {int(rr[show[-1]]):,}", transform=ax.transAxes,
            fontsize=AN, color=tcm(0.55), ha="right", va="bottom")
    ax.set_xlim(0, 16.5)
    ax.set_ylim(0, 37)
    ax.set_xticks([0, 8, 16])
    ax.set_yticks([0, 10, 20, 30])
    tidy(ax, "pocket RMSD (Å)")

    # ================================================================== C  replica exchange
    R = ROW[1]
    head(0.0, R, "C", "Replica exchange")
    L = np.load(DATA / "ladder.npz")
    gam, sacc, nwalk = L["gamma"], L["swap_acc"], L["walkers"]
    lx, lw_ = 0.0, 1.3
    al = ax_at(lx, R + 0.3, lw_, 1.3)
    al.axis("off")
    al.set_xlim(0, 1)
    al.set_ylim(-1.5, 6.5)
    r0, r1 = 0.36, 0.7
    for y, rung in ((0, 0), (1, 1), (2, 2), (4, len(gam) - 2), (5, len(gam) - 1)):
        al.plot([r0, r1], [y, y], color=ink, lw=0.9)
        n = int(min(nwalk[rung], 7))
        al.scatter(np.linspace(r0 + 0.03, r1 - 0.03, n) if n > 1 else [0.5 * (r0 + r1)], [y + 0.22] * n, s=8,
                   color=DOM_I, lw=0, zorder=3)
        if y in (0, 1, 4):
            al.annotate("", xy=(r1 + 0.07, y + 0.9), xytext=(r1 + 0.07, y + 0.1),
                        arrowprops=dict(arrowstyle="<->", color=DOM_REST, lw=0.8, mutation_scale=6,
                                        shrinkA=0, shrinkB=0))
    al.scatter([0.5 * (r0 + r1)] * 3, [2.7, 3.0, 3.3], s=2.5, color=muted, lw=0)
    al.text(r0 - 0.04, 0, "γ = 1", fontsize=AN, color=ink, ha="right", va="center")
    al.text(r0 - 0.04, 5, f"{gam[-1]:.1f}", fontsize=AN, color=ink, ha="right", va="center")
    al.text(0.5 * (r0 + r1), -1.1, "the model", fontsize=AN, color=muted, ha="center", va="center")
    al.text(0.5 * (r0 + r1), 6.1, f"{len(gam)} replicas", fontsize=AN, color=muted, ha="center", va="center")
    al.text(r1 + 0.12, 1.0, f"swap\n{np.median(sacc):.2f}", fontsize=AN, color=DOM_REST, va="center",
            linespacing=1.0)
    V = np.load(DATA / "visits.npz")
    exv = V["ex"] * 10
    xcv = 0.5 * (exv[1:] + exv[:-1])
    ptop, ph = R + 0.5, 0.86
    px, pw = 1.86, 0.9
    ax = ax_at(px, ptop, pw, ph)
    for lo, hi, col in BANDS:
        ax.axvspan(lo, hi, color=col, lw=0, zorder=0)
    for m, ls_ in (("iid", "-"), ("opes_explore", (0, (2.6, 1.6))), ("composite_explore", "-")):
        h = V[f"h_{m}"] / float(V[f"n_{m}"])
        ax.semilogy(xcv, np.where(h > 0, h, np.nan), color=MCOL[m], lw=1.0, ls=ls_)
    ax.set_xlim(0, 16.5)
    ax.set_ylim(1e-6, 0.3)
    ax.set_yticks([1e-5, 1e-3, 1e-1])
    ax.set_xticks([0, 8, 16])
    tidy(ax, "pocket RMSD (Å)", "samples", ypad=1.0)
    # the key, on the heading line
    for xk, (lab_, m_) in zip((1.5, 2.13, 3.2), (("i.i.d.", "iid"), ("replica exch.", "composite_explore"),
                                                    ("OPES only", "opes_explore"))):
        ftext(xk, R + 0.4, ("– – " if m_ == "opes_explore" else "— ") + lab_, fontsize=AN, color=MCOL[m_],
              va="baseline")
    fx = px + pw + 0.4
    ax = ax_at(fx, ptop, pw, ph)
    for lo, hi, col in BANDS:
        ax.axvspan(lo, hi, color=col, lw=0, zorder=0)
    F = np.load(DATA / "fes.npz")
    xcf = 0.5 * (F["gx"][1:] + F["gx"][:-1]) * 10

    def marginal(f2):
        with np.errstate(divide="ignore", invalid="ignore"):
            p_ = np.nansum(np.where(np.isfinite(f2), np.exp(-f2), 0.0), axis=0)
            f1 = -np.log(p_)
        return f1 - np.nanmin(f1[np.isfinite(f1)])

    ax.plot(xcf, marginal(F["f_iid"]), color=MCOL["iid"], lw=1.0, zorder=3)
    f_rw, col_rw = marginal(np.load(DATA / "fes_ladder.npz")["f"]), MCOL["composite_explore"]
    ax.plot(xcf, f_rw, color=col_rw, lw=1.0, zorder=2)
    ax.text(0.6, 27.5, "MBAR", fontsize=AN, color=col_rw, ha="left", va="top")
    ax.set_xlim(0, 16.5)
    ax.set_ylim(0, 28)
    ax.set_xticks([0, 8, 16])
    ax.set_yticks([0, 10, 20])
    tidy(ax, "pocket RMSD (Å)", r"$F_\theta$", ypad=1.0)

    # ================================================================== D  the trade-off (schematic)
    xD = 4.25
    head(xD, R, "D", "The trade-off")
    dx0 = 4.47
    ax = ax_at(dx0, R + 0.33, FW - dx0 - 0.08, 1.17)
    th = np.linspace(0.0, np.pi / 2, 200)
    ax.plot(0.78 * np.cos(th), 0.78 * np.sin(th), color=grey, lw=1.0, zorder=1)
    th = np.linspace(0.62, np.pi / 2, 160)  # the moved front, drawn where the labels leave room
    ax.plot(1.03 * np.cos(th), 1.03 * np.sin(th), color="#c9ccc5", lw=1.0, ls=(0, (3.0, 2.0)), zorder=1)
    ta = 0.95
    ax.annotate("", xy=(1.01 * np.cos(ta), 1.01 * np.sin(ta)), xytext=(0.82 * np.cos(ta), 0.82 * np.sin(ta)),
                arrowprops=dict(arrowstyle="-|>", color=muted, lw=0.8, mutation_scale=7))
    ax.text(0.66, 0.87, "more compute,\nbetter CVs", fontsize=AN,
            color=muted, va="bottom", ha="left", linespacing=1.0)
    #: where each method sits on the trade-off, in the order of the measured medians over the eight targets
    spots = {"iid": (1.42, 0.78, (3, 3), "left", "bottom"), "opes_metad": (0.70, 0.78, (-3, -2), "right", "top"),
             "composite_metad": (0.45, 0.66, (-3, -2), "right", "top"),
             "opes_explore": (0.34, 0.78, (5, 0), "left", "center"),
             "composite_explore": (0.14, 0.72, (9, 0), "left", "center")}
    for m, (t_, r_, off, ha_, va_) in spots.items():
        q = (r_ * np.cos(t_), r_ * np.sin(t_))
        ax.scatter(*q, s=42, color=MCOL[m], edgecolor="white", lw=0.6, zorder=3)
        ax.annotate(MNAME[m].replace("Composite", "Comp."), q, xytext=off, textcoords="offset points",
                    fontsize=AN, color=MCOL[m], ha=ha_, va=va_)
    ax.set_xlim(0, 1.33)
    ax.set_ylim(0, 1.15)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for xy in ((1.33, 0), (0, 1.15)):
        ax.annotate("", xy=xy, xytext=(0, 0), annotation_clip=False,
                    arrowprops=dict(arrowstyle="-|>", color=ink, lw=0.6, mutation_scale=7))
    ax.set_xlabel("exploration", fontsize=LB, labelpad=2.0)
    ax.set_ylabel("exploitation", fontsize=LB, labelpad=2.5)

    # ================================================================== E  case studies
    R = ROW[2]
    head(0.0, R, "E", "Case studies")
    cw = FW / 3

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

    ticks = {"chignolin": ([5, 7], [2, 5, 8]), "mek1": ([0.5, 1.0], [0.7, 0.9]), "cryptic": ([0, 5, 10], [20, 22, 24])}
    for j, (t, title, key, (xl, yl)) in enumerate(CASES):
        P_ = ptp.PANELS[t]
        x0 = j * cw
        sx0, sw, stop, sh = x0 + 0.56, 0.88, R + 0.32, 0.9   # surface
        ix0, iw = sx0 + sw + 0.1, x0 + cw - (sx0 + sw + 0.1) - 0.04  # structure
        ftext(ix0 + iw / 2, R + 0.17, title, fontsize=TT, ha="center", va="baseline", color=ink)
        spec = P_["insets"][key]
        B = json.loads((ptp.BFES / f"{t}.json").read_text())
        d_ins = json.loads((INSETS / f"{spec['stem']}.json").read_text())
        img = plt.imread(INSETS / d_ins["png"])
        if t in CASE_INSET_RENDER:
            img = plt.imread(SADDLES / "renders" / CASE_INSET_RENDER[t])
            d_ins = {"arrows": []}
        ih, iw_px = img.shape[:2]
        ai = ax_at(ix0, R + 0.3, iw, 0.78)
        ai.imshow(img)
        ai.set_xlim(0, iw_px)
        ai.set_ylim(ih, 0)
        ai.set_aspect("equal", adjustable="datalim")
        ai.axis("off")
        extra = [] if t in CASE_INSET_RENDER else \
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
            ai.add_patch(FancyArrowPatch(tuple(f0), tuple(f1), arrowstyle="-|>,head_length=3.2,head_width=1.8",
                                         connectionstyle=f"arc3,rad={rad}", lw=1.0, color=ptp.ARROW, shrinkA=0,
                                         shrinkB=0, zorder=5))
        ftext(ix0 + iw / 2, R + 1.12, MOTION[t], fontsize=AN, color=ptp.ARROW, style="italic", ha="center",
              va="top", linespacing=1.0)
        ax = ax_at(sx0, stop, sw, sh)
        method, cap = CASE_SURFACE.get(t, (P_["method"], P_.get("cap", ptp.CAP)))
        f2 = ptp.arr(B["cells"][method]["f_hi"])
        bx, by = ptp.sc(B["cv_x"]), ptp.sc(B["cv_y"])
        nh = f2.shape[0]
        gxs = np.linspace(B["x"][0] * bx, B["x"][1] * bx, nh + 1)
        gys = np.linspace(B["y"][0] * by, B["y"][1] * by, nh + 1)
        gxc, gyc = 0.5 * (gxs[1:] + gxs[:-1]), 0.5 * (gys[1:] + gys[:-1])
        tidy(ax, xl, {"mek1": "ligand–\npocket (Å)"}.get(t, yl), xpad=1.0, ypad=2.5)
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
                   colors=[ink], linewidths=0.3, alpha=0.45, zorder=2)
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
            ax.plot(P[:-2, 0], P[:-2, 1], color=ptp.ARROW, lw=0.9, zorder=7, solid_capstyle="round")
            ax.add_patch(FancyArrowPatch(tuple(P[-4]), tuple(P[-1]), arrowstyle="-|>,head_length=3.4,head_width=1.9",
                                         lw=0.9, color=ptp.ARROW, shrinkA=0, shrinkB=1.5, zorder=7))
            for sx_, sy_ in st["ts"]:
                ax.text(sx_, sy_, "‡", ha="center", va="center", fontsize=AN, color="#c0392b", zorder=9,
                        bbox=dict(boxstyle="round,pad=0.02", fc="white", ec="none", alpha=0.85),
                        path_effects=[pe.withStroke(linewidth=1.6, foreground="white")])
        if not steps_:
            for p0, p1 in zip(pts[:-1], pts[1:]):
                ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>,head_length=3.4,head_width=1.9",
                                             connectionstyle="arc3,rad=0.25", lw=0.9, color=ptp.ARROW, shrinkA=2.5,
                                             shrinkB=3.0, zorder=7))
        ax.scatter([pts[0][0]], [pts[0][1]], s=14, color=ink, lw=0, zorder=8)
        ax.scatter([q[0]], [q[1]], s=22, facecolor="white", edgecolor=ptp.ARROW, lw=0.9, zorder=8, clip_on=False)

    # ================================================================== F  against experiment and the training set
    R = ROW[3]
    head(0.0, R, "F", "Against experiment and training data")
    ftop, fh = R + 0.32, 0.95
    M = np.load(DATA / "motions.npz")
    domI = M["moving"].astype(bool)
    for j, (ka, lab) in enumerate((("crystal", "crystal"), ("model", "model"))):
        a_ = ax_at(0.0, R + 0.3 + 0.64 * j, 0.66, 0.45)
        show_render(a_, f"F_{ka}")
        ftext(0.33, R + 0.3 + 0.64 * j + 0.47, lab, fontsize=AN, color=ink, ha="center", va="top")
    sx0 = 1.12
    ax = ax_at(sx0, ftop, 0.9, fh)
    ok = M["ok"]
    ax.scatter(M["crystal_A"][ok & ~domI], M["model_A"][ok & ~domI], s=3.5, color=DOM_REST, lw=0)
    ax.scatter(M["crystal_A"][domI], M["model_A"][domI], s=3.5, color=DOM_I, lw=0)
    lim = 65.0
    ax.plot([0, lim], [0, lim], color=grey, lw=0.6, ls=(0, (2.5, 1.8)))
    ax.set_xticks([0, 30, 60])
    ax.set_yticks([0, 30, 60])
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.text(3, 63, rf"$\rho$ = {float(M['spearman_moving']):.3f}", fontsize=AN, color=DOM_I, va="top")
    tidy(ax, "crystal shift (Å)", "model shift (Å)", ypad=1.0)

    E = json.loads((REPO / "outputs/analysis/experiment_check/fig_experiment.json").read_text())
    #: (label, colour, offset in points, ha, va) of each EF-Tu state
    short = {"EF-Tu compact": ("compact\n(GTP)", DOM_REST, (4, 0), "left", "center"),
             "EF-Tu half-open": ("half-open\n(new)", ptp.ARROW, (-4, -3), "right", "bottom"),
             "EF-Tu open": ("open (GDP)", "#5b2a86", (6, -3), "center", "top")}
    tx0, tw0 = 2.75, 1.25
    ax = ax_at(tx0, ftop, tw0, fh)
    ftext(tx0 + tw0 / 2, R + 0.17, "EF-Tu distance to training", fontsize=AN, color=muted, ha="center",
          va="baseline", style="italic")
    ax.axvspan(0.8, 3.0, color="#f1f2ee", lw=0, zorder=0)
    ax.text(0.83, 1.6, "memorized", fontsize=AN, color=muted, va="bottom", ha="left", rotation=90)
    for ptn in E["points"]:
        if ptn["label"] not in short:
            continue
        tr, cr = ptn["train"], ptn["crystal"]
        name, col, off, ha_, va_ = short[ptn["label"]]
        ax.errorbar([tr[1]], [cr[1]], xerr=[[tr[1] - tr[0]], [tr[2] - tr[1]]], yerr=[[cr[1] - cr[0]], [cr[2] - cr[1]]],
                    fmt="o", ms=4.0, color=col, lw=0.8, capsize=0)
        # a label beyond the end of the error bar it sits beside
        if ha_ == "left":
            anchor = (tr[2], cr[1])
        elif ha_ == "right":
            anchor = (tr[0], cr[1])
        else:
            anchor = (tr[1], cr[0])
        ax.annotate(name, anchor, xytext=off,
                    textcoords="offset points", fontsize=AN, color=col, ha=ha_, va=va_, linespacing=1.0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([1, 3, 10])
    ax.set_xticklabels(["1", "3", "10"])
    ax.set_yticks([1, 3, 10])
    ax.set_yticklabels(["1", "3", "10"])
    ax.minorticks_off()
    ax.set_xlim(0.8, 15)
    ax.set_ylim(0.6, 40)
    tidy(ax, "to training (Å)", "to crystal (Å)", ypad=1.0)

    hx0 = 4.6
    ax = ax_at(hx0, ftop, FW - hx0 - 0.05, fh)
    ftext(hx0 + 0.5 * (FW - hx0), R + 0.17, "minor-state free energy", fontsize=AN, color=muted, ha="center",
          va="baseline", style="italic")
    xx = np.array([0, 8])
    ax.fill_between(xx, xx + 6, xx + 11, color="#f3ead6", lw=0, zorder=0)
    ax.text(0.15, 19.3, "6–11 $k_BT$ too stable", fontsize=AN, color=ptp.ARROW, va="top")
    ax.plot(xx, xx, color=grey, lw=0.6, ls=(0, (2.5, 1.8)))
    ax.text(6.95, 4.4, "agreement", fontsize=AN, color=muted, ha="right", va="top")
    tags = {"chignolin unfolding": ("chignolin", (5, 0), "left", "center"),
            "Src SH3–SH2 release (SAXS)": ("Src SH2", (3, -4), "left", "top"),
            "Src SH3 release (binding cycle)": ("Src SH3", (3, 3), "left", "bottom"),
            "p38α DFG flip": ("p38α DFG", (22, 0), "left", "center")}
    for label, meas, model, bound in THERMO:
        if label not in tags:
            continue
        if isinstance(meas, tuple):
            meas = meas[1]
        ax.scatter([meas], [model], s=16, color=ptp.ARROW, lw=0, zorder=3)
        if bound:
            ax.annotate("", xy=(meas + (1.0 if bound == "lower" else -0.9), model), xytext=(meas, model),
                        arrowprops=dict(arrowstyle="-|>", color=ptp.ARROW, lw=0.8, mutation_scale=7))
        tg, off, ha_, va_ = tags[label]
        ax.annotate(tg, (meas, model), xytext=off, textcoords="offset points", fontsize=AN, color=ink, ha=ha_,
                    va=va_)
    ax.set_xticks([0, 2, 4, 6])
    ax.set_yticks([0, 5, 10, 15])
    ax.set_xlim(0, 7)
    ax.set_ylim(0, 19.5)
    tidy(ax, r"measured $\Delta F$ ($k_BT$)", r"model $\Delta F$ ($k_BT$)", ypad=1.0)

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
