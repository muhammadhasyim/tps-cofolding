#!/usr/bin/env python
"""The nucleotide-free and the GDP figure of EF-Tu with all their text at the ratio to the body text of the paper's
Figure 3 (18 Nov 2026; the user: "Do similar ratios for fontsizes in all the results plots!").

``fig_cell_eftu_apo.pdf`` and ``fig_cell_eftu_gdp_branch.pdf`` as ``cell_figures.fig_eftu_apo`` and
``eftu_context_figures.fig_gdp_state`` compose them, on the font table ``case_figure_draw._FS_BODY`` (at the print scale
of 1.052: tick labels 10.2 pt, axis labels 11 pt, headings and structure labels 10.5 pt, legends 10 pt, letters 11 pt).
The larger text needs room, so against those two builders

* the first row is taller (the landscape and the profiles grow with the text, panels B and C under each other at
  their right get the height their labels take);
* panel B names its three curves at the upper right, over the domains that do not move, on axes tall enough for
  three lines, and its blue curve is named "model RMSF" (the axis it belongs to is blue);
* panel C has its key in one line above the axes, beside the "3 A" of the shaded band, in place of a key on the data;
* a heading of the structure row that does not fit its structure on one line at full size goes on two lines.

Since 21 Nov 2026 the GDP figure has two structure rows (the user: "Also show the zoom-in inset of the GDP in the bottom
row of this current row of structue visualizations ... why not orient the protein int he same way?", then "is it
possible to make the the box around it and them the dashed inset on the structuves above it?"): the whole protein in the
camera of the nucleotide-free figure, each structure with a dashed box around its nucleotide site, and under it the
framed close-up of that site, joined to its box by two thin lines. Both sets of renders and the boxes come from
``scripts.paper.eftu_gdp_insets whole site``.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from scripts.paper import case_figure_draw as C
from scripts.paper import cell_figures as CF

FS = C.FS
#: Inches. The first row of each figure, and the case row (landscape and profiles) inside it, ``PAD`` under its top
#: (the name of the string's method stands over the profile and must clear the edge of the page).
APO_TOP, APO_ROW = 2.44, 2.20
GDP_TOP, GDP_ROW = 2.66, 2.34
PAD = 0.06
#: The GDP landscape has a y label of two lines: its axes start further right, and the profiles are narrower for it.
GDP_L_LEFT, GDP_PX, GDP_PW = 0.60, 2.36, 1.24
#: The right-hand block: left edge and width of the axes of B and C, and the letters' left edge.
BX, BW, LETTER_X = 4.32, 1.93, 3.82
B_TOP, B_H = 0.29, 0.62  # panel B: its axes' top (under the domain ribbon and its names) and height
C_KEY = 0.19  # the line of the key and of "3 A" over the axes of panel C
HEAD2 = 0.40  # the heading band of a structure row whose values stand on two lines
#: The GDP figure's second structure row (21 Nov 2026): the framed close-ups of the nucleotide site, one for each
#: structure of the row over it, which carries the dashed box of its close-up. Inches: the gap between the two rows
#: (the lines from each box to its frame cross it), the gap between two frames, and the room under the row.
SITE_GAP, SITE_SEP, SITE_FOOT = 0.26, 0.14, 0.04
MIN_PT = 9.1  # the smallest text of a figure, pt on the page of the figure (9.6 pt in print); sub- and superscripts apart


# ------------------------------------------------------------------------------------------------ panels
def per_residue(ax, p: dict, *, crystal_label: str, model_label: str | None, rmsf_text: str, domains, xl: str,
                yl: str, rmsf_frac: float = 0.45) -> None:
    """``cell_figures.per_residue`` for a short panel under body-size text: the three curves are named at the upper
    right, one line apart, where the domains that stay in place leave the axes empty; the right axis keeps its label
    clear of its tick labels."""
    from matplotlib.patches import Rectangle

    r = p["resn"]
    ax.plot(r, p["crystal"], color=CF.INK, lw=0.9, zorder=3)
    if "model" in p:
        ax.plot(r, p["model"], color=CF.OCHRE, lw=0.9, zorder=3)
    ax.set_xlim(r.min(), r.max())
    ax.set_ylim(0, np.nanmax(p["crystal"]) * 1.12)
    ax.set_xticks([x for x in (100, 200, 300) if r.min() < x < r.max()])  # none at the right end: the right axis has its 0 there
    CF.tidy(ax, xl, yl)
    ax2 = ax.twinx()
    ax2.plot(r, p["rmsf"], color=CF.BLUE, lw=0.7, zorder=2)
    ax2.set_ylim(0, np.nanmax(p["rmsf"]) / rmsf_frac)
    ax2.set_ylabel("RMSF (Å)", fontsize=FS["label"], color=CF.BLUE, labelpad=2.0)
    ax2.tick_params(axis="y", colors=CF.BLUE, labelsize=FS["tick"], pad=1.5)
    for sp in ("top", "left"):
        ax2.spines[sp].set_visible(False)
    ax2.spines["right"].set_color(CF.BLUE)
    step = 1.34 * FS["legend"]
    stack = [(crystal_label, CF.INK)] + ([(model_label, CF.OCHRE)] if model_label else []) + [(rmsf_text, CF.BLUE)]
    for i, (text, col) in enumerate(stack):
        ax.annotate(text, (0.985, 0.99), xycoords="axes fraction", xytext=(0, -i * step), textcoords="offset points",
                    ha="right", va="top", fontsize=FS["legend"], color=col)
    for name, a, b, col in domains:
        ax.add_patch(Rectangle((a, 1.02), b - a, 0.05, transform=ax.get_xaxis_transform(), color=col, lw=0, clip_on=False))
        ax.text((a + b) / 2, 1.09, name, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=FS["legend"], color=CF.INK)


def training_strip(ax, points: list[dict], order: list[tuple[str, str]], xmax: float, yl: str = "",
                   labels: tuple[str, str] = ("nearest training", "own crystal"), ticks: list[float] | None = None) -> None:
    """``cell_figures.training_strip`` with its key in one line over the axes, at the right of the "3 A" of the band
    (a key inside the axes lies on the ranges once the text is at body size).

    22 Nov 2026 (the user on panel C of the nucleotide-free figure: "why is there training and crystal? I thought
    they're the same thing? Why is there a grey dashed one??"): a row without a crystal of its own draws no second
    bar (it used to draw its distance to another state's crystal in grey), and the key says what the two distances
    are (``labels``). ``ticks``: x ticks that include 3, which then stands for the "3 A" over the band."""
    byname = {p["label"]: p for p in points}
    ax.axvspan(0, 3.0, color="#eef0ec", lw=0, zorder=0)
    ax.axvline(3.0, color=CF.GREY, lw=0.5, ls=(0, (2, 2)), zorder=1)
    for i, (key, _name) in enumerate(order):
        p = byname[key]
        rows = [(-0.17, p["train"], CF.OCHRE)] + ([(0.17, p["crystal"], CF.BLUE)] if p["has_crystal"] else [])
        if len(rows) == 1:
            rows = [(0.0, p["train"], CF.OCHRE)]  # alone on its line
        for off, vals, col in rows:
            lo, md, hi = vals
            ax.plot([lo, hi], [i + off] * 2, color=col, lw=1.8, solid_capstyle="round", zorder=3)
            ax.plot(md, i + off, "o", ms=3.6, mfc=col, mec=col, mew=0.8, zorder=4)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([name for _k, name in order], fontsize=FS["tick"])
    ax.set_ylim(len(order) - 0.45, -0.55)
    ax.set_xlim(0, xmax)
    CF.tidy(ax, "Cα RMSD (Å)", yl)
    if ticks is not None:
        ax.set_xticks(ticks)
    else:
        ax.annotate("3 Å", (3.0, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 2.5), textcoords="offset points",
                    fontsize=FS["legend"], ha="center", va="bottom", color="#6b7169")
    ax.plot([], [], "o", color=CF.OCHRE, ms=3.6, label=labels[0])
    ax.plot([], [], "o", color=CF.BLUE, ms=3.6, label=labels[1])
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=FS["legend"], frameon=False,
              handletextpad=0.1, columnspacing=0.9, handlelength=0.6, borderaxespad=0.15, borderpad=0.0)


# ------------------------------------------------------------------------------------------------ the structure row
def _shrunk(fig) -> list[str]:
    """The headings of a structure row that ``draw_strip`` set smaller than the heading size to make them fit."""
    return [t.get_text() for t in fig.texts if FS["head"] - 2.3 < t.get_fontsize() < FS["head"] - 0.05]


def strip_plan(t: str, only_keys=None, tag: str = "") -> tuple[dict, float]:
    """The keywords of ``draw_strip`` under which every heading of the row of ``t`` is set at full size, and the height
    the row then takes: one line each; else two lines each; else, for a heading still too wide, its heights without
    brackets (as ``draw_row`` writes them in a very narrow cell)."""
    import matplotlib.pyplot as plt

    D = C.load(t, tag)
    base = dict(tag=tag, only_keys=only_keys)
    two = dict(base, two_line=True, head_h=HEAD2)

    def heights(fmt: str) -> dict:  # the two heights of every transition state of the row, written as ``fmt``
        vals = {}
        for k in (only_keys or [k for k in D["route"]["order"] if k in D["marks"]]):
            v = C.mark_info(D, k)[2].replace(" (", "\n(", 1)
            short = re.sub(r"\((\$\+[^$]*\$) / (\$\+[^$]*\$)\)", fmt, v)
            if short != v:
                vals[k] = short
        return vals

    # one line; two lines; then the heights in brackets without spaces; then without brackets
    for kw in (dict(base), two, dict(two, values=heights(r"(\1/\2)")), dict(two, values=heights(r"\1/\2"))):
        probe = CF.begin(5.0)
        h = C.draw_strip(probe, t, y0=0.0, **kw)
        small = _shrunk(probe)
        plt.close(probe)
        if not small:
            return kw, h + 0.04
    raise RuntimeError(f"{t}: headings of the structure row still below size: {small}")


def clear_daggers(fig, near: float = 1.6, gap: float = 2.4) -> None:
    """Move a dagger sideways where it stands closer than ``near`` points to a mark of its panel, until ``gap`` points
    lie between them (a saddle just before a state on a short profile: the dagger stays over the maximum, a little
    away from the state's circle). A move that would bring it as close to another mark is not made."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    pt = fig.dpi / 72.0

    def apart(bd, bm, d_: float) -> bool:
        return bd.x1 + d_ < bm.x0 or bm.x1 + d_ < bd.x0 or bd.y1 + d_ < bm.y0 or bm.y1 + d_ < bd.y0

    for ax in fig.axes:
        marks = [t for t in ax.texts if t.get_text().strip() and "ddagger" not in t.get_text() and t.get_bbox_patch() is not None]
        boxes = [m.get_bbox_patch().get_window_extent(r) for m in marks]
        for d in (t for t in ax.texts if "ddagger" in t.get_text()):
            bd = d.get_window_extent(r)
            for bm in boxes:
                if apart(bd, bm, near * pt):
                    continue
                left = 0.5 * (bd.x0 + bd.x1) <= 0.5 * (bm.x0 + bm.x1)
                need = (bd.x1 + gap * pt - bm.x0) if left else (bm.x1 + gap * pt - bd.x0)
                old = d.get_position()
                x_, y_ = ax.transData.transform(old)
                d.set_position(ax.transData.inverted().transform((x_ - need if left else x_ + need, y_)))
                bn = d.get_window_extent(r)
                if all(apart(bn, bo, near * pt) for bo in boxes):
                    bd = bn
                else:
                    d.set_position(old)


def body_minimum(fig) -> None:
    """Two texts that ``draw_row`` sets below the smallest size are raised to it: the name of the string's method over
    a profile (it is shrunk to the width of its axes; here it may reach past them, the letter B stands clear of it)
    and the "i" of an intermediate's dotted mark."""
    for ax in fig.axes:
        for t in ax.texts:
            s = t.get_text()
            if ("string: " in s or (s == "i" and t.get_bbox_patch() is not None)) and t.get_fontsize() < MIN_PT:
                t.set_fontsize(MIN_PT)


def _save(fig, name: str, out: Path) -> Path:
    import matplotlib.pyplot as plt

    from scripts.paper.prx_figures.evals import truetype_fonts

    out.mkdir(parents=True, exist_ok=True)
    path = out / f"fig_cell_{name}.pdf"
    body_minimum(fig)
    clear_daggers(fig)
    fig.savefig(path, dpi=300)
    plt.close(fig)
    truetype_fonts.fix(str(path))  # CMU Serif is embedded as CFF under a TrueType declaration; pdf.js misreads that
    return path


def _right_block(fig, H: float, prof: dict, dom, pts, order, *, xmax: float, c_h: float, c_ylabel: str = "",
                 c_labels: tuple[str, str] = ("nearest training", "own crystal"), c_ticks: list[float] | None = None) -> None:
    """Panels B (per residue) and C (per state) under each other at the right of the first row."""
    ax_b = CF.axin(fig, H, BX, H - B_TOP - B_H, BW, B_H)
    per_residue(ax_b, prof, crystal_label="crystals", model_label="model states", rmsf_text="model RMSF", domains=dom,
                xl="residue (Thermus EF-Tu numbering)", yl="ΔCα (Å)")
    c_top = B_TOP + B_H + 0.36 + C_KEY  # under B's tick labels and axis label, then the line of the key
    ax_c = CF.axin(fig, H, BX, H - c_top - c_h, BW, c_h)
    training_strip(ax_c, pts, order, xmax=xmax, yl=c_ylabel, labels=c_labels, ticks=c_ticks)
    CF.letter(fig, H, LETTER_X, 0.02, "B")
    CF.letter(fig, H, LETTER_X, c_top - C_KEY - 0.01, "C")


# ------------------------------------------------------------------------------------------------ figures
def fig_eftu_apo(out: Path) -> Path:
    """The nucleotide-free protein: (A) the landscape and the two profiles, the five structures of the route across the
    page under them; (B) the per-residue displacement against the crystals with the model's RMSF; (C) the distance of
    each state's structures to the training set and to its crystal."""
    from scripts.progress_report import experiment_figure as E

    C.DRAG_PANEL = True
    C.set_layout("compact")
    one_row = C.ONE_ROW_MAX
    try:
        C.set_motion(True)
        C.set_label_size("body")
        sk, h_strip = strip_plan("cryptic")
        H = APO_TOP + h_strip
        fig = CF.begin(H)
        C.draw_row(fig, "cryptic", y0=H - PAD - APO_ROW, title=None, h=APO_ROW, only_keys=[], p_x=2.24)
        C.draw_strip(fig, "cryptic", y0=0.0, **sk)
        CF.letter(fig, H, 0.02, 0.02, "A")
        ef = E.profile("cryptic", ("region_compact", "region_open"))
        off = E.OFFSET["cryptic"]
        dom = [("I", 1 + off, 210 + off, CF.GOLD), ("II", 211 + off, 310 + off, CF.SAGE), ("III", 311 + off, 403 + off, CF.SAGE)]
        order = [("EF-Tu compact", "compact"), ("EF-Tu half-open", "half-open"), ("EF-Tu open", "open")]
        _right_block(fig, H, ef, dom, E.state_points(), order, xmax=11.0, c_h=0.54, c_ticks=[0, 3, 6, 9])
        return _save(fig, "eftu_apo", out)
    finally:
        C.set_layout("default")
        C.set_motion(False)
        C.set_label_size(False)
        C.ONE_ROW_MAX = one_row


def frame_size(width: float, stems: list[str], left: float = 0.12, right: float = 0.06, sep: float = SITE_SEP) -> tuple[float, float]:
    """Width and height, inches, of each frame of a row of close-ups rendered with one crop across ``width``."""
    w_px, h_px = json.loads((C.INS / f"{stems[0]}.json").read_text())["size"]
    cw = (width - left - right - sep * (len(stems) - 1)) / len(stems)
    return cw, cw * h_px / w_px


def framed_row(fig, stems: list[str], y0: float, labels: dict, left: float = 0.12, right: float = 0.06,
               sep: float = SITE_SEP) -> list:
    """A row of framed close-ups at one size across the figure, its bottom ``y0`` inches up; the first carries
    ``labels``, kept inside its frame. Returns their axes."""
    from matplotlib.patches import Rectangle

    W, Hf = fig.get_size_inches()
    cw, ch = frame_size(W, stems, left, right, sep)
    axes = []
    for i, stem in enumerate(stems):
        x = left + i * (cw + sep)
        ax, _real = C.draw_inset(fig, [x / W, y0 / Hf, cw / W, ch / Hf], stem, labels if i == 0 else None, labels_inside=True)
        ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, ec=CF.INK, lw=0.6, clip_on=False, zorder=20))
        arrow_labels_outside(ax, stem)
        axes.append(ax)
    return axes


def arrow_labels_outside(ax, stem: str, room: float = 0.085) -> None:
    """The length written at an arrow of a framed close-up, set beside the middle of the arrow and kept inside the
    frame: beyond the bulge of a curved arrow, and for a straight one on its side toward the nearer edge of the frame
    (``draw_inset`` writes it past the head, or on the grey first position of what moved)."""
    d = json.loads((C.INS / f"{stem}.json").read_text())
    w, h = d["size"]
    for a in d.get("arrows", []):
        if not a.get("label"):
            continue
        p0, p1 = np.array(a["from"], dtype=float), np.array(a["to"], dtype=float)
        u = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-9)
        n_ = np.array([-u[1], u[0]])
        mid = 0.5 * (p0 + p1)
        if a.get("rad"):  # ``draw_inset``: the bow's inside is at -sign(rad) * n_ from the chord
            side = np.sign(a["rad"])
            reach = abs(a["rad"]) * 0.5 * np.linalg.norm(p1 - p0) + room * w
        else:
            side = np.sign(n_ @ (mid - np.array([0.5 * w, 0.5 * h]))) or 1.0  # away from the middle of the frame
            reach = (room + 0.02) * w
        at = np.clip(mid + side * reach * n_, [0.11 * w, 0.07 * h], [0.89 * w, 0.93 * h])
        for tx in ax.texts:
            if tx.get_text() == a["label"]:
                tx.set_position(tuple(at))
                tx.set_ha("center")
                tx.set_va("center")


def link_boxes(fig, whole_axes, whole_stems: list[str], frames) -> None:
    """The dashed box ``zoombox0`` of each whole view (the field of its close-up, ``eftu_gdp_insets.render_zooms``),
    and two thin lines from its lower corners to the upper corners of the frame of that close-up."""
    from matplotlib.patches import ConnectionPatch, Rectangle

    for aw, stem, af in zip(whole_axes, whole_stems, frames):
        an = json.loads((C.INS / f"{stem}.json").read_text())["anchors"]
        cs = [an[f"zoombox0:{q}"] for q in range(4)]
        bx0, bx1 = min(c[0] for c in cs), max(c[0] for c in cs)
        by0, by1 = min(c[1] for c in cs), max(c[1] for c in cs)
        aw.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False, ec=CF.INK, lw=0.6, ls=(0, (3, 2)),
                               clip_on=False, zorder=4))  # under the swing arrow and its angle, whose halos interrupt it
        for (qx, qy), corner in (((bx0, by1), (0, 1)), ((bx1, by1), (1, 1))):  # the image's y runs down: by1 is the box's foot
            fig.add_artist(ConnectionPatch(xyA=(qx, qy), coordsA=aw.transData, xyB=corner, coordsB=af.transAxes,
                                           color=CF.INK, lw=0.4, alpha=0.8, zorder=19))


SITE_LABELS = {"lab:GDP": "GDP", "lab:switch I": "switch I", "lab:Thr62": "Thr62"}  # the Mg2+ is the green sphere
#: Figure 11's close-ups without text or heavy arrows inside the frames (22 Nov 2026, the user on its caption: "The inset
#: labels and arrows are blocking the actual understanding of what is happening"). The default since then: thin arcs
#: in the frames (the switch solid, the Thr62 hydroxyl dashed), and under each frame the names of the parts (first frame,
#: in the colours of the parts) or the distances that the arcs stand for.
SITE_PLAIN = os.environ.get("GDP_SITE_STYLE", "plain") == "plain"  # GDP_SITE_STYLE=labels: the earlier frames, text inside
SITE_FOOT_PLAIN = 0.37  # two lines of notes under the frames, inches
FRAME_FOOT = 0.24  # one line of notes under the frames of ``framed_strip(plain=True)``, inches
SITE_SLATE, SITE_NUC, SITE_MG = "#4a5f9c", "#27356b", "#1f7a57"  # "switch I", "GDP" and "Mg2+" in the colours of their parts


#: 22 Nov 2026, the user on Figure 11's close-ups: "we just need different coloring and better placement for the arrows in
#: the framed close ups". The two arcs were both near-black over slate, gold and grey ribbons and crossed each other in
#: the last two frames. Now the switch arc is magenta (solid) and the Thr62 arc cyan (dashed), colours that no part of the
#: picture has (switch slate, domain I gold, domains II-III sage, first structure grey, GDP dark blue, Mg2+ green), and each
#: arc is moved sideways from the line between its two positions, the switch arc toward one side of the frame and the
#: Thr62 arc toward the other, so that they run beside the loop and apart from each other.
SITE_ARC_SWITCH, SITE_ARC_THR = "#d4146a", "#0087b5"
SITE_ASIDE = 0.09  # share of the frame's width that an arc is moved from the line between its two positions


def beside(a: dict, w_px: float, h_px: float, arrows: list, aside: float = SITE_ASIDE) -> dict:
    """``a`` (an arrow of a close-up's JSON, in its pixels) moved ``aside`` of the frame's width sideways, away from the middle
    of the frame, so that it runs beside the part that moves and not over it. Where the frame has two arrows the second
    goes to the side the first did not."""
    p0, p1 = np.array(a["from"], dtype=float), np.array(a["to"], dtype=float)
    u = (p1 - p0) / max(float(np.linalg.norm(p1 - p0)), 1e-9)
    n_ = np.array([-u[1], u[0]])
    mid = np.array([0.5 * w_px, 0.5 * h_px])

    def away(arrow: dict) -> float:
        q0, q1 = np.array(arrow["from"], dtype=float), np.array(arrow["to"], dtype=float)
        v = (q1 - q0) / max(float(np.linalg.norm(q1 - q0)), 1e-9)
        return float(np.sign(np.array([-v[1], v[0]]) @ (0.5 * (q0 + q1) - mid))) or 1.0

    side = away(a)
    if len(arrows) > 1 and a is not arrows[0] and away(arrows[0]) == side:
        side = -side  # the two arcs take opposite sides
    lo, hi = np.array([0.035 * w_px, 0.035 * h_px]), np.array([0.965 * w_px, 0.965 * h_px])
    shift = side * n_ * aside * w_px
    return {**a, "from": np.clip(p0 + shift, lo, hi).tolist(), "to": np.clip(p1 + shift, lo, hi).tolist()}


def apart(ax, a: dict, placed: list, w_px: float, h_px: float, gap: float = 0.05, steps: int = 24) -> dict:
    """``a`` moved away from the arcs already ``placed`` in this frame (arrays of their points, in the frame's pixels), in
    steps of 1.5% of the frame's width along the line from their middle to its own, until the two are ``gap`` of the
    width apart. Each of the frame's arcs then runs by itself, and none crosses another."""
    from matplotlib.patches import FancyArrowPatch

    def points(b: dict) -> np.ndarray:
        q = FancyArrowPatch(b["from"], b["to"], connectionstyle=f"arc3,rad={b.get('rad', 0.0)}", arrowstyle="-|>",
                            mutation_scale=7.0, shrinkA=0, shrinkB=0)
        q.set_transform(ax.transData)
        return q.get_path().interpolated(40).vertices

    if not placed:
        return {**a, "pts": points(a)}
    p0, p1 = np.array(a["from"], dtype=float), np.array(a["to"], dtype=float)
    ref = np.vstack(placed)
    d = 0.5 * (p0 + p1) - ref.mean(0)
    d = d / max(float(np.linalg.norm(d)), 1e-9)
    lo, hi = np.array([0.035 * w_px, 0.035 * h_px]), np.array([0.965 * w_px, 0.965 * h_px])
    best = None
    for k in range(steps + 1):
        sh = k * 0.015 * w_px * d
        b = {**a, "from": np.clip(p0 + sh, lo, hi).tolist(), "to": np.clip(p1 + sh, lo, hi).tolist()}
        pts = points(b)
        clear = float(np.min(np.hypot(*(pts[:, None, :] - ref[None, :, :]).transpose(2, 0, 1))))
        if best is None or clear > best[0]:
            best = (clear, {**b, "pts": pts})
        if clear >= gap * w_px:
            return {**b, "pts": pts}
    return best[1]


def site_row_plain(fig, stems: list[str], y0: float, left: float = 0.12, right: float = 0.06, sep: float = SITE_SEP) -> list:
    """``framed_row`` with nothing written inside the frames. Returns their axes."""
    from matplotlib import patheffects as pe
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch, Rectangle

    W, Hf = fig.get_size_inches()
    cw, ch = frame_size(W, stems, left, right, sep)
    fs = C.FS["inset"]
    axes = []
    for i, stem in enumerate(stems):
        x = left + i * (cw + sep)
        ax, _real = C.draw_inset(fig, [x / W, y0 / Hf, cw / W, ch / Hf], stem, None, arrows=False, labels_inside=True)
        ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, ec=CF.INK, lw=0.6, clip_on=False, zorder=20))
        axes.append(ax)
        d = json.loads((C.INS / f"{stem}.json").read_text())
        w, h = d["size"]
        y1, y2 = (y0 - 0.045) / Hf, (y0 - 0.045 - 0.155) / Hf
        if not d.get("arrows"):
            # the first frame: the parts by name, in their colours, and no leader over the picture
            fig.text((x + 0.02) / W, y1, "switch I", ha="left", va="top", fontsize=fs, color=SITE_SLATE)
            fig.text((x + 0.02) / W, y2, "GDP", ha="left", va="top", fontsize=fs, color=SITE_NUC)
            fig.text((x + 0.50) / W, y2, r"Mg$^{2+}$", ha="left", va="top", fontsize=fs, color=SITE_MG)
            continue
        placed: list = []
        for j, a in enumerate(d["arrows"]):
            thr = a.get("label", "").startswith("Thr62")
            ls = (0, (2.6, 1.6)) if thr else "-"
            col = SITE_ARC_THR if thr else SITE_ARC_SWITCH
            a = apart(ax, beside(a, w, h, d["arrows"], SITE_ASIDE), placed, w, h)
            placed.append(a.pop("pts"))
            patch = FancyArrowPatch(a["from"], a["to"], connectionstyle=f"arc3,rad={a.get('rad', 0.0)}", arrowstyle="-|>",
                                    mutation_scale=7.0, lw=1.5, color=col, linestyle=ls, zorder=8, shrinkA=0, shrinkB=0)
            patch.set_path_effects([pe.withStroke(linewidth=3.3, foreground="white")])
            ax.add_patch(patch)
            yy = y1 if j == 0 else y2
            yl = yy - 0.5 * fs / 72 / Hf
            fig.add_artist(Line2D([(x + 0.02) / W, (x + 0.20) / W], [yl, yl], color=col, lw=1.5, linestyle=ls))
            dist = a["label"].replace("Thr62 ", "")
            fig.text((x + 0.25) / W, yy, ("Thr62 " if thr else "switch I ") + dist, ha="left", va="top", fontsize=fs, color=CF.INK)
    return axes


def framed_strip(fig, t: str, keys: list[str], y0: float, frame_h: float, lead: str, *, labels: dict,
                 lead_labels: dict | None = None, head_h: float = HEAD2, sep: float = 0.12, lead_sep: float = 0.22,
                 plain: bool = False, names: tuple = (), moving: str = "switch I", aside: float = 0.09) -> None:
    """One whole view and the close-ups of a route in a row (the GppNHp panel, 21 Nov 2026): the whole molecule
    ``lead`` (a stem) with its dashed box ``zoombox0``, then the framed close-up of every mark of ``keys``
    (``path_<t>_<mark>``, all rendered with one field), ``frame_h`` inches high and headed by its mark and its value on
    two lines. The box opens into the first frame; the others show the same site of the later structures. The row is
    centred on the page, its bottom ``y0`` inches up; it takes ``frame_h + head_h``.

    ``plain`` (22 Nov 2026, the user on this panel: "The labels and arrows kind of block the how are strutures are
    moving"): nothing is written inside a close-up, as in ``site_row_plain``. The motion is a thin arrow, and under each
    frame, in the band ``FRAME_FOOT`` that the caller leaves below ``y0``, stand the parts of the first frame by name
    in their colours (``names``: pairs of text and colour) or a sample of the arrow with ``moving`` and its length.
    The arrow is moved ``aside`` (a share of the frame's width) from the line between the two positions."""
    import matplotlib.pyplot as plt
    from matplotlib import patheffects as pe
    from matplotlib.lines import Line2D
    from matplotlib.patches import ConnectionPatch, FancyArrowPatch, Rectangle

    W, Hf = fig.get_size_inches()
    D = C.load(t, "")
    stems = [f"path_{t}_{k}" for k in keys]
    w_px, h_px = json.loads((C.INS / f"{stems[0]}.json").read_text())["size"]
    fw = frame_h * w_px / h_px
    lj = json.loads((C.INS / f"{lead}.json").read_text())
    limg = plt.imread(C.INS / lj["png"])
    lw = frame_h * limg.shape[1] / limg.shape[0]
    used = lw + lead_sep + len(keys) * fw + sep * (len(keys) - 1)
    x = 0.5 * (W - used)
    lead_ax, _real = C.draw_inset(fig, [x / W, y0 / Hf, lw / W, frame_h / Hf], lead, lead_labels)
    cs = [lj["anchors"][f"zoombox0:{q}"] for q in range(4)]
    bx0, bx1 = min(c[0] for c in cs), max(c[0] for c in cs)
    by0, by1 = min(c[1] for c in cs), max(c[1] for c in cs)
    lead_ax.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False, ec=CF.INK, lw=0.6, ls=(0, (3, 2)),
                                clip_on=False, zorder=20))
    x += lw + lead_sep
    for i, (k, stem) in enumerate(zip(keys, stems)):
        if plain:
            ax, _real = C.draw_inset(fig, [x / W, y0 / Hf, fw / W, frame_h / Hf], stem, None, arrows=False, labels_inside=True)
        else:
            ax, _real = C.draw_inset(fig, [x / W, y0 / Hf, fw / W, frame_h / Hf], stem, labels if i == 0 else None, labels_inside=True)
        ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, ec=CF.INK, lw=0.6, clip_on=False, zorder=20))
        if plain:
            fs = C.FS["inset"]
            yn = (y0 - 0.05) / Hf
            arrows = json.loads((C.INS / f"{stem}.json").read_text()).get("arrows", [])
            if not arrows and names:  # the first frame: its parts by name, centred under it
                r = fig.canvas.get_renderer()
                txts = [fig.text(0, yn, s_, ha="left", va="top", fontsize=fs, color=c_) for s_, c_ in names]
                ws = [tx.get_window_extent(r).width / fig.dpi for tx in txts]
                gap = 0.09
                xn = x + 0.5 * fw - 0.5 * (sum(ws) + gap * (len(ws) - 1))
                for tx, w_ in zip(txts, ws):
                    tx.set_x(xn / W)
                    xn += w_ + gap
            for a in arrows[:1]:
                # the arrow runs beside the part that moves, not over it: shifted sideways, away from the middle of the frame
                w_px, h_px = json.loads((C.INS / f"{stem}.json").read_text())["size"]
                p0, p1 = np.array(a["from"], dtype=float), np.array(a["to"], dtype=float)
                u = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-9)
                n_ = np.array([-u[1], u[0]])
                side = np.sign(n_ @ (0.5 * (p0 + p1) - np.array([0.5 * w_px, 0.5 * h_px]))) or 1.0
                shift = side * n_ * aside * w_px
                lo, hi = np.array([0.035 * w_px, 0.035 * h_px]), np.array([0.965 * w_px, 0.965 * h_px])
                p0, p1 = np.clip(p0 + shift, lo, hi), np.clip(p1 + shift, lo, hi)
                a = {**a, "from": p0.tolist(), "to": p1.tolist()}
                patch = FancyArrowPatch(a["from"], a["to"], connectionstyle=f"arc3,rad={a.get('rad', 0.0)}", arrowstyle="-|>",
                                        mutation_scale=7.0, lw=1.25, color=CF.INK, zorder=8, shrinkA=0, shrinkB=0)
                patch.set_path_effects([pe.withStroke(linewidth=2.9, foreground="white")])
                ax.add_patch(patch)
                yl = yn - 0.5 * fs / 72 / Hf
                fig.add_artist(Line2D([(x + 0.02) / W, (x + 0.20) / W], [yl, yl], color=CF.INK, lw=1.25))
                fig.text((x + 0.25) / W, yn, f"{moving} {a.get('label', '')}".strip(), ha="left", va="top", fontsize=fs, color=CF.INK)
        else:
            arrow_labels_outside(ax, stem)
        if i == 0:
            for (qx, qy), corner in (((bx1, by0), (0, 1)), ((bx1, by1), (0, 0))):
                fig.add_artist(ConnectionPatch(xyA=(qx, qy), coordsA=lead_ax.transData, xyB=corner, coordsB=ax.transAxes,
                                               color=CF.INK, lw=0.4, alpha=0.8, zorder=19))
        kind, gtext, value = C.mark_info(D, k)
        if "\n" not in value:
            value = value.replace(" (", "\n(", 1) if " (" in value else value.replace(", ", "\n", 1)
        yh = y0 + frame_h + 0.5 * head_h
        C.glyph(fig, (x + 0.14) / W, yh / Hf, kind, gtext, size=C.FS["glyph"], transform=fig.transFigure, z=12)
        fig.text((x + 0.27) / W, yh / Hf, value, fontsize=C.FS["head"], ha="left", va="center", zorder=12, linespacing=1.05)
        x += fw + sep


def fig_gdp_state(out: Path) -> Path:
    """EF-Tu with GDP alone, in the format of the nucleotide-free figure (``eftu_context_figures.fig_gdp_state``)."""
    from scripts.paper import eftu_biochemical_figure as B
    from scripts.paper import eftu_context_figures as X

    X.setup()  # the 1 Nov analysis tree and the EF-Tu adapters, as ``eftu_context_figures.main``
    C.DRAG_PANEL = True
    C.set_motion(True)
    C.set_label_size("body")
    l_left = C.L_LEFT
    try:
        C.L_LEFT = GDP_L_LEFT
        t, keys = X.GDP_ROWS[0]
        sk, h_strip = strip_plan(t, only_keys=keys)
        stems = [f"path_gdp-site_{k}" for k in keys]
        _cw, h_site = frame_size(CF.W, stems)
        foot = SITE_FOOT_PLAIN if SITE_PLAIN else SITE_FOOT
        H = GDP_TOP + h_strip + SITE_GAP + h_site + foot
        fig = CF.begin(H)
        C.draw_row(fig, t, y0=H - PAD - GDP_ROW, title=None, h=GDP_ROW, only_keys=[], p_x=GDP_PX, p_w=GDP_PW)
        n0 = len(fig.axes)
        C.draw_strip(fig, t, y0=foot + h_site + SITE_GAP, **sk)
        whole = fig.axes[n0:n0 + len(keys)]  # one axes for each structure of the row, in its order
        frames = site_row_plain(fig, stems, foot) if SITE_PLAIN else framed_row(fig, stems, SITE_FOOT, SITE_LABELS)
        link_boxes(fig, whole, [f"path_{t}_{k}" for k in keys], frames)
        CF.letter(fig, H, 0.02, 0.02, "A")
        ins = json.loads((B.DEFAULT_EXPANDED_DIR / X.GDP_INSIGHT).read_text())
        marks = ins["planes"]["couple"]["marks"]
        off = 2  # model residue + 2 = T. thermophilus numbering (eftu_cycle_panel.NUMBERING_OFFSET)
        prof = {"resn": np.array(ins["crystal_displacement"]["residues"]) + off,
                "crystal": np.array(ins["crystal_displacement"]["1EXM->1TUI"], dtype=float),
                "model": np.array(marks["S4"]["displacement_from_reference"], dtype=float),
                "rmsf": np.array(marks["S1"]["rmsf"], dtype=float)}
        dom = [("I", 1 + off, 210 + off, CF.GOLD), ("II", 211 + off, 310 + off, CF.SAGE), ("III", 311 + off, 403 + off, CF.SAGE)]
        pts = []
        for k, _name in X.GDP_STATES:
            m = marks[k]
            pts.append({"label": k, "train": [m["training"][q] for q in ("q10", "median", "q90")],
                        "crystal": [m["domI_rmsd_1TUI"][q] for q in ("q10", "median", "q90")], "has_crystal": m["kind"] == "state"})
        _right_block(fig, H, prof, dom, pts, list(X.GDP_STATES), xmax=41.0, c_h=0.80, c_ylabel="state",
                     c_labels=("nearest training", "1TUI"))
        return _save(fig, "eftu_gdp_branch", out)
    finally:
        C.L_LEFT = l_left
        C.set_layout("default")


FIGURES = {"apo": fig_eftu_apo, "gdp": fig_gdp_state}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="the folder the PDFs are written to")
    ap.add_argument("--only", choices=sorted(FIGURES), default=None, help="one figure, drawn in this process")
    a = ap.parse_args()
    if a.only:
        print("wrote", FIGURES[a.only](a.out), flush=True)
        return
    for name in FIGURES:  # one process each: the two figures read different output trees
        subprocess.run([sys.executable, "-P", "-m", "scripts.paper.body_figures.eftu_apo_gdp", "--out", str(a.out),
                        "--only", name], check=True)


if __name__ == "__main__":
    main()
