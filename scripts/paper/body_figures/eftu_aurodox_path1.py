#!/usr/bin/env python
"""Figure 12 of the paper, path 1 of the aurodox pose plane, redrawn after the user's comment of 18 Nov 2026:

    "It is not very clear that in panel A we are tracing only the main pathway ... Maybe in the FES, that line could
    be made thicker? And also the transition state symbol should not block the pathway's visualization? And also
    overall the pathways in FES should be thicker ... put model string and energy string instead of beside each other
    they are on top of one another. Lastly, for Panel B, is it possible to make structure visualization three rows
    instead of two rows? ... it's not clear how things move relative to the reference configuration, i.e., is it
    turning? What is the hinge, and what rotation, etc.?"

(A) The landscape with path 1 as one heavy ink line and paths 2-5 as lighter coloured lines (all heavier than before,
named in a key); every transition state is a short red bar across its path with the dagger set beside the path, so
that no symbol lies on a line. The profile of path 1 stands over the dragged energy, on one axis of positions. The
state on the crystal pose (printed 5) has its circle filled pale gold inside a second ring, under the tag "1HA3"
(21 Nov 2026: the dominant state 1 is not the crystal pose, and the reader must see at once which state is).

(B) The ten structures of path 1 in three rows of four cells, from the renders of
``scripts.paper.eftu_aurodox_hinge_insets``: one camera down the hinge axis of domains II-III, one frame, domain I
(sage) fixed, state 1 in grey. The motion is drawn from the measured numbers of those renders: the hinge (ring with
a dot), the turn of domains II-III about it (slate arrow past their rim, with the angle of the best-fit rotation)
and the turn of the antibiotic (gold arrow from where its far end was to where it is, with its angle; the dark bead
is its pyridone end). An arrow is drawn where the turn is 15 degrees or more and its end travels 8 A or more. The
two cells left in the last row hold the key.

    PYTHONPATH=src:. python -P -m scripts.paper.figure_audit -m scripts.paper.body_figures.eftu_aurodox_path1 --out DIR
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from scripts.paper import eftu_context_figures as X
from scripts.paper.body_figures import eftu_gtp_aurodox as G
from scripts.paper.eftu_aurodox_hinge_insets import PATH1, STEM

T = "aurodox-antibiotic"
ROW_A = 2.50  # in, the landscape and the two stacked profiles
A_LEFT, A_LW = 0.68, 2.30  # in, the landscape's left edge (a y label of two lines) and its width
A_PX, A_PW = 4.02, 2.52  # in, the left edge and the width of the two profiles
LW_MAIN, LW_BRANCH, HALO = 2.6, 1.5, 1.7  # pt: path 1, paths 2-5, the white edge on either side of a line
DAGGER_OFF = 9.5  # pt, a dagger's centre from the centre line of its path
TS_BAR = 4.6  # pt, half the length of the bar that marks a transition state on its path
#: a dagger slid along its path, pt (toward the path's end: positive), where it would stand too near a state's circle
DAGGER_SLIDE = {"T3-5-0": 7.0, "T2-3-0": -4.0, "T3-4-0": 6.0}
#: the side of its path a dagger takes where the freer side by distance reads worse (a direction on the page: x right, y up)
DAGGER_TOWARD = {"T3-5-0": (1.0, 0.0)}
COLS, GAP, ROW_GAP = 4, 0.06, 0.04  # the grid of structures: columns, inches between cells and between rows
B_LEFT, B_RIGHT = 0.06, 0.04
HEAD_B = 0.27  # in, the band of a structure's mark and value
MIN_TURN, MIN_TRAVEL = 15.0, 8.0  # degrees and A: below these no arrow is drawn
LABEL_OFF = 9.5  # pt, an angle's centre from its arrow
TAG_DX = -8.0  # pt, the centre of the crystal's name from the centre of its state's circle on the landscape
#: where along its arrow the angle of domains II-III stands (0.5: the middle), per structure
DOM_LABEL_T: dict = {}
#: where along its bow the angle of the antibiotic stands, and the side (+1 outside the bow, -1 inside), per structure
LIG_LABEL: dict = {"S7": (0.16, 1.0), "T7-8-0": (0.18, 1.0), "S10": (0.30, 1.0)}  # clear of the other arrow and its angle
SLATE_DARK, GOLD_DARK, END_DARK = "#36457f", "#8a6418", "#3a2a10"
SAGE, SLATE_BODY, GHOST, GOLD = "#8dba8f", "#aab4d8", "#c9cfca", "#d9ad4c"
B_HEAD = "Structures along path 1, seen down the hinge axis of domains II\u2013III"
VALUES = {**X.AURODOX_VALUES, "S10": r"$9.1$, shallow"}


def _heavier_paths(ax, D: dict) -> None:
    """The route's strings on the landscape again: path 1 heavy and on top, the others lighter, each on a white edge."""
    C, _CF = G._modules()
    path = C.route_path(D)
    for ln in list(ax.lines):  # the lines ``draw_paths_on_plane`` drew
        if abs(ln.get_linewidth() - 0.75) < 1e-6 or (ln.get_color() == "white" and abs(ln.get_linewidth() - 2.4) < 1e-6):
            ln.remove()
    ext = path.get("ext", np.zeros(len(path["xy"]), dtype=bool))
    for k, idx in reversed(list(enumerate(C.independent_paths(path)))):
        xy = path["xy"][idx]
        lw = LW_MAIN if k == 0 else LW_BRANCH
        z = 6.0 if k == 0 else 4.0
        ax.plot(xy[:, 0], xy[:, 1], color="white", lw=lw + 2 * HALO, solid_capstyle="round", zorder=z)
        for part, ls in ((~ext[idx], "-"), (ext[idx], C.EXT_DASH)):
            if part.any():
                ax.plot(np.where(part, xy[:, 0], np.nan), np.where(part, xy[:, 1], np.nan), color=C.PATH_COLOURS[k % len(C.PATH_COLOURS)],
                        lw=lw, ls=ls, zorder=z + 1, solid_capstyle="round")
    return path


def _daggers_beside(fig, ax, D: dict, path: dict) -> None:
    """Every transition state of the landscape: a short red bar across its path where it lies, and its dagger moved
    off the line, to the side that is freer of the other marks and of the other paths."""
    C, _CF = G._modules()
    fig.canvas.draw()
    to_px, to_data = ax.transData.transform, ax.transData.inverted().transform
    pt = fig.dpi / 72.0
    ok = np.isfinite(path["xy"]).all(axis=1)
    pxy = np.full_like(path["xy"], np.nan, dtype=float)
    pxy[ok] = to_px(path["xy"][ok])
    daggers = [tx for tx in ax.texts if "ddagger" in tx.get_text()]
    others = [np.asarray(to_px(tx.get_position()), dtype=float) for tx in ax.texts if tx.get_text().strip()]
    saddles = {k: np.asarray(m["xy"], dtype=float) for k, m in D["marks"].items() if m.get("kind") == "ts"}
    placed = []
    for tx in daggers:
        here = np.asarray(tx.get_position(), dtype=float)
        k = min(saddles, key=lambda q: float(np.linalg.norm(to_px(saddles[q]) - to_px(here))))
        s_px = np.asarray(to_px(saddles[k]), dtype=float)
        d = np.linalg.norm(pxy - s_px, axis=1)
        i = int(np.nanargmin(d))
        a, b = max(i - 2, 0), min(i + 2, len(pxy) - 1)
        while not ok[a]:
            a += 1
        while not ok[b]:
            b -= 1
        on = pxy[i]  # the point of the path at the transition state
        u = pxy[b] - pxy[a]
        u /= max(np.linalg.norm(u), 1e-9)
        n = np.array([-u[1], u[0]])
        best, best_free = None, -1.0
        for side in (1.0, -1.0):
            cand = on + side * DAGGER_OFF * pt * n + DAGGER_SLIDE.get(k, 0.0) * pt * u
            far = [np.linalg.norm(cand - o) for o in others if np.linalg.norm(o - s_px) > 2.0 * pt] + [np.linalg.norm(cand - p) for p in placed]
            line = np.linalg.norm(pxy[ok & (d > 1.6 * DAGGER_OFF * pt)] - cand, axis=1)
            free = min(min(far, default=1e9), float(line.min()) if len(line) else 1e9)
            if k in DAGGER_TOWARD:
                free = float(side * n @ np.asarray(DAGGER_TOWARD[k]))
            if free > best_free:
                best, best_free = cand, free
        placed.append(best)
        tx.set_position(tuple(to_data(best)))
        tx.set_bbox(dict(boxstyle="round,pad=0.03", fc="white", ec="none", alpha=0.8))
        tx.set_zorder(11)
        p0, p1 = to_data(on - TS_BAR * pt * n), to_data(on + TS_BAR * pt * n)
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=C.TS_RED, lw=1.5, solid_capstyle="butt", zorder=9)


def _path_key(ax) -> None:
    """The key of the lines on the landscape, in its empty lower right corner."""
    from matplotlib.lines import Line2D

    C, _CF = G._modules()
    handles = [Line2D([], [], color=C.PATH_COLOURS[0], lw=LW_MAIN, label="path 1"),
               Line2D([], [], color=C.PATH_COLOURS[1], lw=LW_BRANCH, label="paths 2\u20135")]
    leg = ax.legend(handles=handles, fontsize=C.FS["legend"], frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.0),
                    handlelength=1.5, handletextpad=0.5, borderaxespad=0.25, labelspacing=0.25)
    leg.set_zorder(12)
    # paths 2-5 have a colour each: the second handle shows them all, as four short strokes
    fig = ax.figure
    fig.canvas.draw()
    h = leg.legend_handles[1]
    box = h.get_window_extent(fig.canvas.get_renderer())
    h.set_visible(False)
    inv = ax.transAxes.inverted().transform
    (x0, y0), (x1, _y1) = inv((box.x0, 0.5 * (box.y0 + box.y1))), inv((box.x1, 0.5 * (box.y0 + box.y1)))
    n = 4
    for j in range(n):
        a, b = x0 + (x1 - x0) * j / n, x0 + (x1 - x0) * (j + 0.78) / n
        ax.plot([a, b], [y0, y0], color=C.PATH_COLOURS[1 + j], lw=LW_BRANCH + 0.4, transform=ax.transAxes, zorder=13, solid_capstyle="butt")


def _crystal_state(fig, ax, D: dict) -> None:
    """The crystal-like pose on the landscape (``eftu_gtp_aurodox.CRYSTAL_KEY``): its numbered circle marked, and the
    crystal named over it."""
    from matplotlib import patheffects as pe
    from matplotlib.text import Text

    C, _CF = G._modules()
    G._min_size(fig.findobj(Text), G.SCALE["aurodox"])  # the mark is sized to the circle: every text at its final size first
    num = G.crystal_number()
    to_px = ax.transData.transform
    home = to_px(np.asarray(D["marks"][G.CRYSTAL_KEY]["xy"], dtype=float))
    marks = [tx for tx in ax.texts if tx.get_text() == num and tx.get_bbox_patch() is not None]
    tx = min(marks, key=lambda t: float(np.linalg.norm(to_px(t.get_position()) - home)))
    radius = G.crystal_glyph(fig, tx)
    # a little left of the circle's centre: path 3 leaves this state to the upper right
    ax.annotate(G.CRYSTAL_TAG, xy=tx.get_position(), xytext=(TAG_DX, radius + 1.6), textcoords="offset points", ha="center", va="bottom",
                fontsize=C.FS["legend"], color=C.INK, zorder=12, annotation_clip=False,
                path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])


def _arrow(ax, pts: np.ndarray, color: str, lw: float, head: float, z: float = 8.0) -> None:
    from matplotlib import patheffects as pe
    from matplotlib.patches import FancyArrowPatch
    from matplotlib.path import Path as MPath

    patch = FancyArrowPatch(path=MPath(pts), arrowstyle="-|>", lw=lw, color=color, mutation_scale=head, zorder=z, shrinkA=0, shrinkB=0,
                            joinstyle="round", capstyle="round")
    patch.set_path_effects([pe.withStroke(linewidth=lw + 2.4, foreground="white")])
    ax.add_patch(patch)


def _label(ax, at, text: str, color: str, offset_pt=(0.0, 0.0), fs: float = 10.0, **kw) -> None:
    from matplotlib import patheffects as pe

    ax.annotate(text, xy=tuple(at), xytext=offset_pt, textcoords="offset points", ha=kw.pop("ha", "center"), va=kw.pop("va", "center"),
                fontsize=fs, color=color, zorder=12, annotation_clip=False,
                path_effects=[pe.withStroke(linewidth=2.2, foreground="white")], **kw)


def hinge_mark(ax, c, ms: float = 5.6) -> None:
    C, _CF = G._modules()
    ax.plot(*c, marker="o", ms=ms, mfc="white", mec=C.INK, mew=1.0, zorder=10, clip_on=False)
    ax.plot(*c, marker="o", ms=ms * 0.32, color=C.INK, zorder=11, clip_on=False)


def motion_marks(d: dict, key: str) -> dict:
    """The hinge, and the two turns of a structure against state 1, from the pixels and numbers of its render:
    ``arcs`` (points in pixels of the render, colour) and ``labels`` (pixel, text, colour, offset in points)."""
    an, mo = {k: np.asarray(v, dtype=float) for k, v in d["anchors"].items()}, d["notes"].get("motion", {})
    out = {"hinge": an["hinge"], "arcs": [], "labels": []}
    if not mo:
        return out
    px_A = d["px_per_A"]
    if mo["domains_turn_deg"] >= MIN_TURN:
        c = an["hinge"]
        v0, v1 = an["rim0"] - c, an["rim"] - c
        a0, a1 = math.atan2(v0[1], v0[0]), math.atan2(v1[1], v1[0])
        dt = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
        R = max(np.linalg.norm(v0), np.linalg.norm(v1)) + 2.2 * px_A
        ts = np.linspace(a0, a0 + dt, 70)
        out["arcs"].append((np.stack([c[0] + R * np.cos(ts), c[1] + R * np.sin(ts)], 1), SLATE_DARK))
        mid = a0 + DOM_LABEL_T.get(key, 0.5) * dt
        o = np.array([math.cos(mid), math.sin(mid)])
        out["labels"].append((c + R * o, rf"${mo['domains_turn_deg']:.0f}^\circ$", SLATE_DARK, (LABEL_OFF * o[0], -LABEL_OFF * o[1])))
    travel = float(np.linalg.norm(an["lig:far"] - an["lig0:far"])) / px_A
    if mo["aurodox_turn_deg"] >= MIN_TURN and travel >= MIN_TRAVEL:
        p0, p1 = an["lig0:far"], an["lig:far"]
        chord = p1 - p0
        n = np.array([-chord[1], chord[0]]) / max(np.linalg.norm(chord), 1e-9)
        pivot = 0.5 * (an["lig0:ring"] + an["lig:ring"])
        if n @ (0.5 * (p0 + p1) - pivot) < 0:
            n = -n  # the bow away from the end that turns least
        sag = float(np.clip(0.5 * math.tan(math.radians(min(mo["aurodox_turn_deg"], 179.0)) / 4.0), 0.10, 0.42)) * np.linalg.norm(chord)
        ctrl = 0.5 * (p0 + p1) + 2.0 * sag * n
        tt = np.linspace(0.0, 1.0, 50)[:, None]
        curve = (1 - tt) ** 2 * p0 + 2 * (1 - tt) * tt * ctrl + tt ** 2 * p1
        out["arcs"].append((curve, GOLD_DARK))
        t_, side = LIG_LABEL.get(key, (0.5, 1.0))  # where along the bow its angle stands, and on which side (+1: outside)
        at = (1 - t_) ** 2 * p0 + 2 * (1 - t_) * t_ * ctrl + t_ ** 2 * p1
        tan = 2 * (1 - t_) * (ctrl - p0) + 2 * t_ * (p1 - ctrl)
        nn = np.array([-tan[1], tan[0]]) / max(np.linalg.norm(tan), 1e-9)
        nn = side * (nn if nn @ n > 0 else -nn)
        out["labels"].append((at, rf"${mo['aurodox_turn_deg']:.0f}^\circ$", GOLD_DARK, ((LABEL_OFF + 1.0) * nn[0], -(LABEL_OFF + 1.0) * nn[1])))
    return out


def draw_motion(ax, marks: dict, fs: float, pt_per_px: float) -> None:
    hinge_mark(ax, marks["hinge"])
    for pts, colour in marks["arcs"]:
        length = float(np.hypot(*np.diff(pts, axis=0).T).sum()) * pt_per_px
        k = float(np.clip(length / 26.0, 0.55, 1.0))  # a short arrow is lighter: its head must not be all there is
        _arrow(ax, pts, colour, 2.0 * max(k, 0.75), 10.5 * k, z=9.0 if colour == GOLD_DARK else 8.0)
    for at, text, colour, off in marks["labels"]:
        _label(ax, at, text, colour, offset_pt=off, fs=fs)


def common_crop(docs: dict, marks: dict, cw_in: float) -> tuple:
    """One crop for the ten panels (pixels of the render: x0, y0, x1, y1): everything any panel draws, its arrows and
    the angles beside them."""
    import matplotlib.pyplot as plt

    C, _CF = G._modules()
    box = None
    for k, d in docs.items():
        img = plt.imread(C.INS / d["png"])
        ys, xs = np.nonzero(img[..., 3] > 0.04)
        b = np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=float)
        box = b if box is None else np.array([min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]), max(box[3], b[3])])
    for _ in range(2):  # the labels' size in pixels depends on the crop
        px_pt = (box[2] - box[0]) / (cw_in * 72.0)
        ext = box.copy()
        for k in docs:
            for pts, _c in marks[k]["arcs"]:
                ext = np.array([min(ext[0], pts[:, 0].min() - 3 * px_pt), min(ext[1], pts[:, 1].min() - 3 * px_pt),
                                max(ext[2], pts[:, 0].max() + 3 * px_pt), max(ext[3], pts[:, 1].max() + 3 * px_pt)])
            for at, _t, _c, off in marks[k]["labels"]:
                cx, cy = at[0] + off[0] * px_pt, at[1] - off[1] * px_pt
                ext = np.array([min(ext[0], cx - 10 * px_pt), min(ext[1], cy - 6.5 * px_pt), max(ext[2], cx + 10 * px_pt), max(ext[3], cy + 6.5 * px_pt)])
        box = ext
    pad = 1.5 * (box[2] - box[0]) / (cw_in * 72.0)
    return box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad


def draw_grid(fig, D: dict, y0: float) -> float:
    """The ten structures of path 1 in rows of ``COLS`` cells, in the order of the string, and the key in the cells
    left; returns the height of the grid, inches."""
    C, CF = G._modules()
    W, H = fig.get_size_inches()
    docs = {k: json.loads((C.INS / f"{STEM.format(k)}.json").read_text()) for k in PATH1}
    marks = {k: motion_marks(docs[k], k) for k in PATH1}
    cw = (W - B_LEFT - B_RIGHT - GAP * (COLS - 1)) / COLS
    bx0, by0, bx1, by1 = common_crop(docs, marks, cw)
    ih = cw * (by1 - by0) / (bx1 - bx0)
    row_h = ih + HEAD_B
    rows = -(-len(PATH1) // COLS)
    total = rows * row_h + (rows - 1) * ROW_GAP
    rr = fig.canvas.get_renderer()
    for j, k in enumerate(PATH1):
        r, c = divmod(j, COLS)
        x = B_LEFT + c * (cw + GAP)
        yr = y0 + total - (r + 1) * row_h - r * ROW_GAP
        kind, gtext, value = C.mark_info(D, k)
        value = VALUES.get(k, value)
        yh = yr + ih + 0.5 * HEAD_B - 0.01
        C.glyph(fig, (x + 0.14) / W, yh / H, kind, gtext, size=C.FS["glyph"], transform=fig.transFigure, z=12)
        head = fig.text((x + 0.28) / W, yh / H, value, fontsize=C.FS["head"], ha="left", va="center", zorder=12)
        wide = head.get_window_extent(rr).width / fig.dpi
        if wide > cw - 0.30:
            head.set_fontsize(C.FS["head"] * (cw - 0.30) / wide)
        ax, _real = C.draw_inset(fig, [x / W, yr / H, cw / W, ih / H], STEM.format(k), None)
        ax.set_position([x / W, yr / H, cw / W, ih / H])
        ax.set_xlim(bx0, bx1)
        ax.set_ylim(by1, by0)
        draw_motion(ax, marks[k], C.FS["inset"], cw * 72.0 / (bx1 - bx0))
    # ---- the key, in the cells the last row leaves
    used = len(PATH1) % COLS
    if used:
        from matplotlib.lines import Line2D
        from matplotlib.patches import FancyArrowPatch, Rectangle

        x0 = B_LEFT + used * (cw + GAP) + 0.04
        pitch, sw = 0.215, 0.20
        y_top = y0 + 0.5 * ih + 1.5 * pitch
        fs = C.FS["legend"]
        col2 = x0 + 1.37

        def text(x, row, s_):
            fig.text(x / W, (y_top - (row + 0.5) * pitch) / H, s_, fontsize=fs, ha="left", va="center")

        for row, (colr, s_) in enumerate(((SAGE, "domain I (fixed)"), (SLATE_BODY, "domains II–III"), (GHOST, "state 1"))):
            yc = y_top - (row + 0.5) * pitch
            fig.add_artist(Rectangle((x0 / W, (yc - 0.055) / H), sw / W, 0.11 / H, transform=fig.transFigure, fc=colr, ec=C.INK, lw=0.4))
            text(x0 + sw + 0.07, row, s_)
        # aurodox: a gold bar with the dark bead at one end
        yc = y_top - 0.5 * pitch
        fig.add_artist(Line2D([(col2 + 0.03) / W, (col2 + sw) / W], [yc / H, yc / H], transform=fig.transFigure, color=GOLD, lw=3.2, solid_capstyle="round"))
        fig.add_artist(Line2D([(col2 + 0.03) / W], [yc / H], transform=fig.transFigure, marker="o", ms=5.6, color=END_DARK, lw=0))
        text(col2 + sw + 0.07, 0, "aurodox, pyridone end dark")
        yc = y_top - 1.5 * pitch
        fig.add_artist(Line2D([(col2 + 0.5 * sw) / W], [yc / H], transform=fig.transFigure, marker="o", ms=5.6, mfc="white", mec=C.INK, mew=1.0, lw=0))
        fig.add_artist(Line2D([(col2 + 0.5 * sw) / W], [yc / H], transform=fig.transFigure, marker="o", ms=1.8, color=C.INK, lw=0))
        text(col2 + sw + 0.07, 1, "hinge of domains II–III")
        yc = y_top - 2.5 * pitch
        for dx, colr in ((-0.02, SLATE_DARK), (0.11, GOLD_DARK)):
            fig.add_artist(FancyArrowPatch(((col2 + dx) / W, (yc - 0.05) / H), ((col2 + 0.11 + dx) / W, (yc + 0.045) / H),
                                           connectionstyle="arc3,rad=-0.45", arrowstyle="-|>", mutation_scale=5.5, lw=1.3, color=colr,
                                           transform=fig.transFigure))
        text(col2 + sw + 0.07, 2, "turn against state 1")
    return total


def fig_aurodox(out: Path) -> Path:
    import matplotlib.pyplot as plt

    C, CF = G._modules()
    s = G.SCALE["aurodox"]
    D = C.load(T)
    probe = CF.begin(6.0)
    grid_h = draw_grid(probe, D, 0.0)
    plt.close(probe)
    H = X.HEAD_H + ROW_A + X.HEAD_H + grid_h + 0.04
    fig = CF.begin(H)
    for letter, y_top, text in (("A", H, X.HEAD[T]), ("B", grid_h + 0.04 + X.HEAD_H, B_HEAD)):
        fig.text(0.02 / CF.W, (y_top - 0.03) / H, letter, fontproperties=C.bold(C.FS["title"]), ha="left", va="top")
        fig.text(0.30 / CF.W, (y_top - 0.045) / H, text, fontsize=C.FS["title"] - 1, ha="left", va="top")
    n0 = len(fig.axes)
    with G._layout(L_W=A_LW, L_LEFT=A_LEFT):
        C.draw_row(fig, T, y0=grid_h + 0.04 + X.HEAD_H, title=None, h=ROW_A, only_keys=[], profile_path=0, p_x=A_PX, p_w=A_PW,
                   skip_marks=X.AURODOX_SKIP, add_marks=X.AURODOX_SADDLES)
    axes = fig.axes[n0:]
    G._refit_profiles(fig, axes, s)
    land = next(a for a in axes if "aurodox" in a.get_ylabel())
    path = _heavier_paths(land, D)
    _daggers_beside(fig, land, D, path)
    _path_key(land)
    draw_grid(fig, D, 0.04)
    _crystal_state(fig, land, D)
    return G._save(fig, "eftu_aurodox", out, s)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    X.setup()
    C, _CF = G._modules()
    drag, fs, motion = C.DRAG_PANEL, dict(C.FS), dict(C.MOTION)
    C.DRAG_PANEL = True
    C.set_motion(True)
    C.set_label_size("body")
    try:
        print(fig_aurodox(a.out), flush=True)
    finally:
        C.set_layout("default")
        C.DRAG_PANEL = drag
        C.MOTION.clear()
        C.MOTION.update(motion)
        C.FS.clear()
        C.FS.update(fs)


if __name__ == "__main__":
    main()
