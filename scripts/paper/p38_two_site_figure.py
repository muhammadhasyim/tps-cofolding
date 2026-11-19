#!/usr/bin/env python
"""p38alpha with 4-FPP alone and with SB203580 + 4-FPP, one row per ligand context (17 Nov 2026).

The user, 17 Nov 2026, on the one-row version: "why the protein viz only shows one protein that has two ligands in there?
Shouldn't it be like we have two identical proteins but different ligand placements, each of them we can zoom in to the two
pockets ... you seem to imply that ATP site and lipid pocket can be simultaneously occupied by overlapping molecules."
Each row now holds the landscape of one context on the ligand RMSDs to the two 4-FPP sites of 2P5A (ATP site, lipid
pocket), the whole kinase of its dominant state 1 with the two pockets in gold (dashed boxes), and the framed close-ups of
the two pockets in that state: (A) 4-FPP alone, in the ATP site, the lipid pocket empty (4-FPP of the rare state 2 in
grey); (B) SB203580 in the ATP site and 4-FPP in the lipid pocket, with the positions of 4-FPP along its slide out of the
pocket in grey (saddle, state 2). Colour is always state 1 and grey the same ligand in a rare state, so no two ligands
overlap. (C) -ln p along the string of (B) and the energy of the system dragged along it in ff14SB/GAFF.

18 Nov 2026 (the user, on the redrawn Figure 3: "I really like the ratio between label fontsize in this plot compared
to the fontsize of the actual main text ... Do similar ratios for fontsizes in all the results plots!"): the figure is
drawn on a canvas ``ZOOM`` times narrower than the 6.75-in page with the usual font table, so that at the same printed
width every text prints ``ZOOM`` times larger (ticks 10.2 pt, axis labels and titles 10.9 pt, the text of the structure
panels 10.2 pt, the marks of the landscapes 9.5 pt, panel letters 11 pt). The three rows of structures keep their
design, shrunk with their text; the two profiles of (C) and the key of the structure panels, which stood in a column at
the right, now form a row under them, the profiles side by side over one axis label, and the colour bar stands under
the landscape of (A).

    PYTHONPATH=src:. pixi run python -m scripts.paper.p38_two_site_render      # the renders (PyMOL)
    PYTHONPATH=src:. pixi run python -m scripts.paper.p38_two_site_figure --out <paper>/figures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.paper import case_figure_draw as C
from scripts.paper import cell_figures as F

FS = C.FS
INK = C.INK
ZOOM = 1.36  # the page width over the canvas width: what every font size is multiplied by in print
W = 6.75 / ZOOM  # the canvas, inches (all lengths below are canvas inches)
FS_PANEL = 7.5  # text inside the structure panels (10.2 pt in print)
FS_MARK = 7.0  # the marks of the landscapes (9.5 pt in print; 5.4 pt on the 6.75-in canvas)
FS_LETTER = 11.0 / ZOOM  # panel letters: 11 pt in print, as in every figure
K = FS_PANEL / 8.5  # the block of structures against its 6.75-in version: the frames shrink with their text
HB = 1.12 * K  # height of a row of structures
GAP = 0.24  # between two rows: the pocket names under one, the ligand names over the next (0.27 until 18 Nov 2026)
# the profiles of (C): bottom and height (0.74 until 18 Nov 2026; the user: "IF you can make the figure slightly shorter")
Y_P, HP = 0.36, 0.60
Y_C = Y_P + HP + 0.31  # bottom of the row of state 3 of B
Y_B = Y_C + HB + GAP  # bottom of the row of state 2 of B
Y_A = Y_B + HB + GAP  # bottom of row A
H = Y_A + HB + 0.21
XS = W - 0.10 - 3.53 * K  # left edge of the block of structures (3.53 in wide on the 6.75-in canvas)
LBOX = (0.60, 1.00, 1.04)  # a landscape: left edge, width, height
CAP = 30.0
SLATE, GOLD, GOLD_TXT, GREY = "#5b6fae", "#d9a441", "#b07a14", "#7d8580"


def axin(fig, x: float, y: float, w: float, h: float, **kw):
    """Axes at canvas inches (x, y) from the bottom left, w by h (``cell_figures.axin`` assumes the 6.75-in page)."""
    return fig.add_axes([x / W, y / H, w / W, h / H], **kw)


def letter(fig, x: float, y: float, text: str) -> None:
    """A panel letter with its foot at canvas inches (x, y)."""
    fig.text(x / W, y / H, text, fontproperties=C.bold(FS_LETTER), ha="left", va="bottom")


def landscape(fig, t: str, box, *, path: bool, title: str, xlabel: bool, cbar: bool):
    """One landscape (box: inches x, y, w, h) with its states; the string and saddle where the route has one."""
    from matplotlib.colors import LinearSegmentedColormap

    D = C.load(t)
    ax = axin(fig, *box)
    cmap = LinearSegmentedColormap.from_list("fes_soft", ["#24305a", "#3f5a92", "#5f8fa8", "#8dba8f", "#c9dcaa", "#f1efd9"])
    S, Fd = D["S"], D["disp"]
    xc, yc = 0.5 * (S["xe"][1:] + S["xe"][:-1]), 0.5 * (S["ye"][1:] + S["ye"][:-1])
    main = np.isfinite(Fd) & (Fd <= CAP + 4)
    pcm = ax.contourf(xc, yc, np.where(main, np.minimum(Fd, CAP), np.nan).T, levels=np.linspace(0, CAP, 65), cmap=cmap, vmin=0, vmax=CAP)
    pcm.set_rasterized(True)
    pcm.set_edgecolor("face")
    ax.contour(xc, yc, np.where(main, Fd, np.nan).T, levels=np.arange(3, CAP, 3), colors="white", linewidths=0.3, alpha=0.7)
    route = None
    if path:
        route = C.route_path(D)
        C.draw_paths_on_plane(ax, route)
    # 17 Nov 2026 (the user: "the number labeling in the FES obscure the basins depth"): each mark stands beside its
    # basin, joined to it by a thin line, at the free spot farthest from the other marks and from the string
    gl = {}
    keys = [k for k in D["route"]["order"] if k in D["marks"]]
    pts = {k: np.array(D["marks"][k]["xy"], dtype=float) for k in keys}
    busy = [p_ for p_ in pts.values()] + ([] if route is None else [q for q in route["xy"][::3] if np.isfinite(q).all()])
    placed = []
    for k in keys:
        kind, gtext, _ = C.mark_info(D, k)
        best = None
        for r_ in (10.5, 13.5):  # 8.5 and 11 for the marks of 5.4 pt: a mark of ``FS_MARK`` is 8 axis units across
            for ang in np.radians(np.arange(0, 360, 30)):
                c = pts[k] + r_ * np.array([np.cos(ang), np.sin(ang)])
                if not (1.5 <= c[0] <= 39.5 and 0.5 <= c[1] <= 37.5):
                    continue
                others = [b for b in busy if np.hypot(*(b - pts[k])) > 1e-6] + placed
                score = min(np.hypot(*(c - b)) for b in others) - 0.15 * r_
                if best is None or score > best[0]:
                    best = (score, c)
        c = best[1] if best is not None else pts[k]
        placed.append(c)
        u = (c - pts[k]) / max(np.hypot(*(c - pts[k])), 1e-9)
        ax.plot([pts[k][0] + 1.6 * u[0], c[0] - 4.4 * u[0]], [pts[k][1] + 1.6 * u[1], c[1] - 4.4 * u[1]], color=INK, lw=0.5, zorder=9)
        C.glyph(ax, c[0], c[1], kind, gtext, size=FS_MARK - 1.5 * (kind == "ts"))  # the dagger is set 2.5 pt above its size
        gl[k] = ax.texts[-1]
    ax.set_xlim(-4, 44)
    ax.set_ylim(-4, 42)
    ax.set_xticks([0, 20, 40])
    ax.set_yticks([0, 20, 40])
    ax.tick_params(labelsize=FS["tick"], pad=1.5)
    ax.set_ylabel("4-FPP RMSD to\nlipid-pocket pose (Å)", fontsize=FS["label"], labelpad=1.5)
    if xlabel:
        ax.set_xlabel("4-FPP RMSD to\nATP-site pose (Å)", fontsize=FS["label"], labelpad=1.5)  # two lines: it stands beside a row of structures
    else:
        ax.set_xticklabels([])
    fig.text((box[0] - 0.40) / W, (box[1] + box[3] + 0.05) / H, title, ha="left", va="bottom", fontsize=FS["head"], fontweight="bold")
    if cbar:
        # under the landscape (18 Nov 2026): above it the bar and its numbers took a strip over the whole figure
        cax = axin(fig, box[0] + box[2] - 0.40, box[1] - 0.20, 0.38, 0.05)
        cb = fig.colorbar(pcm, cax=cax, orientation="horizontal")
        cb.ax.tick_params(labelsize=FS["cbar"], length=1.5, pad=1)
        cb.set_ticks([0, CAP / 2, CAP])
        cb.outline.set_linewidth(0.4)
        fig.text((box[0] + box[2] - 0.45) / W, (box[1] - 0.175) / H, r"$F_\theta$", fontsize=FS["cbar"], ha="right", va="center")
    return D, ax, route


def structure_row(fig, r: str, y0: float, whole_labels: list, rows_atp, rows_lip, labels_atp=None, labels_lip=None, tag=("1", "2")):
    """Row ``r`` ("a": 4-FPP alone, "b": SB203580 + 4-FPP), state 2 in colour over state 1 in grey with the arrows of what
    moves (drawn from the renders' JSON): the whole kinase with the two close-up frames
    dashed, and the framed close-ups of the ATP site and of the lipid pocket. ``whole_labels`` are the ligand names of
    the whole view (name, position across the view, colour), ``rows_*`` the lines printed in a close-up, (state
    numbers, text, colour), and ``labels_*`` the residues named in it. Returns the two close-up axes."""
    from matplotlib import patheffects as pe
    from matplotlib.patches import ConnectionPatch, Rectangle

    halo = [pe.withStroke(linewidth=1.8, foreground="white")]
    wx, ww = XS, 1.10 * K
    wj = json.loads((C.INS / f"p38ts_{r}_whole.json").read_text())
    wh = ww * wj["size"][1] / wj["size"][0]
    ax_w, _ = C.draw_inset(fig, [wx / W, (y0 + (HB - wh) / 2) / H, ww / W, wh / H], f"p38ts_{r}_whole", None)
    anchors = wj["anchors"]
    # the ligand names above the kinase, in the ligand's colour, each joined to its ligand (the right of the view is
    # taken by the lines to the close-ups)
    for lab, fx, col in whole_labels:
        ax_w.annotate(lab, xy=tuple(anchors[f"lab:{lab}"]), xytext=(fx * wj["size"][0], -0.035 * wj["size"][1]), ha="center", va="bottom",
                      fontsize=FS_PANEL, color=col, zorder=25, annotation_clip=False, path_effects=halo,
                      arrowprops=dict(arrowstyle="-", lw=0.5, color=INK, shrinkA=0.5, shrinkB=1.5))
    boxes = ((XS + 1.17 * K, y0 + (HB - 0.96 * K) / 2, 1.20 * K, 0.96 * K), (XS + 2.43 * K, y0 + (HB - 1.10 * K) / 2, 1.10 * K, 1.10 * K))
    out = []
    # under the whole view, which state is drawn against which: the reference, an arrow, the state in colour
    for q, num in enumerate(tag):
        C.glyph(ax_w, 0.33 + 0.34 * q, -0.075, "state", num, size=FS_PANEL, transform=ax_w.transAxes, z=24)
    ax_w.text(0.50, -0.075, r"$\rightarrow$", transform=ax_w.transAxes, ha="center", va="center", fontsize=FS_PANEL, color=INK, zorder=24)
    # the two states of the ligand that moves, numbered beside its grey and its coloured position
    at = {key: np.array(anchors[key], dtype=float) + [0.0, 0.14 * wj["size"][1]] for key in ("state1", "state2") if key in anchors}
    if len(at) == 2:  # two marks nearer than their own width are pushed apart along the line that joins them
        d = at["state2"] - at["state1"]
        short = 0.21 * wj["size"][0] - np.hypot(*d)
        if short > 0:
            at["state1"] -= 0.5 * short * d / np.hypot(*d)
            at["state2"] += 0.5 * short * d / np.hypot(*d)
    for num, key in (("1", "state1"), ("2", "state2")):
        if key in at:
            C.glyph(ax_w, at[key][0], at[key][1], "state", num, size=FS_PANEL - 0.5, z=24)
    for i, (box, kind, lab, rows, zlabels) in enumerate(zip(boxes, ("atp", "lipid"), ("ATP site", "lipid pocket"), (rows_atp, rows_lip),
                                                           (labels_atp, labels_lip))):
        zax, _ = C.draw_inset(fig, [box[0] / W, box[1] / H, box[2] / W, box[3] / H], f"p38ts_{r}_{kind}", zlabels, labels_inside=True)
        zax.add_patch(Rectangle((0, 0), 1, 1, transform=zax.transAxes, fill=False, ec=INK, lw=0.6, clip_on=False, zorder=20))
        cs = [anchors[f"zoombox{i}:{q}"] for q in range(4)]
        bx0, bx1 = min(c[0] for c in cs), max(c[0] for c in cs)
        by0, by1 = min(c[1] for c in cs), max(c[1] for c in cs)
        ax_w.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False, ec=INK, lw=0.6, ls=(0, (3, 2)), clip_on=False, zorder=20))
        if i == 0:
            # the length of the arrow of the whole view stood beside the arrow's head, across the dashed frame of the
            # lipid pocket and against the mark of state 2; over that frame's right end it lay on the line to the
            # ATP-site close-up. It is set over the frame of the ATP site, at its left end, above the arrow's tail and
            # clear of every line (18 Nov 2026)
            for tx in ax_w.texts:
                if "Å" in tx.get_text():
                    tx.set_position((bx0 + 0.01 * wj["size"][0], by0 - 0.015 * wj["size"][1]))
                    tx.set_ha("left")
                    tx.set_va("bottom")
        for (qx, qy), (fx, fy) in (((bx1, by0), (0, 1)), ((bx1, by1), (0, 0))):
            fig.add_artist(ConnectionPatch(xyA=(qx, qy), coordsA=ax_w.transData, xyB=(fx, fy), coordsB=zax.transAxes, color=INK, lw=0.4, alpha=0.8, zorder=19))
        # the name of the pocket under its frame (inside, it lay on the arrows of the residues)
        fig.text((box[0] + box[2] / 2) / W, (box[1] - 0.035) / H, lab, ha="center", va="top", fontsize=FS_PANEL, color=INK)
        # who sits here: the state number beside what the pocket holds in that state, in the ligand's colour
        for j, (nums, name, col) in enumerate(rows):
            for q, num in enumerate(nums):
                C.glyph(zax, 0.08 + 0.16 * q, 0.91 - 0.20 * j, "state", num, size=FS_PANEL, transform=zax.transAxes, z=22)
            zax.text(0.185 + 0.16 * (len(nums) - 1), 0.91 - 0.20 * j, name, transform=zax.transAxes, ha="left", va="center", fontsize=FS_PANEL,
                     color=col, zorder=22, path_effects=halo)
        out.append(zax)
    return out


def main() -> None:
    from matplotlib import patheffects as pe

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    C.set_layout("compact")
    C.set_motion(True)  # heavy arrows over a white outline, as in the EF-Tu figures
    C.DRAG_PANEL = True
    C.DRAG_SYSTEM[("p38_sb2_gg5", "")] = "p38_sb2_gg5"
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    C.style(plt)
    fig = plt.figure(figsize=(W, H))

    # --- left: the landscape of each ligand context, centred on its row; that of (B) stands between its two rows
    lx, lw, lh = LBOX
    ya = Y_A + (HB - lh) / 2
    yb = (Y_C + Y_B + HB) / 2 - lh / 2
    DA, axA, _ = landscape(fig, "p38_gg5", (lx, ya, lw, lh), path=False, title="4-FPP", xlabel=False, cbar=True)
    DB, axB, route = landscape(fig, "p38_sb2_gg5", (lx, yb, lw, lh), path=True, title="SB203580 + 4-FPP", xlabel=True, cbar=False)
    letter(fig, 0.02, ya + lh + 0.045, "A")
    letter(fig, 0.02, yb + lh + 0.045, "B")

    # --- middle: per row the same kinase from the same side: a rare state in colour over state 1 (the reference) in grey,
    # with an arrow for each part that moves between the two, and close-ups of the two pockets
    zatp_a, zlip_a = structure_row(fig, "a", Y_A, [("4-FPP", 0.50, GOLD_TXT)],
                  rows_atp=((("1",), "4-FPP", GREY), (("2",), "empty", INK)), rows_lip=((("1",), "empty", GREY), (("2",), "4-FPP", GOLD_TXT)))
    _, zlip = structure_row(fig, "b", Y_B, [("SB203580", 0.26, SLATE), ("4-FPP", 0.82, GOLD_TXT)],
                            rows_atp=((("1", "2"), "SB203580", SLATE),), rows_lip=((("1",), "4-FPP", GREY), (("2",), "4-FPP", GOLD_TXT)))
    # state 3 of (B): the two ligands have exchanged pockets; each pocket is drawn with the ligand that holds it now alone
    structure_row(fig, "c", Y_C, [("4-FPP", 0.24, GOLD_TXT), ("SB203580", 0.80, SLATE)], rows_atp=((("3",), "4-FPP", GOLD_TXT),),
                  rows_lip=((("3",), "SB203580", SLATE),), tag=("1", "3"))
    # the saddle of the string of (b), on the way of 4-FPP out of the lipid pocket
    zb = json.loads((C.INS / "p38ts_b_lipid.json").read_text())
    an = zb["anchors"]
    C.glyph(zlip, an["fpT"][0] + 45, an["fpT"][1] + 45, "ts", size=FS_PANEL - 0.5, z=22)
    # what each arrow of a close-up is, beside it and inside its frame (frame fractions, from the lower left): the residue
    # with the shift of its side-chain atom that moves farthest, and the slide of 4-FPP
    mv = {**json.loads((C.INS / "p38ts_a_atp.json").read_text())["notes"]["moved_A"],
          **json.loads((C.INS / "p38ts_a_lipid.json").read_text())["notes"]["moved_A"]}
    tkw = dict(fontsize=FS_PANEL, color=INK, zorder=23, path_effects=[pe.withStroke(linewidth=1.8, foreground="white")])
    zatp_a.text(0.27, 0.35, rf"Thr106, ${mv['Thr106']:.1f}\,$Å", transform=zatp_a.transAxes, ha="left", va="center", **tkw)
    zlip_a.text(0.77, 0.74, "Trp197\n" + rf"${mv['Trp197']:.1f}\,$Å", transform=zlip_a.transAxes, ha="center", va="bottom", linespacing=1.0, **tkw)
    zlip_a.text(0.05, 0.15, rf"Met198, ${mv['Met198']:.1f}\,$Å", transform=zlip_a.transAxes, ha="left", va="center", **tkw)
    zlip.text(0.64, 0.53, rf"${zb['notes']['slide_A']:.1f}\,$Å", transform=zlip.transAxes, ha="left", va="top", **tkw)

    # --- bottom row: -ln p along the string of (b) and the dragged energy, side by side over one axis label
    px, pw, ex, ew = 2.02, 1.20, 3.68, 1.18
    ap_ = axin(fig, px, Y_P, pw, HP)
    ae = axin(fig, ex, Y_P, ew, HP)
    letter(fig, px - 0.46, Y_P + HP + 0.02, "C")
    # the key of the structure panels, at the left of that row (the user, 17 Nov 2026: labels are short nouns,
    # "motion", never a phrase such as "what moves")
    from matplotlib.patches import FancyArrowPatch

    axk = axin(fig, 0.12, Y_P - 0.02, 1.40, 0.66)
    axk.set_xlim(0, 1)
    axk.set_ylim(0, 1)
    axk.set_axis_off()
    axk.plot([0.02, 0.20], [0.84, 0.84], color="#c9cdca", lw=3.2, solid_capstyle="round")
    axk.text(0.27, 0.84, "state 1 (reference)", ha="left", va="center", fontsize=FS_PANEL, color=INK)
    axk.plot([0.02, 0.10], [0.50, 0.50], color=GOLD, lw=3.2, solid_capstyle="round")
    axk.plot([0.12, 0.20], [0.50, 0.50], color=SLATE, lw=3.2, solid_capstyle="round")
    axk.text(0.27, 0.50, "states 2, 3", ha="left", va="center", fontsize=FS_PANEL, color=INK)
    axk.add_patch(FancyArrowPatch((0.01, 0.16), (0.22, 0.16), arrowstyle="-|>", mutation_scale=9, lw=1.6, color=C.MOTION["color"], shrinkA=0, shrinkB=0))
    axk.text(0.27, 0.16, "motion", ha="left", va="center", fontsize=FS_PANEL, color=INK)
    s, Fv = route["s"], route["F"]
    C.plot_along(ap_, route, Fv, color=INK, lw=1.0, zorder=2)
    for k in DB["route"]["order"]:
        s_k = route["at"].get(k)
        if s_k is None:
            continue
        kind, gtext, _ = C.mark_info(DB, k)
        yk = C.height_on_route(route, DB["marks"][k]["xy"])
        if kind == "ts":
            yk += 0.11 * (Fv.max() - Fv.min() + 2.0)
        C.glyph(ap_, s_k, yk, kind, gtext, size=FS["glyph"] - 0.8, box=False)
    ap_.set_xlim(s.min() - 0.05 * np.ptp(s), s.max() + 0.05 * np.ptp(s))
    ap_.set_ylim(-1.5, Fv.max() + 0.24 * Fv.max())
    ap_.set_ylabel(r"$F_\theta$", fontsize=FS["label"], labelpad=1.5)
    # the surface the string is read on, as on every other case profile (17 Nov 2026: this string is Composite Explore's,
    # which puts the saddle at 38 and state 2 at 33, while independent generation has state 2 at 10.5)
    reads = sorted({C.edge_of(DB["doc"], st["edge"])["reading"] for st in DB["route"]["steps"]})
    legend_fs = FS["legend"]
    FS["legend"] = FS_MARK + 0.5  # ``string_label`` sets its text 0.5 pt under the legend size: 9.5 pt in print
    try:
        C.string_label(ap_, "string: " + ", ".join(C.MSHORT.get(r, r) for r in reads), s, Fv)
    finally:
        FS["legend"] = legend_fs
    drag = C.drag_along("p38_sb2_gg5", "", route)
    for g in drag:
        st = C.DRAG_STYLE[g["backend"]]
        ae.fill_between(s, g["lo"], g["hi"], where=np.isfinite(g["med"]), color=st["color"], alpha=0.18, lw=0)
        C.plot_along(ae, route, g["med"], color=st["color"], lw=1.0, ls=st["ls"])
    ae.set_xlim(ap_.get_xlim())
    ae.set_ylabel(r"$\Delta U$ (kcal/mol)", fontsize=FS["label"], labelpad=1.5)
    fig.text((px + ex + ew) / 2 / W, (Y_P - 0.19) / H, "position along the string of B", fontsize=FS["label"], ha="center", va="top")
    for a_ in (ap_, ae):
        a_.tick_params(labelsize=FS["tick"], pad=1.5)
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
    F.save(fig, "p38_two_site", a.out)
    C.set_motion(False)
    print("drag curves:", [(g["backend"], g["n"], g.get("band")) for g in drag])


if __name__ == "__main__":
    main()
