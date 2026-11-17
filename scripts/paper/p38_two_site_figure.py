#!/usr/bin/env python
"""p38alpha with 4-FPP alone and with SB203580 + 4-FPP, in the layout of the MAP2K1-FZC row (17 Nov 2026).

Left, the two landscapes on the ligand RMSDs to the two 4-FPP sites of 2P5A (ATP site, lipid pocket); the string of the
two-ligand cell and its saddle are drawn on it. Middle, the whole kinase with its two pockets in gold (dashed boxes) and
the framed close-ups of each pocket: the ATP site with SB203580 (state 1) over 4-FPP (state 3, swapped) and the lipid pocket
with 4-FPP (state 1) over SB203580 (state 3) and the positions of 4-FPP along its slide out of the pocket (saddle,
state 2). Right, -ln p along the string and the energy of the system dragged along it in ff14SB/GAFF.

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
W = 6.75
H = 2.62
CAP = 30.0
SLATE, GOLD, GOLD_TXT = "#5b6fae", "#d9a441", "#b07a14"


def landscape(fig, t: str, box, *, path: bool, title: str, xlabel: bool, cbar: bool):
    """One landscape (box: inches x, y, w, h) with its states; the string and saddle where the route has one."""
    from matplotlib.colors import LinearSegmentedColormap

    D = C.load(t)
    ax = F.axin(fig, H, *box)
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
        for r_ in (8.5, 11.0):
            for ang in np.radians(np.arange(0, 360, 30)):
                c = pts[k] + r_ * np.array([np.cos(ang), np.sin(ang)])
                if not (1.5 <= c[0] <= 39.5 and 0.5 <= c[1] <= 38.0):
                    continue
                others = [b for b in busy if np.hypot(*(b - pts[k])) > 1e-6] + placed
                score = min(np.hypot(*(c - b)) for b in others) - 0.15 * r_
                if best is None or score > best[0]:
                    best = (score, c)
        c = best[1] if best is not None else pts[k]
        placed.append(c)
        u = (c - pts[k]) / max(np.hypot(*(c - pts[k])), 1e-9)
        ax.plot([pts[k][0] + 1.6 * u[0], c[0] - 3.0 * u[0]], [pts[k][1] + 1.6 * u[1], c[1] - 3.0 * u[1]], color=INK, lw=0.5, zorder=9)
        C.glyph(ax, c[0], c[1], kind, gtext, size=FS["glyph"] - 2.6 - 1.0 * (kind == "ts"))
        gl[k] = ax.texts[-1]
    ax.set_xlim(-4, 44)
    ax.set_ylim(-4, 42)
    ax.set_xticks([0, 20, 40])
    ax.set_yticks([0, 20, 40])
    ax.tick_params(labelsize=FS["tick"], pad=1.5)
    if xlabel:
        ax.set_xlabel("4-FPP RMSD to ATP-site pose (Å)", fontsize=FS["label"], labelpad=1.5)
    else:
        ax.set_xticklabels([])
    fig.text((box[0] - 0.30) / W, (box[1] + box[3] + 0.05) / H, title, ha="left", va="bottom", fontsize=FS["head"], fontweight="bold")
    if cbar:
        cax = F.axin(fig, H, box[0] + box[2] - 0.40, box[1] + box[3] + 0.13, 0.38, 0.05)
        cb = fig.colorbar(pcm, cax=cax, orientation="horizontal")
        cb.ax.tick_params(labelsize=FS["cbar"], length=1.5, pad=1, top=True, bottom=False, labeltop=True, labelbottom=False)
        cb.set_ticks([0, CAP / 2, CAP])
        cb.outline.set_linewidth(0.4)
        fig.text((box[0] + box[2] - 0.44) / W, (box[1] + box[3] + 0.155) / H, r"$-\ln p$", fontsize=FS["cbar"], ha="right", va="center")
    return D, ax, route


def main() -> None:
    from matplotlib import patheffects as pe
    from matplotlib.lines import Line2D
    from matplotlib.patches import ConnectionPatch, Rectangle

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    C.set_layout("compact")
    C.DRAG_PANEL = True
    C.DRAG_SYSTEM[("p38_sb2_gg5", "")] = "p38_sb2_gg5"
    fig = F.begin(H)

    # --- left: the two landscapes
    DA, axA, _ = landscape(fig, "p38_gg5", (0.46, 1.56, 1.10, 0.74), path=False, title="4-FPP", xlabel=False, cbar=True)
    DB, axB, route = landscape(fig, "p38_sb2_gg5", (0.46, 0.46, 1.10, 0.74), path=True, title="SB203580 + 4-FPP", xlabel=True, cbar=False)

    fig.text(0.07 / W, 1.40 / H, "lipid-pocket pose RMSD of 4-FPP (Å)", rotation=90, ha="center", va="center", fontsize=FS["label"])

    # --- middle: the whole kinase and the two framed close-ups
    wx, wy, ww = 1.78, 0.78, 1.66
    wj = json.loads((C.INS / "p38ts_whole.json").read_text())
    wimg_h = ww * wj["size"][1] / wj["size"][0] if "size" in wj else ww * 0.89
    za = (3.62, 1.38, 1.45, 1.16)
    zl = (3.62, 0.12, 1.45, 1.16)
    ax_w, _ = C.draw_inset(fig, [wx / W, wy / H, ww / W, wimg_h / H], "p38ts_whole", {"lab:SB203580": "SB203580", "lab:4-FPP": "4-FPP"})
    anchors = wj["anchors"]
    for i, (box, stem, lab) in enumerate(((za, "p38ts_atp", "ATP site"), (zl, "p38ts_lipid", "lipid pocket"))):
        zax, _ = C.draw_inset(fig, [box[0] / W, box[1] / H, box[2] / W, box[3] / H], stem, None)
        zax.add_patch(Rectangle((0, 0), 1, 1, transform=zax.transAxes, fill=False, ec=INK, lw=0.6, clip_on=False, zorder=20))
        cs = [anchors[f"zoombox{i}:{q}"] for q in range(4)]
        bx0, bx1 = min(c[0] for c in cs), max(c[0] for c in cs)
        by0, by1 = min(c[1] for c in cs), max(c[1] for c in cs)
        ax_w.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False, ec=INK, lw=0.6, ls=(0, (3, 2)), clip_on=False, zorder=20))
        for (qx, qy), (fx, fy) in (((bx1, by0), (0, 1)), ((bx1, by1), (0, 0))):
            fig.add_artist(ConnectionPatch(xyA=(qx, qy), coordsA=ax_w.transData, xyB=(fx, fy), coordsB=zax.transAxes, color=INK, lw=0.4, alpha=0.8, zorder=19))
        zax.text(0.03, 0.04, lab, transform=zax.transAxes, ha="left", va="bottom", fontsize=FS["legend"], zorder=21,
                 bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))
        # who sits where: the state number beside the ligand it names, in the ligand's colour
        rows = (("1", "SB203580", SLATE), ("3", "4-FPP", GOLD_TXT)) if i == 0 else (("1", "4-FPP", GOLD_TXT), ("3", "SB203580", SLATE))
        for j, (num, name, col) in enumerate(rows):
            C.glyph(zax, 0.07, 0.92 - 0.12 * j, "state", num, size=FS["glyph"] - 1.0, transform=zax.transAxes, z=22)
            zax.text(0.15, 0.92 - 0.12 * j, name, transform=zax.transAxes, ha="left", va="center", fontsize=FS["legend"], color=col, zorder=22,
                     path_effects=[pe.withStroke(linewidth=1.8, foreground="white")])
        if i == 1:
            zj = json.loads((C.INS / "p38ts_lipid.json").read_text())
            an = zj["anchors"]
            sl = zj["notes"]["slide_A"]
            mid = (np.array(an["fp1"]) + np.array(an["fp3"])) / 2
            zax.text(mid[0] - 10, mid[1] + 35, rf"${sl:.1f}\,$Å", ha="center", va="top", fontsize=FS["inset"], color=C.ARROW, zorder=22,
                     path_effects=[pe.withStroke(linewidth=1.8, foreground="white")])
            zax.set_xlim(0, zj["size"][0])
            zax.set_ylim(zj["size"][1], 0)
            C.glyph(zax, an["fpT"][0] + 55, an["fpT"][1] - 20, "ts", size=FS["glyph"] - 1.2, z=22)
            C.glyph(zax, an["fp3"][0] + 5, an["fp3"][1] + 105, "state", "2", size=FS["glyph"] - 1.0, z=22)

    # --- right: -ln p along the string and the dragged energy
    px, pw = 5.50, 1.15
    ap_ = F.axin(fig, H, px, 1.56, pw, 0.74)
    ae = F.axin(fig, H, px, 0.46, pw, 0.74)
    s, Fv = route["s"], route["F"]
    C.plot_along(ap_, route, Fv, color=INK, lw=1.0, zorder=2)
    for k in DB["route"]["order"]:
        s_k = route["at"].get(k)
        if s_k is None:
            continue
        kind, gtext, _ = C.mark_info(DB, k)
        yk = C.height_on_route(route, DB["marks"][k]["xy"])
        if kind == "ts":
            yk += 0.07 * (Fv.max() - Fv.min() + 2.0)
        C.glyph(ap_, s_k, yk, kind, gtext, size=FS["glyph"] - 0.8, box=False)
    ap_.set_xlim(s.min() - 0.05 * np.ptp(s), s.max() + 0.05 * np.ptp(s))
    ap_.set_ylim(-1.5, Fv.max() + 0.14 * Fv.max())
    ap_.set_ylabel(r"$-\ln p$", fontsize=FS["label"], labelpad=1.5)
    ap_.set_xticklabels([])
    # the surface the string is read on, as on every other case profile (17 Nov 2026: this string is Composite Explore's,
    # which puts the saddle at 38 and state 2 at 33, while independent generation has state 2 at 10.5)
    reads = sorted({C.edge_of(DB["doc"], st["edge"])["reading"] for st in DB["route"]["steps"]})
    C.string_label(ap_, "string: " + ", ".join(C.MSHORT.get(r, r) for r in reads), s, Fv)
    drag = C.drag_along("p38_sb2_gg5", "", route)
    for g in drag:
        st = C.DRAG_STYLE[g["backend"]]
        ae.fill_between(s, g["lo"], g["hi"], where=np.isfinite(g["med"]), color=st["color"], alpha=0.18, lw=0)
        C.plot_along(ae, route, g["med"], color=st["color"], lw=1.0, ls=st["ls"])
    ae.set_xlim(ap_.get_xlim())
    ae.set_ylabel(r"$\Delta U$ (kcal/mol)", fontsize=FS["label"], labelpad=1.5)
    ae.set_xlabel("position along the string", fontsize=FS["label"], labelpad=1.5)
    for a_ in (ap_, ae):
        a_.tick_params(labelsize=FS["tick"], pad=1.5)
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
    F.save(fig, "p38_two_site", a.out)
    print("drag curves:", [(g["backend"], g["n"]) for g in drag])


if __name__ == "__main__":
    main()
