#!/usr/bin/env python
"""The translation-cycle figure of EF-Tu (``fig_cell_eftu_cycle.pdf``) with its text at the ratio to the body text of
the paper's Figure 3 (18 Nov 2026, the user: "Do similar ratios for fontsizes in all the results plots!").

The figure keeps the content of ``eftu_context_figures.fig_cycle``: (A) the cycle with the five inputs as their most
populated generated structures (``eftu_cycle_panel.py`` renders them; this module reads its images and metadata), each
liganded input with a framed close-up of its ligand, the steps as curved arrows and, in red, what the model misses;
(B) the accuracy of each input's independent ensemble against the crystal of its state. It is drawn in one pass on the
6.75-in page, which prints at 1.052 when included at the text width, with the font table ``case_figure_draw._FS_BODY``:
tick labels print at 10.2 pt, axis labels at 11 pt, the names of the complexes at 10.5 pt, legends, notes and step
labels at 10 pt, the residue labels of the close-ups at 9.6 pt, panel letters at 11 pt.

What the larger text changes: the close-ups are 1.15 in wide (0.9 before) so that their labels fit along their edges;
the three top inputs keep their row, the ternary complex's close-up moves under its image, and the GDP input sits
beside it with the aurodox branch at its left (it was at its right); the legend of B stands above its axes, the two
notes of B take two lines, and where two neighbouring bars both miss, the lower value is printed beside its bar.

    PYTHONPATH=src:. python -m scripts.paper.body_figures.eftu_cycle --out DIR [--png]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.paper import eftu_context_figures as X
from scripts.paper import eftu_cycle_panel as P

#: Layout of the cycle band, inches (page width ``cell_figures.W``). Images keep the scale of the old figure.
IMG_W = 1.0  # the nucleotide-free image; the others follow at the same pixels per inch
ZOOM_W = 1.15  # a close-up (3:2)
GAP = 0.10  # between an image and the close-up beside it
ROW1, ROW2 = 2.25, 0.80  # the centres of the two rows above the band's bottom
BAND_H = 3.09
IMG_X0 = {"apo": 0.45, "gnp": 2.00, "ternary": 4.80, "aurodox": 1.34, "gdp": 3.09}  # left edges
ROW = {"apo": ROW1, "gnp": ROW1, "ternary": ROW1, "aurodox": ROW2, "gdp": ROW2}
#: close-ups: the side of the image they stand on; the ternary complex's stands in the second row, under its image
ZOOM_SIDE = {"gnp": "right", "gdp": "right", "aurodox": "left", "ternary": "below"}
ZOOM_BELOW_X0 = {"ternary": 5.50}
ABOVE = {"apo", "gnp", "ternary"}  # names above these images, below the others
LABEL_FS = 9.1  # pt on the page, the residue and ion labels of a close-up (9.6 in print)
LABEL_GAP = 0.05  # in, least clear space between two labels along one edge of a close-up
TOP = 0.12  # in, above the band for the letter

#: Panel B
ACC_H = 2.02  # in
ACC_LEFT, ACC_RIGHT, ACC_BOTTOM, ACC_AX_H = 0.76, 0.10, 0.44, 1.12
ACC_NOTE = {"eftu_gdp": "closed\ndomain I", "eftu_aurodox": "off-site\naurodox"}


def _pack(wanted: list[float], widths: list[float], lo: float, hi: float, gap: float) -> list[float]:
    """Centres of labels of the given widths, in order, as near ``wanted`` as they go without touching (``gap``
    apart) and inside [lo, hi]."""
    xs = [min(max(x, lo + w / 2), hi - w / 2) for x, w in zip(wanted, widths)]
    for i in range(1, len(xs)):
        xs[i] = max(xs[i], xs[i - 1] + (widths[i - 1] + widths[i]) / 2 + gap)
    if xs and xs[-1] + widths[-1] / 2 > hi:
        xs[-1] = hi - widths[-1] / 2
        for i in range(len(xs) - 2, -1, -1):
            xs[i] = min(xs[i], xs[i + 1] - (widths[i] + widths[i + 1]) / 2 - gap)
    return xs


def annotate_zoom(fig, ax, zoom: dict, zx0: float, zy0: float, zw: float, zh: float) -> list:
    """Label the lining residues and Mg2+ inside a close-up, as ``eftu_cycle_panel.annotate_zoom`` does, at
    ``LABEL_FS``: the upper half of the anchors along the top edge, the rest along the bottom, each label as near its
    atoms as the others allow (packed by their measured widths), a thin leader from each label to its atoms."""
    from scripts.paper import case_figure_draw as C

    r = fig.canvas.get_renderer()
    pw, ph = zoom["size"]
    pts = {n: (zx0 + p[0] / pw * zw, zy0 + zh - p[1] / ph * zh) for n, p in zoom["anchors"].items()
           if 0.04 * pw < p[0] < 0.96 * pw and 0.06 * ph < p[1] < 0.94 * ph}  # only what is inside the frame
    by_y = sorted(pts, key=lambda n: -pts[n][1])
    n_top = (len(by_y) + 1) // 2
    made = []
    for edge, group in (("top", by_y[:n_top]), ("bottom", by_y[n_top:])):
        names = sorted(group, key=lambda n: pts[n][0])
        ty = zy0 + zh - 0.035 if edge == "top" else zy0 + 0.035
        ts = [ax.text(pts[n][0], ty, n, fontsize=LABEL_FS, ha="center", va="top" if edge == "top" else "bottom",
                      color=C.INK, zorder=7, bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))
              for n in names]
        boxes = [t.get_window_extent(r) for t in ts]
        widths = [b.width / fig.dpi for b in boxes]
        tall = max((b.height / fig.dpi for b in boxes), default=0.0)
        xs = _pack([pts[n][0] for n in names], widths, zx0 + 0.05, zx0 + zw - 0.05, LABEL_GAP)
        for n, t, x in zip(names, ts, xs):
            t.set_x(x)
            ax_, ay_ = pts[n]
            ly = ty - tall - 0.012 if edge == "top" else ty + tall + 0.012  # where the leader leaves the label
            if (edge == "top" and ay_ < ly) or (edge == "bottom" and ay_ > ly):
                ax.plot([x, ax_], [ly, ay_], color=C.INK, lw=0.4, alpha=0.85, zorder=6, solid_capstyle="round")
        made += ts
    return made


def draw_cycle(fig, H: float, y0: float) -> list[str]:
    """The cycle band with its bottom ``y0`` inches above the figure's; returns the overlaps it finds (none expected)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, Rectangle

    from scripts.paper import case_figure_draw as C
    from scripts.paper import cell_figures as CF

    meta = json.loads((P.OUT / "cycle.json").read_text())
    W = CF.W
    ax = fig.add_axes([0, y0 / H, 1, BAND_H / H])
    ax.set_xlim(0, W)
    ax.set_ylim(0, BAND_H)
    ax.set_axis_off()
    in_per_px = IMG_W / meta["apo"]["size"][0]
    extent, texts, inner = {}, [], []
    for key, _cif, label, role, frac in P.INPUTS:
        img = P._img(key)
        h, w = img.shape[:2]
        iw, ih = w * in_per_px, h * in_per_px
        x0, cy = IMG_X0[key], ROW[key]
        x1, yb, yt = x0 + iw, cy - ih / 2, cy + ih / 2
        ax.imshow(img, extent=(x0, x1, yb, yt), zorder=3, interpolation="lanczos")
        extent[key] = (x0, x1, yb, yt)
        lx0, lx1 = x0, x1  # what the name is centred on
        if "zoom" in meta[key]:
            # the close-up, a thin frame, a small frame around the molecule in the whole view and two leader lines
            # between them (a magnifier)
            zw, zh = ZOOM_W, ZOOM_W * meta[key]["zoom"]["size"][1] / meta[key]["zoom"]["size"][0]
            side = ZOOM_SIDE[key]
            if side == "below":
                zx0, zy0 = ZOOM_BELOW_X0[key], ROW2 - zh / 2
            else:
                zx0, zy0 = (x1 + GAP if side == "right" else x0 - GAP - zw), cy - zh / 2
            zimg = plt.imread(P.OUT / meta[key]["zoom"]["png"])
            ax.imshow(zimg, extent=(zx0, zx0 + zw, zy0, zy0 + zh), zorder=3, interpolation="lanczos")
            ax.add_patch(Rectangle((zx0, zy0), zw, zh, fill=False, ec=C.INK, lw=0.6, zorder=4))
            l0, t0, l1, t1 = meta[key]["ligand_px"]
            pad = 0.03
            fx0, fx1 = x0 + l0 * in_per_px - pad, x0 + l1 * in_per_px + pad
            fy1, fy0 = yt - t0 * in_per_px + pad, yt - t1 * in_per_px - pad
            ax.add_patch(Rectangle((fx0, fy0), fx1 - fx0, fy1 - fy0, fill=False, ec=C.INK, lw=0.5, zorder=5))
            if side == "right":
                leaders = [((fx1, fy1), (zx0, zy0 + zh)), ((fx1, fy0), (zx0, zy0))]
            elif side == "left":
                leaders = [((fx0, fy1), (zx0 + zw, zy0 + zh)), ((fx0, fy0), (zx0 + zw, zy0))]
            else:
                leaders = [((fx0, fy0), (zx0, zy0 + zh)), ((fx1, fy0), (zx0 + zw, zy0 + zh))]
            for (ax_, ay_), (bx_, by_) in leaders:
                ax.plot([ax_, bx_], [ay_, by_], color=C.INK, lw=0.4, zorder=5)
            extent[key + "_zoom"] = (zx0, zx0 + zw, zy0, zy0 + zh)
            inner.append((key, annotate_zoom(fig, ax, meta[key]["zoom"], zx0, zy0, zw, zh), (zx0, zx0 + zw, zy0, zy0 + zh)))
            if side != "below":
                lx0, lx1 = min(x0, zx0), max(x1, zx0 + zw)
        lx = (lx0 + lx1) / 2
        sub = P.WARN.get(key, role + (f", {frac}" if frac else ""))
        sub_col = P.WARN_INK if key in P.WARN else P.GREY_INK
        if key in ABOVE:
            texts.append(ax.text(lx, yt + 0.195, label, fontsize=C.FS["head"], ha="center", va="bottom", color=C.INK, zorder=5))
            texts.append(ax.text(lx, yt + 0.02, sub, fontsize=C.FS["legend"], ha="center", va="bottom", color=sub_col, zorder=5))
        else:
            texts.append(ax.text(lx, yb - 0.02, label, fontsize=C.FS["head"], ha="center", va="top", color=C.INK, zorder=5))
            texts.append(ax.text(lx, yb - 0.21, sub, fontsize=C.FS["legend"], ha="center", va="top", color=sub_col, zorder=5))

    def edge(a: str, b: str, label: str, at, rad: float = 0.0, dashed: bool = False, pad: float = 0.05,
             ha: str = "center", va: str = "center", a_side=None, b_side=None) -> None:
        """A (curved) arrow between the boxes ``a`` and ``b``, leaving and entering at the given points (fractions of
        the box, default the facing edges); the label at ``at`` (inches)."""
        ax0, ax1, ay0, ay1 = extent[a]
        bx0, bx1, by0, by1 = extent[b]
        ca, cb = np.array([(ax0 + ax1) / 2, (ay0 + ay1) / 2]), np.array([(bx0 + bx1) / 2, (by0 + by1) / 2])
        d = cb - ca

        def exit_point(c, x0, x1, yl, yh, dd):  # where the ray from the centre along dd leaves the box
            tx = (x1 - c[0]) / dd[0] if dd[0] > 0 else (x0 - c[0]) / dd[0] if dd[0] < 0 else np.inf
            ty = (yh - c[1]) / dd[1] if dd[1] > 0 else (yl - c[1]) / dd[1] if dd[1] < 0 else np.inf
            return c + dd * min(tx, ty)

        p = np.array([ax0 + a_side[0] * (ax1 - ax0), ay0 + a_side[1] * (ay1 - ay0)]) if a_side else exit_point(ca, ax0, ax1, ay0, ay1, d)
        q = np.array([bx0 + b_side[0] * (bx1 - bx0), by0 + b_side[1] * (by1 - by0)]) if b_side else exit_point(cb, bx0, bx1, by0, by1, -d)
        u = (q - p) / np.linalg.norm(q - p)
        p, q = p + pad * u, q - pad * u
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=1.0, color=C.INK, zorder=6,
                                     connectionstyle=f"arc3,rad={rad}", ls=(0, (3.0, 1.6)) if dashed else "-",
                                     shrinkA=0, shrinkB=0))
        texts.append(ax.text(at[0], at[1], label, fontsize=C.FS["legend"], ha=ha, va=va, color=C.INK,
                             style="italic", linespacing=1.1, zorder=7))

    gx = lambda a, b: (extent[a][1] + extent[b][0]) / 2  # noqa: E731, the middle of the gap between two boxes
    edge("apo", "gnp", "GTP\nbinding", (gx("apo", "gnp"), ROW1 + 0.10), rad=-0.3, va="bottom")
    edge("gnp_zoom", "ternary", "+ Phe-\ntRNA", (gx("gnp_zoom", "ternary"), ROW1 + 0.10), rad=-0.25, va="bottom")
    edge("ternary", "gdp", "GTP hydrolysis\non the ribosome", (3.52, 1.60), rad=-0.22, ha="center", va="center",
         a_side=(0.10, 0.0), b_side=(0.93, 1.0))
    edge("gdp", "apo", "GDP release\nby EF-Ts", (0.62, 1.50), rad=0.12, ha="center", va="center",
         a_side=(0.06, 1.0), b_side=(0.5, 0.0))
    edge("gdp", "aurodox", "+ aurodox", (gx("aurodox", "gdp"), ROW2 - 0.09), dashed=True, va="top")
    P.check_overlaps(fig, ax, texts, extent)
    bad = [f"{a} x {b}" for a, b in getattr(fig, "_label_overlaps", [])]
    # the labels inside a close-up: clear of one another and inside their frame
    r = fig.canvas.get_renderer()
    for key, ts, (fx0, fx1, fy0, fy1) in inner:
        bs = [(t.get_text(), t.get_window_extent(r)) for t in ts]
        lo, hi = ax.transData.transform((fx0, fy0)), ax.transData.transform((fx1, fy1))
        for i, (n1, b1) in enumerate(bs):
            if b1.x0 < lo[0] - 0.5 or b1.x1 > hi[0] + 0.5 or b1.y0 < lo[1] - 0.5 or b1.y1 > hi[1] + 0.5:
                bad.append(f"{key} close-up: {n1} leaves its frame")
            bad += [f"{key} close-up: {n1} x {n2}" for n2, b2 in bs[i + 1:] if b1.overlaps(b2)]
    return bad


def accuracy_panel(fig, H: float, y0: float) -> None:
    """Panel B, as ``eftu_context_figures.accuracy_panel``, with room for the larger text: the legend in two rows above
    the axes, the notes on two lines, and a failing value beside its bar where its right neighbour fails too."""
    from matplotlib.patches import Patch

    from scripts.paper import case_figure_draw as C
    from scripts.paper import cell_figures as CF

    d = json.loads(X.ACCURACY_JSON.read_text())
    order = ["eftu_apo", "eftu_gnp", "eftu_ternary", "eftu_gdp", "eftu_aurodox"]
    names = {"eftu_apo": "nucleotide-free", "eftu_gnp": r"GppNHp$\cdot$Mg$^{2+}$", "eftu_ternary": "+ Phe-tRNA",
             "eftu_gdp": r"GDP$\cdot$Mg$^{2+}$", "eftu_aurodox": r"GDP$\cdot$Mg$^{2+}\cdot$aurodox"}
    bars = [("fold of domain I", "domain I fold", CF.GOLD), ("fold of domain II", "domain II fold", CF.SAGE),
            ("fold of domain III", "domain III fold", "#5f9a6b"), ("switch I", "switch I", "#6b7fb3"),
            ("domain arrangement", "domain I against II–III", C.INK), ("nucleotide pose", "nucleotide pose", "#8a5fa8"),
            ("tRNA pose", "tRNA pose", "#7f93c9"), ("aurodox pose", "aurodox pose", C.ARROW)]
    ax = CF.axin(fig, H, ACC_LEFT, y0 + ACC_BOTTOM, CF.W - ACC_LEFT - ACC_RIGHT, ACC_AX_H)
    bw, gap = 0.105, 0.22
    warn = dict(fontsize=C.FS["tick"], color=X.ACCURACY_WARN, fontweight="bold", zorder=4)
    for g, t in enumerate(order):
        m = d[t]["metrics"]
        present = [b_ for b_ in bars if b_[0] in m]
        x0 = g - (len(present) - 1) * bw / 2
        fails = [d[t]["own_crystal"] and m[key][1] >= X.ACCURACY_FAIL for key, _lab, _col in present]
        for i, (key, _lab, col) in enumerate(present):
            lo, med, hi = m[key]
            x = x0 + i * bw
            ax.bar(x, med, width=bw * 0.86, bottom=0.0, color=col, alpha=1.0 if d[t]["own_crystal"] else 0.45, lw=0, zorder=2)
            ax.plot([x, x], [lo, hi], color="0.25", lw=0.6, zorder=3)
            if fails[i]:
                if i + 1 < len(present) and fails[i + 1]:  # two misses side by side: this value beside its bar
                    ax.text(x - 0.62 * bw, med, f"{med:.1f}", ha="right", va="center", **warn)
                else:
                    ax.text(x, hi * 1.12, f"{med:.1f}", ha="center", va="bottom", **warn)
        if t in ACC_NOTE:
            ax.text(g, 3300, ACC_NOTE[t], fontsize=C.FS["tick"], ha="center", va="top", color=X.ACCURACY_WARN, style="italic",
                    linespacing=1.05, zorder=4)
    ax.axhline(1.0, color=CF.GREY, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.set_yscale("log")
    ax.set_ylim(0.1, 4000)
    ax.set_yticks([0.1, 1, 10, 100, 1000])
    ax.set_yticklabels(["0.1", "1", "10", "100", "1000"])
    ax.set_xlim(-0.5 - gap / 2, len(order) - 0.5 + gap / 2)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([names[t] + "\n" + ("vs " + d[t]["crystal"] if d[t]["own_crystal"] else "no crystal; vs " + d[t]["crystal"])
                        for t in order], fontsize=C.FS["tick"])
    CF.tidy(ax, None, "RMSD to the\ncrystal (Å)")
    ax.tick_params(axis="x", length=0, pad=2)
    used = [b_ for b_ in bars if any(b_[0] in d[t]["metrics"] for t in order)]
    fig.legend(handles=[Patch(fc=col, ec="none", label=lab) for _k, lab, col in used], fontsize=C.FS["legend"], frameon=False,
               loc="lower left", bbox_to_anchor=(ACC_LEFT / CF.W, (y0 + ACC_BOTTOM + ACC_AX_H + 0.05) / H), ncol=4,
               handlelength=1.0, handleheight=0.8, columnspacing=1.4, handletextpad=0.4, labelspacing=0.3, borderaxespad=0)


def build(out: Path, png: bool = False) -> Path:
    """Draw the figure into ``out``; module state is set as ``eftu_context_figures.main`` sets it for ``--cycle``."""
    import matplotlib.pyplot as plt

    from scripts.paper import case_figure_draw as C
    from scripts.paper import cell_figures as CF
    from scripts.paper import figure_audit

    X.setup()
    C.DRAG_PANEL = False
    C.set_motion(True)
    C.set_label_size("body")
    try:
        H = TOP + BAND_H + ACC_H
        fig = CF.begin(H)
        fig.text(0.02 / CF.W, 1 - 0.02 / H, "A", fontproperties=C.bold(C.FS["title"]), ha="left", va="top")
        fig.text(0.02 / CF.W, (ACC_H - 0.02) / H, "B", fontproperties=C.bold(C.FS["title"]), ha="left", va="top")
        bad = draw_cycle(fig, H, ACC_H)
        accuracy_panel(fig, H, 0.0)
        found = figure_audit.audit(fig)
        out.mkdir(parents=True, exist_ok=True)
        path = out / "fig_cell_eftu_cycle.pdf"
        fig.savefig(path, dpi=450)
        if png:
            fig.savefig(path.with_suffix(".png"), dpi=200)
        plt.close(fig)
        from scripts.paper.prx_figures.evals import truetype_fonts

        print("fonts re-embedded as TrueType:", truetype_fonts.fix(str(path)))
        print("cycle band overlaps:", bad or "none")
        print("figure audit:", found or "none")
        return path
    finally:
        C.set_layout("default")
        C.set_motion(False)
        C.set_label_size(False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="the folder that receives fig_cell_eftu_cycle.pdf")
    ap.add_argument("--png", action="store_true", help="also write a PNG preview (200 dpi)")
    a = ap.parse_args()
    print(build(a.out, a.png))


if __name__ == "__main__":
    main()
