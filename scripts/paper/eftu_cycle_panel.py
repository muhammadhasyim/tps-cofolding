#!/usr/bin/env python
"""Panel A of the EF-Tu figure (5 Nov 2026): the translation cycle of EF-Tu with the five modelled inputs placed on it.

The five inputs of the EF-Tu study are five points of the elongation cycle (nucleotide exchange, GTP binding, the
ternary complex, GTP hydrolysis on the ribosome and the antibiotic-stalled branch). The panel draws the cycle in the
spirit of the textbook diagram (cf. the Wikipedia EF-Tu article, "The cyclical role of EF-Tu in translation") but with
the model's own dominant-state structures: each input's most populated state, rendered in the house inset style in one
shared view after superposing domains II-III, so the domain-I swing and the growth of the complex read directly. The
partners that are not in any input (EF-Ts, the ribosome) are grey dashed boxes.

    PYTHONPATH=src:. python -m scripts.paper.eftu_cycle_panel render                        # PyMOL: the five images (cached)
    PYTHONPATH=src:. python -m scripts.paper.eftu_cycle_panel panel --out <paper>/figures/source   # fig_cell_eftu_cycle.pdf
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
EXPANDED = REPO / "outputs/analysis/eftu_expanded_20261101"
STRUCT = EXPANDED / "structures"
OUT = EXPANDED / "insets"
CORE = "chain A and name CA and resi 211-403"  # domains II-III: the superposition frame of the whole study

#: The five inputs in cycle order: key, representative structure (the most populated state of the plane that resolves
#: the input), the label under the image and the fraction of independent draws in that state.
INPUTS = [
    ("apo", STRUCT / "apo-pocket_S1.cif", "EF-Tu", "nucleotide-free", "99.98%"),
    ("gnp", STRUCT / "gnp-switch_S1.cif", r"EF-Tu$\cdot$GppNHp$\cdot$Mg$^{2+}$", "GTP analogue", "99.95%"),
    ("ternary", STRUCT / "ternary-trna_S1.cif", r"EF-Tu$\cdot$GppNHp$\cdot$Mg$^{2+}\cdot$Phe-tRNA", "ternary complex, single state", ""),
    ("gdp", STRUCT / "gdp-couple_S3.cif", r"EF-Tu$\cdot$GDP$\cdot$Mg$^{2+}$", "after hydrolysis", ""),
    ("aurodox", STRUCT / "aurodox-antibiotic_S2.cif", r"EF-Tu$\cdot$GDP$\cdot$Mg$^{2+}\cdot$aurodox", "antibiotic-stalled", "54%"),
]
GREY_INK = "#6b7169"
NUCLEOTIDE = "#3b4f9e"  # nucleotide and Mg2+ (and the Phe of Phe-tRNA), as spheres
ANTIBIOTIC = "#c0392b"  # aurodox, as spheres
SIZE = (1500, 1500)  # px, shared camera: the images keep one scale (px per A) across the inputs


LIGAND = "not polymer and not resn HOH"
ZOOM_TARGET = {"gnp": "resn GNP+MG", "ternary": "resn GNP+MG", "gdp": "resn GDP+MG", "aurodox": "resn MAU"}
ZOOM_SIZE = (1200, 800)  # px, the close-up of the small molecule (a 3:2 rectangle)
ZOOM_PAD = 2.5  # A of margin around the small molecule in the close-up: it fills the frame
N_LINING = 4  # side chains nearest the small molecule drawn and labelled in the close-up
NUMBERING_OFFSET = 2  # the model is T. thermophilus EF-Tu without its first two residues: labels use model + 2



def render() -> dict:
    """Render ``cycle_<input>.png`` (whole molecule, one shared view) and ``cycle_<input>_zoom.png`` (the small
    molecule close up, element colours, its pocket residues) for the five inputs; returns the per-image metadata."""
    import pymol
    from pymol import cmd
    from PIL import Image

    from scripts.progress_report import inset_style as st
    from scripts.progress_report import render_paper_insets as rpi

    pymol.finish_launching(["pymol", "-qc"])
    rpi.cmd = cmd
    rpi.OUT = OUT
    rpi.TMP = OUT / "layers"
    rpi.OUT.mkdir(parents=True, exist_ok=True)
    rpi.TMP.mkdir(parents=True, exist_ok=True)
    rpi.reset()
    cmd.set_color("trna", st.rgb("#7b8fc4"))
    cmd.set_color("el_P", st.rgb("#d08a2e"))
    cmd.set_color("el_Mg", st.rgb("#1f7a57"))
    cmd.set_color("sage_pale", st.rgb("#d3e4cf"))  # the ribbon behind a close-up: pale tints of sage and gold
    cmd.set_color("gold_pale", st.rgb("#f0dfb4"))
    objs = []
    for j, (key, cif, *_rest) in enumerate(INPUTS):
        o = f"c{j}"
        rpi.load(str(cif), o)
        if j:
            r = rpi.fit(f"{o} and ({CORE})", f"c0 and ({CORE})")
            print(f"  {key}: domains II-III fit {r:.2f} A on the nucleotide-free compact state", flush=True)
        objs.append(o)
    cmd.orient("c0 and polymer")
    cmd.zoom("all", 4.0)
    view = cmd.get_view()
    h_A = 2.0 * abs(view[11]) * np.tan(np.radians(st.FOV / 2.0))  # A spanned by the image height
    meta = {}
    for j, (key, cif, *_rest) in enumerate(INPUTS):
        o = objs[j]
        for i, oo in enumerate(objs):
            (cmd.enable if i == j else cmd.disable)(oo)
        lig = f"{o} and ({LIGAND})"
        cmd.create(f"srf_{o}", f"{o} and polymer and chain A")
        top = [(f"{o} and polymer and chain A", "cartoon", "sage"),
               (f"{o} and polymer and chain A and resi 1-210", "cartoon", "gold"),
               (f"{o} and polymer and not chain A", "cartoon", "trna"),
               (f"{lig} and not resn MAU", "sticks", "el:slate"),
               (f"{o} and resn MG", "spheres", "el_Mg"),
               (f"{o} and resn MAU", "sticks", "el:gold_dark")]
        cmd.set("sphere_scale", 0.4)
        cmd.set("cartoon_ring_mode", 3)
        png = rpi.render(f"cycle_{key}", view, SIZE, halo=[f"srf_{o}"], top=top)
        cmd.delete(f"srf_{o}")
        box = st.crop_box(png, pad=20)
        im = Image.open(png).convert("RGBA").crop(box)
        out = OUT / f"cycle_{key}.png"
        im.save(out)
        m = {"png": out.name, "cif": str(cif), "size": im.size, "px_per_A": SIZE[1] / h_A, "box": list(map(int, box))}
        if key in ZOOM_TARGET:
            tgt = f"{o} and ({ZOOM_TARGET[key]})"
            # where the small molecule sits in the whole view (pixel box after the crop), for the magnifier frame
            px = st.project(rpi.xyz(f"{tgt} and not resn MG"), view, *SIZE) - np.array(box[:2])
            m["ligand_px"] = [float(px[:, 0].min()), float(px[:, 1].min()), float(px[:, 0].max()), float(px[:, 1].max())]
            # the close-up: the molecule fills the frame in element colours, the few side chains that line it as
            # thin sticks (sage, domain I gold), the surrounding ribbon pale and translucent behind them, Mg2+ a
            # sphere; the lining residues and the ion are labelled by the panel (anchors in pixels)
            cmd.orient(f"{tgt} and not resn MG")
            zv = least_occluded_view(cmd, st, tgt, f"{o} and polymer")
            cmd.set_view(zv)
            cmd.zoom(tgt, ZOOM_PAD)
            zv = cmd.get_view()
            lin = rpi.lining(f"{o} and chain A", f"{tgt} and not resn MG", 4.0)  # chain A: tRNA numbers overlap
            lin = [(r, n, d) for r, n, d in lin if n != "GLY"][:N_LINING]
            resi = "+".join(str(r) for r, _n, _d in lin)
            side = f"{o} and polymer and chain A and resi {resi} and not name N+C+O"
            under = [(f"{o} and polymer and chain A", "cartoon", "sage_pale"),
                     (f"{o} and polymer and chain A and resi 1-210", "cartoon", "gold_pale")]
            ghost = [(side, "sticks", "sage"), (f"{side} and resi 1-210", "sticks", "gold")]  # drawn over the ribbon
            ztop = [(f"{tgt} and not resn MAU", "sticks", "el:slate"),
                    (f"{o} and resn MG", "spheres", "el_Mg"),
                    (f"{tgt} and resn MAU", "sticks", "el:gold_dark")]
            cmd.set("stick_radius", 0.17)
            cmd.set("sphere_scale", 0.55)
            zpng = rpi.render(f"cycle_{key}_zoom", zv, ZOOM_SIZE, under=under, under_alpha=0.9, ghost=ghost,
                              ghost_alpha=1.0, top=ztop)
            cmd.set("stick_radius", 0.22)
            cmd.set("sphere_scale", 0.4)
            # labels: the side-chain centroids of the lining residues (T. thermophilus numbering = model + 2) and Mg2+
            anchors = {}
            for r, n, _d in lin:
                c = rpi.xyz(f"{o} and polymer and chain A and resi {r} and not name N+C+O+CA").mean(0)
                anchors[f"{rpi.three(n)}{r + NUMBERING_OFFSET}"] = st.project(c[None, :], zv, *ZOOM_SIZE)[0].tolist()
            if cmd.count_atoms(f"{o} and resn MG"):
                anchors["Mg$^{2+}$"] = st.project(rpi.xyz(f"{o} and resn MG"), zv, *ZOOM_SIZE)[0].tolist()
            zim = Image.open(zpng).convert("RGBA")
            zout = OUT / f"cycle_{key}_zoom.png"
            zim.save(zout)
            m["zoom"] = {"png": zout.name, "size": zim.size, "target": ZOOM_TARGET[key], "anchors": anchors,
                         "lining": [f"{rpi.three(n)}{r + NUMBERING_OFFSET} {d:.1f}" for r, n, d in lin]}
        meta[key] = m
        print(f"  wrote {out.name} {im.size}" + (" + close-up" if key in ZOOM_TARGET else ""), flush=True)
    (OUT / "cycle.json").write_text(json.dumps(meta, indent=1))
    return meta


def least_occluded_view(cmd, st, target: str, protein: str):
    """From the current orientation (``orient``: the molecule's long axes in the screen plane, so it shows its
    largest silhouette), the face (this one or the one seen from behind, a half turn about y) with the fewest
    protein atoms in front of the small molecule, so the close-up shows it rather than a ribbon across it."""
    lig = np.asarray(cmd.get_coords(target), dtype=float)
    prot = np.asarray(cmd.get_coords(protein), dtype=float)
    base = cmd.get_view()
    best = None
    for axis, angle in (("y", 0), ("y", 180)):
        cmd.set_view(base)
        if angle:
            cmd.turn(axis, angle)
        v = cmd.get_view()
        m, cam, origin = st.view_matrices(v)
        cl = (lig - origin) @ m + cam
        cp = (prot - origin) @ m + cam
        lo, hi = cl[:, :2].min(0) - 1.5, cl[:, :2].max(0) + 1.5
        inside = np.all((cp[:, :2] >= lo) & (cp[:, :2] <= hi), axis=1)
        n = int(np.sum(inside & (cp[:, 2] > cl[:, 2].mean() + 1.0)))  # closer to the camera than the molecule
        if best is None or n < best[0]:
            best = (n, v, f"{axis}{angle:+d}")
    print(f"    close-up camera {best[2]}: {best[0]} protein atoms in front", flush=True)
    cmd.set_view(base)
    return best[1]


# ------------------------------------------------------------------------------------------------ the panel
#: Layout in inches inside the band (W x PANEL_H): the whole-molecule image centres, and on which side of each image
#: its close-up sits. Four inputs around the cycle, aurodox as a branch off the GDP state; EF-Ts and the ribosome,
#: which no input contains, are named on the arrows only.
PANEL_H = 2.65
IMG_W = {"apo": 1.0}  # the nucleotide-free image is this wide; the others follow at the same px per inch
ZOOM_W = 0.9  # in, the close-up rectangle (3:2)
GAP = 0.10  # in, between an image and its close-up
NODE = {"apo": (0.80, 1.88), "gnp": (2.32, 1.88), "ternary": (5.00, 1.88), "gdp": (3.15, 0.75), "aurodox": (4.85, 0.75)}
ZOOM_SIDE = {"gnp": "right", "ternary": "right", "gdp": "left", "aurodox": "right"}
ABOVE = {"apo", "gnp", "ternary"}  # labels above these images, below the others
LABEL_FS = 5.0  # pt, the residue and ion labels inside a close-up
LABEL_SEP = 0.24  # in, least spacing between labels along one edge of a close-up


def _img(key: str):
    import matplotlib.pyplot as plt

    return plt.imread(OUT / f"cycle_{key}.png")


def draw(fig, H: float, y0: float) -> None:
    """Draw the cycle band with its bottom at ``y0`` inches in a figure of height ``H`` (width ``cell_figures.W``)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, Rectangle

    from scripts.paper import case_figure_draw as C
    from scripts.paper import cell_figures as CF

    meta = json.loads((OUT / "cycle.json").read_text())
    W = CF.W
    ax = fig.add_axes([0, y0 / H, 1, PANEL_H / H])
    ax.set_xlim(0, W)
    ax.set_ylim(0, PANEL_H)
    ax.set_axis_off()
    in_per_px = IMG_W["apo"] / meta["apo"]["size"][0]
    extent, texts = {}, []
    for key, _cif, label, role, frac in INPUTS:
        img = _img(key)
        h, w = img.shape[:2]
        iw, ih = w * in_per_px, h * in_per_px
        cx, cy = NODE[key]
        x0, x1, yb, yt = cx - iw / 2, cx + iw / 2, cy - ih / 2, cy + ih / 2
        ax.imshow(img, extent=(x0, x1, yb, yt), zorder=3, interpolation="lanczos")
        extent[key] = (x0, x1, yb, yt)
        lx = cx
        if "zoom" in meta[key]:
            # the close-up beside the image, a thin frame, a small frame around the molecule in the whole view and
            # two leader lines between them (a magnifier)
            zw, zh = ZOOM_W, ZOOM_W * meta[key]["zoom"]["size"][1] / meta[key]["zoom"]["size"][0]
            side = ZOOM_SIDE[key]
            zx0 = x1 + GAP if side == "right" else x0 - GAP - zw if side == "left" else cx - zw / 2
            zy0 = cy - zh / 2 if side in ("right", "left") else yb - GAP - zh
            zimg = plt.imread(OUT / meta[key]["zoom"]["png"])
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
            annotate_zoom(ax, meta[key]["zoom"], zx0, zy0, zw, zh)
            if side != "below":
                lx = (min(x0, zx0) + max(x1, zx0 + zw)) / 2  # the label spans image and close-up
                x0, x1 = min(x0, zx0), max(x1, zx0 + zw)
            else:
                yb = zy0
        sub = role + (f", {frac} of draws" if frac else "")
        if key in ABOVE:
            texts.append(ax.text(lx, yt + 0.145, label, fontsize=C.FS["legend"], ha="center", va="bottom", color=C.INK, zorder=5))
            texts.append(ax.text(lx, yt + 0.02, sub, fontsize=C.FS["legend"] - 1.0, ha="center", va="bottom", color=GREY_INK, zorder=5))
        else:
            texts.append(ax.text(lx, yb - 0.02, label, fontsize=C.FS["legend"], ha="center", va="top", color=C.INK, zorder=5))
            texts.append(ax.text(lx, yb - 0.15, sub, fontsize=C.FS["legend"] - 1.0, ha="center", va="top", color=GREY_INK, zorder=5))

    def edge(a: str, b: str, label: str, at, rad: float = 0.0, dashed: bool = False, pad: float = 0.05,
             ha: str = "center", va: str = "center", a_side=None, b_side=None) -> None:
        """A (curved) arrow between the whole-molecule images ``a`` and ``b``, leaving and entering at the given
        points (fractions of the image box, default the facing edges); the label at ``at`` (inches)."""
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
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.9, color=C.INK, zorder=6,
                                     connectionstyle=f"arc3,rad={rad}", ls=(0, (3.0, 1.6)) if dashed else "-",
                                     shrinkA=0, shrinkB=0))
        texts.append(ax.text(at[0], at[1], label, fontsize=C.FS["legend"] - 0.8, ha=ha, va=va, color=C.INK,
                             style="italic", linespacing=1.1, zorder=7))

    edge("apo", "gnp", "GTP binds", (1.56, 1.97), rad=-0.3, va="bottom")
    edge("gnp_zoom", "ternary", "+ aminoacyl-\ntRNA", (4.06, 1.97), rad=-0.25, va="bottom")
    edge("ternary", "gdp", "on the ribosome: GTP hydrolysis, release", (4.40, 1.30), rad=0.3, ha="left", va="center",
         a_side=(0.15, 0.0), b_side=(0.95, 1.0))
    edge("gdp", "apo", "EF-Ts exchanges\nGDP out", (0.95, 1.05), rad=0.25, va="top", a_side=(0.1, 1.0), b_side=(0.5, 0.0))
    edge("gdp", "aurodox", "+ aurodox", (3.995, 0.66), dashed=True, va="top")
    check_overlaps(fig, ax, texts, extent)


def annotate_zoom(ax, zoom: dict, zx0: float, zy0: float, zw: float, zh: float) -> None:
    """Label the lining residues and Mg2+ inside a close-up: each label sits against the top or bottom edge of the
    frame (whichever its atoms are nearer), labels along one edge are spread at least ``LABEL_SEP`` apart, and a
    thin leader joins each label to its atoms."""
    from scripts.paper import case_figure_draw as C

    pw, ph = zoom["size"]
    pts = {n: (zx0 + p[0] / pw * zw, zy0 + zh - p[1] / ph * zh) for n, p in zoom["anchors"].items()
           if 0.04 * pw < p[0] < 0.96 * pw and 0.06 * ph < p[1] < 0.94 * ph}  # only what is inside the frame
    by_y = sorted(pts, key=lambda n: -pts[n][1])
    n_top = (len(by_y) + 1) // 2  # the upper half of the anchors label along the top edge, the rest along the bottom
    for edge, group in (("top", by_y[:n_top]), ("bottom", by_y[n_top:])):
        names = sorted(group, key=lambda n: pts[n][0])
        lo, hi = zx0 + 0.13, zx0 + zw - 0.13
        xs = [min(max(pts[n][0], lo), hi) for n in names]
        for _ in range(20):  # spread along the edge
            for i in range(1, len(xs)):
                if xs[i] - xs[i - 1] < LABEL_SEP:
                    mid = (xs[i] + xs[i - 1]) / 2
                    xs[i - 1], xs[i] = mid - LABEL_SEP / 2, mid + LABEL_SEP / 2
            if xs and xs[0] < lo:
                xs = [x + (lo - xs[0]) for x in xs]
            if xs and xs[-1] > hi:
                xs = [x - (xs[-1] - hi) for x in xs]
        for n, x in zip(names, xs):
            ax_, ay_ = pts[n]
            ty = zy0 + zh - 0.03 if edge == "top" else zy0 + 0.03
            ly = ty - 0.085 if edge == "top" else ty + 0.085  # where the leader leaves the label
            ax.plot([x, ax_], [ly, ay_], color=C.INK, lw=0.35, alpha=0.8, zorder=6, solid_capstyle="round")
            ax.text(x, ty, n, fontsize=LABEL_FS, ha="center", va="top" if edge == "top" else "bottom", color=C.INK,
                    zorder=7, bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))


def check_overlaps(fig, ax, texts, extent) -> None:
    """Fail if any label touches another label or an image: the panel must never have overlapping text."""
    from matplotlib.transforms import Bbox

    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = [(t.get_text().replace("\n", " / "), t.get_window_extent(r)) for t in texts]
    boxes += [(f"image {k}", Bbox.from_extents(*ax.transData.transform((e[0], e[2])), *ax.transData.transform((e[1], e[3]))))
              for k, e in extent.items()]
    bad = [(n1, n2) for i, (n1, b1) in enumerate(boxes) for n2, b2 in boxes[i + 1:]
           if not (n1.startswith("image") and n2.startswith("image")) and b1.overlaps(b2)]
    if bad:
        fig._label_overlaps = bad
        print("  OVERLAPPING LABELS: " + "; ".join(f"{a!r} x {b!r}" for a, b in bad), flush=True)
    else:
        print("  no label overlaps", flush=True)


def panel(out: Path | None = None) -> Path:
    """The lettered panel on its own, ``fig_cell_eftu_cycle.pdf``: the paper's ``scripts/cell_systems/compact_eftu.py``
    stacks it over the nucleotide-free panels to make Figure 6."""
    from scripts.paper import cell_figures as CF

    fig = CF.begin(PANEL_H)
    draw(fig, PANEL_H, 0.0)  # the panel letter is typeset by compact_eftu.py with those of B-D
    bad = getattr(fig, "_label_overlaps", None)
    path = CF.save(fig, "eftu_cycle", out)
    if bad:
        raise SystemExit(f"{path}: overlapping labels, see above")
    return path


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["render", "panel"], nargs="?", default="panel")
    ap.add_argument("--out", type=Path, default=None, help="also write the panel PDF here (the paper's figures/source)")
    a = ap.parse_args()
    if a.what == "render":
        render()
    else:
        print(panel(a.out))
