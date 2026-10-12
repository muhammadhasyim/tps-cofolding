#!/usr/bin/env python
"""Target-by-target figure pages: each target's free-energy surface with its structures as insets around it.

Each panel holds the best single surface of one target on its basin map (``basin_fes_by_method.py``), the basins
numbered, and two or three structure insets (``render_paper_insets.py``) joined to the point of the surface they
come from by a leader line. On the insets, arrows drawn over the render mark each conformational change between
basin 1 and the basin shown (their pixel positions are projected from the atoms by the renderer), and labels name
residues (UniProt numbering), domains and ligands.

    pixi run python -m scripts.progress_report.paper_target_panels --out <paper>/figures [--preview]

Writes ``fig_targets_boltz.pdf`` (chignolin, MAP2K1–FZC, Src kinase, EF-Tu), ``fig_targets_p38.pdf``
(p38α with SB203580, with 4-FPP, with both, without ligand) and ``fig_targets_confornet.pdf`` (the six
transporters of the ConforNet ladder, each on its inward/outward-facing plane with both references marked).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch  # noqa: E402

_REPO = Path(__file__).resolve().parents[2]
BFES = _REPO / "outputs/analysis/basin_fes"
INS = _REPO / "outputs/analysis/paper_insets"

INK = "#26332a"
ARROW = "#8a6418"
SLATE = "#4b5f9e"
CAP = 12.0
#: Free energy, low to high: deep slate through sage to a pale sand; above the cap a light warm grey.
FES_CMAP = LinearSegmentedColormap.from_list("fes_soft", ["#24305a", "#3f5a92", "#5f8fa8", "#8dba8f", "#c9dcaa", "#f1efd9"])
ABOVE = (0.88, 0.88, 0.85, 1.0)

plt.rcParams.update({"font.size": 6, "font.family": "serif", "axes.linewidth": 0.45, "xtick.major.width": 0.45,
                     "ytick.major.width": 0.45, "pdf.fonttype": 42, "axes.edgecolor": INK, "text.color": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK})

NM = {"ligand_pocket_dist", "rmsd_to_dfg_in", "rmsd_to_dfg_out", "rmsd_to_apo", "rg", "rmsd_to_lipid_open",
      "rmsd_to_atp_holo", "rmsd_to_state1", "rmsd_to_state2"}
CV_LABEL = {
    "d_asp3n_gly7o": "Asp3 N–Gly7 O (Å)", "d_asp3n_thr8o": "Asp3 N–Thr8 O (Å)",
    "ligand_rmsd_xtal": "ligand RMSD to crystal (Å)", "ligand_pocket_dist": "ligand–pocket distance (Å)",
    "ligand_contacts": "ligand–pocket contacts",
    "rmsd_to_dfg_in": "RMSD to inactive 2SRC (Å)", "rmsd_to_dfg_out": "RMSD to active-like 1Y57 (Å)",
    "rmsd_to_apo": "pocket RMSD to 1EXM (Å)", "rg": r"$R_g$ (Å)",
    "ligand_rmsd_site2_xtal": "RMSD to lipid-pocket pose (Å)",
    "rmsd_to_lipid_open": "lipid pocket, RMSD to 2P5A (Å)", "rmsd_to_atp_holo": "ATP site, RMSD to 2P5A (Å)",
    "rmsd_to_state1": "RMSD to inward-facing (Å)", "rmsd_to_state2": "RMSD to outward-facing (Å)",
}
METHOD = {"iid": "i.i.d.", "opes_metad": "OPES MetaD", "opes_explore": "OPES Explore",
          "composite_metad": "Composite MetaD", "composite_explore": "Composite Explore"}
BADGE = "①②③④"

#: Panel layout in inches inside a 3.3 x 3.0 in panel: the surface, and the boxes an inset may take.
PANEL_W, PANEL_H = 3.3, 3.0
FES_BOX = (0.42, 0.36, 1.18, 1.18)
SLOTS = {"R1": (1.78, 1.52, 1.50, 1.24), "R2": (1.78, 0.10, 1.50, 1.30), "T": (0.10, 1.72, 1.55, 1.04),
         "RB": (1.78, 0.10, 1.50, 2.66)}


def sc(cv: str) -> float:
    return 10.0 if cv in NM else 1.0


def arr(rows) -> np.ndarray:
    return np.array([[np.nan if v is None else v for v in r] for r in rows], dtype=float)


def pct(p: float) -> str:
    if p >= 0.1:
        return f"{100 * p:.0f}%"
    if p >= 0.001:
        return f"{100 * p:.1f}%"
    return f"{p:.0e}".replace("e-0", "e-").replace("e-", "×10^-")


def pop_text(B: dict, k: int, method: str | None = None) -> str:
    if method:  # a surface without an i.i.d. reference: the population by the drawn method (named on the surface)
        p = B["cells"][method]["pop"][k - 1]
        if p >= 0.001:
            return pct(p)
        e = int(math.floor(math.log10(p)))
        return rf"${p / 10 ** e:.1f}\times10^{{{e}}}$"
    iid = B["cells"].get("iid")
    if iid and iid["n_basin"][k - 1] >= 20:
        p = iid["pop"][k - 1]
        if p >= 0.001:
            return pct(p)
        e = int(math.floor(math.log10(p)))
        return rf"${p / 10 ** e:.1f}\times10^{{{e}}}$"
    n = iid["n_basin"][k - 1] if iid else 0
    return f"{n} i.i.d. sample{'s' if n != 1 else ''}"


# ------------------------------------------------------------------------------------------------- panels
#: Per target: the surface to draw (method), and the insets: image stem, slot, what on the surface it comes from
#: (basin k, or a CV point), caption, and labels (anchor -> text). Residue anchors ("res:...") label themselves.
PANELS = {
    "chignolin": dict(title="Chignolin", method="opes_metad", cap=110.0, order=["folded", "FES", "unfolded"], insets={
        "folded": dict(stem="chignolin_folded", at=("basin", 1), caption="folded β-hairpin",
                       labels={"Tyr2": "Tyr2", "Trp9": "Trp9", "hbond": "H-bond"}),
        "unfolded": dict(stem="chignolin_unfolded", at=("note", "d_N3_O7", "d_N3_O8"), caption="unfolded: strand 2 peels off",
                         nobadge=True, labels={})}),
    "mek1": dict(title="MAP2K1–FZC", method="opes_metad", order=["whole", "FES", "lig1", "lig2"], insets={
        "whole": dict(stem="mek1_whole", at=("basin", 1), caption="FZC in the ATP site", nobadge=True,
                      labels={"ligand": "FZC"}),
        "lig1": dict(stem="mek1_lig_b1", at=("basin", 1), caption="terminal ring (gold) anti, torsion 168°",
                     labels={"amine": "NH$_2$"}),
        "lig2": dict(stem="mek1_lig_b2", at=("basin", 2), caption="ring turned 61° about the O–C bond (107°)",
                     labels={"amine": "NH$_2$"})}),
    "kinase": dict(title="Src kinase", method="opes_metad", order=["A", "FES", "B", "C"], tour=True, insets={
        "A": dict(stem="src_tour_A", at=("stop", "A"), caption="tip of the upper tongue",
                  labels={"aC": "αC", "Tyr416": "Tyr416", "Phe405": "Phe405"}),
        "B": dict(stem="src_tour_B", at=("stop", "B"), caption="minimum: inactive, as 2SRC",
                  labels={"aC": "αC", "Aloop": "A-loop", "Tyr416": "Tyr416"}),
        "C": dict(stem="src_tour_C", at=("stop", "C"), caption="bottom of the lower lobe",
                  labels={"aC": "αC", "preaC": "pre-αC loop", "Tyr416": "Tyr416"})}),
    "cryptic": dict(title="EF-Tu", method="iid", order=["b1", "FES", "b2", "b3"], insets={
        "b1": dict(stem="eftu_b1", at=("basin", 1), caption="GTP-like, closed",
                   labels={"domI": "I", "domII": "II", "domIII": "III", "effector": "effector helix"}, big_labels=True),
        "b2": dict(stem="eftu_b2", at=("basin", 2), caption="effector refolded, half open",
                   labels={"domI": "I", "domII": "II", "domIII": "III", "effector": "β-hairpin"}, big_labels=True),
        "b3": dict(stem="eftu_b3", at=("basin", 3), caption="open GDP form (1TUI)",
                   labels={"domI": "I", "domII": "II", "domIII": "III"}, big_labels=True)}),
    "1a9u": dict(title="p38α–SB203580 (1a9u)", method="iid", order=["whole", "FES", "spread"], insets={
        "whole": dict(stem="1a9u_whole", at=("basin", 1), caption="SB203580 in the ATP site", labels={"ligand": "SB203580"}),
        "spread": dict(stem="1a9u_spread", at=("basin", 1), caption="eleven saved poses", nobadge=True, labels={})}),
    "p38_gg5": dict(title="p38α + 4-FPP", method="iid", order=["b1", "FES", "b2", "lipid"], insets={
        "b1": dict(stem="p38_gg5_b1", at=("basin", 1), caption="4-FPP in the ATP site",
                   labels={"GG5": "4-FPP", "lipid_pocket": "lipid pocket"}),
        "b2": dict(stem="p38_gg5_b2", at=("basin", 2), caption="4-FPP in the lipid pocket", labels={"gly_loop": "Gly-rich loop"}),
        "lipid": dict(stem="p38_gg5_lipid", at=("basin", 2), caption="the lipid pocket", nobadge=True, labels={})}),
    "p38_sb2_gg5": dict(title="p38α + SB203580 + 4-FPP", method="iid", order=["b1", "FES", "b2"], insets={
        "b1": dict(stem="p38_sb2_gg5_b1", at=("basin", 1), caption="SB203580 in ATP site, 4-FPP in lipid pocket",
                   labels={"SB2": "SB203580", "GG5": "4-FPP"}),
        "b2": dict(stem="p38_sb2_gg5_b2", at=("basin", 2), caption="the ligands swap sites",
                   labels={"SB2": "SB203580", "GG5": "4-FPP"})}),
    "p38_apo": dict(title="p38α, no ligand", method="opes_metad", order=["b1", "FES", "b2"], insets={
        "b1": dict(stem="p38_apo_b1", at=("basin", 1), caption="Tyr35 folded over the ATP site", labels={"ligand_site": "ATP site"}),
        "b2": dict(stem="p38_apo_b2", at=("basin", 2), caption="Tyr35 swung out, site open", labels={"ligand_site": "ATP site"})}),
}
#: The ConforNet transporters: sequence identity to PF0708 (Needleman–Wunsch), fold, and the basins drawn.
CN_ROWS = {"PF0708": ("PF0708 (PfMATE)", 1.000, "MATE", "opes_explore", (1, 2)),
           "OCC_13226": ("OCC_13226", 0.961, "MATE", "opes_metad", (1, 2)),
           "TSIB_1728": ("TSIB_1728", 0.859, "MATE", "opes_metad", (1,)),
           "TM_1701": ("TM_1701", 0.581, "MATE", "opes_metad", (1, 2)),
           "mdfA": ("mdfA", 0.314, "MFS", "opes_metad", (1, 3)),
           "ptsG": ("ptsG", 0.313, "EIIC", "opes_metad", (1,))}


#: Static core and moving part, by fold (as in render_paper_insets.CN_PARTS).
CN_PARTS = {"MATE": ("N-lobe", "C-lobe"), "MFS": ("C-domain", "N-domain"), "EIIC": ("scaffold", "transport domain")}


#: What each basin is, read from the lobe gaps and the shift of each half of the moving part toward the other
#: reference (render_paper_insets notes ``lobe_gap_A``, ``fraction_toward_other``; 0-recycle runs of 12 Oct 2026).
CN_STATE = {("PF0708", 1): "outward-facing, periplasm partly closed", ("PF0708", 2): "occluded",
            ("OCC_13226", 1): "occluded", ("OCC_13226", 2): "outward-facing, periplasm partly closed",
            ("TSIB_1728", 1): "outward-facing, periplasm half closed",
            ("TM_1701", 1): "occluded", ("TM_1701", 2): "outward-facing, periplasm partly closed",
            ("mdfA", 1): "inward-facing, cytoplasm partly closed", ("mdfA", 3): "outward-facing",
            ("ptsG", 1): "neither state"}


def _cn_caption(t: str, k: int) -> str:
    n = json.loads((INS / f"cn_{t}_b{k}.json").read_text())["notes"]
    d_if, d_of = n["centre_A"]
    return f"{CN_STATE[(t, k)]} · {d_if:.1f} / {d_of:.1f} Å from IF / OF"


for _t, (_title, _ident, _fold, _m, _show) in CN_ROWS.items():
    PANELS[_t] = dict(
        title=f"{_title} · {_fold} · identity {_ident:.3f}", method=_m, pop_method=True, refs=True,
        order=["refs", "FES"] + [f"b{k}" for k in _show],
        insets={"refs": dict(stem=f"cn_{_t}_refs", at=("ref", "IF"), nobadge=True,
                             caption="references: IF (colour) over OF (grey)", no_scale_note=True,
                             labels=dict(zip(("static", "moving"), CN_PARTS[_fold]))),
                **{f"b{k}": dict(stem=f"cn_{_t}_b{k}", at=("basin", k), caption=None, no_scale_note=True,
                                 labels=dict(zip(("static", "moving"), CN_PARTS[_fold]))) for k in _show}})
ARROW_TEXT = {"GG5": "", "SB2": "", "domain I swing": "", "pose spread": "", "SH2 βD": "", "SH2 loop": "",
              "A-loop tip": "", "Gly-rich loop": "", "strand 2 peels off": "",
              "amine swings": "", "Tyr35 swings": "", "αC": "", "A-loop (N)": "", "A-loop (C)": ""}


def place(fig, x0: float, y0: float, box: tuple[float, float, float, float], aspect: float | None = None):
    """Axes at ``box`` (x, y, w, h in panel inches) of the panel at figure inches (x0, y0); for an image of
    ``aspect`` = h/w, shrink to fit and centre."""
    FW, FH = fig.get_size_inches()
    x, y, w, h = box
    if aspect is not None:
        if h / w > aspect:
            nh = w * aspect
            y, h = y + (h - nh) / 2, nh
        else:
            nw = h / aspect
            x, w = x + (w - nw) / 2, nw
    return fig.add_axes([(x0 + x) / FW, (y0 + y) / FH, w / FW, h / FH])


def draw_fes(ax, t: str, method: str, cap: float = CAP) -> tuple[dict, dict]:
    """The cell's smoothed fine-grid surface as filled contours, grey above ``cap``, thin isolines, and the pooled
    basins as soft dashed outlines."""
    from scipy.ndimage import gaussian_filter, zoom

    B = json.loads((BFES / f"{t}.json").read_text())
    c = B["cells"][method]
    f = arr(c["f_hi"])  # [iy][ix]
    sx, sy = sc(B["cv_x"]), sc(B["cv_y"])
    nh = f.shape[0]
    ext = [B["x"][0] * sx, B["x"][1] * sx, B["y"][0] * sy, B["y"][1] * sy]
    xs = np.linspace(ext[0], ext[1], nh + 1); ys = np.linspace(ext[2], ext[3], nh + 1)
    xc, yc = 0.5 * (xs[1:] + xs[:-1]), 0.5 * (ys[1:] + ys[:-1])
    fin = np.isfinite(f)
    ax.contourf(xc, yc, np.where(fin & (f <= cap), f, np.nan), levels=np.linspace(0, cap, 25), cmap=FES_CMAP, zorder=1)
    ax.contourf(xc, yc, np.where(fin & (f > cap), 1.0, np.nan), levels=[0.5, 1.5], colors=[ABOVE[:3]], zorder=1)
    step = 2.0 if cap <= 20 else 20.0
    ax.contour(xc, yc, np.where(fin, f, np.nan), levels=np.arange(step, cap + 1e-6, step), colors=[INK], linewidths=0.25,
               alpha=0.45, zorder=2)
    nb = int(B["nb"])
    lab = np.array(B["labels"]).T  # [iy][ix] on the coarse grid
    xb = np.linspace(ext[0], ext[1], nb + 1); yb = np.linspace(ext[2], ext[3], nb + 1)
    for k in range(1, len(B["basins"]) + 1):
        m = gaussian_filter(zoom((lab == k).astype(float), nh / nb, order=1), 1.5)
        ax.contour(xc, yc, m, levels=[0.5], colors=[INK], linewidths=0.5, linestyles=[(0, (3, 1.5))], zorder=3)
    jj, ii = np.nonzero(fin | (zoom((lab > 0).astype(float), nh / nb, order=0) > 0.5))
    x0, x1 = xs[max(ii.min() - 4, 0)], xs[min(ii.max() + 5, nh)]
    y0, y1 = ys[max(jj.min() - 4, 0)], ys[min(jj.max() + 5, nh)]
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    ax.set_xlabel(CV_LABEL.get(B["cv_x"], B["cv_x"]), fontsize=5.2, labelpad=1)
    ax.set_ylabel(CV_LABEL.get(B["cv_y"], B["cv_y"]), fontsize=5.2, labelpad=1)
    ax.tick_params(labelsize=4.6, length=1.5, pad=1)
    pts = {k + 1: (b["centre"][0] * sx, b["centre"][1] * sy) for k, b in enumerate(B["basins"])}
    # the method label goes in the emptiest corner: no basin near it, least surface under it
    fx_ = (xc - x0) / (x1 - x0)
    fy_ = (yc - y0) / (y1 - y0)
    best = None
    for cx, cy in ((1, 0), (0, 1), (1, 1), (0, 0)):
        inx = (fx_ > 0.55) if cx else (fx_ < 0.45)
        iny = (fy_ > 0.78) if cy else (fy_ < 0.22)
        dens = float(np.mean(np.isfinite(f[np.ix_(iny, inx)]) & (f[np.ix_(iny, inx)] <= cap))) if inx.any() and iny.any() else 0.0
        near = sum(1 for q in pts.values()  # inside the footprint of the label (about 2/3 of the width, 1/6 of the height)
                   if (((q[0] - x0) / (x1 - x0) > 0.33) if cx else ((q[0] - x0) / (x1 - x0) < 0.67))
                   and (((q[1] - y0) / (y1 - y0) > 0.8) if cy else ((q[1] - y0) / (y1 - y0) < 0.2)))
        score = 10 * near + dens
        if best is None or score < best[0]:
            best = (score, cx, cy)
    _, cx, cy = best
    ax.text(0.97 if cx else 0.03, 0.97 if cy else 0.03, f"{METHOD[method]} · {c['round']:,} rounds", transform=ax.transAxes,
            fontsize=4.4, ha="right" if cx else "left", va="top" if cy else "bottom", zorder=10,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    return B, pts


def draw_inset(fig, x0, y0, spec: dict, B: dict, k, box):
    d = json.loads((INS / f"{spec['stem']}.json").read_text())
    img = plt.imread(INS / d["png"])
    h, w = img.shape[:2]
    ax = place(fig, x0, y0, box, aspect=h / w)
    ax.imshow(img)
    ax.set_xlim(0, w); ax.set_ylim(h, 0)
    ax.set_xticks([]); ax.set_yticks([])
    opaque_edge = img.shape[2] == 4 and float(np.median(img[:3, :, 3])) > 0.9
    for sp in ax.spines.values():
        sp.set_visible(opaque_edge)
        sp.set_linewidth(0.5)
        sp.set_color(INK)
    if not opaque_edge:
        ax.set_frame_on(False)
    # arrows over the render
    for a in d["arrows"]:
        if a.get("kind") in ("axis", "spin"):  # a rotation axis: dashed, no head
            ax.plot([a["from"][0], a["to"][0]], [a["from"][1], a["to"][1]], ls=(0, (2.5, 1.5)), lw=0.9, color=INK,
                    zorder=5)
            if a["kind"] == "spin":  # the rotation symbol: an arc wrapped around the axis, arrowhead at its end
                f0, f1 = np.array(a["from"]), np.array(a["to"])
                u = (f1 - f0) / np.linalg.norm(f1 - f0)
                n = np.array([-u[1], u[0]])
                c = f0 + 0.72 * (f1 - f0)
                r1, r2 = 0.085 * w, 0.03 * w
                ts = np.radians(np.linspace(-160, 150, 60))
                pts = np.stack([c + r1 * np.cos(tt) * n + r2 * np.sin(tt) * u for tt in ts])
                from matplotlib.path import Path as MPath

                ax.add_patch(FancyArrowPatch(path=MPath(pts), arrowstyle="-|>,head_length=4.2,head_width=2.2", lw=1.3,
                                             color=ARROW, zorder=6))
                lab_at = c - 1.6 * r1 * n
                ax.annotate(a["label"], lab_at, ha="center", va="center", fontsize=5.6, color=ARROW, fontweight="bold",
                            zorder=7, bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))
            continue
        style = "<|-|>,head_length=3.2,head_width=1.7" if a.get("both") else "-|>,head_length=3.6,head_width=1.9"
        ax.add_patch(FancyArrowPatch(a["from"], a["to"], arrowstyle=style, connectionstyle=f"arc3,rad={a['rad']}",
                                     lw=1.25, color=ARROW, shrinkA=1, shrinkB=1, zorder=5))
        txt = ARROW_TEXT.get(a["label"], a["label"])
        if txt:
            mx, my = (a["from"][0] + a["to"][0]) / 2, (a["from"][1] + a["to"][1]) / 2
            ax.annotate(txt, (mx, my), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=4.3,
                        color=ARROW, style="italic", zorder=6)
    for a in d.get("arcs", []):  # a rotation about an axis seen end-on: an arc around it, arrow at the end
        c = np.array(a["center"]); u, v = np.array(a["from"]) - c, np.array(a["to"]) - c
        t1, t2 = math.atan2(u[1], u[0]), math.atan2(v[1], v[0])
        dt = (t2 - t1 + math.pi) % (2 * math.pi) - math.pi
        r = max(0.5 * (np.linalg.norm(u) + np.linalg.norm(v)), 0.16 * w)
        ts = np.linspace(t1, t1 + dt, 40)
        from matplotlib.path import Path as MPath

        pts = np.stack([c[0] + r * np.cos(ts), c[1] + r * np.sin(ts)], 1)
        ax.add_patch(FancyArrowPatch(path=MPath(pts), arrowstyle="-|>,head_length=3.6,head_width=1.9", lw=1.1,
                                     color=ARROW, zorder=6))
        mid = t1 + dt / 2
        ax.annotate(a["label"], (c[0] + 1.18 * r * math.cos(mid), c[1] + 1.18 * r * math.sin(mid)), ha="center",
                    va="center", fontsize=5.0, color=ARROW, fontweight="bold", zorder=7,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.75))
    for m in d["marks"]:
        ax.add_patch(Circle(m["at"], m["r_px"], fill=False, ls=(0, (2, 1.5)), lw=0.7, ec=SLATE, zorder=5))
    # labels: residues (UniProt numbering) and named anchors
    lab = dict(spec.get("labels", {}))
    for key in d["anchors"]:
        if key.startswith("res:"):
            lab[key] = key[4:]
    for key, text in lab.items():
        if key not in d["anchors"] or not text:
            continue
        x, y = d["anchors"][key]
        big = spec.get("big_labels") and key.startswith("dom")
        edge = x > 0.78 * w  # near the right edge: the label goes to the left of its point
        ax.annotate(text, (x, y), xytext=(0, 0) if big else ((-2.5 if edge else 2.5), 2.5), textcoords="offset points",
                    ha="center" if big else ("right" if edge else "left"), va="center" if big else "bottom",
                    fontsize=6.5 if big else 4.4, fontweight="bold" if big else "normal", color=INK, zorder=7,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.72))
    # caption above the image, the basin number in a circle as on the surface
    pop = "" if spec.get("nobadge") or not isinstance(k, int) else f" · {pop_text(B, k, spec.get('pop_method'))}"
    if spec.get("caption") is None and spec["stem"].startswith("cn_"):
        spec = {**spec, "caption": _cn_caption(spec["stem"][3:spec["stem"].rindex("_b")], k)}
    pos = ax.get_position()
    FW = fig.get_size_inches()[0]
    tx = pos.x0
    if not spec.get("nobadge") and k is not None:
        fig.text(pos.x0 + 0.045 / FW, pos.y0 - 0.008, str(k), fontsize=4.4, fontweight="bold", ha="center",
                 va="top", bbox=dict(boxstyle="circle,pad=0.18", fc="white", ec=INK, lw=0.5))
        tx = pos.x0 + 0.12 / FW
    import textwrap

    scales = sorted({a["scale"] for a in d["arrows"] if a.get("scale", 1.0) != 1.0})
    note = f" (arrows ×{scales[0]:g})" if scales and not spec.get("no_scale_note") else ""
    body = f"{pop[3:]} · {spec['caption']}{note}" if (spec.get("pop_method") and pop) else f"{spec['caption']}{pop}{note}"
    text = "\n".join(textwrap.wrap(body, max(18, int(32 * (pos.x1 - pos.x0) * FW / 1.45))))
    fig.text(tx, pos.y0 - 0.006, text, fontsize=4.9, ha="left", va="top", linespacing=1.15)
    return ax


ROW_H = 1.92            # inches per target row
FES_W = 1.30            # surface axes, square
BLOCK_W = 2.05          # the surface, its axis labels and colour bar
PAGE_W = 6.75
CAP_H = 0.27            # caption strip above an inset


def _fig_pt(fig, ax, xy):
    return fig.transFigure.inverted().transform(ax.transData.transform(xy))


def row(fig, y0: float, t: str) -> dict:
    """One target: insets left and right of the surface, sized to the row height, leader lines to each."""
    P = PANELS[t]
    FW, FH = fig.get_size_inches()
    order = P["order"]
    i_fes = order.index("FES")
    hs = ROW_H - CAP_H - 0.13
    dims = {}
    for key in order:
        if key == "FES":
            continue
        d = json.loads((INS / f"{P['insets'][key]['stem']}.json").read_text())
        w, h = d["size"]
        dims[key] = (min(hs * w / h, 2.2), hs)
    avail = PAGE_W - BLOCK_W - 0.06 * (len(order) - 1)
    total = sum(w for w, _ in dims.values())
    shrink = min(1.0, avail / total)
    widths = [BLOCK_W if k == "FES" else dims[k][0] * shrink for k in order]
    x = (PAGE_W - sum(widths) - 0.06 * (len(order) - 1)) / 2
    xs = []
    for wdt in widths:
        xs.append(x)
        x += wdt + 0.06
    # the surface
    fx = xs[i_fes] + 0.42
    fy = 0.27
    fes_ax = place(fig, 0, y0, (fx, fy, FES_W, FES_W))
    cap = P.get("cap", CAP)
    B, pts = draw_fes(fes_ax, t, P["method"], cap)
    refpts = {}
    if P.get("refs"):  # both references on the plane: IF at (0, d), OF at (d, 0), d their RMSD
        d = json.loads((INS / f"{P['insets']['refs']['stem']}.json").read_text())["notes"]["rmsd_if_of_A"]
        refpts = {"IF": (0.0, d), "OF": (d, 0.0)}
        (a0, a1), (b0, b1) = fes_ax.get_xlim(), fes_ax.get_ylim()
        hi = max(a1, b1, d) * 1.06
        fes_ax.set_xlim(-0.04 * hi, hi); fes_ax.set_ylim(-0.04 * hi, hi)
        fes_ax.plot([0, d], [d, 0], ls=(0, (2, 1.5)), lw=0.6, color=SLATE, zorder=4)
        for name, q in refpts.items():
            fes_ax.plot(*q, marker="s", ms=4.2, mfc=SLATE, mec="white", mew=0.5, zorder=8, clip_on=False)
            fes_ax.annotate(name, q, xytext=(4, 2) if name == "IF" else (2, 4), textcoords="offset points", fontsize=4.8,
                            color=SLATE, fontweight="bold", zorder=9)
        for spec in P["insets"].values():
            spec["pop_method"] = P["method"]
    cax = place(fig, 0, y0, (fx + FES_W + 0.05, fy, 0.05, FES_W * 0.55))
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=FES_CMAP, norm=plt.Normalize(0, cap)), cax=cax)
    cb.ax.tick_params(labelsize=4.0, length=1.1, pad=0.6)
    cb.outline.set_linewidth(0.3)
    cb.set_ticks([0, cap / 2, cap])
    cax.set_title(r"$F/k_BT$", fontsize=4.2, pad=1.2)
    fig.text(0.04 / FW, (y0 + ROW_H - 0.01) / FH, P["title"], fontsize=7.2, fontweight="bold", ha="left", va="top")
    lims = fes_ax.get_xlim(), fes_ax.get_ylim()
    clamp = lambda q: (min(max(q[0], lims[0][0]), lims[0][1]), min(max(q[1], lims[1][0]), lims[1][1]))  # noqa: E731
    stops = {}
    info = {"method": P["method"], "insets": []}
    for j, key in enumerate(order):
        if key == "FES":
            continue
        spec = P["insets"][key]
        at = spec["at"]
        if at[0] == "basin":
            k, pt = at[1], pts[at[1]]
        elif at[0] == "ref":
            k, pt = None, refpts[at[1]]
        elif at[0] == "stop":
            note = json.loads((INS / f"{spec['stem']}.json").read_text())["notes"]
            k, pt = at[1], tuple(note["stops"][at[1]]["map_point_A"])
            stops[at[1]] = pt
        else:
            note = json.loads((INS / f"{spec['stem']}.json").read_text())["notes"]
            k, pt = None, (note[at[1]], note[at[2]])
        pt = clamp(pt)
        box = (xs[j], CAP_H, widths[j], hs)
        ax = draw_inset(fig, 0, y0, spec, B, k, box)
        # leader: straight to an adjacent inset; to a farther one along the top of the row
        p0 = _fig_pt(fig, fes_ax, pt)
        bpos = ax.get_position()
        if abs(j - i_fes) == 1:
            q = (bpos.x0, (bpos.y0 + bpos.y1) / 2) if j > i_fes else (bpos.x1, (bpos.y0 + bpos.y1) / 2)
            path = [p0, q]
        else:
            rail = (y0 + ROW_H - 0.055) / FH
            qx = (bpos.x0 + bpos.x1) / 2
            path = [p0, (p0[0], rail), (qx, rail), (qx, bpos.y1)]
        fig.add_artist(Line2D([q[0] for q in path], [q[1] for q in path], transform=fig.transFigure, lw=0.45,
                              color=INK, alpha=0.7, zorder=3))
        info["insets"].append({"stem": spec["stem"], "at": str(at)})
    if P.get("tour"):
        seq = [stops[s_] for s_ in sorted(stops)]
        fes_ax.plot([q[0] for q in seq], [q[1] for q in seq], ls=(0, (1.2, 1.2)), lw=0.9, color=ARROW, zorder=7)
        for s_, q in stops.items():
            fes_ax.plot(*q, marker="o", ms=6.5, mfc="white", mec=ARROW, mew=0.7, zorder=8)
            fes_ax.text(*q, s_, fontsize=4.6, ha="center", va="center", zorder=9, fontweight="bold", color=ARROW)
    iid = B["cells"].get("iid")
    for k, q in pts.items():
        if P.get("tour"):
            break
        fes_ax.plot(*q, marker="o", ms=6.5, mfc="white", mec=INK, mew=0.6, zorder=8)
        fes_ax.text(*q, str(k), fontsize=4.6, ha="center", va="center", zorder=9, fontweight="bold")
        if k > 1 and iid and iid["n_basin"][k - 1] >= 3 and iid["pop"][0] > 0 and iid["pop"][k - 1] > 0:
            dF = -math.log(iid["pop"][k - 1] / iid["pop"][0])
            right = (q[0] - lims[0][0]) / (lims[0][1] - lims[0][0]) < 0.62
            low = (q[1] - lims[1][0]) / (lims[1][1] - lims[1][0]) < 0.25
            fes_ax.annotate(rf"$\Delta F={dF:.1f}$", q, xytext=(6 if right else -6, 8 if low else -7), textcoords="offset points",
                            fontsize=4.3, ha="left" if right else "right", va="center", zorder=9,
                            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8))
            info.setdefault("dF_iid", {})[k] = dF
    for spec in P["insets"].values():
        if spec["at"][0] == "note":
            note = json.loads((INS / f"{spec['stem']}.json").read_text())["notes"]
            fes_ax.plot(*clamp((note[spec["at"][1]], note[spec["at"][2]])), marker="D", ms=3.2, mfc=ARROW, mec="white",
                        mew=0.4, zorder=8, clip_on=False)
    return info


def page(targets: list[str], out: Path, name: str) -> dict:
    FH = len(targets) * ROW_H + 0.04
    fig = plt.figure(figsize=(PAGE_W, FH))
    info = {}
    for i, t in enumerate(targets):
        info[t] = row(fig, FH - (i + 1) * ROW_H, t)
    fig.savefig(out / name, dpi=300)
    plt.close(fig)
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--only", nargs="*", default=None, help="pages to build: boltz, p38, confornet")
    a = ap.parse_args()
    if a.preview:
        from matplotlib.figure import Figure

        _save = Figure.savefig

        def _with_png(self, fname, *args, **kw):
            _save(self, fname, *args, **kw)
            if str(fname).endswith(".pdf"):
                _save(self, str(fname)[:-4] + ".png", dpi=200)

        Figure.savefig = _with_png
    a.out.mkdir(parents=True, exist_ok=True)
    ap_only = getattr(a, "only", None)
    info = {}
    if not ap_only or "boltz" in ap_only:
        info["boltz"] = page(["chignolin", "mek1", "kinase", "cryptic"], a.out, "fig_targets_boltz.pdf")
    if not ap_only or "p38" in ap_only:
        info["p38"] = page(["1a9u", "p38_gg5", "p38_sb2_gg5", "p38_apo"], a.out, "fig_targets_p38.pdf")
    if not ap_only or "confornet" in ap_only:
        info["confornet"] = {**page(["PF0708", "OCC_13226", "TSIB_1728"], a.out, "fig_targets_confornet.pdf"),
                             **page(["TM_1701", "mdfA", "ptsG"], a.out, "fig_targets_confornet2.pdf")}
    nums = a.out / "targets_numbers.json"
    old = json.loads(nums.read_text()) if nums.is_file() else {}
    nums.write_text(json.dumps({**old, **info}, indent=1))


if __name__ == "__main__":
    main()
