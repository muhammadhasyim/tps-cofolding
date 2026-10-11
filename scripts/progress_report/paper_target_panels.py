#!/usr/bin/env python
"""Target-by-target figure pages: each target's free-energy surface with its structures as insets around it.

Each panel holds the best single surface of one target on its basin map (``basin_fes_by_method.py``), the basins
numbered, and two or three structure insets (``render_paper_insets.py``) joined to the point of the surface they
come from by a leader line. On the insets, arrows drawn over the render mark each conformational change between
basin 1 and the basin shown (their pixel positions are projected from the atoms by the renderer), and labels name
residues (UniProt numbering), domains and ligands.

    pixi run python -m scripts.progress_report.paper_target_panels --out <paper>/figures [--preview]

Writes ``fig_targets_boltz.pdf`` (chignolin, MAP2K1–FZC, Src kinase, EF-Tu) and ``fig_targets_p38.pdf``
(p38α with SB203580, with 4-FPP, with both, without ligand).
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
      "rmsd_to_atp_holo"}
CV_LABEL = {
    "d_asp3n_gly7o": "Asp3 N–Gly7 O (Å)", "d_asp3n_thr8o": "Asp3 N–Thr8 O (Å)",
    "ligand_rmsd_xtal": "ligand RMSD to crystal (Å)", "ligand_pocket_dist": "ligand–pocket distance (Å)",
    "ligand_contacts": "ligand–pocket contacts",
    "rmsd_to_dfg_in": "RMSD to inactive 2SRC (Å)", "rmsd_to_dfg_out": "RMSD to active-like 1Y57 (Å)",
    "rmsd_to_apo": "pocket RMSD to 1EXM (Å)", "rg": r"$R_g$ (Å)",
    "ligand_rmsd_site2_xtal": "RMSD to lipid-pocket pose (Å)",
    "rmsd_to_lipid_open": "lipid pocket, RMSD to 2P5A (Å)", "rmsd_to_atp_holo": "ATP site, RMSD to 2P5A (Å)",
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


def pop_text(B: dict, k: int) -> str:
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
    "chignolin": dict(title="Chignolin", method="opes_metad", cap=110.0, insets=[
        dict(stem="chignolin_folded", slot="R1", at=("basin", 1), caption="folded β-hairpin",
             labels={"Tyr2": "Tyr2", "Trp9": "Trp9", "hbond": "H-bond"}),
        dict(stem="chignolin_unfolded", slot="R2", at=("note", "d_N3_O7", "d_N3_O8"), caption="unfolded: strand 2 peels off",
             nobadge=True, labels={})]),
    "mek1": dict(title="MAP2K1–FZC", method="iid", insets=[
        dict(stem="mek1_whole", slot="R1", at=("basin", 1), caption="crystal pose", labels={"ligand": "FZC"}),
        dict(stem="mek1_flip", slot="R2", at=("basin", 2), caption="amine swings", labels={})]),
    "kinase": dict(title="Src kinase", method="opes_metad", insets=[
        dict(stem="src_inactive", slot="R1", at=("basin", 1), caption="inactive, as 2SRC",
             labels={"aC": "αC", "Aloop": "A-loop", "SH2": "SH2"}),
        dict(stem="src_basin2", slot="R2", at=("basin", 2), caption="SH2 and A-loop shift", labels={"SH2": "SH2", "Aloop": "A-loop"})]),
    "cryptic": dict(title="EF-Tu", method="iid", insets=[
        dict(stem="eftu_b1", slot="T", at=("basin", 1), caption="GTP-like, closed",
             labels={"domI": "I", "domII": "II", "domIII": "III", "effector": "effector helix"}, big_labels=True),
        dict(stem="eftu_b2", slot="R1", at=("basin", 2), caption="effector refolded, half open",
             labels={"domI": "I", "domII": "II", "domIII": "III", "effector": "β-hairpin"}, big_labels=True),
        dict(stem="eftu_b3", slot="R2", at=("basin", 3), caption="open GDP form (1TUI)",
             labels={"domI": "I", "domII": "II", "domIII": "III"}, big_labels=True)]),
    "1a9u": dict(title="p38α–SB203580 (1a9u)", method="iid", insets=[
        dict(stem="1a9u_whole", slot="R1", at=("basin", 1), caption="SB203580 in the ATP site", labels={"ligand": "SB203580"}),
        dict(stem="1a9u_spread", slot="R2", at=("basin", 1), caption="eleven saved poses", nobadge=True, labels={})]),
    "p38_gg5": dict(title="p38α + 4-FPP", method="iid", insets=[
        dict(stem="p38_gg5_b1", slot="T", at=("basin", 1), caption="4-FPP in the ATP site",
             labels={"GG5": "4-FPP", "lipid_pocket": "lipid pocket"}),
        dict(stem="p38_gg5_b2", slot="R1", at=("basin", 2), caption="4-FPP in the lipid pocket",
             labels={"gly_loop": "Gly-rich loop"}),
        dict(stem="p38_gg5_lipid", slot="R2", at=("basin", 2), caption="lipid pocket", nobadge=True, labels={"GG5": "4-FPP"})]),
    "p38_sb2_gg5": dict(title="p38α + SB203580 + 4-FPP", method="iid", insets=[
        dict(stem="p38_sb2_gg5_b1", slot="R1", at=("basin", 1), caption="SB203580 in ATP site, 4-FPP in lipid pocket",
             labels={"SB2": "SB203580", "GG5": "4-FPP"}),
        dict(stem="p38_sb2_gg5_b2", slot="R2", at=("basin", 2), caption="the two ligands swap sites",
             labels={"SB2": "SB203580", "GG5": "4-FPP"})]),
    "p38_apo": dict(title="p38α, no ligand", method="iid", insets=[
        dict(stem="p38_apo_b1", slot="R1", at=("basin", 1), caption="Tyr35 folded over the ATP site",
             labels={"ligand_site": "ATP site"}),
        dict(stem="p38_apo_b2", slot="R2", at=("basin", 2), caption="Tyr35 swung out, site open",
             labels={"ligand_site": "ATP site"})]),
}
ARROW_TEXT = {"GG5": "", "SB2": "", "domain I swing": "", "pose spread": "", "SH2 βD": "", "SH2 loop": "",
              "A-loop tip": "", "Gly-rich loop": "", "strand 2 peels off": "",
              "amine swings": "", "Tyr35 swings": ""}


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
    B = json.loads((BFES / f"{t}.json").read_text())
    c = B["cells"][method]
    f = arr(c["f"])  # [iy][ix]
    sx, sy = sc(B["cv_x"]), sc(B["cv_y"])
    ext = [B["x"][0] * sx, B["x"][1] * sx, B["y"][0] * sy, B["y"][1] * sy]
    img = np.zeros(f.shape + (4,))
    fin = np.isfinite(f)
    img[fin] = FES_CMAP(np.clip(f[fin] / cap, 0, 1))
    img[fin & (f > cap)] = ABOVE
    ax.imshow(img, origin="lower", interpolation="nearest", aspect="auto", extent=ext)
    nb = int(B["nb"])
    lab = np.array(B["labels"]).T
    xs, ys = np.linspace(ext[0], ext[1], nb + 1), np.linspace(ext[2], ext[3], nb + 1)
    xc, yc = 0.5 * (xs[1:] + xs[:-1]), 0.5 * (ys[1:] + ys[:-1])
    for k in range(1, len(B["basins"]) + 1):
        ax.contour(xc, yc, (lab == k).astype(float), levels=[0.5], colors=[INK], linewidths=0.45, linestyles="--")
    # zoom on what this surface and the basins cover
    jj, ii = np.nonzero(fin | (lab > 0))
    x0, x1 = xs[max(ii.min() - 2, 0)], xs[min(ii.max() + 3, nb)]
    y0, y1 = ys[max(jj.min() - 2, 0)], ys[min(jj.max() + 3, nb)]
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    ax.set_xlabel(CV_LABEL.get(B["cv_x"], B["cv_x"]), fontsize=5.4, labelpad=1)
    ax.set_ylabel(CV_LABEL.get(B["cv_y"], B["cv_y"]), fontsize=5.4, labelpad=1)
    ax.tick_params(labelsize=4.8, length=1.6, pad=1)
    ax.set_title(f"{METHOD[method]} · {c['round']:,} rounds", fontsize=4.8, pad=2.5, loc="left")
    pts = {k + 1: (b["centre"][0] * sx, b["centre"][1] * sy) for k, b in enumerate(B["basins"])}
    return B, pts


def draw_inset(fig, x0, y0, spec: dict, B: dict, k: int | None):
    d = json.loads((INS / f"{spec['stem']}.json").read_text())
    img = plt.imread(INS / d["png"])
    h, w = img.shape[:2]
    sx, sy, sw, sh = SLOTS[spec["slot"]]
    cap_h = 0.2
    ax = place(fig, x0, y0, (sx, sy, sw, sh - cap_h), aspect=h / w)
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
        style = "<|-|>,head_length=3.2,head_width=1.7" if a.get("both") else "-|>,head_length=3.6,head_width=1.9"
        ax.add_patch(FancyArrowPatch(a["from"], a["to"], arrowstyle=style, connectionstyle=f"arc3,rad={a['rad']}",
                                     lw=1.0, color=ARROW, shrinkA=1, shrinkB=1, zorder=5))
        txt = ARROW_TEXT.get(a["label"], a["label"])
        if txt:
            mx, my = (a["from"][0] + a["to"][0]) / 2, (a["from"][1] + a["to"][1]) / 2
            ax.annotate(txt, (mx, my), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=4.3,
                        color=ARROW, style="italic", zorder=6)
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
        ax.annotate(text, (x, y), xytext=(0, 0) if big else (2.5, 2.5), textcoords="offset points",
                    ha="center" if big else "left", va="center" if big else "bottom",
                    fontsize=6.5 if big else 4.4, fontweight="bold" if big else "normal", color=INK, zorder=7,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.72))
    # caption above the image, the basin number in a circle as on the surface
    pop = "" if spec.get("nobadge") or k is None else f" · {pop_text(B, k)}"
    pos = ax.get_position()
    FW = fig.get_size_inches()[0]
    tx = pos.x0
    if not spec.get("nobadge") and k is not None:
        fig.text(pos.x0 + 0.045 / FW, pos.y1 + 0.006, str(k), fontsize=4.4, fontweight="bold", ha="center",
                 va="bottom", bbox=dict(boxstyle="circle,pad=0.18", fc="white", ec=INK, lw=0.5))
        tx = pos.x0 + 0.12 / FW
    import textwrap

    scales = sorted({a["scale"] for a in d["arrows"] if a.get("scale", 1.0) != 1.0})
    note = f" (arrows ×{scales[0]:g})" if scales else ""
    text = "\n".join(textwrap.wrap(f"{spec['caption']}{pop}{note}", 33))
    fig.text(tx, pos.y1 + 0.004, text, fontsize=4.9, ha="left", va="bottom", linespacing=1.15)
    return ax


def leader(fig, fes_ax, point, ax):
    """Thin line from a point of the surface to the nearest edge midpoint of an inset."""
    p = fig.transFigure.inverted().transform(fes_ax.transData.transform(point))
    b = ax.get_position()
    cands = [(b.x0, (b.y0 + b.y1) / 2), (b.x1, (b.y0 + b.y1) / 2), ((b.x0 + b.x1) / 2, b.y0), ((b.x0 + b.x1) / 2, b.y1)]
    q = min(cands, key=lambda c: (c[0] - p[0]) ** 2 + (c[1] - p[1]) ** 2)
    fig.add_artist(Line2D([p[0], q[0]], [p[1], q[1]], transform=fig.transFigure, lw=0.5, color=INK, alpha=0.75,
                          zorder=3))


def panel(fig, x0: float, y0: float, t: str) -> dict:
    P = PANELS[t]
    fig.text((x0 + 0.08) / fig.get_size_inches()[0], (y0 + PANEL_H - 0.02) / fig.get_size_inches()[1], P["title"],
             fontsize=7.2, fontweight="bold", ha="left", va="top")
    fx, fy, fw, fh = FES_BOX
    fes_ax = place(fig, x0, y0, (fx, fy, fw, fh))
    cap = P.get("cap", CAP)
    B, pts = draw_fes(fes_ax, t, P["method"], cap)
    cax = place(fig, x0, y0, (fx + fw + 0.04, fy, 0.045, fh * 0.6))
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=FES_CMAP, norm=plt.Normalize(0, cap)), cax=cax)
    cb.ax.tick_params(labelsize=4.2, length=1.2, pad=0.8)
    cb.outline.set_linewidth(0.35)
    cb.set_ticks([0, cap / 2, cap])
    cax.set_title(r"$F/k_BT$", fontsize=4.3, pad=1.5)
    info = {"method": P["method"], "insets": []}
    lims = fes_ax.get_xlim(), fes_ax.get_ylim()
    for spec in P["insets"]:
        at = spec["at"]
        if at[0] == "basin":
            k, pt = at[1], pts[at[1]]
        else:
            note = json.loads((INS / f"{spec['stem']}.json").read_text())["notes"]
            k, pt = None, (note[at[1]], note[at[2]])
        pt = (min(max(pt[0], lims[0][0]), lims[0][1]), min(max(pt[1], lims[1][0]), lims[1][1]))
        ax = draw_inset(fig, x0, y0, spec, B, k)
        leader(fig, fes_ax, pt, ax)
        info["insets"].append({"stem": spec["stem"], "basin": k})
    iid = B["cells"].get("iid")
    for k, p in pts.items():
        fes_ax.plot(*p, marker="o", ms=6.5, mfc="white", mec=INK, mew=0.6, zorder=8)
        fes_ax.text(*p, str(k), fontsize=4.6, ha="center", va="center", zorder=9, fontweight="bold")
        if k > 1 and iid and iid["n_basin"][k - 1] >= 3 and iid["pop"][0] > 0 and iid["pop"][k - 1] > 0:
            dF = -math.log(iid["pop"][k - 1] / iid["pop"][0])
            xl, yl = fes_ax.get_xlim(), fes_ax.get_ylim()
            right = (p[0] - xl[0]) / (xl[1] - xl[0]) < 0.62
            fes_ax.annotate(rf"$\Delta F={dF:.1f}$", p, xytext=(6 if right else -6, -7), textcoords="offset points",
                            fontsize=4.4, ha="left" if right else "right", va="center", zorder=9,
                            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8))
        info.setdefault("dF_iid", {})
    for spec in P["insets"]:
        if spec["at"][0] == "note":
            note = json.loads((INS / f"{spec['stem']}.json").read_text())["notes"]
            pt = (note[spec["at"][1]], note[spec["at"][2]])
            pt = (min(max(pt[0], lims[0][0]), lims[0][1]), min(max(pt[1], lims[1][0]), lims[1][1]))
            fes_ax.plot(*pt, marker="D", ms=3.2, mfc=ARROW, mec="white", mew=0.4, zorder=8, clip_on=False)
    return info


def page(targets: list[str], out: Path, name: str) -> dict:
    rows = math.ceil(len(targets) / 2)
    FW, FH = 2 * PANEL_W + 0.15, rows * PANEL_H + 0.05
    fig = plt.figure(figsize=(FW, FH))
    info = {}
    for i, t in enumerate(targets):
        r, c = divmod(i, 2)
        info[t] = panel(fig, c * (PANEL_W + 0.15), FH - (r + 1) * PANEL_H - 0.02, t)
    fig.savefig(out / name, dpi=300)
    plt.close(fig)
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--preview", action="store_true")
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
    info = {"boltz": page(["chignolin", "mek1", "kinase", "cryptic"], a.out, "fig_targets_boltz.pdf"),
            "p38": page(["1a9u", "p38_gg5", "p38_sb2_gg5", "p38_apo"], a.out, "fig_targets_p38.pdf")}
    (a.out / "targets_numbers.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
