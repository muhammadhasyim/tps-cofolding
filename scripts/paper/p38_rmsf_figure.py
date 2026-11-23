#!/usr/bin/env python
"""Appendix figure (17 Nov 2026): per-residue C-alpha motion between the lipid-closed (1A9U) and lipid-open (3HVC) crystals of
p38alpha against the model's C-alpha RMSF with 4-FPP alone and with SB203580 plus 4-FPP, after C-lobe core superposition.
This is the panel C of the first two-pocket draft (``p38_two_pocket.py``), now a figure of its own.

Drawn for the one-column Supplementary Information (22 Nov 2026): the canvas is the 6.5 in text width, so the sizes
below are the printed sizes. The user on the SI figures: "follow the conventions of the main text where the idea is to
make labels as legible as possible and lines are not super thin". The two inputs stay one above the other, now across
the whole text width: they share the residue axis, a residue is compared by eye down the page, and the profile of 350
residues needs the width (side by side, each panel would be as narrow as in the former one-column version, 3.25 in).
Tick labels print at 9.6 pt, axis labels at 10.5 pt, labels in the panels at 10 pt, the two profiles at 1.3-1.4 pt.

    PYTHONPATH=src:. nice pixi run python -m scripts.paper.p38_rmsf_figure [--out <paper>/figures]

Builds go to outputs/analysis/si_onecolumn_20261122/fig_cell_p38_rmsf; ``--out`` copies the PDF.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from scripts.paper import case_figure_draw as C
from scripts.paper import cell_figures as F
from scripts.progress_report import experiment_figure as E

BUILD = C.REPO / "outputs/analysis/si_onecolumn_20261122/fig_cell_p38_rmsf"
FIG_W = 6.5  # in, the text width of the Supplementary Information
LEFT, RIGHT, BOTTOM, TOP, GAP, PANEL_H = 0.80, 0.08, 0.50, 0.08, 0.20, 1.34
H = BOTTOM + 2 * PANEL_H + GAP + TOP
#: printed sizes (pt)
FS = {"tick": 9.6, "label": 10.5, "note": 10.0, "letter": 11.0}
LW = {"crystal": 1.4, "rmsf": 1.3, "leader": 0.9, "axis": 0.8}
MS = 3.8


def figure(out: Path | None = None) -> Path:
    import matplotlib.pyplot as plt

    BLUE, INK = F.BLUE, F.INK
    fig = F.begin(H, FIG_W)
    plt.rcParams.update({"axes.linewidth": LW["axis"], "xtick.major.width": LW["axis"], "ytick.major.width": LW["axis"],
                         "xtick.major.size": 3.2, "ytick.major.size": 3.2})
    ps = {c: E.profile(c, None, rmsf_target=c) for c in ("p38_gg5", "p38_sb2_gg5")}
    lip = [(a + 3, b + 3) for a, b in E.TARGETS["p38_gg5"]["measure"]]
    ymax = max(float(np.nanmax(q["crystal"])) for q in ps.values())
    step_lbl = 1.25 * FS["note"]
    for k, (c, lab_) in enumerate((("p38_gg5", "model RMSF, 4-FPP alone"), ("p38_sb2_gg5", "model RMSF, SB203580 + 4-FPP"))):
        y0 = BOTTOM + (1 - k) * (PANEL_H + GAP)  # A on top, B below
        ax = fig.add_axes([LEFT / FIG_W, y0 / H, (FIG_W - LEFT - RIGHT) / FIG_W, PANEL_H / H])
        for sp in ax.spines.values():
            sp.set_linewidth(LW["axis"])
        ax.tick_params(width=LW["axis"], length=3.2)
        p = ps[c]
        rn, xt, rm = p["resn"], p["crystal"], p["rmsf"]
        for band_a, band_b in lip:
            ax.axvspan(band_a, band_b, color="#e9ece6", lw=0, zorder=0)
        ax.plot(rn, xt, color=INK, lw=LW["crystal"], zorder=3)
        ax.plot(rn, rm, color=BLUE, lw=LW["rmsf"], zorder=4)
        ax.set_xlim(rn.min(), rn.max())
        ax.set_ylim(0, ymax * 1.14)
        ax.set_yticks([0, 2, 4, 6])
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(labelsize=FS["tick"], pad=2.0, labelbottom=(k == 1))
        ax.set_ylabel("Cα displacement\nor RMSF (Å)", fontsize=FS["label"], labelpad=3.0)
        if k == 1:
            ax.set_xlabel("residue (UniProt p38α numbering)", fontsize=FS["label"], labelpad=3.0)
        for i_lbl, (txt_lbl, col_lbl) in enumerate((("crystals", INK), (lab_, BLUE))):
            ax.annotate(txt_lbl, (0.995, 0.99), xycoords="axes fraction", xytext=(0, -i_lbl * step_lbl), textcoords="offset points",
                        ha="right", va="top", fontsize=FS["note"], color=col_lbl)
        i170 = int(np.flatnonzero(rn == 170)[0])
        ax.plot(170, rm[i170], "o", ms=MS, mew=0, color=BLUE, zorder=5)
        if k == 0:
            ax.text(246, 4.05, "lipid pocket", fontsize=FS["note"], ha="center", va="center", color="#4f554d")
            ax.plot([169.2, 160.0], [float(rm[i170]) + 0.22, 3.55], color=BLUE, lw=LW["leader"], zorder=2)
            ax.text(158, 3.60, "Gly170", fontsize=FS["note"], ha="center", va="bottom", color=BLUE)
        else:
            ax.plot([169.4, 162.0], [float(rm[i170]) + 0.22, 2.75], color=BLUE, lw=LW["leader"], zorder=2)
            ax.text(160, 2.80, "Gly170", fontsize=FS["note"], ha="center", va="bottom", color=BLUE)
            i197, i198 = int(np.flatnonzero(rn == 197)[0]), int(np.flatnonzero(rn == 198)[0])
            ax.plot([197, 198], [rm[i197], rm[i198]], "o", ms=MS, mew=0, color=BLUE, zorder=5)
            ax.plot([199.0, 207.0], [float(rm[i198]) + 0.16, 2.95], color=BLUE, lw=LW["leader"], zorder=2)
            ax.text(207.5, 2.98, "Trp197/Met198", fontsize=FS["note"], ha="left", va="bottom", color=BLUE)
        fig.text(0.03 / FIG_W, (y0 + PANEL_H + 0.02) / H, "AB"[k], fontproperties=C.bold(FS["letter"]), ha="left", va="top")
    fig.align_ylabels(fig.axes)
    BUILD.mkdir(parents=True, exist_ok=True)
    path = BUILD / "fig_cell_p38_rmsf.pdf"
    fig.savefig(path, dpi=300)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / path.name, dpi=300)
    plt.close(fig)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    print(figure(ap.parse_args().out))
