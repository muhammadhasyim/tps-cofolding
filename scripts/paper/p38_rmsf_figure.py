#!/usr/bin/env python
"""Appendix figure (17 Nov 2026): per-residue C-alpha motion between the lipid-closed (1A9U) and lipid-open (3HVC) crystals of
p38alpha against the model's C-alpha RMSF with 4-FPP alone and with SB203580 plus 4-FPP, after C-lobe core superposition.
This is the panel C of the first two-pocket draft (``p38_two_pocket.py``), now a figure of its own.

Drawn one column wide with the two inputs stacked (22 Nov 2026; the user: "if you can fit things as single-column
stacked figures then you do so, like Figure S2 DEFINITELY"). Each panel keeps the width it had side by side, so the
text prints at the same size; the figure is included at \\columnwidth.

    PYTHONPATH=src:. nice pixi run python -m scripts.paper.p38_rmsf_figure --out <paper>/figures
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from scripts.paper import case_figure_draw as C
from scripts.paper import cell_figures as F
from scripts.progress_report import experiment_figure as E

COL_W = 3.25  # in, one column of the two-column page (text width 6.75 in, column gap 0.25 in)
LEFT, RIGHT, BOTTOM, TOP, GAP, PANEL_H = 0.60, 0.05, 0.42, 0.07, 0.16, 1.14
H = BOTTOM + 2 * PANEL_H + GAP + TOP


def figure(out: Path | None = None) -> Path:
    BLUE, INK = F.BLUE, F.INK
    fig = F.begin(H, COL_W)
    ps = {c: E.profile(c, None, rmsf_target=c) for c in ("p38_gg5", "p38_sb2_gg5")}
    lip = [(a + 3, b + 3) for a, b in E.TARGETS["p38_gg5"]["measure"]]
    ymax = max(float(np.nanmax(q["crystal"])) for q in ps.values())
    step_lbl = 1.25 * F.FS["legend"]
    for k, (c, lab_) in enumerate((("p38_gg5", "model RMSF, 4-FPP alone"), ("p38_sb2_gg5", "model RMSF, SB203580 + 4-FPP"))):
        y0 = BOTTOM + (1 - k) * (PANEL_H + GAP)  # A on top, B below
        ax = fig.add_axes([LEFT / COL_W, y0 / H, (COL_W - LEFT - RIGHT) / COL_W, PANEL_H / H])
        p = ps[c]
        rn, xt, rm = p["resn"], p["crystal"], p["rmsf"]
        for band_a, band_b in lip:
            ax.axvspan(band_a, band_b, color="#eef0ec", lw=0, zorder=0)
        ax.plot(rn, xt, color=INK, lw=0.9, zorder=3)
        ax.plot(rn, rm, color=BLUE, lw=0.8, zorder=4)
        ax.set_xlim(rn.min(), rn.max())
        ax.set_ylim(0, ymax * 1.14)
        ax.set_yticks([0, 1, 2, 3, 4, 5, 6])
        F.tidy(ax, "residue (UniProt p38α numbering)" if k == 1 else "", "Cα displacement\nor RMSF (Å)")
        if k == 0:
            ax.tick_params(labelbottom=False)
        for i_lbl, (txt_lbl, col_lbl) in enumerate((("crystals", INK), (lab_, BLUE))):
            ax.annotate(txt_lbl, (0.99, 0.97), xycoords="axes fraction", xytext=(0, -i_lbl * step_lbl), textcoords="offset points",
                        ha="right", va="top", fontsize=F.FS["legend"], color=col_lbl)
        i170 = int(np.flatnonzero(rn == 170)[0])
        ax.plot(170, rm[i170], "o", ms=2.0, color=BLUE, zorder=5)
        if k == 0:
            ax.text(246, 3.85, "lipid pocket", fontsize=F.FS["legend"], ha="center", va="center", color="#5a6058")
            ax.plot([170.0, 150.0], [float(rm[i170]) + 0.12, 3.08], color=BLUE, lw=0.5, zorder=2)
            ax.text(148, 3.15, "Gly170", fontsize=F.FS["legend"], ha="center", va="bottom", color=BLUE)
        else:
            ax.plot([170.4, 175.5], [float(rm[i170]) + 0.12, 2.78], color=BLUE, lw=0.5, zorder=2)
            ax.text(175.5, 2.85, "Gly170", fontsize=F.FS["legend"], ha="center", va="bottom", color=BLUE)
            i197, i198 = int(np.flatnonzero(rn == 197)[0]), int(np.flatnonzero(rn == 198)[0])
            ax.plot([197, 198], [rm[i197], rm[i198]], "o", ms=2.0, color=BLUE, zorder=5)
            ax.plot([198.8, 211.0], [float(rm[i198]) + 0.10, 3.28], color=BLUE, lw=0.5, zorder=2)
            ax.text(212, 3.32, "Trp197/Met198", fontsize=F.FS["legend"], ha="left", va="bottom", color=BLUE)
        fig.text(0.02 / COL_W, (y0 + PANEL_H) / H, "AB"[k], fontproperties=C.bold(C.FS["title"]), ha="left", va="top")
    return F.save(fig, "p38_rmsf", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    print(figure(ap.parse_args().out))
