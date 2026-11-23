"""Supplementary figure: the dragged structures against the model's own structures along three strings.

    source /scratch/mh7373/texlive/env.sh
    PYTHONPATH=src:. .pixi/envs/default/bin/python -m scripts.paper.string_drag.si_figure [--out <paper>/figures]
Reads <system>/amber/discrepancy.json (scripts.paper.string_drag.discrepancy) for chignolin, MAP2K1-FZC and EF-Tu with
GDP and writes fig_drag_structures.pdf: per system, the RMSD of the moving part (dragged against model, and the
model's own spread) and the progress along the model's own change, against the position along the string.

Drawn for the one-column Supplementary Information (22 Nov 2026): the canvas is the 6.5 in text width, so the sizes
below are the printed sizes. The user on the SI figures: "follow the conventions of the main text where the idea is to
make labels as legible as possible and lines are not super thin". Tick labels print at 9.6 pt, axis labels, titles and
keys at 10-10.5 pt, data lines at 1.4 pt with markers of 3.5 pt. The three columns share one axis label under the
figure, and the keys read "minimized to model" and "model to model" (they were "... against model", too long for a
column at this size). Builds go to outputs/analysis/si_onecolumn_20261122/fig_drag_structures; ``--out`` copies the
PDF.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.paper import case_figure_draw as C

OUT = C.REPO / "outputs/analysis/string_drag_20261113"
BUILD = C.REPO / "outputs/analysis/si_onecolumn_20261122/fig_drag_structures"
# The third panel was ligand-free p38alpha (the Tyr35 gate) until 22 Nov 2026; the paper no longer has that
# string, and the GDP drag is the one whose 6.8 A distance from the model the main text quotes.
SYSTEMS = [("chignolin", "Chignolin"), ("mek1", "MAP2K1–FZC"), ("eftu_gdp_couple", "EF-Tu with GDP")]
RED, PURPLE, BLUE = "#b3541e", "#6b46c1", "#1f4e79"
#: printed sizes (pt) and the canvas (in)
FS = {"tick": 9.6, "label": 10.5, "legend": 10.0}
LW = {"data": 1.4, "second": 1.3, "guide": 0.9, "axis": 0.8}
MS = 3.5
W, H = 6.5, 4.05
LEFT, RIGHT, TOP, BOTTOM, WGAP, HGAP = 0.92, 0.10, 0.68, 0.56, 0.42, 0.22


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    C.style(plt)
    plt.rcParams.update({"axes.linewidth": LW["axis"], "xtick.major.width": LW["axis"], "ytick.major.width": LW["axis"],
                         "xtick.major.size": 3.2, "ytick.major.size": 3.2})
    fig = plt.figure(figsize=(W, H))
    pw = (W - LEFT - RIGHT - 2 * WGAP) / 3
    ph = (H - TOP - BOTTOM - HGAP) / 2
    axes = np.empty((2, 3), dtype=object)
    for j in range(3):
        for i in range(2):
            axes[i, j] = fig.add_axes([(LEFT + j * (pw + WGAP)) / W, (BOTTOM + (1 - i) * (ph + HGAP)) / H, pw / W, ph / H])
    for j, (name, title) in enumerate(SYSTEMS):
        d = json.loads((OUT / name / "amber" / "discrepancy.json").read_text())
        arr = lambda k: np.array([np.nan if v is None else v for v in d[k]], dtype=float)  # noqa: E731
        x = np.arange(d["n_points"]) / (d["n_points"] - 1)
        top, bot = axes[0, j], axes[1, j]
        top.plot(x, arr("cross_moving"), color=RED, lw=LW["data"], marker="o", ms=MS, mew=0, label="minimized to model")
        top.plot(x, arr("model_moving"), color=PURPLE, lw=LW["second"], marker="o", ms=MS, mew=0, label="model to model")
        top.set_ylim(0, 1.6 * np.nanmax(arr("cross_moving")))  # room for the key above the data
        bot.plot(x, arr("q_model"), color=PURPLE, lw=LW["second"], marker="o", ms=MS, mew=0, label="model")
        bot.plot(x, arr("q_drag"), color=BLUE, lw=LW["data"] + 0.2, label="minimized")
        bot.axhline(0.0, color="0.72", lw=LW["guide"], zorder=0)
        bot.axhline(1.0, color="0.72", lw=LW["guide"], zorder=0)
        bot.set_ylim(-0.2, 1.25)
        bot.set_yticks([0.0, 0.5, 1.0])
        mp = d["moving_part"]
        top.set_title(f"{title}\n{mp['atoms']} atoms, {mp['rms_shift_of_moving_part_A']:.1f} Å", fontsize=FS["label"], pad=17,
                      linespacing=1.15)
        for ax in (top, bot):
            ax.set_xlim(-0.04, 1.04)
            ax.set_xticks([0.0, 0.5, 1.0])
            ax.set_xticklabels(["0", "0.5", "1"])
            ax.tick_params(labelsize=FS["tick"], pad=2.0, labelbottom=ax is bot)
            ax.yaxis.set_major_locator(plt.MaxNLocator(4, integer=ax is top)) if ax is top else None
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for k, i in d["marks"].items():
                ax.axvline(i / (d["n_points"] - 1), color="0.80", lw=LW["guide"], zorder=0)
        for k, i in d["marks"].items():
            top.text(i / (d["n_points"] - 1), 1.01, k, transform=top.get_xaxis_transform(), ha="center", va="bottom",
                     fontsize=FS["tick"], color="0.25")
    axes[0, 0].set_ylabel("RMSD of the\nmoving part (Å)", fontsize=FS["label"], labelpad=3.0)
    axes[1, 0].set_ylabel("progress along\nthe model's change", fontsize=FS["label"], labelpad=3.0)
    fig.align_ylabels(list(axes[:, 0]))
    fig.text((LEFT + 1.5 * pw + WGAP) / W, 0.06 / H, "position along the string (fraction)", ha="center", va="bottom",
             fontsize=FS["label"])
    # the keys sit in the EF-Tu column, whose upper left is empty in both rows, on white over the guide lines
    kw = dict(fontsize=FS["legend"], frameon=True, facecolor="white", edgecolor="none", framealpha=1.0, borderpad=0.15,
              handlelength=1.4, handletextpad=0.5, borderaxespad=0.1, labelspacing=0.25)
    axes[0, 2].legend(loc="upper left", **kw)
    axes[1, 2].legend(loc="upper left", bbox_to_anchor=(0.0, 0.80), **kw)
    BUILD.mkdir(parents=True, exist_ok=True)
    dest = BUILD / "fig_drag_structures.pdf"
    fig.savefig(dest, dpi=300)
    fig.savefig(dest.with_suffix(".png"), dpi=200)
    if a.out is not None:
        fig.savefig(a.out / dest.name, dpi=300)
    print("wrote", dest)


if __name__ == "__main__":
    main()
