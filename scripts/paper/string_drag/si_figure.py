"""Supplementary figure: the dragged structures against the model's own structures along three strings.

    source /scratch/mh7373/texlive/env.sh
    PYTHONPATH=src:. .pixi/envs/default/bin/python -m scripts.paper.string_drag.si_figure [--out <paper>/figures]
Reads <system>/amber/discrepancy.json (scripts.paper.string_drag.discrepancy) for chignolin, MAP2K1-FZC and EF-Tu with
GDP and writes fig_drag_structures.pdf: per system, the RMSD of the moving part (dragged against model, and the
model's own spread) and the progress along the model's own change, against the position along the string.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.paper import case_figure_draw as C

OUT = C.REPO / "outputs/analysis/string_drag_20261113"
# The third panel was ligand-free p38alpha (the Tyr35 gate) until 22 Nov 2026; the paper no longer has that
# string, and the GDP drag is the one whose 6.8 A distance from the model the main text quotes.
SYSTEMS = [("chignolin", "Chignolin"), ("mek1", "MAP2K1–FZC"), ("eftu_gdp_couple", "EF-Tu with GDP")]
RED, PURPLE, BLUE = "#b3541e", "#6b46c1", "#1f4e79"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    C.style(plt)
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.2), sharex="col")
    for j, (name, title) in enumerate(SYSTEMS):
        d = json.loads((OUT / name / "amber" / "discrepancy.json").read_text())
        arr = lambda k: np.array([np.nan if v is None else v for v in d[k]], dtype=float)  # noqa: E731
        x = np.arange(d["n_points"]) / (d["n_points"] - 1)
        top, bot = axes[0, j], axes[1, j]
        top.plot(x, arr("cross_moving"), color=RED, lw=1.0, marker="o", ms=1.6, label="minimized against model")
        top.plot(x, arr("model_moving"), color=PURPLE, lw=0.8, marker="o", ms=1.6, label="model against model")
        top.set_ylim(0, 1.3 * np.nanmax(arr("cross_moving")))
        bot.plot(x, arr("q_model"), color=PURPLE, lw=0.8, marker="o", ms=1.6, label="model")
        bot.plot(x, arr("q_drag"), color=BLUE, lw=1.0, label="minimized")
        bot.axhline(0.0, color="0.75", lw=0.5, zorder=0)
        bot.axhline(1.0, color="0.75", lw=0.5, zorder=0)
        bot.set_ylim(-0.2, 1.25)
        bot.set_xlabel("position along the string (fraction)", fontsize=C.FS["label"], labelpad=1.5)
        mp = d["moving_part"]
        top.set_title(f"{title}\n{mp['atoms']} atoms, {mp['rms_shift_of_moving_part_A']:.1f} Å", fontsize=C.FS["label"], pad=9)
        for ax in (top, bot):
            ax.tick_params(labelsize=C.FS["tick"], pad=1.5)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for k, i in d["marks"].items():
                ax.axvline(i / (d["n_points"] - 1), color="0.85", lw=0.5, zorder=0)
        for k, i in d["marks"].items():
            top.text(i / (d["n_points"] - 1), 1.0, k, transform=top.get_xaxis_transform(), ha="center", va="bottom", fontsize=C.FS["tick"], color="0.3")
    axes[0, 0].set_ylabel("RMSD of the\nmoving part (Å)", fontsize=C.FS["label"], labelpad=1.5)
    axes[1, 0].set_ylabel("progress along\nthe model's change", fontsize=C.FS["label"], labelpad=1.5)
    # the legends sit in the MAP2K1 column, whose upper left is empty in both rows
    axes[0, 1].legend(fontsize=C.FS["legend"], frameon=False, loc="upper left", handlelength=1.6, borderaxespad=0.2)
    axes[1, 1].legend(fontsize=C.FS["legend"], frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.84), handlelength=1.6, borderaxespad=0.2)
    fig.subplots_adjust(left=0.105, right=0.99, top=0.84, bottom=0.135, wspace=0.26, hspace=0.16)
    dest = OUT / "fig_drag_structures.pdf"
    fig.savefig(dest, dpi=300)
    fig.savefig(dest.with_suffix(".png"), dpi=200)
    if a.out is not None:
        fig.savefig(a.out / dest.name, dpi=300)
    print("wrote", dest)


if __name__ == "__main__":
    main()
