#!/usr/bin/env python3
"""Reveal sequences of the paper's own figures, one PNG per click, drawn by the paper's own plotting code.

    <worktree default env python> tools/make_paper_reveals.py

The figure functions of scripts/progress_report/paper_figures.py (fig_boltz_fes / fig_confornet_fes grids and
fig_basins) are run on the progress page's current data; each returned matplotlib figure is then saved several
times with the not-yet-revealed axes hidden. Every image of a sequence has the same canvas, so a slide stacks
them (\\Pimg<k>{...}) and the figure builds up in place. Output: figures/paper/reveal/<name>_kNN.png (alpha
background, so it sits on the page colour).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
WT = Path("/scratch/mh7373/tps-cofolding/.claude/worktrees/score-tempering-v2")
BUILD = Path("/scratch/mh7373/tps-cofolding/logs/local/slurm_monitor/progress_build")
sys.path[:0] = [str(WT), str(WT / "src")]
from scripts.progress_report import paper_figures as pf  # noqa: E402

OUT = HERE / "figures/paper/reveal"
DPI = 260
CAPTURED: list[Figure] = []
REAL_SAVEFIG = Figure.savefig


def capture(self, fname, *a, **k):  # replaces Figure.savefig inside the paper functions: keep the figure, write nothing
    CAPTURED.append(self)


def white_to_alpha(path: Path) -> None:
    a = np.asarray(Image.open(path).convert("RGB")).astype(float) / 255.0
    alpha = 1.0 - a.min(axis=2)
    safe = np.where(alpha > 1e-3, alpha, 1.0)[..., None]
    rgb = np.where(alpha[..., None] > 1e-3, (a - (1.0 - safe)) / safe, 0.0)
    Image.fromarray((np.dstack([np.clip(rgb, 0, 1), alpha]) * 255).round().astype(np.uint8), "RGBA").save(path)


def save_states(fig: Figure, name: str, states: list[set], all_axes: list, box=None) -> None:
    """states[k]: set of axes visible at click k (others hidden). box: common crop in figure fractions (x0,y0,x1,y1)."""
    OUT.mkdir(parents=True, exist_ok=True)
    for k, vis in enumerate(states):
        for ax in all_axes:
            ax.set_visible(ax in vis)
        path = OUT / f"{name}_k{k:02d}.png"
        REAL_SAVEFIG(fig, path, dpi=DPI, facecolor="white", bbox_inches=None)
        im = Image.open(path).convert("RGB")
        if box is not None:
            w, h = im.size
            x0, y0, x1, y1 = (max(0.0, box[0]), max(0.0, box[1]), min(1.0, box[2]), min(1.0, box[3]))
            im = im.crop((int(x0 * w), int((1 - y1) * h), int(x1 * w), int((1 - y0) * h)))
        im.save(path)
        white_to_alpha(path)
    print(f"{name}: {len(states)} states", flush=True)


def main() -> None:
    d = json.loads((BUILD / "data.json").read_text())
    d["basins"] = json.loads((WT / "outputs/analysis/basin_structures/basins.json").read_text())
    img = WT / "outputs/analysis/basin_structures/images"
    Figure.savefig, orig = capture, Figure.savefig
    try:
        # FES grids: one method column per click (header and colour bar stay)
        for name, targets in (("boltz_fes", pf.BOLTZ), ("confornet_fes", pf.OF3P)):
            CAPTURED.clear()
            pf.fes_grid(d, targets, Path("/tmp"), name + ".pdf", 6.75)
            fig = CAPTURED[-1]
            axs = [a for a in fig.axes if a.get_label() != "<colorbar>" and len(a.images) + len(a.texts) > 0 and a.get_subplotspec() is not None]
            cols = {}
            for a in axs:
                cols.setdefault(a.get_subplotspec().colspan.start, []).append(a)
            order = sorted(cols)
            others = [a for a in fig.axes if a not in axs]
            states = [set(others)]
            vis = set(others)
            for c in order:
                vis = vis | set(cols[c])
                states.append(set(vis))
            from matplotlib.backends.backend_agg import FigureCanvasAgg

            canvas = FigureCanvasAgg(fig)
            canvas.draw()
            rend = canvas.get_renderer()
            for a in fig.axes:
                a.set_visible(True)
            bb = [a.get_tightbbox(rend).transformed(fig.transFigure.inverted()) for a in fig.axes]
            box = (min(b.x0 for b in bb) - 0.01, min(b.y0 for b in bb) - 0.01, max(b.x1 for b in bb) + 0.01, max(b.y1 for b in bb) + 0.01)
            save_states(fig, name, states, fig.axes, box=box)
        # run status: one image
        CAPTURED.clear()
        pf.fig_status(d, Path("/tmp"))
        save_states(CAPTURED[-1], "status", [set(CAPTURED[-1].axes)], CAPTURED[-1].axes)
        # basin rows: map, then the structures one at a time
        CAPTURED.clear()
        pf.fig_basins(d, img, Path("/tmp"))
        fig = CAPTURED[-1]
        grid = {}
        for a in fig.axes:
            ss = a.get_subplotspec()
            grid[(ss.rowspan.start, ss.colspan.start)] = a
        pick = [t for t in pf.BASIN_ROWS if t in d["basins"]["targets"]]
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        canvas = FigureCanvasAgg(fig)
        canvas.draw()
        rend = canvas.get_renderer()
        for r, t in enumerate(pick):
            row = [grid[(r, c)] for c in range(max(c for rr, c in grid if rr == r) + 1)]
            nb = len(d["basins"]["targets"][t]["basins"])
            row = [a for i, a in enumerate(row) if i == 0 or i <= nb]
            for a in row:
                a.set_visible(True)
            bb = [a.get_tightbbox(rend).transformed(fig.transFigure.inverted()) for a in row]
            box = (min(b.x0 for b in bb) - 0.01, min(b.y0 for b in bb) - 0.01, max(b.x1 for b in bb) + 0.01, max(b.y1 for b in bb) + 0.01)
            states = [{row[0]}] + [set(row[: k + 1]) for k in range(1, len(row))]
            save_states(fig, f"basins_{t}", states, fig.axes, box=box)
    finally:
        Figure.savefig = orig


if __name__ == "__main__":
    main()
