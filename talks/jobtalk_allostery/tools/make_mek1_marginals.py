#!/usr/bin/env python3
"""MAP2K1 + FZC: the free energy along each of the two plot CVs, what every method produces (talk slide 50).

    <worktree default env python> tools/make_mek1_marginals.py   ->   figures/paper/mek1_marginals/marg_kNN.png

F(x) = -kT ln sum_y exp(-F(x, y)) of each method's full-extent reweighted surface (the surfaces behind the paper's
full-range figure, fes_full.json), shifted so each curve's minimum is 0. A curve ends where the method has no
samples. One PNG per click: the methods are added one at a time, i.i.d. first, on a fixed canvas.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
WT = Path("/scratch/mh7373/tps-cofolding/.claude/worktrees/score-tempering-v2")
BUILD = Path("/scratch/mh7373/tps-cofolding/logs/local/slurm_monitor/progress_build")
sys.path[:0] = [str(WT), str(WT / "src")]
from scripts.progress_report import paper_figures as pf  # noqa: E402

OUT = HERE / "figures/paper/mek1_marginals"
YMAX = 24.0
plt.rcParams.update({"font.size": 10, "font.family": "serif", "axes.linewidth": 0.7, "pdf.fonttype": 42})


def marginals(f: np.ndarray):
    """f[y, x] -> F along x, F along y (kT), nan where a column or row holds no finite bin."""
    w = np.where(np.isfinite(f), np.exp(-np.where(np.isfinite(f), f, 0.0)), 0.0)
    px, py = w.sum(axis=0), w.sum(axis=1)
    out = []
    for p in (px, py):
        with np.errstate(divide="ignore"):
            g = -np.log(p)
        g[~np.isfinite(g)] = np.nan
        out.append(g - np.nanmin(g))
    return out


def main() -> None:
    d = json.loads((BUILD / "data.json").read_text())
    full = json.loads((BUILD / "fes_full.json").read_text())["fes"]["mek1"]
    V = full["views"]["af3"]
    cells = full["cells"]["af3"]
    tight = d["fes"]["mek1"]["cells"]["af3"]
    nb = int(d["fes"]["mek1"].get("nb", 88))
    ex = np.linspace(V["x"][0], V["x"][1], nb)
    ey = 10.0 * np.linspace(V["y"][0], V["y"][1], nb)  # the dump stores the pocket distance in nm; the paper shows Å
    curves = {}
    for m in pf.METHODS:
        r = cells.get(m)
        if r:
            curves[m] = marginals(pf.decode16(r["f"], nb, 0.05))
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("marg_k*.png"):
        old.unlink()
    labels = {"x": ("ligand RMSD to the crystal pose (Å)", ex), "y": ("ligand–pocket distance (Å)", ey)}
    for step in range(len(pf.METHODS) + 1):
        fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9))
        for ax, (k, (lab, grid)) in zip(axes, labels.items()):
            ax.set_xlim(grid[0], grid[-1]); ax.set_ylim(0, YMAX)
            ax.set_xlabel(lab); ax.set_ylabel(r"$F/k_{\mathrm{B}}T$")
            ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
            ax.grid(axis="y", lw=0.4, alpha=0.4)
            for m in pf.METHODS[:step]:
                if m not in curves:
                    continue
                g = curves[m][0 if k == "x" else 1]
                ax.plot(grid, g, color=pf.MCOL[m], lw=2.0 if m in ("iid", "composite_explore") else 1.6, label=pf.MNAME[m], solid_capstyle="round")
        axes[0].set_title("(a) a clean double well", loc="left", fontsize=10.5, fontweight="bold")
        axes[1].set_title("(b) a less clean double well", loc="left", fontsize=10.5, fontweight="bold")
        if step:
            h, l = axes[1].get_legend_handles_labels()
            axes[1].legend(h, l, frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0.0, 0.98))
        fig.tight_layout(pad=0.5)
        path = OUT / f"marg_k{step:02d}.png"
        fig.savefig(path, dpi=220, facecolor="white")
        plt.close(fig)
        a = np.asarray(Image.open(path).convert("RGB")).astype(float) / 255.0
        alpha = 1.0 - a.min(axis=2)
        safe = np.where(alpha > 1e-3, alpha, 1.0)[..., None]
        rgb = np.where(alpha[..., None] > 1e-3, (a - (1.0 - safe)) / safe, 0.0)
        Image.fromarray((np.dstack([np.clip(rgb, 0, 1), alpha]) * 255).round().astype(np.uint8), "RGBA").save(path)
    print("rounds:", {m: tight.get(m, {}).get("round") for m in pf.METHODS}, flush=True)
    print("x extent", V["x"], "y extent", V["y"], "methods", list(curves))


if __name__ == "__main__":
    main()
