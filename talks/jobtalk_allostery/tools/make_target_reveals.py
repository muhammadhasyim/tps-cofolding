#!/usr/bin/env python3
"""Click-by-click versions of the paper's target figures (fig_targets_*), from the paper's own code.

    <worktree default env python> tools/make_target_reveals.py [target ...]

scripts/progress_report/paper_target_panels.py draws one row per target: the free-energy surface in the middle, the
structures of its basins as insets joined to it by leader lines, each with a numbered badge and a caption. Here each
row is drawn on its own page and saved several times: first the surface (title, colour bar), then one inset at a
time (picture, arrows, labels, badge, caption, leader line), basin 1 first. All images of a target share one canvas,
so a slide stacks them (\\Pimg<k>{...}). Output: figures/paper/targets/<target>_kNN.png (alpha background).
"""
from __future__ import annotations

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
sys.path[:0] = [str(WT), str(WT / "src")]
from scripts.progress_report import paper_target_panels as tp  # noqa: E402

OUT = HERE / "figures/paper/targets"
DPI = 300
REAL_SAVEFIG = Figure.savefig


def white_to_alpha(path: Path, pad: int = 45) -> None:
    im = Image.open(path).convert("RGB")
    canvas = Image.new("RGB", (im.width + 2 * pad, im.height + 2 * pad), (255, 255, 255))
    canvas.paste(im, (pad, pad))  # the page's left caption would otherwise touch the edge
    a = np.asarray(canvas).astype(float) / 255.0
    alpha = 1.0 - a.min(axis=2)
    safe = np.where(alpha > 1e-3, alpha, 1.0)[..., None]
    rgb = np.where(alpha[..., None] > 1e-3, (a - (1.0 - safe)) / safe, 0.0)
    Image.fromarray((np.dstack([np.clip(rgb, 0, 1), alpha]) * 255).round().astype(np.uint8), "RGBA").save(path)


def reveal_key(at) -> float:
    # basin / stop number first (1, 2, 3 ..), references and other marks last
    return float(at[1]) if at[0] == "basin" else (ord(at[1]) - 64 if at[0] == "stop" else 99)


def make(t: str) -> None:
    groups: list[dict] = []
    orig = tp.draw_inset

    def hooked(fig, x0, y0, spec, B, k, box):
        g = {"spec": spec, "k": k, "ax0": len(fig.axes), "tx0": len(fig.texts), "ar0": len(fig.artists)}
        ax = orig(fig, x0, y0, spec, B, k, box)
        g["ax1"], g["tx1"], g["ar1"] = len(fig.axes), len(fig.texts), len(fig.artists)
        groups.append(g)
        return ax

    tp.draw_inset = hooked
    try:
        FH = tp.ROW_H + 0.04
        fig = plt.figure(figsize=(tp.PAGE_W, FH))
        tp.row(fig, FH - tp.ROW_H, t)
    finally:
        tp.draw_inset = orig
    # the leader line of inset j is the artist added after draw_inset j and before the next call
    for j, g in enumerate(groups):
        end = groups[j + 1]["ar0"] if j + 1 < len(groups) else len(fig.artists)
        g["leader"] = list(fig.artists[g["ar1"]:end])
        g["parts"] = list(fig.axes[g["ax0"]:g["ax1"]]) + list(fig.texts[g["tx0"]:g["tx1"]]) + g["leader"]
    owned = {id(p) for g in groups for p in g["parts"]}
    base = [a for a in list(fig.axes) + list(fig.texts) + list(fig.artists) if id(a) not in owned]
    order = sorted(range(len(groups)), key=lambda j: (reveal_key(groups[j]["spec"]["at"]), j))
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob(f"{t}_k*.png"):
        old.unlink()
    for step in range(len(groups) + 1):
        shown = {id(p) for j in order[:step] for p in groups[j]["parts"]}
        for a in list(fig.axes) + list(fig.texts) + list(fig.artists):
            a.set_visible(id(a) in shown or id(a) not in owned)
        path = OUT / f"{t}_k{step:02d}.png"
        REAL_SAVEFIG(fig, path, dpi=DPI, facecolor="white")
        white_to_alpha(path)
    plt.close(fig)
    print(f"{t}: {len(groups)} insets, {[groups[j]['spec']['stem'] for j in order]}", flush=True)


def main() -> None:
    wanted = sys.argv[1:] or ["chignolin", "mek1", "kinase", "cryptic", "1a9u", "p38_gg5", "p38_sb2_gg5", "p38_apo",
                              "PF0708", "OCC_13226", "TSIB_1728", "TM_1701", "mdfA", "ptsG"]
    for t in wanted:
        make(t)


if __name__ == "__main__":
    main()
