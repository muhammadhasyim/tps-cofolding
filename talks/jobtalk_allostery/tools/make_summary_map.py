#!/usr/bin/env python3
"""The MAP2K1 basin map alone, as drawn on the paper's target page (paper_target_panels.draw_fes), for the summary slide.

    <worktree default env python> tools/make_summary_map.py   ->   figures/results/summary_mek1_map.png
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
WT = Path("/scratch/mh7373/tps-cofolding/.claude/worktrees/score-tempering-v2")
sys.path[:0] = [str(WT), str(WT / "src")]
from scripts.progress_report import paper_target_panels as tp  # noqa: E402

plt.rcParams.update({"font.size": 11})
fig, ax = plt.subplots(figsize=(3.2, 2.9))
B, pts = tp.draw_fes(ax, "mek1", "opes_metad", tp.CAP)
for k, q in pts.items():
    ax.plot(*q, marker="o", ms=16, mfc="white", mec=tp.INK, mew=0.8, zorder=8)
    ax.text(*q, str(k), fontsize=11, ha="center", va="center", zorder=9, fontweight="bold")
ax.xaxis.label.set_size(11); ax.yaxis.label.set_size(11); ax.tick_params(labelsize=10)
for t_ in ax.texts:
    if "OPES" in t_.get_text():
        t_.set_fontsize(9)
cb = fig.colorbar(plt.cm.ScalarMappable(cmap=tp.FES_CMAP, norm=plt.Normalize(0, tp.CAP)), ax=ax, fraction=0.05, pad=0.03)
cb.set_ticks([0, 6, 12]); cb.set_label(r"$F/k_BT$", fontsize=11)
fig.tight_layout(pad=0.3)
out = HERE / "figures/results/summary_mek1_map.png"
fig.savefig(out, dpi=300, facecolor="white")
a = np.asarray(Image.open(out).convert("RGB")).astype(float) / 255.0
alpha = 1.0 - a.min(axis=2)
safe = np.where(alpha > 1e-3, alpha, 1.0)[..., None]
rgb = np.where(alpha[..., None] > 1e-3, (a - (1.0 - safe)) / safe, 0.0)
Image.fromarray((np.dstack([np.clip(rgb, 0, 1), alpha]) * 255).round().astype(np.uint8), "RGBA").save(out)
print("wrote", out)
