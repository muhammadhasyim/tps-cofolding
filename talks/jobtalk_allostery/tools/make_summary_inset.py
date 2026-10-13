#!/usr/bin/env python3
"""The paper's FZC inset (MAP2K1 basin 2: the terminal ring turned 61 degrees), drawn by paper_target_panels.draw_inset.

    <worktree default env python> tools/make_summary_inset.py   ->   figures/results/summary_mek1_inset.png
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

P = tp.PANELS["mek1"]
spec = dict(P["insets"]["lig2"])
spec["pop_method"] = P["method"]
fig0, ax0 = plt.subplots()
B, pts = tp.draw_fes(ax0, "mek1", P["method"], tp.CAP)
plt.close(fig0)
import json

d = json.loads((tp.INS / f"{spec['stem']}.json").read_text())
iw, ih = d["size"]
W = 2.1                      # small canvas: the inset's fixed-size text is scaled up when the picture is placed
H = W * ih / iw + 0.62
fig = plt.figure(figsize=(W, H))
tp.draw_inset(fig, 0, 0, spec, B, 2, (0.03, 0.58, W - 0.06, H - 0.6))
for t_ in fig.texts:
    t_.set_fontsize(5.6)
out = HERE / "figures/results/summary_mek1_inset.png"
fig.savefig(out, dpi=300, facecolor="white")
a = np.asarray(Image.open(out).convert("RGB")).astype(float) / 255.0
alpha = 1.0 - a.min(axis=2)
safe = np.where(alpha > 1e-3, alpha, 1.0)[..., None]
rgb = np.where(alpha[..., None] > 1e-3, (a - (1.0 - safe)) / safe, 0.0)
Image.fromarray((np.dstack([np.clip(rgb, 0, 1), alpha]) * 255).round().astype(np.uint8), "RGBA").save(out)
im = Image.open(out)
bb = im.getchannel("A").point(lambda v: 255 if v > 8 else 0).getbbox()
pad = 14
im.crop((max(0, bb[0] - pad), max(0, bb[1] - pad), min(im.width, bb[2] + pad), min(im.height, bb[3] + pad))).save(out)
print("wrote", out)
