#!/usr/bin/env python3
"""Panel-by-panel versions of the paper's Figure 2 (fig_agnostic.pdf: a coverage, b free-energy error, c Pareto).

    <worktree default env python> tools/make_agnostic_reveal.py

The paper's PDF is rasterised and the panels to the right of the one being revealed are blanked; the legend row on
top stays. The cuts are the emptiest columns near the two panel gaps. Output: figures/paper/agnostic/agnostic_kNN.png.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
PDF = Path("/scratch/mh7373/tps-cofolding/.claude/worktrees/score-tempering-v2/third_party/boltz-tps-paper/figures/fig_agnostic.pdf")
PDFTOPPM = "/scratch/mh7373/.pixi/envs/texlive-core/bin/pdftoppm"
OUT = HERE / "figures/paper/agnostic"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    base = OUT / "raw"
    subprocess.run([PDFTOPPM, "-r", "320", "-png", "-singlefile", str(PDF), str(base)], check=True)
    im = Image.open(str(base) + ".png").convert("RGB")
    a = np.asarray(im).astype(float) / 255.0
    ink = (1 - a.min(axis=2))
    w, h = im.size
    body = ink[int(0.08 * h):, :].sum(axis=0)  # below the legend row
    cuts = []
    for lo, hi in ((0.295, 0.325), (0.60, 0.665)):
        i0, i1 = int(lo * w), int(hi * w)
        cuts.append(i0 + int(np.argmin(body[i0:i1])))
    print("cuts at", [round(c / w, 3) for c in cuts])
    for k, cut in enumerate([cuts[0], cuts[1], w]):
        arr = np.asarray(im).copy()
        arr[int(0.054 * h):, cut:, :] = 255  # the panel tags sit just under the legend
        out = OUT / f"agnostic_k{k:02d}.png"
        Image.fromarray(arr).save(out)
        # white to alpha
        b = np.asarray(Image.open(out).convert("RGB")).astype(float) / 255.0
        alpha = 1.0 - b.min(axis=2)
        safe = np.where(alpha > 1e-3, alpha, 1.0)[..., None]
        rgb = np.where(alpha[..., None] > 1e-3, (b - (1.0 - safe)) / safe, 0.0)
        Image.fromarray((np.dstack([np.clip(rgb, 0, 1), alpha]) * 255).round().astype(np.uint8), "RGBA").save(out)
    base.with_suffix(".png").unlink()
    print("done", (w, h))


if __name__ == "__main__":
    main()
