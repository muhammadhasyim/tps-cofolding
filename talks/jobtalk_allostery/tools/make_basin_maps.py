#!/usr/bin/env python3
"""Basin maps and cropped structure panels for the talk, in the style of the paper's fig_basins.

    python tools/make_basin_maps.py

For each target the map is the reweighted FES on the plot CVs (viridis, grey outside every basin,
numbered discs in the basin colours). One PNG per reveal step (discs 1..k) so the slide can add basins
one at a time, plus autocropped copies of the basin renders (outputs/analysis/basin_structures/images).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageChops

HERE = Path(__file__).resolve().parents[1]
WT = Path("/scratch/mh7373/tps-cofolding/.claude/worktrees/score-tempering-v2")
sys.path.insert(0, str(WT))
from scripts.progress_report.paper_figures import arr, rgba_surface  # noqa: E402

OUT = HERE / "figures/results/states"
IMG = WT / "outputs/analysis/basin_structures/images"
BCOL = ["#1f5c7a", "#b57a00", "#c0392b", "#5b2a86"]  # paper: basin 1 blue, 2 amber, 3 red, 4 violet
NAMES = {"mek1": "MAP2K1 + FZC", "cryptic": "EF-Tu", "PF0708": "PF0708", "mdfA": "mdfA", "kinase": "Src kinase", "1a9u": "p38α + SB203580"}


def basin_map(T: dict, name: str, upto: int, path: Path) -> None:
    plt.rcParams.update({"font.size": 11, "font.family": "sans-serif", "axes.linewidth": 0.8})
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    f = arr(T["f"]).T
    lab = np.array(T["labels"]).T
    img = rgba_surface(f, None)
    img[..., 3] = np.where(np.isfinite(f), np.where(lab > 0, 1.0, 0.35), 0)
    ax.imshow(img, origin="lower", interpolation="nearest", aspect="auto", extent=[T["x"][0], T["x"][1], T["y"][0], T["y"][1]])
    for bi, b in enumerate(T["basins"][:upto]):
        ax.text(b["centre"][0], b["centre"][1], str(bi + 1), color="white", fontsize=15, ha="center", va="center", fontweight="bold",
                bbox=dict(boxstyle="circle,pad=0.22", fc=BCOL[bi % 4], ec="white", lw=1.2))
    ax.set_xlabel(T["cv_x"].replace("_", " "), fontsize=11); ax.set_ylabel(T["cv_y"].replace("_", " "), fontsize=11)
    ax.tick_params(labelsize=9)
    fig.tight_layout(pad=0.4)
    fig.savefig(path, dpi=200, transparent=True); plt.close(fig)


def white_to_alpha(im: Image.Image) -> Image.Image:
    """Colour-on-white to colour-with-alpha, so a render blends into the page's off-white background."""
    a = np.asarray(im.convert("RGB")).astype(float) / 255.0
    alpha = 1.0 - a.min(axis=2)
    safe = np.where(alpha > 1e-3, alpha, 1.0)[..., None]
    rgb = np.where(alpha[..., None] > 1e-3, (a - (1.0 - safe)) / safe, 0.0)
    out = np.dstack([np.clip(rgb, 0, 1), alpha])
    return Image.fromarray((out * 255).round().astype(np.uint8), "RGBA")


def autocrop(src: Path, dst: Path, pad: int = 12, box=None) -> tuple:
    im = Image.open(src).convert("RGB")
    if box is None:
        bg = Image.new("RGB", im.size, (255, 255, 255))
        box = ImageChops.difference(im, bg).getbbox()
    l, t, r, b = box
    box = (max(0, l - pad), max(0, t - pad), min(im.width, r + pad), min(im.height, b + pad))
    white_to_alpha(im.crop(box)).save(dst)
    return box


def main() -> None:
    B = json.loads((WT / "outputs/analysis/basin_structures/basins.json").read_text())["targets"]
    OUT.mkdir(parents=True, exist_ok=True)
    for t in ["mek1", "cryptic", "PF0708", "mdfA"]:
        T = B[t]
        for k in range(0, len(T["basins"]) + 1):
            basin_map(T, t, k, OUT / f"map_{t}_{k}.png")
        print(t, len(T["basins"]), "basins", [round(b["pop"], 6) for b in T["basins"]], flush=True)
    # structure panels: common crop box per target so the stacked images do not jump
    for t, n in [("mek1", 3), ("PF0708", 2), ("mdfA", 2)]:
        for suffix in (["_pocket"] if t == "mek1" else [""]):
            src = [IMG / f"{t}_b{i}{suffix}.png" for i in range(1, n + 1)]
            boxes = []
            for p in src:
                im = Image.open(p).convert("RGB")
                boxes.append(ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255))).getbbox())
            box = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
            for i, p in enumerate(src, 1):
                autocrop(p, OUT / f"{t}_b{i}{suffix}.png", box=box)
    # EF-Tu steps: one crop box over all steps
    steps = sorted(OUT.glob("eftu_s0?.png"))
    boxes = [ImageChops.difference(Image.open(p).convert("RGB"), Image.new("RGB", Image.open(p).size, (255, 255, 255))).getbbox() for p in steps]
    box = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
    for p in steps:
        autocrop(p, p.with_name(p.stem + "c.png"), box=box)
    print("done")


if __name__ == "__main__":
    main()
