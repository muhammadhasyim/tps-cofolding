#!/usr/bin/env python
"""Repaint axis labels that were baked into pptx pictures with raw LaTeX.

The MAP2K1 free-energy pictures (s15_5, s16_5) came out of matplotlib with
``(\\AA)`` in their axis labels. Each label's pixel box is painted white and the
label is redrawn in the same face (DejaVu Sans, matplotlib's default) at the
height of the old one, centred on it. Writes ``<name>_fixed.png`` next to the
original.

    pixi run python talks/jobtalk_allostery/tools/fix_axis_labels.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FIG = Path(__file__).resolve().parents[1] / "figures" / "pptx"
FONT = Path(matplotlib.__file__).parent / "mpl-data/fonts/ttf/DejaVuSans.ttf"
X_LABEL = "Ligand pose RMSD (Å)"
Y_LABEL = "Ligand–pocket distance (Å)"

# picture -> [(orientation, search box x0 y0 x1 y1, text)]; the search box holds
# only the label, the ink bbox inside it is what gets replaced.
LABELS = {
    "s16_5": [("h", (150, 625, 700, 682), X_LABEL), ("v", (0, 15, 60, 590), Y_LABEL)],
    "s15_5": [
        ("h", (150, 625, 720, 682), X_LABEL),
        ("v", (0, 15, 60, 590), Y_LABEL),
        ("h", (1000, 625, 1560, 682), X_LABEL),
        ("v", (860, 15, 925, 590), Y_LABEL),
    ],
}


def ink_bbox(a: np.ndarray, box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = box
    ys, xs = np.nonzero(a[y0:y1, x0:x1] < 160)
    return x0 + xs.min(), y0 + ys.min(), x0 + xs.max() + 1, y0 + ys.max() + 1


def text_image(text: str, height: int) -> Image.Image:
    """Text in black on white, cropped to its ink, parentheses ``height`` px tall."""
    size = height
    for _ in range(3):
        font = ImageFont.truetype(str(FONT), size)
        l, t, r, b = font.getbbox(text)
        size = max(4, round(size * height / (b - t)))
    font = ImageFont.truetype(str(FONT), size)
    l, t, r, b = font.getbbox(text)
    im = Image.new("L", (r - l + 4, b - t + 4), 255)
    ImageDraw.Draw(im).text((2 - l, 2 - t), text, font=font, fill=0)
    a = np.asarray(im)
    ys, xs = np.nonzero(a < 250)
    return im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))


def main() -> int:
    for name, labels in LABELS.items():
        im = Image.open(FIG / f"{name}.png").convert("RGB")
        gray = np.asarray(im.convert("L"))
        for orient, box, text in labels:
            x0, y0, x1, y1 = ink_bbox(gray, box)
            ImageDraw.Draw(im).rectangle([x0 - 2, y0 - 2, x1 + 1, y1 + 1], fill="white")
            if orient == "h":
                t = text_image(text, y1 - y0)
            else:
                t = text_image(text, x1 - x0).rotate(90, expand=True, fillcolor=255)
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            mask = Image.eval(t, lambda v: 255 - v)
            im.paste(Image.new("RGB", t.size, "black"), (cx - t.width // 2, cy - t.height // 2), mask)
        out = FIG / f"{name}_fixed.png"
        im.save(out)
        print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
