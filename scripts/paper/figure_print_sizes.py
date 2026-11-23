#!/usr/bin/env python
"""Printed font sizes and line widths of a figure PDF (22 Nov 2026).

The paper's figures print their text about as large as the body text (ticks about 9.7 pt, labels about 10.5 pt) with
lines that can be seen (data lines about 1.3 pt). This lists, for a figure included at a given printed width, the
sizes of its text spans and the widths of its stroked lines at that scale, and the smallest items of each.

    python -I scripts/paper/figure_print_sizes.py FIGURE.pdf [PRINTED_WIDTH_IN] [-v]

Without a width the figure is taken at its own size (scale 1). ``-v`` lists the texts under 9 pt and the hairlines.
"""
import sys

import numpy as np
import pymupdf

args = [a for a in sys.argv[1:] if a != "-v"]
verbose = "-v" in sys.argv
page = pymupdf.open(args[0])[0]
scale = float(args[1]) * 72 / page.rect.width if len(args) > 1 else 1.0
sizes, small = [], []
for b in page.get_text("dict")["blocks"]:
    for ln in b.get("lines", []):
        for s in ln["spans"]:
            t = s["text"].strip()
            if t:
                sizes += [s["size"] * scale] * len(t)
                if s["size"] * scale < 9.0:
                    small.append((round(s["size"] * scale, 1), t[:40]))
widths = []
for d in page.get_drawings():
    if d.get("width") and d.get("color") is not None and d.get("type") in ("s", "fs"):
        widths.append(d["width"] * scale)
sizes = np.array(sizes or [0.0])
widths = np.array(widths or [0.0])
print(f"{args[0]}: {page.rect.width / 72 * scale:.2f} x {page.rect.height / 72 * scale:.2f} in printed (scale {scale:.2f})")
print(f"  text pt   min {sizes.min():.1f}  10% {np.percentile(sizes, 10):.1f}  median {np.median(sizes):.1f}  max {sizes.max():.1f}  | under 9 pt: {100 * (sizes < 9).mean():.0f}% of characters")
print(f"  lines pt  min {widths.min():.2f}  10% {np.percentile(widths, 10):.2f}  median {np.median(widths):.2f}  max {widths.max():.2f}  | under 0.6 pt: {100 * (widths < 0.6).mean():.0f}% of strokes")
if verbose:
    for sz, t in sorted(set(small))[:40]:
        print(f"    {sz:4.1f} pt  {t}")
