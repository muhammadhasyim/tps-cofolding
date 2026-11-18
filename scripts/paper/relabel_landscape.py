#!/usr/bin/env python3
"""Replace the label "-ln p" by "F_theta" inside finished figure PDFs, changing nothing else.

18 Nov 2026 (the user: "stop using -ln p, we already define model landscape as F_\\theta so why not use it?"). The SI
figures come from six generators with their own data; their label is three text spans (a minus of cmsy, "ln" of cmr,
"p" of cmmi), horizontal or turned upward. This script removes those spans and sets "F" with a subscript theta in
cmmi10 at the same size, colour, baseline and direction: at the old start where text precedes the label, against the
old end where text follows it, centred on the old extent otherwise. It then renders both files and requires every
differing pixel to lie inside the label boxes.

    PYTHONPATH=src:. python -P -m scripts.paper.relabel_landscape OUT_DIR figures/a.pdf [figures/b.pdf ...]

A file name followed by ``:cover`` is handled without removing text: the old label is painted over in white and the new
one set on top. PyMuPDF's redaction rewrites the page's drawing commands, and in ``fig_chignolin_ring.pdf`` that made
the outlines of its scatter markers heavier (the check caught it), so that file keeps its old glyphs under the paint.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pymupdf as pdf

MINUS = {"¡", "−", "-", "−"}
SUB = 0.7  # the subscript's size against the letter's
DROP = 0.15  # and its drop below the baseline, in letter sizes


def cmmi() -> str:
    import matplotlib

    return os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data/fonts/ttf/cmmi10.ttf")


def find(page) -> list[dict]:
    """Every "-ln p" on the page: its direction, size, colour, start, end along the text and whether text adjoins it."""
    out = []
    for b in page.get_text("dict")["blocks"]:
        for line in b.get("lines", []):
            sp = line["spans"]
            for i in range(len(sp) - 2):
                a, m, p = sp[i], sp[i + 1], sp[i + 2]
                if not (a["text"].strip() in MINUS and m["text"].strip() == "ln" and p["text"].strip() == "p"):
                    continue
                up = abs(line["dir"][1]) > 0.5  # reads upward
                ox, oy = a["origin"]
                if up:
                    start, end = oy, min(p["bbox"][1], p["bbox"][3])  # y falls along the text
                    rect = pdf.Rect(m["bbox"][0], end, m["bbox"][2], start)
                else:
                    start, end = ox, max(p["bbox"][0], p["bbox"][2])
                    rect = pdf.Rect(start, m["bbox"][1], end, m["bbox"][3])
                c = m["color"]
                out.append({"up": up, "size": m["size"], "color": ((c >> 16) / 255, ((c >> 8) & 255) / 255, (c & 255) / 255),
                            "origin": (ox, oy), "start": start, "end": end, "rect": rect,
                            "before": any(s["text"].strip() for s in sp[:i]), "after": any(s["text"].strip() for s in sp[i + 3:])})
    return out


def relabel(src: Path, dst: Path, cover: bool = False) -> list:
    doc = pdf.open(src)
    font = pdf.Font(fontfile=cmmi())
    boxes = []
    for page in doc:
        hits = find(page)
        for h in hits:
            if cover:
                page.draw_rect(pdf.Rect(h["rect"]) + (-0.3, 0.2, 0.3, 0.3), color=None, fill=(1, 1, 1), width=0)
            else:
                page.add_redact_annot(h["rect"], fill=False, cross_out=False)
        if hits and not cover:
            page.apply_redactions(images=pdf.PDF_REDACT_IMAGE_NONE, graphics=pdf.PDF_REDACT_LINE_ART_NONE)
        for h in hits:
            s = h["size"]
            w_f, w_t = font.text_length("F", s), font.text_length("\xb5", SUB * s)
            length = abs(h["end"] - h["start"])
            if h["before"] and not h["after"]:
                off = 0.0
            elif h["after"] and not h["before"]:
                off = length - (w_f + w_t)
            elif not h["before"] and not h["after"]:
                off = 0.5 * (length - (w_f + w_t))
            else:
                off = 0.0
            ox, oy = h["origin"]
            kw = dict(fontname="cmmi10F", fontfile=cmmi(), color=h["color"])
            if h["up"]:
                page.insert_text((ox, oy - off), "F", fontsize=s, rotate=90, **kw)
                page.insert_text((ox + DROP * s, oy - off - w_f), "\xb5", fontsize=SUB * s, rotate=90, **kw)
            else:
                page.insert_text((ox + off, oy), "F", fontsize=s, **kw)
                page.insert_text((ox + off + w_f, oy + DROP * s), "\xb5", fontsize=SUB * s, **kw)
            boxes.append((page.number, pdf.Rect(h["rect"]) + (-3, -3, 3, 3)))
    doc.save(dst, garbage=3, deflate=True)
    return boxes


def check(src: Path, dst: Path, boxes: list, dpi: int = 220) -> tuple[int, int]:
    """(pixels that differ, pixels that differ outside the label boxes)."""
    a, b = pdf.open(src), pdf.open(dst)
    total = outside = 0
    for n in range(len(a)):
        pa, pb = a[n].get_pixmap(dpi=dpi), b[n].get_pixmap(dpi=dpi)
        A = np.frombuffer(pa.samples, dtype=np.uint8).reshape(pa.height, pa.width, pa.n).astype(int)
        B = np.frombuffer(pb.samples, dtype=np.uint8).reshape(pb.height, pb.width, pb.n).astype(int)
        diff = np.abs(A - B).max(axis=2) > 8
        total += int(diff.sum())
        k = dpi / 72.0
        for pn, r in boxes:
            if pn == n:
                diff[max(0, int(r.y0 * k)):int(r.y1 * k) + 1, max(0, int(r.x0 * k)):int(r.x1 * k) + 1] = False
        outside += int(diff.sum())
    return total, outside


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for arg in sys.argv[2:]:
        cover = arg.endswith(":cover")
        f = Path(arg[:-len(":cover")] if cover else arg)
        boxes = relabel(f, out / f.name, cover=cover)
        total, outside = check(f, out / f.name, boxes)
        left = 0 if cover else sum(1 for pg in pdf.open(out / f.name) for _ in find(pg))
        print(f"{f.name}: {len(boxes)} labels replaced{' (painted over)' if cover else ''}, {total} pixels differ, "
              f"{outside} outside the label boxes, labels left: {left}{'' if outside == 0 and left == 0 else '   <-- CHECK'}")


if __name__ == "__main__":
    main()
