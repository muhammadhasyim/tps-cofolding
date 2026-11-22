#!/usr/bin/env python
"""Where each float sits against the page that first mentions it, in a built PDF.

A float is found by its caption line ("Figure S3." or "Table 2."), and the first mention is the first occurrence of
the same label anywhere else in the text. A float on a later page than its first mention makes the reader turn
forward; the user's rule is that a figure appears on the page of the text that first mentions it.

    python -I float_pages.py si.pdf [--prefix S]
"""
import re
import sys

import fitz


def pages(doc) -> list[str]:
    # join words that a column break splits ("Fig-" + "ure S8"); a mention at a line end is missed otherwise
    return [re.sub(r"(?<=[A-Za-z])-\n(?=[a-z])", "", p.get_text().replace("\u00a0", " ")) for p in doc]


def main() -> None:
    path = sys.argv[1]
    doc = fitz.open(path)
    txt = pages(doc)
    kinds = ("Figure", "Table", "Algorithm")
    caption_at: dict[str, int] = {}
    for pno, t in enumerate(txt, start=1):
        for k in kinds:
            for m in re.finditer(rf"^\s*{k}\s*(S?A?\d+)\s*[.:]", t, flags=re.M):
                caption_at.setdefault(f"{k} {m.group(1)}", pno)
    rows = []
    for name, cap in sorted(caption_at.items(), key=lambda kv: kv[1]):
        kind, num = name.split()
        first = None
        for pno, t in enumerate(txt, start=1):
            body = re.sub(rf"^\s*{kind}\s*{re.escape(num)}\s*[.:].*", "", t, flags=re.M)
            # a panel letter may follow the number ("Figure S5A"), so the number ends at a non-digit
            # and the extractor sometimes drops the space ("FigureS8")
            if re.search(rf"\b{kind}s?\s*{re.escape(num)}(?![0-9])", body):
                first = pno
                break
        rows.append((name, cap, first))
    bad = 0
    for name, cap, first in rows:
        if first is None:
            flag = "NEVER MENTIONED"
        elif cap == first:
            flag = ""
        else:
            flag = f"<-- {'ahead of' if cap < first else 'AFTER'} its mention by {abs(cap - first)}"
        if flag:
            bad += 1
        print(f"  {name:14s} caption p{cap:<3d} first mention {str(first):>4s}  {flag}")
    print(f"{len(rows)} floats | off their mention page: {bad}")


if __name__ == "__main__":
    main()
