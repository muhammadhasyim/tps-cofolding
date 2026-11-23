"""Number of printed lines of every figure caption in a built PDF.

A caption starts at a line whose first words are "Figure N." (or "Figure AN.") and runs through the following lines of
the same text size at caption line spacing. Only spans of the caption's own size define a line (sub- and superscripts
and tall symbols are ignored), and lines are told apart by the top of their text, so a line cut into pieces by inline
marks counts once.

    python -I caption_lines.py main.pdf [MAXLINES] [-v]
"""
import re
import sys

import fitz

doc = fitz.open(sys.argv[1])
limit = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 8
verbose = "-v" in sys.argv
rows = []
for pno, page in enumerate(doc):
    spans = []
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for s in l["spans"]:
                if s["text"].strip():
                    x0, y0, x1, y1 = s["bbox"]
                    spans.append({"y0": y0, "x0": x0, "x1": x1, "size": s["size"], "text": s["text"], "font": s["font"], "flags": s["flags"]})
    # a caption label may be split over spans ("Figure 5" + "."): join the spans that follow "Figure" on its line
    starts = []
    for s in spans:
        if not re.match(r"^\s*Figure\b", s["text"]):
            continue
        styled = "Ital" in s["font"] or "Bold" in s["font"] or s["flags"] & 2 or s["flags"] & 16
        row = sorted((q for q in spans if abs(q["y0"] - s["y0"]) < 2.6 and q["x0"] >= s["x0"] - 0.5 and q["x0"] < s["x0"] + 90), key=lambda q: q["x0"])
        # a caption label is set in italic or bold ("Figure 5."); the one-column SI sets it upright with a colon
        # ("Figure S5:"), which a citation in the text never has
        m = re.match(r"^\s*Figure\s+((?:A|S)?\d+)\s*" + (r"[.:]" if styled else r":"), " ".join(q["text"].strip() for q in row))
        if m:
            starts.append((s, m.group(1)))
    for st, name in starts:
        size = st["size"]
        # the caption's own width: the run of the label's line that starts at the label and has no gap as wide as the
        # gutter between two columns. Text of the same size in the neighbouring column is no part of a one-column
        # caption, and must be left out BEFORE the lines are told apart: its lines stand at other heights and would cut
        # a caption line in two.
        near = sorted((s for s in spans if abs(s["size"] - size) < 0.45 and abs(s["y0"] - st["y0"]) < 2.6 and s["x0"] >= st["x0"] - 0.5),
                      key=lambda s: s["x0"])
        run = [near[0]]
        for s in near[1:]:
            if s["x0"] - run[-1]["x1"] > 14.0:
                break
            run.append(s)
        capx0, capx1 = run[0]["x0"], max(s["x1"] for s in run)
        same = [s for s in spans if abs(s["size"] - size) < 0.45 and s["y0"] >= st["y0"] - 1.0
                and s["x0"] < capx1 + 3.0 and s["x1"] > capx0 - 3.0]
        same.sort(key=lambda s: s["y0"])
        lines = []
        for s in same:
            if lines and abs(s["y0"] - lines[-1]["y0"]) < 2.6:
                lines[-1]["spans"].append(s)
            else:
                lines.append({"y0": s["y0"], "spans": [s]})
        cap = [lines[0]]
        for ln in lines[1:]:
            gap = ln["y0"] - cap[-1]["y0"]
            if gap > 1.4 * size:  # caption lines stand 1.1 sizes apart; the text after a caption starts further down
                break
            sp = sorted(ln["spans"], key=lambda s: s["x0"])
            if re.match(r"^\s*(Figure|Table)\s+((?:A|S)?\d+)\s*[.:]", sp[0]["text"]):
                break
            cap.append({"y0": ln["y0"], "spans": sp})
        text = " ".join(" ".join(s["text"].strip() for s in sorted(c["spans"], key=lambda s: s["x0"])) for c in cap)
        rows.append((name, pno + 1, len(cap), round(size, 1), round(capx1 - capx0), text))
for name, pg, n, size, width, text in rows:
    flag = "  <-- over" if n > limit else ""
    print(f"Figure {name:>4s}  p{pg:<3d} lines {n:2d}{flag:10s}  {text[:64]}")
    if verbose:
        print("        … " + text[-90:])
print("captions:", len(rows), "| over", limit, "lines:", sum(1 for r in rows if r[2] > limit), "| lines to cut:", sum(max(0, r[2] - limit) for r in rows))
