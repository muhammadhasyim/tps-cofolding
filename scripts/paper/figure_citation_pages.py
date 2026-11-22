"""For each main-text figure of a built PDF: the page of its caption and the pages whose body text cites it."""
import re
import sys
from collections import defaultdict

import fitz

doc = fitz.open(sys.argv[1])
last = int(sys.argv[2]) if len(sys.argv) > 2 else 22
cap, cites = {}, defaultdict(list)
for i, page in enumerate(doc):
    if i >= last:
        break
    for b in page.get_text("blocks"):
        t = b[4].replace("\n", " ")
        m = re.match(r"\s*Figure (\d+)\.", t)
        if m:
            cap[int(m.group(1))] = i + 1
            continue
        for n in re.findall(r"Figure (\d+)(?![0-9])", t):
            cites[int(n)].append(i + 1)
        for a, b_ in re.findall(r"Figures (\d+)[–-](\d+)", t):
            for n in range(int(a), int(b_) + 1):
                cites[n].append(i + 1)
for n in sorted(cap):
    pg = sorted(set(cites[n]))
    near = [p for p in pg if abs(p - cap[n]) <= 1]
    first = min(pg) if pg else None
    print(f"Figure {n:2d} on p{cap[n]:2d} | cited on {pg} | first cite p{first} | {'ok' if cap[n] in pg else ('adjacent' if near else 'APART')}")
