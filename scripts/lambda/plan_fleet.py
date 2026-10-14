#!/usr/bin/env python3
"""Assign manifest cells to GPUs of a mixed Lambda fleet -> lambda/plan.json.

    python scripts/lambda/plan_fleet.py --fleet a100x8,a100x8 [--only REGEX] [--max-cells N]

Fleet items are ``<gpu_class>x<n_gpus>``; classes: a100 (80 GB), a6000 (48 GB),
h100 (80 GB). A cell goes on a 48 GB card only if its measured GPU memory is
<= A6000_FIT_GIB (unmeasured cells are 80 GB-only). Cells keep manifest order, so
put the cells you most want finished first (or select them with --only).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GPU = {"a100": (80, 2.79), "h100": (80, 3.99), "a6000": (48, 1.09)}  # (GiB, $/GPU-hr), 2026-10-08 list prices
A6000_FIT_GIB = 40  # nvidia-smi usage incl. allocator cache; a 48 GB card has ~45 GiB usable


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "lambda" / "manifest.json"))
    ap.add_argument("--fleet", required=True)
    ap.add_argument("--only", help="regex on cell id")
    ap.add_argument("--max-cells", type=int)
    ap.add_argument("--hours", type=float, help="planned runtime, for the cost estimate")
    ap.add_argument("--out", default=str(ROOT / "lambda" / "plan.json"))
    args = ap.parse_args()

    cells = json.loads(Path(args.manifest).read_text())["cells"]
    if args.only:
        cells = [c for c in cells if re.search(args.only, c["id"])]
    if args.max_cells:
        cells = cells[: args.max_cells]

    hosts, slots = [], []
    for n, item in enumerate(args.fleet.split(",")):
        cls, count = item.split("x")
        host = {"label": f"{cls}-{n}", "gpu_class": cls, "cells": []}
        hosts.append(host)
        slots += [(host, g) for g in range(int(count))]

    big = [s for s in slots if GPU[s[0]["gpu_class"]][0] >= 80]
    small = [s for s in slots if GPU[s[0]["gpu_class"]][0] < 80]
    todo, unplaced = list(cells), []
    # Cells that fit a small card go there first (cheaper); the rest take 80 GB cards.
    for c in [c for c in todo if c["mem_gib"] is not None and c["mem_gib"] <= A6000_FIT_GIB]:
        if small:
            host, g = small.pop(0)
            host["cells"].append({"gpu": g, "id": c["id"]}); todo.remove(c)
    for c in todo:
        if big:
            host, g = big.pop(0)
            host["cells"].append({"gpu": g, "id": c["id"]})
        else:
            unplaced.append(c["id"])

    Path(args.out).write_text(json.dumps({"hosts": hosts, "unplaced": unplaced}, indent=1))
    rate = sum(GPU[h["gpu_class"]][1] * len(h["cells"]) for h in hosts)
    print(f"{sum(len(h['cells']) for h in hosts)} cells placed, {len(unplaced)} unplaced; fleet rate ${rate:.2f}/h (cells only)")
    for h in hosts:
        print(f"  {h['label']}: {len(h['cells'])} cells")
    if args.hours:
        print(f"  {args.hours:g} h -> ${rate * args.hours:,.0f}")
    elif rate:
        print(f"  $2000 lasts {2000 / rate:.0f} h at full utilisation")
    return 0


if __name__ == "__main__":
    sys.exit(main())
