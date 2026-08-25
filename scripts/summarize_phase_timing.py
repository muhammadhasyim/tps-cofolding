#!/usr/bin/env python3
"""Summarise ``phase_timing.jsonl`` by ``move`` (shoot vs reshuffle).

Usage:
    pixi run python scripts/summarize_phase_timing.py \\
        outputs/class_ladder_mw_r0x10_pace100_occ_only_n50k/mek1/mw_r0x10/phase_timing.jsonl
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path)
    args = parser.parse_args()
    by_move: dict[str, list[float]] = defaultdict(list)
    shoot_walls: dict[str, list[float]] = defaultdict(list)
    n = 0
    for line in args.jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        n += 1
        move = str(rec.get("move", "unknown"))
        wall = float(rec.get("round_wall_ms", rec.get("wall_s", 0.0) * 1e3))
        by_move[move].append(wall)
        phases = rec.get("phases") or {}
        shoot = phases.get("shoot") or {}
        if "wall_ms" in shoot:
            shoot_walls[move].append(float(shoot["wall_ms"]))
    print(f"rounds={n} path={args.jsonl}")
    for move in sorted(by_move):
        vals = by_move[move]
        mean = statistics.fmean(vals)
        print(
            f"  move={move:12s} n={len(vals):4d}  "
            f"mean_round_ms={mean:.1f}  "
            f"min={min(vals):.1f}  max={max(vals):.1f}"
        )
        if shoot_walls[move]:
            print(
                f"    shoot_wall_ms mean={statistics.fmean(shoot_walls[move]):.1f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
