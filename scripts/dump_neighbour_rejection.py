#!/usr/bin/env python3
"""Print per-neighbour swap accept/reject rates from a OneOPES checkpoint.

This is the input a later Syed schedule tuner would use. It does not respace γ.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch


def neighbour_rejection_table(
    events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Aggregate ``move==exchange`` events by ordered replica pair."""
    counts: dict[tuple[int, int], list[int]] = defaultdict(lambda: [0, 0])
    for event in events:
        if str(event.get("move", "exchange")) != "exchange":
            continue
        pair = event.get("replica_pair") or ()
        if len(pair) != 2:
            continue
        key = (int(pair[0]), int(pair[1]))
        counts[key][0] += 1
        if event.get("accepted"):
            counts[key][1] += 1
    rows: list[dict[str, Any]] = []
    for pair, (n_try, n_acc) in sorted(counts.items()):
        accept = (n_acc / n_try) if n_try else 0.0
        rows.append(
            {
                "pair": list(pair),
                "n_try": n_try,
                "n_accept": n_acc,
                "accept": accept,
                "reject": 1.0 - accept,
            }
        )
    return rows


def _latest_state_pt(output: Path) -> Path:
    latest = output / "checkpoints" / "LATEST"
    if latest.is_file() or latest.is_symlink():
        gen = Path(latest.read_text(encoding="utf-8").strip())
        if not gen.is_absolute():
            gen = latest.parent / gen
        candidate = gen / "rank_000" / "state.pt"
        if candidate.is_file():
            return candidate
    matches = sorted(output.glob("checkpoints/step_*/rank_000/state.pt"))
    if not matches:
        raise FileNotFoundError(f"no rank_000/state.pt under {output}")
    return matches[-1]


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)
    state_path = _latest_state_pt(args.output)
    payload = torch.load(state_path, map_location="cpu", weights_only=False)
    events = list(payload.get("event_stats") or [])
    rows = neighbour_rejection_table(events)
    print(f"state={state_path} n_events={len(events)} n_pairs={len(rows)}")
    print("pair  n_try  n_acc  accept  reject")
    for row in rows:
        i, j = row["pair"]
        print(
            f"{i:3d}-{j:<3d} {row['n_try']:5d} {row['n_accept']:5d} "
            f"{row['accept']:.3f}  {row['reject']:.3f}"
        )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
