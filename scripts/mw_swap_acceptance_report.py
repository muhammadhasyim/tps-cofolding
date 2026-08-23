#!/usr/bin/env python3
"""Report MW swap acceptance per group interface from a run checkpoint.

Exchange events are recorded per *slot* pair. Under ``replicas.mode: mw`` a rung
is a group of walkers, so the interesting quantity is acceptance per group
interface ``(g, g+1)`` and, at the base interface, how evenly the base walkers
share the handoff: a topology that lets one walker monopolise it would show up
here as a single hot slot.

Usage::

    python scripts/mw_swap_acceptance_report.py outputs/oneopes/<run>
    python scripts/mw_swap_acceptance_report.py outputs/oneopes/<run> --interface 0
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import torch


def latest_checkpoint(run_dir: Path) -> Path:
    ckpt_root = run_dir / "checkpoints"
    latest = ckpt_root / "LATEST"
    if latest.is_file():
        name = latest.read_text(encoding="utf-8").strip()
        candidate = ckpt_root / name
        if candidate.is_dir():
            return candidate
    dirs = sorted(p for p in ckpt_root.iterdir() if p.is_dir() and p.name.startswith("step_"))
    if not dirs:
        raise SystemExit(f"no checkpoints under {ckpt_root}")
    return dirs[-1]


def load_payload(ckpt_dir: Path) -> dict[str, Any]:
    state = ckpt_dir / "rank_000" / "state.pt"
    if not state.is_file():
        raise SystemExit(f"missing {state}")
    return torch.load(state, map_location="cpu", weights_only=False)


def slot_groups(payload: dict[str, Any]) -> list[int]:
    """Group index per slot, preferring what the run itself recorded."""
    replicas = payload.get("replicas") or []
    groups = [rep.get("group_idx") for rep in replicas]
    if groups and all(g is not None for g in groups):
        return [int(g) for g in groups]
    return list(range(len(replicas)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument(
        "--interface",
        type=int,
        default=0,
        help="group interface (g, g+1) to break down by walker slot (default 0)",
    )
    parser.add_argument("--json", action="store_true", help="emit JSON instead of a table")
    args = parser.parse_args(argv)

    ckpt = latest_checkpoint(args.run_dir)
    payload = load_payload(ckpt)
    groups = slot_groups(payload)
    events = [e for e in (payload.get("event_stats") or []) if e.get("move") == "exchange"]

    n_by_iface: Counter[tuple[int, int]] = Counter()
    acc_by_iface: Counter[tuple[int, int]] = Counter()
    n_by_slot: Counter[int] = Counter()
    acc_by_slot: Counter[int] = Counter()
    intra_group = 0

    for ev in events:
        pair = ev.get("replica_pair")
        if pair is None:
            continue
        a, b = int(pair[0]), int(pair[1])
        ga, gb = groups[a], groups[b]
        if ga == gb:
            intra_group += 1
            continue
        iface = (min(ga, gb), max(ga, gb))
        n_by_iface[iface] += 1
        if ev.get("accepted"):
            acc_by_iface[iface] += 1
        if iface == (args.interface, args.interface + 1):
            for slot in (a, b):
                if groups[slot] == args.interface:
                    n_by_slot[slot] += 1
                    if ev.get("accepted"):
                        acc_by_slot[slot] += 1

    total = sum(n_by_iface.values())
    total_acc = sum(acc_by_iface.values())
    report = {
        "checkpoint": ckpt.name,
        "completed_round": int(payload.get("completed_round", 0)),
        "n_slots": len(groups),
        "n_groups": len(set(groups)),
        "n_exchange_events": total,
        "overall_acceptance": (total_acc / total) if total else 0.0,
        # Intra-group swaps have log A == 0 by construction, so the pairing
        # helper is supposed to never propose one.
        "intra_group_proposals": intra_group,
        "by_interface": {
            f"{g}-{h}": {
                "n": n_by_iface[(g, h)],
                "accepted": acc_by_iface[(g, h)],
                "rate": acc_by_iface[(g, h)] / n_by_iface[(g, h)],
            }
            for (g, h) in sorted(n_by_iface)
        },
        f"interface_{args.interface}_{args.interface + 1}_by_slot": {
            str(slot): {
                "n": n_by_slot[slot],
                "accepted": acc_by_slot[slot],
                "rate": acc_by_slot[slot] / n_by_slot[slot] if n_by_slot[slot] else 0.0,
            }
            for slot in sorted(n_by_slot)
        },
    }

    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print(f"checkpoint {report['checkpoint']} round={report['completed_round']}")
    print(f"{report['n_slots']} slots / {report['n_groups']} groups")
    print(
        f"exchange proposals={report['n_exchange_events']} "
        f"acceptance={report['overall_acceptance']:.3f} "
        f"intra_group_proposals={report['intra_group_proposals']}"
    )
    print("\nper interface:")
    for key, val in report["by_interface"].items():
        print(f"  r{key:<8} n={val['n']:<6} accepted={val['accepted']:<6} rate={val['rate']:.3f}")
    by_slot = report[f"interface_{args.interface}_{args.interface + 1}_by_slot"]
    if by_slot:
        print(f"\ninterface r{args.interface}-r{args.interface + 1} by base walker slot:")
        for slot, val in by_slot.items():
            print(f"  slot {slot:<4} n={val['n']:<6} accepted={val['accepted']:<6} rate={val['rate']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
