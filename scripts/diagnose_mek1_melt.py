#!/usr/bin/env python3
"""Diagnose first-order-like melt from an OneOPES ``all_replicas_cv_dump.json``.

Plots (or prints) bound fraction, median CVs, path-action proxy Q, and swap
rate versus gamma. Intended for MEK1 MW ladders; works on any dump that
includes replica gamma metadata in ``samples`` or ``replica_ladder``.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


def _load_dump(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _newest_cv_dump(run_dir: Path) -> Path:
    ck_root = run_dir / "checkpoints"
    candidates = sorted(
        ck_root.glob("step_*/all_replicas_cv_dump.json"),
        key=lambda p: int(p.parent.name.split("_")[-1]),
    )
    if not candidates:
        raise FileNotFoundError(f"no all_replicas_cv_dump.json under {ck_root}")
    return candidates[-1]


def _gamma_for_sample(sample: dict[str, Any], ladder: list[dict[str, Any]]) -> float | None:
    if "gamma" in sample:
        return float(sample["gamma"])
    idx = sample.get("replica_idx")
    if idx is None or idx >= len(ladder):
        return None
    entry = ladder[int(idx)]
    for key in ("gamma", "score_scale", "score_gamma"):
        if key in entry:
            return float(entry[key])
    return None


def _bound_fraction(rows: list[dict[str, Any]], *, pocket_idx: int, cutoff: float) -> float:
    if not rows:
        return math.nan
    bound = 0
    for row in rows:
        cv = row.get("cv")
        if not cv or len(cv) <= pocket_idx:
            continue
        if float(cv[pocket_idx]) <= cutoff:
            bound += 1
    return bound / len(rows)


def summarize_melt(
    dump: dict[str, Any],
    *,
    pocket_idx: int = 0,
    bound_cutoff: float = 1.5,
    contacts_idx: int = 1,
) -> dict[str, Any]:
    samples = list(dump.get("samples") or [])
    ladder = list(dump.get("replica_ladder") or [])
    by_gamma: dict[float, list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        gamma = _gamma_for_sample(sample, ladder)
        if gamma is None:
            continue
        by_gamma[round(gamma, 6)].append(sample)

    rows: list[dict[str, Any]] = []
    gammas = sorted(by_gamma.keys(), reverse=True)
    for gamma in gammas:
        bucket = by_gamma[gamma]
        pocket_vals = [
            float(s["cv"][pocket_idx])
            for s in bucket
            if s.get("cv") and len(s["cv"]) > pocket_idx
        ]
        contact_vals = [
            float(s["cv"][contacts_idx])
            for s in bucket
            if s.get("cv") and len(s["cv"]) > contacts_idx
        ]
        rows.append(
            {
                "gamma": gamma,
                "n_samples": len(bucket),
                "bound_fraction": _bound_fraction(
                    bucket,
                    pocket_idx=pocket_idx,
                    cutoff=bound_cutoff,
                ),
                "median_pocket_dist": (
                    sorted(pocket_vals)[len(pocket_vals) // 2] if pocket_vals else math.nan
                ),
                "median_contacts": (
                    sorted(contact_vals)[len(contact_vals) // 2] if contact_vals else math.nan
                ),
                "Q_proxy": float(dump.get("quadratic_action") or math.nan),
            },
        )

    swap_rate = dump.get("recent_swap_fraction")
    if swap_rate is None:
        swap_rate = dump.get("swap_accept_rate")
    return {
        "n_samples_pooled": dump.get("n_samples_pooled"),
        "bound_cutoff": bound_cutoff,
        "rows": rows,
        "recent_swap_fraction": swap_rate,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, nargs="?", default=None)
    parser.add_argument("--dump", type=Path, default=None)
    parser.add_argument("--pocket-idx", type=int, default=0)
    parser.add_argument("--bound-cutoff", type=float, default=1.5)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    dump_path = args.dump
    if dump_path is None:
        if args.run_dir is None:
            raise SystemExit("provide run_dir or --dump")
        dump_path = _newest_cv_dump(args.run_dir)

    summary = summarize_melt(
        _load_dump(dump_path),
        pocket_idx=int(args.pocket_idx),
        bound_cutoff=float(args.bound_cutoff),
    )
    text = json.dumps(summary, indent=2)
    print(text)
    if args.out is not None:
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
