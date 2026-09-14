#!/usr/bin/env python
"""Diff two ``phase_timing.jsonl`` runs and flag shoot-wall regressions.

Usage::

    pixi run python scripts/compare_phase_timing.py \\
        --baseline outputs/profile/of3p_pf0708/shoot_batch_0008/phase_timing.jsonl \\
        --candidate outputs/profile/of3p_pf0708_opt/shoot_batch_0008/phase_timing.jsonl

Exit 1 when the candidate's mean shoot wall is more than ``--threshold``
worse than the baseline (default 10%).
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.10,
        help="relative shoot-wall increase that counts as a regression",
    )
    parser.add_argument("--phase", default="shoot")
    return parser.parse_args(argv)


def load_rounds(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"no rounds in {path}")
    return rows


def phase_wall_ms(rounds: list[dict[str, Any]], phase: str) -> list[float]:
    values: list[float] = []
    for row in rounds:
        payload = (row.get("phases") or {}).get(phase) or {}
        wall = payload.get("wall_ms")
        if wall is None:
            wall = row.get("wall_s", 0.0) * 1000.0 if phase == "shoot" else 0.0
        values.append(float(wall))
    return values


def cpu_overhead_fraction(
    rounds: list[dict[str, Any]],
    phases: tuple[str, ...] = ("collect", "checkpoint"),
) -> float:
    """Share of mean round wall spent in named CPU-side phases."""
    if not rounds:
        raise ValueError("rounds must be non-empty")
    totals = []
    for row in rounds:
        wall_s = float(row.get("wall_s") or 0.0)
        wall_ms = wall_s * 1000.0
        if wall_ms <= 0.0:
            wall_ms = sum(
                float((payload or {}).get("wall_ms") or 0.0)
                for payload in (row.get("phases") or {}).values()
            )
        cpu_ms = sum(phase_wall_ms([row], name)[0] for name in phases)
        totals.append(cpu_ms / wall_ms if wall_ms > 0.0 else 0.0)
    return statistics.fmean(totals)


def compare_runs(
    baseline: list[dict[str, Any]],
    candidate: list[dict[str, Any]],
    *,
    phase: str = "shoot",
    threshold: float = 0.10,
) -> dict[str, Any]:
    """Return mean walls and whether the candidate regressed."""
    if threshold < 0.0:
        raise ValueError(f"threshold must be >= 0; got {threshold}")
    base_vals = phase_wall_ms(baseline, phase)
    cand_vals = phase_wall_ms(candidate, phase)
    base_mean = statistics.fmean(base_vals)
    cand_mean = statistics.fmean(cand_vals)
    delta = cand_mean - base_mean
    relative = delta / base_mean if base_mean > 0.0 else 0.0
    return {
        "phase": phase,
        "baseline_mean_ms": base_mean,
        "candidate_mean_ms": cand_mean,
        "delta_ms": delta,
        "relative": relative,
        "threshold": threshold,
        "regressed": relative > threshold,
        "n_baseline": len(base_vals),
        "n_candidate": len(cand_vals),
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = compare_runs(
        load_rounds(args.baseline),
        load_rounds(args.candidate),
        phase=args.phase,
        threshold=args.threshold,
    )
    print(json.dumps(report, indent=2))
    if report["regressed"]:
        print(
            f"REGRESSION: {args.phase} wall rose "
            f"{report['relative'] * 100:.1f}% "
            f"(threshold {args.threshold * 100:.1f}%)",
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
