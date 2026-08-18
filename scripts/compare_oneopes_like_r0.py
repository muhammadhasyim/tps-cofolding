#!/usr/bin/env python3
"""Compare r0 20-bin occupancy and CV span for a OneOPES-like probe vs baseline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.analyze_class_ladder_probe import newest_dump
from tps_cofolding.evaluation.tps.fes_box_occupancy import fes_box_bin_occupancy


def r0_cv0(dump: Mapping[str, Any]) -> np.ndarray:
    vals: list[float] = []
    for raw in dump.get("samples") or []:
        if int(raw.get("replica_idx", -1)) != 0:
            continue
        cv = raw.get("cv") or []
        if not cv:
            continue
        vals.append(float(cv[0]))
    return np.asarray(vals, dtype=np.float64)


def summarize_r0(
    dump: Mapping[str, Any],
    *,
    grid_min: float,
    grid_max: float,
    n_bins: int = 20,
) -> dict[str, Any]:
    cv0 = r0_cv0(dump)
    if cv0.size == 0:
        return {
            "n_r0": 0,
            "r0_occupancy": 0.0,
            "cv0_min": None,
            "cv0_max": None,
            "cv0_span": None,
        }
    return {
        "n_r0": int(cv0.size),
        "r0_occupancy": fes_box_bin_occupancy(
            cv0, grid_min=grid_min, grid_max=grid_max, n_bins=n_bins,
        ),
        "cv0_min": float(np.min(cv0)),
        "cv0_max": float(np.max(cv0)),
        "cv0_span": float(np.max(cv0) - np.min(cv0)),
    }


def compare_r0(
    probe_dump: Mapping[str, Any],
    baseline_dump: Mapping[str, Any],
    *,
    grid_min: float,
    grid_max: float,
    n_bins: int = 20,
) -> dict[str, Any]:
    probe = summarize_r0(probe_dump, grid_min=grid_min, grid_max=grid_max, n_bins=n_bins)
    baseline = summarize_r0(
        baseline_dump, grid_min=grid_min, grid_max=grid_max, n_bins=n_bins,
    )
    return {
        "grid_min": float(grid_min),
        "grid_max": float(grid_max),
        "n_bins": int(n_bins),
        "probe": probe,
        "baseline": baseline,
        "occupancy_delta": float(probe["r0_occupancy"] - baseline["r0_occupancy"]),
        "span_delta": (
            None
            if probe["cv0_span"] is None or baseline["cv0_span"] is None
            else float(probe["cv0_span"] - baseline["cv0_span"])
        ),
    }


def _load_dump(path: Path) -> dict[str, Any]:
    if path.is_dir():
        path = newest_dump(path)
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("probe", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--grid-min", type=float, default=2.5)
    parser.add_argument("--grid-max", type=float, default=9.0)
    parser.add_argument("--n-bins", type=int, default=20)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    summary = compare_r0(
        _load_dump(args.probe),
        _load_dump(args.baseline),
        grid_min=args.grid_min,
        grid_max=args.grid_max,
        n_bins=args.n_bins,
    )
    text = json.dumps(summary, indent=2)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
