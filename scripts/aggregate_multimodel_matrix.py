#!/usr/bin/env python3
"""Aggregate multi-model matrix cells into a single JSON/Markdown report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _load_metrics(cell_dir: Path) -> dict | None:
    for name in ("metrics.json", "oneopes_summary.json"):
        path = cell_dir / name
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    ens = cell_dir / "tps_terminal_ensemble.npz"
    if ens.is_file():
        data = np.load(ens)
        return {
            "n_samples": int(data["coords"].shape[0]),
            "sampling_mode": str(data["sampling_mode"]) if "sampling_mode" in data else None,
            "compute_wall_seconds": (
                float(data["compute_wall_seconds"]) if "compute_wall_seconds" in data else None
            ),
        }
    return None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args(argv)

    rows = []
    for method_dir in sorted(args.results_dir.iterdir()):
        if not method_dir.is_dir() or method_dir.name == "state":
            continue
        for system_dir in sorted(method_dir.iterdir()):
            if not system_dir.is_dir():
                continue
            metrics = _load_metrics(system_dir)
            rows.append(
                {
                    "method": method_dir.name,
                    "system": system_dir.name,
                    "has_metrics": metrics is not None,
                    "metrics": metrics,
                }
            )

    out = args.output or (args.results_dir / "aggregate_report.json")
    out.write_text(json.dumps({"n_cells": len(rows), "cells": rows}, indent=2), encoding="utf-8")

    md = args.results_dir / "aggregate_report.md"
    lines = ["# Multi-model matrix aggregate", "", "| Method | System | Status |", "|---|---|---|"]
    for r in rows:
        status = "OK" if r["has_metrics"] else "missing"
        lines.append(f"| {r['method']} | {r['system']} | {status} |")
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out} and {md} ({len(rows)} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
