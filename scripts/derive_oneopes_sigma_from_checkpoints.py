#!/usr/bin/env python3
"""Derive OPES SIGMA / dump grids from exploration CV dumps (pilot substitute).


Uses replica-0 trajectories in ``all_replicas_cv_dump.json`` to estimate
basin fluctuation widths via rolling std, then prints YAML-ready sigma,
sigma_min, and dump_grid_* recommendations.

Example::

    pixi run python scripts/derive_oneopes_sigma_from_checkpoints.py \\
        --run-dir outputs/oneopes/kinase_dfg_score_tempering_prod
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def _rolling_std(values: list[float], *, window: int = 20) -> list[float]:
    out: list[float] = []
    if len(values) < 5:
        return out
    step = max(1, window)
    for start in range(0, max(1, len(values) - window + 1), step):
        chunk = values[start : start + window]
        if len(chunk) >= 5:
            out.append(float(statistics.pstdev(chunk)))
    return out


def _load_latest_dump(run_dir: Path) -> dict:
    cps = sorted(run_dir.glob("checkpoints/step_*"))
    for cp in reversed(cps):
        path = cp / "all_replicas_cv_dump.json"
        if path.is_file():
            return json.loads(path.read_text())
    raise FileNotFoundError(f"no all_replicas_cv_dump.json under {run_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--window", type=int, default=20)
    parser.add_argument("--pad", type=float, default=0.2)
    args = parser.parse_args()

    dump = _load_latest_dump(args.run_dir)
    names = list(dump.get("dump_cvs") or dump.get("stored_cv_names") or [])
    rows = sorted(
        [r for r in dump["samples"] if int(r["replica_idx"]) == 0],
        key=lambda r: int(r["mc_step"]),
    )
    if not rows:
        raise SystemExit("no replica-0 samples")
    ncv = len(rows[0]["cv"])
    print(f"run={args.run_dir} n_r0={len(rows)}")
    sigma: list[float] = []
    gmin: list[float] = []
    gmax: list[float] = []
    for k in range(min(2, ncv)):
        label = names[k] if k < len(names) else f"cv{k}"
        vals = [float(r["cv"][k]) for r in rows]
        rolls = _rolling_std(vals, window=int(args.window))
        rolls_sorted = sorted(rolls)
        p25 = rolls_sorted[max(0, len(rolls_sorted) // 4)] if rolls_sorted else float(
            statistics.pstdev(vals)
        )
        sig = max(float(p25), 1e-3)
        # Cap aggressive overestimate from still-biased exploration drift.
        span = max(vals) - min(vals)
        sig = min(sig, max(0.05 * span, 1e-3))
        sigma.append(sig)
        gmin.append(min(vals) - float(args.pad))
        gmax.append(max(vals) + float(args.pad))
        print(
            f"  {label}: range=[{min(vals):.3f},{max(vals):.3f}] "
            f"p25_roll_std={p25:.4f} -> sigma={sig:.4f}"
        )
    print(f"suggested_sigma: {sigma}")
    print(f"suggested_sigma_min: {[0.4 * s for s in sigma]}")
    print(f"suggested_dump_grid_min: {gmin}")
    print(f"suggested_dump_grid_max: {gmax}")


if __name__ == "__main__":
    main()
