#!/usr/bin/env python3
"""Derive OPES SIGMA / dump grids from exploration CV dumps (pilot substitute).


Uses replica-0 trajectories in ``all_replicas_cv_dump.json`` to estimate
basin fluctuation widths via rolling std, then prints YAML-ready sigma,
sigma_min, and dump_grid_* recommendations. With ``--from-ablation-iid``
it writes machine-readable ``sigma0`` + sampled-box JSON from each i.i.d.
arm (the unbiased reference OPES asks for).

Example::

    pixi run python scripts/derive_oneopes_sigma_from_checkpoints.py \\
        --run-dir outputs/oneopes/kinase_dfg_score_tempering_prod

    pixi run python scripts/derive_oneopes_sigma_from_checkpoints.py \\
        --from-ablation-iid --out-json outputs/ablation_5x11/derived_sigma0.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.ablation_matrix import TARGETS, decode_pair
from tps_cofolding.evaluation.tps.fes_bandwidth import (
    analysis_grid_from_samples,
    weighted_cv_std,
)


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


def _load_latest_dump(run_dir: Path) -> dict[str, Any]:
    cps = sorted(run_dir.glob("checkpoints/step_*"))
    for cp in reversed(cps):
        path = cp / "all_replicas_cv_dump.json"
        if path.is_file():
            return json.loads(path.read_text())
    raise FileNotFoundError(f"no all_replicas_cv_dump.json under {run_dir}")


def sigma0_from_iid_dump(
    dump: dict[str, Any],
    *,
    pad_frac: float = 0.08,
) -> dict[str, Any]:
    """Weighted std + sampled box from an unbiased (or any) CV dump."""
    names = list(dump.get("dump_cvs") or dump.get("stored_cv_names") or [])
    samples = list(dump.get("samples") or [])
    if not samples:
        raise ValueError("dump has no samples")
    ncv = len(samples[0]["cv"])
    take = min(2, ncv)
    cv = []
    log_w = []
    for row in samples:
        vals = [float(v) for v in row["cv"][:take]]
        if any(not (v == v) for v in vals):
            continue
        cv.append(vals)
        log_w.append(0.0)
    xy = np.asarray(cv, dtype=np.float64)
    lw = np.asarray(log_w, dtype=np.float64)
    sigma0 = weighted_cv_std(xy, lw)
    grid_x, grid_y, n_bins = analysis_grid_from_samples(
        xy, lw, sigma0, pad_frac=float(pad_frac),
    )
    labels = [names[k] if k < len(names) else f"cv{k}" for k in range(take)]
    return {
        "cv_names": labels,
        "sigma0": [float(v) for v in sigma0],
        "sigma_min": [0.2 * float(v) for v in sigma0],
        "grid_min": [grid_x[0], grid_y[0]],
        "grid_max": [grid_x[1], grid_y[1]],
        "n_bins": [int(n_bins), int(n_bins)],
        "n_samples": int(xy.shape[0]),
    }


def derive_ablation_iid_table(*, pad_frac: float = 0.08) -> dict[str, Any]:
    """One record per ablation target with an i.i.d. CV dump."""
    table: dict[str, Any] = {"targets": {}}
    for target in TARGETS:
        cell = decode_pair(target, "iid")
        try:
            dump = _load_latest_dump(cell.output_dir)
        except FileNotFoundError:
            continue
        rec = sigma0_from_iid_dump(dump, pad_frac=pad_frac)
        rec["target"] = target
        rec["run_dir"] = str(cell.output_dir)
        table["targets"][target] = rec
    return table


def _print_run_dir(run_dir: Path, *, window: int, pad: float) -> None:
    dump = _load_latest_dump(run_dir)
    names = list(dump.get("dump_cvs") or dump.get("stored_cv_names") or [])
    rows = sorted(
        [r for r in dump["samples"] if int(r["replica_idx"]) == 0],
        key=lambda r: int(r["mc_step"]),
    )
    if not rows:
        raise SystemExit("no replica-0 samples")
    ncv = len(rows[0]["cv"])
    print(f"run={run_dir} n_r0={len(rows)}")
    sigma: list[float] = []
    gmin: list[float] = []
    gmax: list[float] = []
    for k in range(min(2, ncv)):
        label = names[k] if k < len(names) else f"cv{k}"
        vals = [float(r["cv"][k]) for r in rows]
        rolls = _rolling_std(vals, window=int(window))
        rolls_sorted = sorted(rolls)
        p25 = rolls_sorted[max(0, len(rolls_sorted) // 4)] if rolls_sorted else float(
            statistics.pstdev(vals)
        )
        sig = max(float(p25), 1e-3)
        span = max(vals) - min(vals)
        sig = min(sig, max(0.05 * span, 1e-3))
        sigma.append(sig)
        gmin.append(min(vals) - float(pad))
        gmax.append(max(vals) + float(pad))
        print(
            f"  {label}: range=[{min(vals):.3f},{max(vals):.3f}] "
            f"p25_roll_std={p25:.4f} -> sigma={sig:.4f}"
        )
    print(f"suggested_sigma: {sigma}")
    print(f"suggested_sigma_min: {[0.4 * s for s in sigma]}")
    print(f"suggested_dump_grid_min: {gmin}")
    print(f"suggested_dump_grid_max: {gmax}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--from-ablation-iid", action="store_true")
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--window", type=int, default=20)
    parser.add_argument("--pad", type=float, default=0.2)
    parser.add_argument("--pad-frac", type=float, default=0.08)
    args = parser.parse_args()

    if args.from_ablation_iid:
        table = derive_ablation_iid_table(pad_frac=float(args.pad_frac))
        if args.out_json is None:
            print(json.dumps(table, indent=2))
        else:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(table, indent=2), encoding="utf-8")
            print(f"wrote {args.out_json} ({len(table['targets'])} targets)")
        return

    if args.run_dir is None:
        parser.error("pass --run-dir or --from-ablation-iid")
    _print_run_dir(args.run_dir, window=int(args.window), pad=float(args.pad))
    if args.out_json is not None:
        dump = _load_latest_dump(args.run_dir)
        rec = sigma0_from_iid_dump(dump, pad_frac=float(args.pad_frac))
        rec["run_dir"] = str(args.run_dir)
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        print(f"wrote {args.out_json}")


if __name__ == "__main__":
    main()
