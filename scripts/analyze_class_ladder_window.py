#!/usr/bin/env python3
"""Swap / overlap / MBAR QC for a class-ladder hot-window cell."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.analyze_class_ladder_probe import newest_dump
from scripts.generate_stochastic_heun_dense_yamls import SYSTEM_SPECS
from tps_cofolding.evaluation.tps.mbar_states import solve_pooled_mbar
from tps_cofolding.evaluation.tps.oneopes_fes import (
    filter_replica_samples,
    write_pooled_reweight_fes,
)

_SWAP_RE = re.compile(r"MC round (\d+) .* swap=([0-9.]+) swap_recent=([0-9.]+)")

GRID: dict[str, dict[str, float]] = {
    "chignolin": {"grid_min": 2.5, "grid_max": 9.0, "sigma": 0.12},
    "mek1": {"grid_min": 0.0, "grid_max": 5.0, "sigma": 0.15},
    "cryptic": {"grid_min": 0.0, "grid_max": 2.5, "sigma": 0.15},
    "1a9u": {"grid_min": 0.0, "grid_max": 2.5, "sigma": 0.15},
    "kinase": {"grid_min": 0.0, "grid_max": 4.0, "sigma": 0.15},
}


def parse_swap(log_path: Path) -> dict[str, float | int | None]:
    last: dict[str, float | int | None] = {
        "round": None,
        "swap": None,
        "swap_recent": None,
    }
    if not log_path.is_file():
        return last
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = _SWAP_RE.search(line)
        if match:
            last = {
                "round": int(match.group(1)),
                "swap": float(match.group(2)),
                "swap_recent": float(match.group(3)),
            }
    return last


def _adjacent_overlaps(overlap: np.ndarray) -> list[float]:
    return [float(overlap[i, i + 1]) for i in range(overlap.shape[0] - 1)]


def _plot_fes(grid: np.ndarray, fes: np.ndarray, out: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    ax.plot(grid, fes, color="C0", lw=1.8)
    ax.set_xlabel("CV")
    ax.set_ylabel("F / kT")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def analyze_window(
    run_dir: Path,
    *,
    system: str,
    log_path: Path | None = None,
) -> dict[str, Any]:
    spec = SYSTEM_SPECS[system]
    grid = GRID[system]
    dump_path = newest_dump(run_dir)
    dump = json.loads(dump_path.read_text(encoding="utf-8"))
    rows = filter_replica_samples(dump.get("samples") or [])
    ladder = list(dump.get("replica_ladder") or [])
    if not rows or not ladder:
        raise ValueError(f"{dump_path} missing samples or replica_ladder")

    result = solve_pooled_mbar(rows, ladder=ladder)
    adj = _adjacent_overlaps(result.overlap)
    isolated_cold = bool(adj and adj[0] <= 1e-12 and abs(float(ladder[0].get("score_scale", 1.0)) - 1.0) < 1e-9)
    hot_adj = adj[1:] if isolated_cold else adj
    hot_min = min(hot_adj) if hot_adj else 1.0

    fes_path = run_dir / "all_replicas_mbar_fes.json"
    write_pooled_reweight_fes(
        rows,
        out_path=fes_path,
        cv_index=0,
        kbt=1.0,
        sigma=grid["sigma"],
        grid_min=grid["grid_min"],
        grid_max=grid["grid_max"],
        n_bins=100,
        burnin_fraction=0.4,
        tempering_mode="score_tempering",
        estimator="mbar",
        replica_ladder=ladder,
    )
    fes = json.loads(fes_path.read_text(encoding="utf-8"))
    _plot_fes(
        np.asarray(fes["grid_cv"], dtype=float),
        np.asarray(fes["fes_kbt"], dtype=float),
        run_dir / "all_replicas_mbar_fes.png",
        f"{system} window MBAR (all rungs)",
    )

    hot_fes_path = None
    hot_ess = None
    if isolated_cold:
        hot_rows = [row for row in rows if int(getattr(row, "replica_idx", 0)) > 0]
        hot_ladder = ladder[1:]
        hot = solve_pooled_mbar(hot_rows, ladder=hot_ladder)
        hot_ess = float(hot.ess_over_n)
        hot_fes_path = run_dir / "all_replicas_mbar_fes_hot.json"
        write_pooled_reweight_fes(
            hot_rows,
            out_path=hot_fes_path,
            cv_index=0,
            kbt=1.0,
            sigma=grid["sigma"],
            grid_min=grid["grid_min"],
            grid_max=grid["grid_max"],
            n_bins=100,
            burnin_fraction=0.4,
            tempering_mode="score_tempering",
            estimator="mbar",
            replica_ladder=hot_ladder,
        )
        hot_fes = json.loads(hot_fes_path.read_text(encoding="utf-8"))
        _plot_fes(
            np.asarray(hot_fes["grid_cv"], dtype=float),
            np.asarray(hot_fes["fes_kbt"], dtype=float),
            run_dir / "all_replicas_mbar_fes_hot.png",
            f"{system} window MBAR (hot block)",
        )
        hot_min = min(_adjacent_overlaps(hot.overlap)) if hot.overlap.shape[0] > 1 else 1.0

    swap = parse_swap(log_path) if log_path is not None else {}
    swap_ok = (
        swap.get("swap") is not None
        and 0.15 <= float(swap["swap"]) <= 0.55
    )
    overlap_ok = float(hot_min) > 0.05
    fes_vals = np.asarray(fes.get("fes_kbt") or [], dtype=float)
    fes_ok = bool(fes_vals.size and np.isfinite(fes_vals).all() and float(np.nanmax(fes_vals) - np.nanmin(fes_vals)) > 1.0)

    summary = {
        "system": system,
        "explode_max": spec.explode_max,
        "source_dump": str(dump_path),
        "n_samples": len(rows),
        "n_rungs": len(ladder),
        "gammas": [float(r.get("score_scale", r.get("gamma", 0.0))) for r in ladder],
        "swap": swap,
        "swap_ok": swap_ok,
        "mbar_ess_over_n": float(result.ess_over_n),
        "mbar_overlap_min": float(result.overlap_min),
        "mbar_adjacent_overlaps": adj,
        "isolated_cold_rung": isolated_cold,
        "hot_overlap_min": float(hot_min),
        "hot_mbar_ess_over_n": hot_ess,
        "hot_fes": str(hot_fes_path) if hot_fes_path is not None else None,
        "fes_range_kbt": float(np.nanmax(fes_vals) - np.nanmin(fes_vals)) if fes_vals.size else None,
        "overlap_ok": overlap_ok,
        "fes_ok": fes_ok,
        "passed": bool(swap_ok and overlap_ok and fes_ok),
    }
    out = run_dir / "window_qc.json"
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--system", required=True, choices=sorted(SYSTEM_SPECS))
    parser.add_argument("--log", type=Path, default=None)
    args = parser.parse_args(argv)
    log = args.log or (_REPO / "logs" / "class_ladder_windows" / args.system / "study.log")
    summary = analyze_window(args.run_dir, system=args.system, log_path=log)
    print(json.dumps({k: summary[k] for k in (
        "system", "swap", "swap_ok", "mbar_overlap_min", "hot_overlap_min",
        "mbar_ess_over_n", "fes_range_kbt", "passed",
    )}, indent=2))
    print(f"wrote {args.run_dir / 'window_qc.json'}")
    return 0 if summary["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
