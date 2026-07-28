#!/usr/bin/env python3
"""Conformational coverage report for focused-paper campaign cells."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from tps_cofolding.evaluation.suite.config import load_benchmark_case
from tps_cofolding.evaluation.suite.recall import both_states_coverage, success_at_b
from tps_cofolding.paths import repo_root


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _grid_bin_occupancy(
    samples: np.ndarray,
    *,
    grid_min: np.ndarray,
    grid_max: np.ndarray,
    n_bins: tuple[int, ...],
) -> float:
    if samples.size == 0:
        return 0.0
    mins = np.asarray(grid_min, dtype=np.float64)
    maxs = np.asarray(grid_max, dtype=np.float64)
    bins = np.asarray(n_bins, dtype=int)
    hist, _ = np.histogramdd(samples, bins=bins, range=list(zip(mins, maxs, strict=True)))
    occupied = int(np.count_nonzero(hist))
    return float(occupied / hist.size)


def report_cell(run_dir: Path, *, manifest: Path | None = None) -> dict[str, Any]:
    """Summarize coverage metrics for one campaign cell directory."""
    run_dir = run_dir.resolve()
    meta = _load_json(run_dir / "cell_meta.json") or {}
    compute = _load_json(run_dir / "compute_cost.json") or {}
    cv_dump = _load_json(run_dir / "replica0_cv_dump.json") or _load_json(
        run_dir / "all_replicas_cv_dump.json"
    )
    out: dict[str, Any] = {
        "run_dir": str(run_dir),
        "target": meta.get("target"),
        "model": meta.get("model"),
        "sampler": meta.get("sampler"),
        "n_model_forwards": compute.get("n_model_forwards"),
        "wall_seconds": compute.get("wall_seconds"),
    }
    if cv_dump is not None:
        out["grid_coverage_fraction"] = cv_dump.get("grid_coverage_fraction")
        out["effective_sample_size"] = cv_dump.get("effective_sample_size")
        out["n_samples"] = cv_dump.get("n_samples") or cv_dump.get("n_samples_pooled")
        dump = cv_dump.get("dump") or {}
        samples = dump.get("samples")
        grid_min = dump.get("grid_min")
        grid_max = dump.get("grid_max")
        n_bins = dump.get("n_bins")
        if samples is not None and grid_min is not None and grid_max is not None and n_bins is not None:
            arr = np.asarray(samples, dtype=np.float64)
            out["cv_bin_occupancy"] = _grid_bin_occupancy(
                arr,
                grid_min=np.asarray(grid_min, dtype=np.float64),
                grid_max=np.asarray(grid_max, dtype=np.float64),
                n_bins=tuple(int(x) for x in n_bins),
            )
    fes = _load_json(run_dir / "all_replicas_score_reweight_fes.json")
    if fes is not None:
        out["fes_ess"] = fes.get("effective_sample_size")

    if manifest is not None and manifest.is_file():
        case = load_benchmark_case(manifest)
        ens = run_dir / "tps_terminal_ensemble.npz"
        if ens.is_file():
            data = np.load(ens, allow_pickle=True)
            if "sample_cvs" in data:
                cvs = np.asarray(data["sample_cvs"], dtype=np.float64)
                budget = int((case.budget or {}).get("b", 10))
                if case.basins and len(case.basins) >= 2:
                    # multistate: use first CV as RMSD proxy when configured
                    rmsd = cvs[:, 0] if cvs.ndim == 2 else cvs
                    tau = float((case.thresholds or {}).get("tau_rmsd_nm", 0.25))
                    out["both_states_coverage"] = both_states_coverage(
                        rmsd,
                        rmsd,
                        budget=budget,
                        tau=tau,
                    )
                else:
                    rmsd = cvs[:, 0] if cvs.ndim == 2 else cvs
                    tau = float((case.thresholds or {}).get("tau_rmsd_nm", 0.25))
                    out["success_at_b"] = success_at_b(rmsd, budget=budget, tau=tau)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("outputs/focused_paper"),
        help="Campaign output root",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("outputs/focused_paper/analysis/coverage_report.json"),
    )
    args = parser.parse_args()
    base = args.root if args.root.is_absolute() else repo_root() / args.root
    rows: list[dict[str, Any]] = []
    if not base.is_dir():
        print(f"warning: missing root {base}")
    else:
        for model_dir in sorted(base.iterdir()):
            if not model_dir.is_dir():
                continue
            for target_dir in sorted(model_dir.iterdir()):
                if not target_dir.is_dir():
                    continue
                for sampler_dir in sorted(target_dir.iterdir()):
                    if not sampler_dir.is_dir():
                        continue
                    manifest = None
                    meta = _load_json(sampler_dir / "cell_meta.json")
                    if meta and meta.get("manifest"):
                        manifest = Path(str(meta["manifest"]))
                    rows.append(report_cell(sampler_dir, manifest=manifest))
    payload = {"cells": rows, "n_cells": len(rows)}
    out_path = args.out_json if args.out_json.is_absolute() else repo_root() / args.out_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_path} ({len(rows)} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
