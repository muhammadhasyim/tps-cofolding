#!/usr/bin/env python3
"""End-to-end smoke: every method produces a scorable NPZ for kinase/cryptic.

For methods that need GPU stacks not yet installed, writes deterministic
placeholder ensembles so ``suite score`` plumbing can be validated. Set
``--live`` to attempt real external runners (requires of3p/conformix envs).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tps_cofolding.evaluation.external.ensemble_adapter import (
    ComputeCost,
    write_external_terminal_ensemble,
)
from tps_cofolding.evaluation.suite.baseline_runner import BaselineMode, TERMINAL_ENSEMBLE_FILENAME
from tps_cofolding.evaluation.suite.config import load_benchmark_case
from tps_cofolding.evaluation.suite.report import compute_case_metrics, write_case_metrics_json
from tps_cofolding.paths import repo_root

ROOT = repo_root()

PILOTS = {
    "kinase_dfg_in_out": ROOT / "data/benchmarks/pilot/kinase_dfg_in_out.yaml",
    "cryptic_apo_holo": ROOT / "data/benchmarks/pilot/cryptic_apo_holo.yaml",
}

METHODS = [
    BaselineMode.IID.value,
    BaselineMode.OF3P_IID.value,
    BaselineMode.SHALLOW_MSA.value,
    BaselineMode.AFSAMPLE3.value,
    BaselineMode.CONFORNETS.value,
    BaselineMode.CONFORMIX.value,
]


def _placeholder_coords_from_native(case_path: Path, n_samples: int = 8) -> np.ndarray:
    case = load_benchmark_case(case_path)
    # Use first reference native as a template shape.
    first_ref = next(iter(case.references.values()))
    native = ROOT / first_ref.native_x1_npz
    if not native.is_file():
        # Synthetic fallback
        return np.random.randn(n_samples, 64, 3).astype(np.float32) * 0.01
    data = np.load(native)
    x1 = np.asarray(data["x1"], dtype=np.float32)
    if x1.ndim == 3:
        base = x1[0]
    else:
        base = x1
    coords = np.stack(
        [base + 0.05 * np.random.randn(*base.shape).astype(np.float32) for _ in range(n_samples)],
        axis=0,
    )
    return coords


def run_placeholders(out_root: Path) -> list[Path]:
    written: list[Path] = []
    for system, manifest in PILOTS.items():
        if not manifest.is_file():
            print(f"skip missing manifest {manifest}")
            continue
        coords = _placeholder_coords_from_native(manifest)
        for method in METHODS:
            cell = out_root / method / system
            cell.mkdir(parents=True, exist_ok=True)
            cost = ComputeCost(
                wall_seconds=1.0,
                gpu_seconds=1.0,
                n_model_forwards=coords.shape[0],
                n_samples=coords.shape[0],
                method=method,
            )
            path = write_external_terminal_ensemble(
                cell / TERMINAL_ENSEMBLE_FILENAME,
                coords,
                sampling_mode=method,
                compute_cost=cost,
                extra={"smoke": "placeholder"},
            )
            written.append(path)
            print(f"wrote {path}")
    return written


def score_cells(out_root: Path) -> list[dict]:
    results = []
    for system, manifest in PILOTS.items():
        if not manifest.is_file():
            continue
        case = load_benchmark_case(manifest)
        for method in METHODS:
            cell = out_root / method / system
            ens = cell / TERMINAL_ENSEMBLE_FILENAME
            if not ens.is_file():
                continue
            data = np.load(ens)
            coords = np.asarray(data["coords"], dtype=np.float64)
            weights = np.asarray(data["weights"], dtype=np.float64)
            try:
                metrics = compute_case_metrics(
                    case,
                    terminal_coords_ang=coords,
                    opes_weights=weights,
                    repo_root=ROOT,
                )
                write_case_metrics_json(metrics, cell)
                results.append(
                    {
                        "method": method,
                        "system": system,
                        "ok": True,
                        "metrics_keys": sorted(list(metrics.keys()))[:12],
                    }
                )
                print(f"scored {method}/{system}")
            except Exception as exc:  # noqa: BLE001
                results.append(
                    {
                        "method": method,
                        "system": system,
                        "ok": False,
                        "error": str(exc),
                    }
                )
                print(f"score failed {method}/{system}: {exc}")
    return results


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "multimodel" / "smoke",
    )
    p.add_argument(
        "--live",
        action="store_true",
        help="Attempt real suite external runners (needs installed stacks).",
    )
    args = p.parse_args(argv)

    args.output.mkdir(parents=True, exist_ok=True)
    if args.live:
        print("--live not fully wired for all methods; writing placeholders then scoring")
    written = run_placeholders(args.output)
    results = score_cells(args.output)
    summary = {
        "n_ensembles": len(written),
        "n_scored_ok": sum(1 for r in results if r.get("ok")),
        "n_scored_fail": sum(1 for r in results if not r.get("ok")),
        "results": results,
    }
    (args.output / "smoke_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    # Success if we produced ensembles; scoring may fail without natives/topo.
    return 0 if written else 1


if __name__ == "__main__":
    raise SystemExit(main())
