#!/usr/bin/env python3
"""Score completed perturbation-ladder cells → metrics.json, then optional aggregate.

Walks ``{root}/{model}/{target}/`` looking for terminal ensembles. Rejects
placeholder NPZs (via ``score_baseline_run``). Landscape-fidelity is computed
when the target manifest has ``md_reference_fes`` on disk and an OPES FES NPZ
is present; otherwise recall/precision remain the primary metrics.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from tps_cofolding.config.model_registry import READY_MODEL_IDS
from tps_cofolding.config.target_registry import MATRIX_TARGET_IDS, require_target
from tps_cofolding.evaluation.suite.aggregate import (
    collect_metrics_from_dir,
    write_aggregate_report,
    write_baseline_comparison_report,
)
from tps_cofolding.evaluation.suite.baseline_runner import (
    TERMINAL_ENSEMBLE_FILENAME,
    score_baseline_run,
)
from tps_cofolding.evaluation.suite.config import load_benchmark_case
from tps_cofolding.paths import repo_root

logger = logging.getLogger(__name__)


def _find_ensemble(cell: Path) -> Path | None:
    direct = cell / TERMINAL_ENSEMBLE_FILENAME
    if direct.is_file():
        return direct
    matches = list(cell.glob(f"**/{TERMINAL_ENSEMBLE_FILENAME}"))
    return matches[0] if matches else None


def _opes_fes_npz(cell: Path) -> Path | None:
    candidates = [
        cell / "opes_fes.npz",
        cell / "fes" / "opes_kernel_fes.npz",
    ]
    for c in candidates:
        if c.is_file():
            return c
    found = list(cell.glob("**/opes*fes*.npz"))
    return found[0] if found else None


def score_cell(
    cell: Path,
    *,
    target_id: str,
    repo: Path,
) -> Path | None:
    ensemble = _find_ensemble(cell)
    if ensemble is None:
        logger.warning("skip %s: no %s", cell, TERMINAL_ENSEMBLE_FILENAME)
        return None
    run_dir = ensemble.parent
    target = require_target(target_id, root=repo)
    case = load_benchmark_case(target.manifest)
    opes_fes = _opes_fes_npz(cell)
    metrics, metrics_path = score_baseline_run(
        case,
        run_dir,
        repo_root=repo,
        output_dir=cell,
        opes_fes_npz=opes_fes,
    )
    metrics["matrix_model"] = cell.parent.name
    metrics["matrix_target"] = target_id
    metrics["landscape_available"] = metrics.get("landscape") is not None
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    logger.info("scored %s -> %s", cell, metrics_path)
    return metrics_path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Matrix root (default: outputs/perturbation_ladder)",
    )
    p.add_argument("--models", nargs="*", default=list(READY_MODEL_IDS))
    p.add_argument("--targets", nargs="*", default=list(MATRIX_TARGET_IDS))
    p.add_argument(
        "--aggregate",
        action="store_true",
        help="Write aggregate_report.json after scoring",
    )
    p.add_argument("--aggregate-output", type=Path, default=None)
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO)
    repo = repo_root()
    root = args.root or (repo / "outputs" / "perturbation_ladder")
    scored = 0
    for model in args.models:
        for target in args.targets:
            cell = root / model / target
            if not cell.is_dir():
                continue
            try:
                path = score_cell(cell, target_id=target, repo=repo)
            except Exception as exc:  # noqa: BLE001
                logger.error("failed scoring %s: %s", cell, exc)
                continue
            if path is not None:
                scored += 1

    print(f"scored {scored} cells under {root}")
    if args.aggregate:
        out = args.aggregate_output or (root / "aggregate_report.json")
        all_metrics = collect_metrics_from_dir(root)
        write_aggregate_report(all_metrics, out)
        write_baseline_comparison_report(
            all_metrics, out.with_name("baseline_comparison_report.json")
        )
        print(f"wrote {out} (n_cases={len(all_metrics)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
