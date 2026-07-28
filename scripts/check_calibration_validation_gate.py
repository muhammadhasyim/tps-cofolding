#!/usr/bin/env python3
"""Pre-flight validation gate for calibrated OPES score-tempering cells.

Gate (plan Phase 5):
  * per-replica post-transient ESS/n >= ess_min (default 0.05)
  * grid_coverage_fraction >= coverage_min (default 0.80)

Example::

    pixi run python scripts/check_calibration_validation_gate.py \\
        --run-dir outputs/calibration_validation/boltz2/chignolin
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from tps_cofolding.evaluation.tps.oneopes_cv_dump import (
    ess_diagnostics_from_log_weights,
    grid_coverage_fraction,
)
from tps_cofolding.evaluation.tps.oneopes_fes import reweight_log_weights_for_samples

_STEP_RE = re.compile(r"step_(\d+)")


def _latest_dump(run_dir: Path) -> tuple[int, dict]:
    cps = sorted(
        [p for p in run_dir.glob("checkpoints/step_*") if p.is_dir()],
        key=lambda p: int(_STEP_RE.search(p.name).group(1))  # type: ignore[union-attr]
        if _STEP_RE.search(p.name)
        else -1,
    )
    for cp in reversed(cps):
        path = cp / "all_replicas_cv_dump.json"
        if path.is_file():
            step = int(_STEP_RE.search(cp.name).group(1))  # type: ignore[union-attr]
            return step, json.loads(path.read_text())
    raise FileNotFoundError(f"no all_replicas_cv_dump.json under {run_dir}/checkpoints")


def evaluate_validation_gate(
    run_dir: Path,
    *,
    ess_min: float = 0.05,
    coverage_min: float = 0.80,
    kbt0: float = 2.4943398,
    tempering_mode: str = "score_tempering",
) -> tuple[bool, list[str]]:
    """Return (passed, human-readable report lines)."""
    step, dump = _latest_dump(run_dir)
    samples = dump["samples"]
    for row in samples:
        if row.get("frozen_bias_kbt") is not None:
            row["explore_bias_kbt"] = float(row["frozen_bias_kbt"])

    by_rep: dict[int, list] = {}
    for row in samples:
        by_rep.setdefault(int(row["replica_idx"]), []).append(row)

    lines = [f"run={run_dir} checkpoint_step={step}"]
    all_pass = True

    grid_min = dump.get("dump_grid_min")
    grid_max = dump.get("dump_grid_max")
    precomputed = dump.get("grid_coverage_fraction")
    if precomputed is not None:
        coverage = float(precomputed)
        cov_ok = coverage >= float(coverage_min)
        all_pass = all_pass and cov_ok
        lines.append(
            f"  grid_coverage={coverage:.4f} "
            f"(min={coverage_min}) {'PASS' if cov_ok else 'FAIL'}",
        )
        warning = dump.get("grid_coverage_warning")
        if warning:
            lines.append(f"  grid_coverage_note: {warning}")
    elif grid_min is None or grid_max is None:
        lines.append("  grid coverage: FAIL (missing dump_grid_min/max in dump)")
        all_pass = False
        coverage = 0.0
    else:
        cv_2d = np.asarray(
            [row["cv"][:2] for row in samples],
            dtype=np.float64,
        )
        coverage = grid_coverage_fraction(
            cv_2d,
            grid_min=grid_min,
            grid_max=grid_max,
        )
        cov_ok = coverage >= float(coverage_min)
        all_pass = all_pass and cov_ok
        lines.append(
            f"  grid_coverage={coverage:.4f} "
            f"(min={coverage_min}) {'PASS' if cov_ok else 'FAIL'}",
        )

    for rid, rows in sorted(by_rep.items()):
        logw = reweight_log_weights_for_samples(
            rows,
            kbt0=float(kbt0),
            tempering_mode=tempering_mode,
        )
        diag = ess_diagnostics_from_log_weights(logw)
        ess_n = float(diag["post_transient_ess_over_n"])
        ok = ess_n >= float(ess_min)
        all_pass = all_pass and ok
        lines.append(
            f"  replica {rid}: ESS/n_post={ess_n:.4f} "
            f"(min={ess_min}) {'PASS' if ok else 'FAIL'}",
        )

    lines.append(f"OVERALL {'PASS' if all_pass else 'FAIL'}")
    return all_pass, lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--ess-min", type=float, default=0.05)
    parser.add_argument("--coverage-min", type=float, default=0.80)
    parser.add_argument("--kbt0", type=float, default=2.4943398)
    parser.add_argument("--tempering-mode", type=str, default="score_tempering")
    args = parser.parse_args()

    passed, lines = evaluate_validation_gate(
        args.run_dir,
        ess_min=float(args.ess_min),
        coverage_min=float(args.coverage_min),
        kbt0=float(args.kbt0),
        tempering_mode=str(args.tempering_mode),
    )
    for line in lines:
        print(line)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
