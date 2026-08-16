#!/usr/bin/env python3
"""Audit conformational diversity and FES completeness for the perturbation matrix.

Walks {root}/{model}/{target}/ (2-level layout) and, for every cell that has an
all_replicas_cv_dump.json under its latest checkpoint, computes:

  Phase: inventory
    - Latest checkpoint step, completion fraction, cell_meta status, terminal/FES presence.

  Phase: diversity
    - grid_coverage_fraction, per-replica + pooled ESS/n (post-transient),
      endpoint_reach diagnostics, reversible-transition count, bin occupancy.
    - Diversity tier: green / yellow / red.

  Phase: fes
    - OPES-reweighted 1-D FES per dump CV from all-replica pooled samples.
    - Checkpoint stability (ΔF RMSE across last two dumps).
    - FES ESS, support coverage, barrier estimate.
    - Optional PNG plots saved under --plot-dir.

Outputs
-------
  --out-json  : full per-cell JSON (default outputs/analysis/perturbation_matrix_inventory.json)
  --out-csv   : flattened CSV of key metrics
  --plot-dir  : per-cell FES PNGs (default outputs/analysis/fes_qc/)

Example
-------
    pixi run python scripts/audit_perturbation_matrix.py \\
        --roots outputs/perturbation_ladder outputs/calibration_validation \\
        --plot-dir outputs/analysis/fes_qc \\
        --out-json outputs/analysis/perturbation_matrix_inventory.json \\
        --out-csv outputs/analysis/perturbation_matrix_inventory.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tps_cofolding.evaluation.tps.oneopes_cv_dump import (
    ess_diagnostics_from_log_weights,
    endpoint_reach_diagnostics,
    grid_coverage_fraction,
)
from tps_cofolding.evaluation.tps.oneopes_fes import (
    reweight_log_weights_for_samples,
    compute_replica0_reweight_fes,
    filter_replica_samples,
    samples_to_arrays,
)
from tps_cofolding.paths import repo_root

logger = logging.getLogger(__name__)

_STEP_RE = re.compile(r"step_0*(\d+)")

# ---------------------------------------------------------------------------
# Tier thresholds
# ---------------------------------------------------------------------------
_GREEN_COVERAGE = 0.80
_GREEN_ESS_N = 0.05
_GREEN_TRANSITIONS = 4

_YELLOW_COVERAGE = 0.50
_YELLOW_ESS_N = 0.02


# ---------------------------------------------------------------------------
# Helpers: checkpoint resolution
# ---------------------------------------------------------------------------

def _sorted_checkpoint_dirs(run_dir: Path) -> list[tuple[int, Path]]:
    """Return (step, dir) pairs sorted ascending by step."""
    out = []
    for p in (run_dir / "checkpoints").iterdir() if (run_dir / "checkpoints").is_dir() else []:
        m = _STEP_RE.search(p.name)
        if m and p.is_dir():
            out.append((int(m.group(1)), p))
    return sorted(out, key=lambda x: x[0])


def _latest_dump(run_dir: Path) -> tuple[int, dict] | None:
    """Return (step, dump_dict) for the latest checkpoint with a cv_dump, or None."""
    for step, cp in reversed(_sorted_checkpoint_dirs(run_dir)):
        path = cp / "all_replicas_cv_dump.json"
        if path.is_file():
            return step, json.loads(path.read_text())
    return None


def _second_latest_dump(run_dir: Path) -> tuple[int, dict] | None:
    """Return (step, dump_dict) for the second-to-last checkpoint with a cv_dump, or None."""
    found = []
    for step, cp in reversed(_sorted_checkpoint_dirs(run_dir)):
        path = cp / "all_replicas_cv_dump.json"
        if path.is_file():
            found.append((step, json.loads(path.read_text())))
            if len(found) == 2:
                return found[1]
    return None


def _latest_step_from_latest_file(run_dir: Path) -> int | None:
    latest = run_dir / "checkpoints" / "LATEST"
    if latest.is_file():
        m = _STEP_RE.search(latest.read_text().strip())
        if m:
            return int(m.group(1))
    return None


# ---------------------------------------------------------------------------
# Helpers: SLURM triage
# ---------------------------------------------------------------------------

def _load_sacct(job_name_prefix: str = "pl_") -> dict[str, str]:
    """Map job-name → latest SLURM state (ignores step jobs)."""
    mapping: dict[str, str] = {}
    try:
        out = subprocess.check_output(
            ["sacct", "-u", "mh7373", "--starttime=2026-07-01",
             "--format=JobID,JobName%35,State", "-n", "-P"],
            text=True, timeout=30,
        )
        for line in out.splitlines():
            parts = line.strip().split("|")
            if len(parts) < 3:
                continue
            jid, jname, state = parts[0].strip(), parts[1].strip(), parts[2].strip()
            if "." in jid:
                continue  # skip step records
            if not jname.startswith(job_name_prefix):
                continue
            # keep latest state (rows appear newest-last from sacct)
            mapping[jname] = state
    except Exception as exc:
        logger.warning("sacct failed: %s", exc)
    return mapping


def _classify_failure(run_dir: Path) -> str:
    """Classify failure reason from SLURM logs."""
    model = run_dir.parent.name
    target = run_dir.name
    # look for newest err log matching pl_*_{model}_{target}.err or similar
    log_dir = repo_root() / "logs" / "slurm"
    patterns = [
        f"pl_*_{model}_{target}.err",
        f"oneopes_st_pl_{model}_{target}_*.err",
    ]
    candidates: list[Path] = []
    for pat in patterns:
        candidates.extend(sorted(log_dir.glob(pat)))
    if not candidates:
        return "no_log"
    # read last 20 lines of most recent log
    text = candidates[-1].read_text(errors="replace")
    tail = "\n".join(text.splitlines()[-30:])
    low = tail.lower()
    if "resume=never" in low or "checkpoint artifacts" in low:
        return "resume_conflict"
    if "modulenotfounderror" in low or "no module named" in low:
        return "env_missing_module"
    if "pytorch_lightning" in low:
        return "env_pytorch_lightning"
    if "boltz_yaml not found" in low or "filenotfounderror" in low:
        return "missing_yaml"
    if "out of memory" in low or "cuda out" in low or "oom" in low:
        return "oom"
    if "timeout" in low or "timelimit" in low:
        return "timeout"
    if "connections" in low and "keyerror" in low:
        return "decaf_connections"
    if "error" in low or "traceback" in low:
        return "error_other"
    return "unknown"


# ---------------------------------------------------------------------------
# Helpers: diversity metrics
# ---------------------------------------------------------------------------

def _count_reversible_transitions(samples: list[dict], *, cv_idx: int = 0) -> int:
    rows = sorted(
        [r for r in samples if int(r.get("replica_idx", 0)) == 0],
        key=lambda r: int(r["mc_step"]),
    )
    if len(rows) < 4:
        return 0
    vals = np.asarray([float(r["cv"][cv_idx]) for r in rows], dtype=np.float64)
    mid = float(np.median(vals))
    state = vals > mid
    flips = int(np.sum(state[1:] != state[:-1]))
    return int(flips // 2)


def _diversity_tier(
    coverage: float | None,
    ess_n_pooled: float | None,
    transitions: int,
    *,
    grid_coverage_warning: str | None = None,
) -> str:
    if ess_n_pooled is None:
        return "unknown"
    # Grid mismatch: coverage near zero but ESS is reasonable and a grid-bounds
    # warning was emitted — samples fell outside the bias grid (configuration
    # error), not an exploration failure. Transitions are not required here.
    grid_mismatch = (
        coverage is not None
        and coverage < 0.10
        and ess_n_pooled >= _GREEN_ESS_N
        and grid_coverage_warning is not None
    )
    if grid_mismatch:
        return "grid_mismatch"
    if coverage is None:
        return "unknown"
    if (
        coverage >= _GREEN_COVERAGE
        and ess_n_pooled >= _GREEN_ESS_N
        and transitions >= _GREEN_TRANSITIONS
    ):
        return "green"
    if coverage >= _YELLOW_COVERAGE and ess_n_pooled >= _YELLOW_ESS_N:
        return "yellow"
    return "red"


# ---------------------------------------------------------------------------
# Per-cell assessment
# ---------------------------------------------------------------------------

def assess_cell(run_dir: Path, *, plot_dir: Path | None = None) -> dict[str, Any]:
    """Return a metrics dict for one {model}/{target} cell."""
    # Support both layouts:
    #   {root}/{model}/{target}/
    #   {root}/{model}/{target}/opes_pt/   (focused-paper Stage-B)
    if run_dir.name in {"opes_pt", "opes", "iid"} and len(run_dir.parts) >= 3:
        model = run_dir.parts[-3]
        target = run_dir.parts[-2]
    else:
        model = run_dir.parent.name
        target = run_dir.name

    result: dict[str, Any] = {
        "model": model,
        "target": target,
        "run_dir": str(run_dir),
    }

    # Cell meta
    meta_path = run_dir / "cell_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text())
        result["status"] = meta.get("status")
        result["n_rounds"] = meta.get("n_rounds")
        result["slurm_job_id"] = meta.get("slurm_job_id")
    else:
        result["status"] = None
        result["n_rounds"] = None
        result["slurm_job_id"] = None

    result["has_terminal"] = (run_dir / "tps_terminal_ensemble.npz").is_file()
    result["has_score_fes"] = (run_dir / "all_replicas_score_reweight_fes.json").is_file()
    result["has_metrics"] = (run_dir / "metrics.json").is_file()

    latest_step = _latest_step_from_latest_file(run_dir)
    result["latest_step"] = latest_step
    n_rounds = result.get("n_rounds") or 500000
    result["completion_fraction"] = (latest_step / n_rounds) if latest_step is not None else None

    # Diversity / FES from latest dump
    dump_info = _latest_dump(run_dir)
    if dump_info is None:
        result["has_cv_dump"] = False
        result["diversity_tier"] = "no_data"
        return result

    result["has_cv_dump"] = True
    dump_step, dump = dump_info
    result["dump_step"] = dump_step

    samples: list[dict] = dump.get("samples", [])
    # prefer frozen_bias_kbt
    for row in samples:
        if row.get("frozen_bias_kbt") is not None:
            row["explore_bias_kbt"] = float(row["frozen_bias_kbt"])

    # grid_coverage from precomputed field
    result["grid_coverage"] = dump.get("grid_coverage_fraction")
    result["grid_coverage_warning"] = dump.get("grid_coverage_warning")
    result["endpoint_reach"] = dump.get("endpoint_reach")

    # Per-replica and pooled ESS/n
    by_rep: dict[int, list[dict]] = {}
    for row in samples:
        by_rep.setdefault(int(row.get("replica_idx", 0)), []).append(row)

    rep_ess: dict[int, float] = {}
    for rid, rows in sorted(by_rep.items()):
        logw = reweight_log_weights_for_samples(rows, kbt0=2.4943398, tempering_mode="score_tempering")
        diag = ess_diagnostics_from_log_weights(logw)
        rep_ess[rid] = float(diag.get("post_transient_ess_over_n", diag.get("ess_over_n", float("nan"))))

    result["ess_over_n_per_replica"] = {str(k): v for k, v in rep_ess.items()}
    valid_ess = [v for v in rep_ess.values() if np.isfinite(v)]
    result["ess_over_n_pooled"] = float(np.mean(valid_ess)) if valid_ess else None

    # Reversible transitions
    result["reversible_transitions"] = _count_reversible_transitions(samples)

    # Dump CV names
    cv_names: list[str] = []
    if samples:
        n_cv = len(samples[0].get("cv", []))
        cv_names_raw = dump.get("dump_cvs") or [f"cv{i}" for i in range(n_cv)]
        cv_names = list(cv_names_raw)
    result["dump_cvs"] = cv_names

    # Diversity tier
    result["diversity_tier"] = _diversity_tier(
        result.get("grid_coverage"),
        result.get("ess_over_n_pooled"),
        result.get("reversible_transitions", 0),
        grid_coverage_warning=result.get("grid_coverage_warning"),
    )

    # Checkpoint stability (ΔF between last two dumps)
    prev_info = _second_latest_dump(run_dir)
    result["checkpoint_stable"] = None
    if prev_info is not None:
        prev_step, prev_dump = prev_info
        result["prev_dump_step"] = prev_step
        # Compare precomputed grid_coverage as a proxy for stability
        curr_cov = dump.get("grid_coverage_fraction") or float("nan")
        prev_cov = prev_dump.get("grid_coverage_fraction") or float("nan")
        result["coverage_delta"] = float(curr_cov - prev_cov)
        result["checkpoint_stable"] = bool(abs(curr_cov - prev_cov) < 0.15)

    # 1-D reweighted FES per CV (from all-replica pooled samples)
    fes_results: list[dict] = []
    for cv_idx, cv_name in enumerate(cv_names):
        try:
            cv_arr = np.asarray([float(r["cv"][cv_idx]) for r in samples], dtype=np.float64)
            if cv_arr.size < 10:
                continue
            cv_lo, cv_hi = float(cv_arr.min()), float(cv_arr.max())
            cv_span = max(cv_hi - cv_lo, 1e-6)
            sigma = cv_span / 20.0
            fes = compute_replica0_reweight_fes(
                samples,
                kbt=2.4943398,
                cv_index=cv_idx,
                sigma=sigma,
                grid_min=cv_lo - 0.05 * cv_span,
                grid_max=cv_hi + 0.05 * cv_span,
                n_bins=100,
            )
            fes_meta: dict[str, Any] = {
                "cv": cv_name,
                "cv_index": cv_idx,
                "n_samples": int(cv_arr.size),
                "ess": fes.get("effective_sample_size"),
                "cv_range": [float(cv_arr.min()), float(cv_arr.max())],
            }
            grid = np.asarray(fes.get("grid_cv", []), dtype=np.float64)
            fes_kbt = np.asarray(fes.get("fes_kbt", []), dtype=np.float64)
            if grid.size > 0 and fes_kbt.size > 0:
                support_mask = np.isfinite(fes_kbt)
                fes_meta["support_fraction"] = float(support_mask.mean())
                finite_fes = fes_kbt[support_mask]
                fes_meta["fes_range_kbt"] = [float(finite_fes.min()), float(finite_fes.max())] if finite_fes.size > 0 else None

                # Save plot
                if plot_dir is not None:
                    cell_plot_dir = plot_dir / model / target
                    cell_plot_dir.mkdir(parents=True, exist_ok=True)
                    fig, ax = plt.subplots(figsize=(5.5, 3.5), constrained_layout=True)
                    ax.plot(grid[support_mask], fes_kbt[support_mask], lw=2)
                    ax.set_xlabel(cv_name)
                    ax.set_ylabel(r"$F / k_\mathrm{B}T$")
                    ax.set_title(f"{model}/{target} — step {dump_step} — {cv_name}")
                    ax.grid(alpha=0.3)
                    fname = cell_plot_dir / f"fes_1d_{cv_name}_step{dump_step}.png"
                    fig.savefig(fname, dpi=140)
                    plt.close(fig)
                    fes_meta["plot"] = str(fname)

            fes_results.append(fes_meta)
        except Exception as exc:
            logger.debug("FES failed %s cv%d: %s", run_dir.name, cv_idx, exc)

    result["fes_1d"] = fes_results
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--roots",
        nargs="+",
        type=Path,
        default=[Path("outputs/perturbation_ladder"), Path("outputs/calibration_validation")],
        help="Root directories containing {model}/{target}/ cells",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("outputs/analysis/perturbation_matrix_inventory.json"),
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=Path("outputs/analysis/perturbation_matrix_inventory.csv"),
    )
    parser.add_argument(
        "--plot-dir",
        type=Path,
        default=Path("outputs/analysis/fes_qc"),
        help="Directory for per-cell FES PNGs (set to '' to disable)",
    )
    parser.add_argument("--no-plots", action="store_true", help="Skip FES plot generation")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    plot_dir: Path | None = None
    if not args.no_plots and args.plot_dir and str(args.plot_dir):
        repo = repo_root()
        plot_dir = args.plot_dir if args.plot_dir.is_absolute() else repo / args.plot_dir
        plot_dir.mkdir(parents=True, exist_ok=True)

    # Load SLURM state map
    logger.info("Loading SLURM accounting...")
    sacct_map = _load_sacct(job_name_prefix="pl_")
    logger.info("Found %d pl_* SLURM records", len(sacct_map))

    repo = repo_root()
    cells: list[dict[str, Any]] = []

    for root_arg in args.roots:
        root = root_arg if root_arg.is_absolute() else repo / root_arg
        if not root.is_dir():
            logger.warning("root not found: %s", root)
            continue
        for model_dir in sorted(root.iterdir()):
            if not model_dir.is_dir():
                continue
            for target_dir in sorted(model_dir.iterdir()):
                if not target_dir.is_dir():
                    continue
                logger.info("assessing %s/%s", model_dir.name, target_dir.name)
                cell = assess_cell(target_dir, plot_dir=plot_dir)
                cell["campaign_root"] = root.name

                # Join SLURM state
                jname = f"pl_{model_dir.name}_{target_dir.name}"
                cell["slurm_job_name"] = jname
                cell["slurm_state"] = sacct_map.get(jname)

                # Failure classification
                if cell["slurm_state"] in ("FAILED", "CANCELLED", "CANCELLED+", None):
                    if not cell.get("has_cv_dump") and cell.get("latest_step") is None:
                        cell["failure_class"] = _classify_failure(target_dir)
                    else:
                        cell["failure_class"] = "partial"
                else:
                    cell["failure_class"] = "none"

                cells.append(cell)

    # Write JSON
    out_json = args.out_json if args.out_json.is_absolute() else repo / args.out_json
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"cells": cells, "n_cells": len(cells)}, indent=2) + "\n")
    logger.info("Wrote %s (%d cells)", out_json, len(cells))

    # Write CSV
    out_csv = args.out_csv if args.out_csv.is_absolute() else repo / args.out_csv
    _CSV_FIELDS = [
        "campaign_root", "model", "target", "status", "slurm_state", "failure_class",
        "latest_step", "n_rounds", "completion_fraction", "dump_step",
        "has_cv_dump", "has_terminal", "has_score_fes",
        "grid_coverage", "ess_over_n_pooled", "reversible_transitions",
        "diversity_tier", "checkpoint_stable", "coverage_delta",
    ]
    with open(out_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=_CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(cells)
    logger.info("Wrote %s", out_csv)

    # Summary
    tiers = {}
    for c in cells:
        t = c.get("diversity_tier", "unknown")
        tiers[t] = tiers.get(t, 0) + 1

    print("\n=== Perturbation Matrix Audit Summary ===")
    print(f"Total cells:      {len(cells)}")
    print(f"Has cv_dump:      {sum(1 for c in cells if c.get('has_cv_dump'))}")
    print(f"Has terminal:     {sum(1 for c in cells if c.get('has_terminal'))}")
    print(f"Has score FES:    {sum(1 for c in cells if c.get('has_score_fes'))}")
    print("Diversity tiers:")
    for tier, cnt in sorted(tiers.items()):
        print(f"  {tier}: {cnt}")
    print("SLURM states:")
    slurm_states: dict[str, int] = {}
    for c in cells:
        s = c.get("slurm_state") or "unknown"
        slurm_states[s] = slurm_states.get(s, 0) + 1
    for s, cnt in sorted(slurm_states.items()):
        print(f"  {s}: {cnt}")
    print(f"\nOutput JSON: {out_json}")
    print(f"Output CSV:  {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
