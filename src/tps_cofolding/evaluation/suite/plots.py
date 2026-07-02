"""Coverage-curve and cross-baseline plotting for paper Figure 2."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from tps_cofolding.evaluation.suite.aggregate import summarize_table
from tps_cofolding.evaluation.suite.basins import compute_case_cv_values, load_case_references
from tps_cofolding.evaluation.suite.config import BenchmarkCase, load_benchmark_case
from tps_cofolding.evaluation.suite.recall import budget_curve, coverage_curve
from tps_cofolding.paths import repo_root as default_repo_root
from tps_cofolding.utils.json_serialize import to_jsonable

__all__ = [
    "build_coverage_curves_from_run",
    "collect_baseline_coverage_curves",
    "plot_baseline_coverage_figure",
    "write_coverage_curves_json",
]


def _default_b_grid(n_terminal: int, *, b_max: int | None = None) -> np.ndarray:
    upper = int(b_max if b_max is not None else min(n_terminal, 50))
    upper = max(upper, 1)
    return np.arange(1, upper + 1, dtype=np.int64)


def _default_tau_grid(tau: float) -> np.ndarray:
    return np.linspace(0.05, max(tau * 2.0, 0.5), 20, dtype=np.float64)


def build_coverage_curves_from_run(
    case: BenchmarkCase,
    run_dir: Path | str,
    *,
    repo_root: Path | None = None,
    b_max: int | None = None,
) -> dict[str, Any]:
    """Compute success@B vs B and vs tau from a terminal ensemble NPZ."""
    root = repo_root if repo_root is not None else default_repo_root()
    ensemble_path = Path(run_dir) / "tps_terminal_ensemble.npz"
    if not ensemble_path.is_file():
        raise FileNotFoundError(f"terminal ensemble not found: {ensemble_path}")

    data = np.load(ensemble_path)
    coords = np.asarray(data["coords"], dtype=np.float64)
    references = load_case_references(case, repo_root=root)
    tau = float(case.thresholds.get("tau_rmsd_nm", 0.25))
    target = case.target_state or next(iter(references))
    cv_values = compute_case_cv_values(coords, case, references)
    rmsd = cv_values[f"rmsd_to_{target}"]

    b_grid = _default_b_grid(coords.shape[0], b_max=b_max)
    tau_grid = _default_tau_grid(tau)
    budget_b = int(case.budget.get("b", 10))

    baseline_mode = None
    if "sampling_mode" in data:
        baseline_mode = str(np.asarray(data["sampling_mode"]).item())

    return {
        "case_id": case.id,
        "baseline_mode": baseline_mode,
        "target_state": target,
        "tau_rmsd_nm": tau,
        "n_terminal_samples": int(coords.shape[0]),
        "budget_b": budget_b,
        "b_grid": b_grid.tolist(),
        "success_at_b_vs_b": budget_curve(rmsd, b_grid, tau).tolist(),
        "tau_grid_nm": tau_grid.tolist(),
        "success_at_b_vs_tau": coverage_curve(rmsd, budget_b, tau_grid).tolist(),
        "success_at_b_point": float(budget_curve(rmsd, np.array([budget_b]), tau)[0]),
    }


def collect_baseline_coverage_curves(
    results_root: Path | str,
    *,
    manifest_dir: Path | str | None = None,
    repo_root: Path | None = None,
) -> list[dict[str, Any]]:
    """Walk ``results_root`` for baseline runs and compute coverage curves."""
    root = Path(results_root)
    manifest_root = Path(manifest_dir) if manifest_dir is not None else default_repo_root() / "data/benchmarks"
    curves: list[dict[str, Any]] = []

    for metrics_path in sorted(root.rglob("metrics.json")):
        with metrics_path.open(encoding="utf-8") as fh:
            metrics = json.load(fh)
        case_id = metrics.get("case_id")
        if case_id is None:
            continue
        manifest_candidates = list(manifest_root.rglob(f"{case_id.split('_', 2)[-1] if case_id.startswith('mdd_') else case_id}.yaml"))
        if not manifest_candidates:
            manifest_candidates = list(manifest_root.rglob("*.yaml"))
            manifest_candidates = [p for p in manifest_candidates if load_benchmark_case(p).id == case_id]
        if not manifest_candidates:
            continue
        case = load_benchmark_case(manifest_candidates[0])
        run_dir = metrics_path.parent
        curve = build_coverage_curves_from_run(case, run_dir, repo_root=repo_root)
        curve["baseline_mode"] = metrics.get("baseline_mode", curve.get("baseline_mode"))
        curve["metrics_path"] = str(metrics_path)
        curves.append(curve)
    return curves


def write_coverage_curves_json(
    curves: list[dict[str, Any]],
    output_path: Path | str,
) -> Path:
    """Write coverage curve data for downstream plotting."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "n_curves": len(curves),
        "curves": curves,
        "table": summarize_table(
            [
                {
                    "case_id": c["case_id"],
                    "tier": None,
                    "n_terminal_samples": c["n_terminal_samples"],
                    "recall": {"success_at_b": c["success_at_b_point"]},
                    "precision": None,
                    "stratification": {},
                    "baseline_mode": c.get("baseline_mode"),
                }
                for c in curves
            ]
        ),
    }
    with out.open("w", encoding="utf-8") as fh:
        json.dump(to_jsonable(payload), fh, indent=2, sort_keys=True)
    return out


def plot_baseline_coverage_figure(
    curves: list[dict[str, Any]],
    output_path: Path | str,
    *,
    title: str = "success@B coverage curves",
) -> Path | None:
    """Plot success@B vs B and vs tau, grouped by baseline mode."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    by_mode: dict[str, list[dict[str, Any]]] = {}
    for curve in curves:
        mode = str(curve.get("baseline_mode") or "enhanced_tps")
        by_mode.setdefault(mode, []).append(curve)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax_b, ax_tau = axes

    for mode, mode_curves in sorted(by_mode.items()):
        b_grids = [np.asarray(c["b_grid"], dtype=np.int64) for c in mode_curves]
        b_common = b_grids[0]
        vs_b = np.mean(
            [np.asarray(c["success_at_b_vs_b"], dtype=np.float64) for c in mode_curves],
            axis=0,
        )
        ax_b.plot(b_common, vs_b, marker="o", label=mode)

        tau_grid = np.asarray(mode_curves[0]["tau_grid_nm"], dtype=np.float64)
        vs_tau = np.mean(
            [np.asarray(c["success_at_b_vs_tau"], dtype=np.float64) for c in mode_curves],
            axis=0,
        )
        ax_tau.plot(tau_grid, vs_tau, marker="o", label=mode)

    ax_b.set_xlabel("budget B")
    ax_b.set_ylabel("success@B")
    ax_b.set_title("vs budget")
    ax_b.legend(fontsize=8)
    ax_tau.set_xlabel("tau (nm)")
    ax_tau.set_ylabel(f"success@B (B={curves[0]['budget_b'] if curves else '?'})")
    ax_tau.set_title("vs threshold")
    ax_tau.legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
