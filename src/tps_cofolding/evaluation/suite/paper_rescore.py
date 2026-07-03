"""Rescore completed TPS+OPES run directories for paper benchmarks."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tps_cofolding.evaluation.suite.config import BenchmarkCase, load_benchmark_case
from tps_cofolding.evaluation.suite.report import compute_case_metrics, write_case_metrics_json
from tps_cofolding.evaluation.tps.opes_fes_estimate import (
    load_opes_kernel_fes_npz,
    postprocess_opes_kernel_fes_from_dir,
)
from tps_cofolding.paths import repo_root as default_repo_root
from tps_cofolding.paths import resolve_repo_path

TERMINAL_ENSEMBLE = "tps_terminal_ensemble.npz"
OPES_STATE = "opes_state.dat"

__all__ = ["find_model_fes_npz", "rescore_run_dir"]


def _resolve_opes_fes(
    case: BenchmarkCase,
    run_dir: Path,
    *,
    repo_root: Path,
) -> object | None:
    """Rebuild OPES kernel FES from STATE when possible; else load saved NPZ."""
    state_path = run_dir / OPES_STATE
    cv_names = tuple(case.cv) if case.cv else ("ligand_rmsd", "ligand_contacts")
    if len(cv_names) < 2:
        cv_names = ("ligand_rmsd", "ligand_contacts")
    cv_x, cv_y = str(cv_names[0]), str(cv_names[1])

    reference_fes = None
    if case.md_reference_fes is not None:
        ref_path = resolve_repo_path(case.md_reference_fes, root=repo_root)
        if ref_path.is_file():
            reference_fes = ref_path

    if state_path.is_file():
        try:
            return postprocess_opes_kernel_fes_from_dir(
                run_dir,
                target_name=case.id,
                cv_x=cv_x,
                cv_y=cv_y,
                cv_names=(cv_x, cv_y),
                reference_fes=reference_fes,
                write_plots=False,
            )
        except (RuntimeError, ValueError, FileNotFoundError, KeyError):
            pass

    fes_npz = find_model_fes_npz(run_dir)
    if fes_npz is not None:
        return load_opes_kernel_fes_npz(fes_npz)
    return None


def find_model_fes_npz(run_dir: Path) -> Path | None:
    """Return the first ``model_fes_*.npz`` in *run_dir*, if any."""
    matches = sorted(run_dir.glob("model_fes_*.npz"))
    return matches[0] if matches else None


def rescore_run_dir(
    manifest: Path,
    run_dir: Path,
    *,
    baseline_mode: str = "enhanced_tps",
    repo_root: Path | None = None,
) -> Path:
    """Recompute metrics.json from terminal ensemble + OPES kernel FES."""
    root = repo_root if repo_root is not None else default_repo_root()
    ensemble_path = run_dir / TERMINAL_ENSEMBLE
    if not ensemble_path.is_file():
        raise FileNotFoundError(f"terminal ensemble not found: {ensemble_path}")

    data = np.load(ensemble_path)
    terminal_coords_ang = np.asarray(data["coords"], dtype=np.float64)
    opes_weights = np.asarray(data["weights"], dtype=np.float64)

    sample_cvs = None
    cv_names = None
    if "sample_cvs" in data:
        sample_cvs = np.asarray(data["sample_cvs"], dtype=np.float64)
    if "cv_names" in data:
        cv_names = [str(x) for x in np.asarray(data["cv_names"]).tolist()]

    reweighting: dict[str, object] | None = None
    if "reweight_method" in data:
        reweighting = {
            "method": str(np.asarray(data["reweight_method"]).item()),
        }
        if "bias_method" in data:
            reweighting["bias_method"] = str(np.asarray(data["bias_method"]).item())
        if "bias_engine" in data:
            reweighting["bias_engine"] = str(np.asarray(data["bias_engine"]).item())
        reweighting["n_colvar_rows"] = int(data["coords"].shape[0])

    opes_fes = None
    case = load_benchmark_case(manifest)
    opes_fes = _resolve_opes_fes(case, run_dir, repo_root=root)

    metrics = compute_case_metrics(
        case,
        terminal_coords_ang,
        opes_weights=opes_weights,
        opes_fes=opes_fes,
        sample_cvs=sample_cvs,
        cv_names=cv_names,
        reweighting=reweighting,
        repo_root=root,
    )
    metrics["baseline_mode"] = baseline_mode
    return write_case_metrics_json(metrics, run_dir)
