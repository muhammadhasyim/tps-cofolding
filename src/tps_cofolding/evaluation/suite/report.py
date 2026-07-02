"""Orchestrate basin CVs and Task 1 metrics into per-case metrics.json.

Implements the TPS-OPES Evaluation Suite plan, Section 3 (basins/report wiring).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from tps_cofolding.evaluation.suite import basins as _basins
from tps_cofolding.evaluation.suite import landscape as _landscape
from tps_cofolding.evaluation.suite import precision as _precision
from tps_cofolding.evaluation.suite import ranking as _ranking
from tps_cofolding.evaluation.suite import recall as _recall
from tps_cofolding.evaluation.suite.config import BenchmarkCase
from tps_cofolding.paths import repo_root as get_repo_root
from tps_cofolding.paths import resolve_repo_path
from tps_cofolding.physics.bias.reweighting import is_uniform_weights
from tps_cofolding.utils.json_serialize import to_jsonable

__all__ = [
    "compute_case_metrics",
    "write_case_metrics_json",
]


def _resolve_hit_mask(
    case: BenchmarkCase,
    cv_values: dict[str, np.ndarray],
    basin_masks: dict[str, np.ndarray],
) -> tuple[np.ndarray | None, float | None]:
    """Return (hit_mask, tau) for the configured target state."""
    if case.target_state is None:
        return None, None
    rmsd_key = f"rmsd_to_{case.target_state}"
    if rmsd_key in cv_values:
        tau = float(
            case.thresholds.get(
                "tau_rmsd_nm",
                case.thresholds.get("tau_rmsd", 0.25),
            )
        )
        return cv_values[rmsd_key] <= tau, tau
    if case.target_state in basin_masks:
        return basin_masks[case.target_state], None
    return None, None


def compute_case_metrics(
    case: BenchmarkCase,
    terminal_coords_ang: np.ndarray,
    opes_weights: np.ndarray | None = None,
    scores: np.ndarray | None = None,
    pb_valid: np.ndarray | None = None,
    lddt_pli: np.ndarray | None = None,
    opes_fes: Any | None = None,
    *,
    sample_cvs: np.ndarray | None = None,
    cv_names: list[str] | tuple[str, ...] | None = None,
    reweighting: dict[str, Any] | None = None,
    repo_root: Path | str | None = None,
) -> dict[str, Any]:
    """Compute the full metrics dict for one benchmark case.

    Pure orchestration, no I/O except loading reference structures / the
    reference FES npz (both via existing helpers).
    """
    references = _basins.load_case_references(case, repo_root=repo_root)
    terminal = np.asarray(terminal_coords_ang, dtype=np.float64)
    if terminal.ndim == 2:
        terminal = terminal[None]
    n = int(terminal.shape[0])

    computed_cvs = _basins.compute_case_cv_values(terminal, case, references)
    stored_cvs: dict[str, np.ndarray] | None = None
    if sample_cvs is not None and cv_names is not None:
        cvs = np.asarray(sample_cvs, dtype=np.float64)
        if cvs.ndim == 1:
            cvs = cvs.reshape(-1, 1)
        if cvs.shape[0] != n:
            raise ValueError(
                f"sample_cvs rows {cvs.shape[0]} != n_terminal {n}"
            )
        stored_cvs = _basins.cv_values_from_stored_sample_cvs(cvs, cv_names)
    cv_values = _basins.merge_stored_and_computed_cvs(stored_cvs, computed_cvs)
    basin_masks = _basins.basin_membership(cv_values, case.basins)

    validity_meta: dict[str, Any] | None = None
    if pb_valid is None and lddt_pli is None:
        from tps_cofolding.evaluation.suite import validity as _validity

        validity_out = _validity.compute_validity_arrays(
            terminal,
            case,
            references,
            repo_root=repo_root,
        )
        pb_valid = validity_out.get("pb_valid")
        lddt_pli = validity_out.get("lddt_pli")
        skipped = validity_out.get("validity_skipped")
        if skipped:
            validity_meta = {"skipped": list(skipped)}

    b = int(case.budget.get("b", 10))
    b_precision = int(case.budget.get("b_precision", b))
    n_boot = int(case.budget.get("n_boot", 1000))

    metrics: dict[str, Any] = {}

    weights = (
        np.asarray(opes_weights, dtype=np.float64).ravel()
        if opes_weights is not None
        else np.ones(n, dtype=np.float64)
    )
    if weights.shape[0] != n:
        raise ValueError(f"opes_weights length {weights.shape[0]} != n_terminal {n}")
    use_weighted = not is_uniform_weights(weights)

    hit_mask, tau = _resolve_hit_mask(case, cv_values, basin_masks)

    # --- Recall ---
    recall: dict[str, Any] | None = None
    if hit_mask is not None:
        k = int(np.sum(hit_mask))
        recall = {
            "success_at_b": _recall.success_at_b(k, n, b),
            "k": k,
            "n": n,
        }
        if tau is not None:
            recall["tau"] = tau
        if use_weighted:
            wstat = _recall.weighted_success_at_b(hit_mask, weights, b, n_boot=n_boot)
            recall["weighted_success_at_b"] = wstat.mean
            recall["weighted_success_at_b_ci"] = [wstat.low, wstat.high]
    metrics["recall"] = recall

    # --- Precision ---
    precision: dict[str, Any] = {
        "basin_membership_counts": {
            name: int(mask.sum()) for name, mask in basin_masks.items()
        },
    }
    if hit_mask is not None:
        if tau is not None and f"rmsd_to_{case.target_state}" in cv_values:
            precision["per_state_precision"] = _precision.per_state_precision(
                cv_values[f"rmsd_to_{case.target_state}"], tau
            )
        elif case.target_state in basin_masks:
            precision["per_state_precision"] = float(basin_masks[case.target_state].mean())
        if use_weighted:
            precision["weighted_per_state_precision"] = _precision.per_state_precision_weighted(
                hit_mask, weights
            )

    if len(case.basins) >= 2:
        basin_names = sorted(case.basins)
        mask_2d = np.column_stack([basin_masks[name] for name in basin_names])
        pops = _precision.thermodynamic_populations(mask_2d, weights)
        precision["thermodynamic_populations"] = {
            name: float(v) for name, v in zip(basin_names, pops)
        }

    if (
        pb_valid is not None
        and lddt_pli is not None
        and hit_mask is not None
    ):
        precision["pb_valid_precision"] = _precision.pb_valid_precision(
            hit_mask,
            pb_valid,
            lddt_pli,
            thr=float(case.thresholds.get("lddt_pli_min", 0.8)),
        )
    metrics["precision"] = precision

    # --- Ranking ---
    ranking: dict[str, Any] | None = None
    if scores is not None and case.target_state is not None:
        rmsd_key = f"rmsd_to_{case.target_state}"
        if rmsd_key in cv_values:
            ranking = _ranking.ranking_decomposition(
                cv_values[rmsd_key],
                scores,
                b,
                n_boot=n_boot,
            )
            if case.target_state in basin_masks:
                ranking["auroc"] = _ranking.ranking_auroc(
                    basin_masks[case.target_state], scores
                )
            else:
                ranking["auroc"] = None
    metrics["ranking"] = ranking

    # --- Landscape ---
    landscape: dict[str, Any] | None = None
    if opes_fes is not None and case.md_reference_fes is not None:
        root = Path(repo_root) if repo_root is not None else get_repo_root()
        ref_path = resolve_repo_path(case.md_reference_fes, root=root)
        if ref_path.is_file():
            landscape = {
                "fes_rmse_kbt": _landscape.fes_rmse_kbt(opes_fes, ref_path),
            }
            if case.basins and len(case.basins) >= 2:
                landscape["population_js"] = _landscape.population_js_from_fes(
                    opes_fes,
                    ref_path,
                    case.basins,
                )
                basin_names = sorted(case.basins)[:2]
                a_ranges = case.basins[basin_names[0]]
                b_ranges = case.basins[basin_names[1]]

                def _centroid(ranges: dict) -> tuple[float, float]:
                    if opes_fes.cv_x in ranges:
                        lo, hi = ranges[opes_fes.cv_x]
                        cx = (float(lo) + float(hi)) / 2.0
                    else:
                        cx = float(np.mean(opes_fes.x_centres))
                    if opes_fes.cv_y in ranges:
                        lo, hi = ranges[opes_fes.cv_y]
                        cy = (float(lo) + float(hi)) / 2.0
                    else:
                        cy = float(np.mean(opes_fes.y_centres))
                    return cx, cy

                barrier = _landscape.barrier_error(
                    opes_fes,
                    ref_path,
                    _centroid(a_ranges),
                    _centroid(b_ranges),
                )
                landscape["barrier_error_kbt"] = barrier.get("error_kbt")
    metrics["landscape"] = landscape

    if reweighting is not None:
        metrics["reweighting"] = dict(reweighting)

    if validity_meta is not None:
        metrics["validity"] = validity_meta

    metrics["case_id"] = case.id
    metrics["tier"] = case.tier
    metrics["n_terminal_samples"] = n
    metrics["budget"] = {"b": b, "b_precision": b_precision, "n_boot": n_boot}
    metrics["stratification"] = dict(case.stratification)

    return metrics


def write_case_metrics_json(metrics: dict[str, Any], output_dir: Path | str) -> Path:
    """Write metrics.json into output_dir, converting numpy types to native JSON types."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "metrics.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(to_jsonable(metrics), fh, indent=2, sort_keys=True)
    return out_path
