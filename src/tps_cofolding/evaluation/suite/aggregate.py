"""Cross-case aggregation of per-case metrics.json files.

Implements TPS-OPES Evaluation Suite Task 5b: tier-level summaries, flat
comparison tables, and optional deltas vs published reference numbers.

Published reference placeholders (``PUBLISHED_REFERENCE``):

- ``multistate``: ConforNets benchmark (Nature Structural & Molecular Biology
  2026; arXiv:2604.18559) — ``recall.success_at_b`` to be filled when
  comparable protocol numbers are finalized.
- ``pli_leakage``: Skrinjar et al. protein–ligand leakage benchmark — same.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from tps_cofolding.evaluation.suite._util import get_nested
from tps_cofolding.utils.json_serialize import to_jsonable

__all__ = [
    "PUBLISHED_REFERENCE",
    "collect_metrics_from_dir",
    "compare_to_reference",
    "load_metrics_json",
    "summarize_by_baseline",
    "summarize_by_tier",
    "summarize_table",
    "write_aggregate_report",
    "write_baseline_comparison_report",
]

PUBLISHED_REFERENCE: dict[str, dict[str, float | None]] = {
    "multistate": {"recall.success_at_b": None},
    "pli_leakage": {"recall.success_at_b": None},
}


def _get_nested(mapping: dict[str, Any], dotted_key: str) -> Any:
    return get_nested(mapping, dotted_key)


def load_metrics_json(path: Path | str) -> dict[str, Any]:
    """Load one metrics.json file."""
    metrics_path = Path(path)
    with metrics_path.open(encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"metrics.json must contain a JSON object: {metrics_path}")
    return data


def collect_metrics_from_dir(results_dir: Path | str) -> list[dict[str, Any]]:
    """Recursively find metrics.json under results_dir; return list of dicts with added '_path' key."""
    root = Path(results_dir)
    collected: list[dict[str, Any]] = []
    for metrics_path in sorted(root.rglob("metrics.json")):
        metrics = load_metrics_json(metrics_path)
        metrics["_path"] = str(metrics_path)
        collected.append(metrics)
    return collected


def summarize_by_tier(all_metrics: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Per tier, compute mean recall.success_at_b, mean precision.per_state_precision (skip None)."""
    tier_recall: dict[str, list[float]] = {}
    tier_precision: dict[str, list[float]] = {}

    for case_metrics in all_metrics:
        tier = case_metrics.get("tier")
        if tier is None:
            continue
        tier_key = str(tier)

        success = _get_nested(case_metrics, "recall.success_at_b")
        if success is not None:
            tier_recall.setdefault(tier_key, []).append(float(success))

        precision = _get_nested(case_metrics, "precision.per_state_precision")
        if precision is not None:
            tier_precision.setdefault(tier_key, []).append(float(precision))

    all_tiers = sorted(set(tier_recall) | set(tier_precision))
    summary: dict[str, dict[str, float]] = {}
    for tier_key in all_tiers:
        tier_summary: dict[str, float] = {}
        if tier_key in tier_recall:
            tier_summary["recall.success_at_b"] = float(np.mean(tier_recall[tier_key]))
        if tier_key in tier_precision:
            tier_summary["precision.per_state_precision"] = float(
                np.mean(tier_precision[tier_key])
            )
        summary[tier_key] = tier_summary
    return summary


def summarize_by_baseline(all_metrics: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Per baseline mode, compute mean recall.success_at_b and precision metrics."""
    mode_recall: dict[str, list[float]] = {}
    mode_precision: dict[str, list[float]] = {}

    for case_metrics in all_metrics:
        mode = case_metrics.get("baseline_mode")
        if mode is None:
            continue
        mode_key = str(mode)

        success = _get_nested(case_metrics, "recall.success_at_b")
        if success is not None:
            mode_recall.setdefault(mode_key, []).append(float(success))

        precision = _get_nested(case_metrics, "precision.per_state_precision")
        if precision is not None:
            mode_precision.setdefault(mode_key, []).append(float(precision))

    all_modes = sorted(set(mode_recall) | set(mode_precision))
    summary: dict[str, dict[str, float]] = {}
    for mode_key in all_modes:
        mode_summary: dict[str, float] = {}
        if mode_key in mode_recall:
            mode_summary["recall.success_at_b"] = float(np.mean(mode_recall[mode_key]))
        if mode_key in mode_precision:
            mode_summary["precision.per_state_precision"] = float(
                np.mean(mode_precision[mode_key])
            )
        summary[mode_key] = mode_summary
    return summary


def summarize_table(all_metrics: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flat table rows: case_id, tier, n_terminal_samples, success_at_b, per_state_precision, fes_rmse_kbt, sucos_bin."""
    rows: list[dict[str, Any]] = []
    for case_metrics in all_metrics:
        stratification = case_metrics.get("stratification") or {}
        rows.append(
            {
                "case_id": case_metrics.get("case_id"),
                "tier": case_metrics.get("tier"),
                "n_terminal_samples": case_metrics.get("n_terminal_samples"),
                "success_at_b": _get_nested(case_metrics, "recall.success_at_b"),
                "per_state_precision": _get_nested(
                    case_metrics, "precision.per_state_precision"
                ),
                "fes_rmse_kbt": _get_nested(case_metrics, "landscape.fes_rmse_kbt"),
                "sucos_bin": stratification.get("sucos_bin"),
            }
        )
    return rows


def compare_to_reference(
    summary: dict[str, dict[str, float]],
    reference: dict[str, dict[str, float | None]],
) -> dict[str, dict[str, float]]:
    """Delta table: our_mean - ref_mean per tier per metric."""
    deltas: dict[str, dict[str, float]] = {}
    for tier, tier_summary in summary.items():
        ref_tier = reference.get(tier)
        if ref_tier is None:
            continue
        tier_deltas: dict[str, float] = {}
        for metric, our_mean in tier_summary.items():
            ref_mean = ref_tier.get(metric)
            if ref_mean is None:
                continue
            tier_deltas[metric] = float(our_mean) - float(ref_mean)
        if tier_deltas:
            deltas[tier] = tier_deltas
    return deltas


def write_aggregate_report(
    all_metrics: list[dict[str, Any]],
    output_path: Path | str,
    *,
    include_reference_comparison: bool = True,
) -> Path:
    """Write aggregate_report.json with tier summaries, flat table, optional reference deltas."""
    out_path = Path(output_path)
    tier_summary = summarize_by_tier(all_metrics)
    report: dict[str, Any] = {
        "n_cases": len(all_metrics),
        "tier_summary": tier_summary,
        "table": summarize_table(all_metrics),
    }
    if include_reference_comparison:
        report["reference_comparison"] = compare_to_reference(
            tier_summary, PUBLISHED_REFERENCE
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(to_jsonable(report), fh, indent=2, sort_keys=True)
    return out_path


def write_baseline_comparison_report(
    all_metrics: list[dict[str, Any]],
    output_path: Path | str,
) -> Path:
    """Write baseline_comparison_report.json grouped by baseline_mode."""
    out_path = Path(output_path)
    baseline_summary = summarize_by_baseline(all_metrics)
    report: dict[str, Any] = {
        "n_cases": len(all_metrics),
        "baseline_summary": baseline_summary,
        "table": summarize_table(all_metrics),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(to_jsonable(report), fh, indent=2, sort_keys=True)
    return out_path
