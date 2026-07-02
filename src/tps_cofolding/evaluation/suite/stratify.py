"""SuCOS-pocket stratification for benchmark generalization analysis.

Implements Skrinjar-style stratification: group per-case metrics by training-set
similarity (SuCOS-pocket bins) and summarize generalization trends.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from tps_cofolding.evaluation.suite._util import get_nested

__all__ = [
    "SimilarityBin",
    "aggregate_by_sucos_bin",
    "assign_sucos_bin",
    "generalization_slope",
    "parse_sucos_bins",
    "stratify_metrics_by_bin",
]


@dataclass(frozen=True)
class SimilarityBin:
    """Half-open SuCOS similarity interval ``[lo, hi)`` (last bin inclusive at ``hi``)."""

    name: str
    lo: float
    hi: float


def parse_sucos_bins(stratification: dict) -> list[SimilarityBin]:
    """Parse ``stratification['sucos_bins']`` into an ordered list of bins.

    Expected YAML shape::

        stratification:
          sucos_pocket: 0.42
          sucos_bins:
            - {name: low, lo: 0.0, hi: 0.3}
            - {name: mid, lo: 0.3, hi: 0.6}
            - {name: high, lo: 0.6, hi: 1.01}

    Returns ``[]`` if ``sucos_bins`` is absent.
    """
    raw_bins = stratification.get("sucos_bins")
    if raw_bins is None:
        return []
    if not isinstance(raw_bins, list):
        raise ValueError("sucos_bins must be a list")

    bins: list[SimilarityBin] = []
    for idx, entry in enumerate(raw_bins):
        if not isinstance(entry, dict):
            raise ValueError(f"sucos_bins[{idx}] must be a mapping")
        name = entry.get("name")
        lo = entry.get("lo")
        hi = entry.get("hi")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"sucos_bins[{idx}] requires non-empty string name")
        if lo is None or hi is None:
            raise ValueError(f"sucos_bins[{idx}] requires lo and hi")
        bins.append(SimilarityBin(name=name.strip(), lo=float(lo), hi=float(hi)))
    return bins


def assign_sucos_bin(sucos_value: float, bins: list[SimilarityBin]) -> str | None:
    """Return the bin name containing ``sucos_value``, or ``None`` if outside all bins."""
    if not bins:
        return None

    for idx, bin_def in enumerate(bins):
        if idx < len(bins) - 1:
            if bin_def.lo <= sucos_value < bin_def.hi:
                return bin_def.name
        elif bin_def.lo <= sucos_value <= bin_def.hi:
            return bin_def.name
    return None


def _get_nested(mapping: dict[str, Any], dotted_key: str) -> Any:
    return get_nested(mapping, dotted_key)


def stratify_metrics_by_bin(
    case_metrics: dict[str, Any],
    *,
    sucos_value: float | None = None,
    bins: list[SimilarityBin] | None = None,
) -> dict[str, Any]:
    """Attach stratification metadata to a single case's metrics dict.

    Adds or updates:

    - ``stratification.sucos_pocket`` (from existing metrics or ``sucos_value``)
    - ``stratification.sucos_bin`` (assigned bin name)
    """
    stratification = dict(case_metrics.get("stratification") or {})

    pocket = sucos_value
    if pocket is None:
        raw_pocket = stratification.get("sucos_pocket")
        pocket = float(raw_pocket) if raw_pocket is not None else None
    elif stratification.get("sucos_pocket") is None:
        stratification["sucos_pocket"] = pocket

    if bins is None:
        bins = parse_sucos_bins(stratification)

    if pocket is not None:
        stratification["sucos_bin"] = assign_sucos_bin(float(pocket), bins)
    else:
        stratification["sucos_bin"] = None

    case_metrics["stratification"] = stratification
    return case_metrics


def generalization_slope(
    bin_centers: np.ndarray,
    metric_values: np.ndarray,
) -> dict[str, float]:
    """Linear regression slope of a metric vs SuCOS similarity bin centers.

    Returns ``{"slope": float, "intercept": float, "r2": float}``.
    Uses ``np.polyfit`` degree 1. If ``B < 2`` or all ``metric_values`` are NaN,
    returns NaN statistics.
    """
    x = np.asarray(bin_centers, dtype=np.float64).ravel()
    y = np.asarray(metric_values, dtype=np.float64).ravel()
    nan_result = {"slope": float("nan"), "intercept": float("nan"), "r2": float("nan")}

    if x.size != y.size:
        raise ValueError(f"bin_centers length {x.size} != metric_values length {y.size}")
    if x.size < 2 or np.all(np.isnan(y)):
        return nan_result

    mask = ~(np.isnan(x) | np.isnan(y))
    if np.sum(mask) < 2:
        return nan_result

    x_fit = x[mask]
    y_fit = y[mask]
    slope, intercept = np.polyfit(x_fit, y_fit, 1)
    y_pred = slope * x_fit + intercept
    ss_res = float(np.sum((y_fit - y_pred) ** 2))
    ss_tot = float(np.sum((y_fit - np.mean(y_fit)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else float("nan")
    return {"slope": float(slope), "intercept": float(intercept), "r2": float(r2)}


def aggregate_by_sucos_bin(
    all_metrics: list[dict[str, Any]],
    metric_key: str = "recall.success_at_b",
) -> dict[str, dict[str, float]]:
    """Group cases by ``stratification.sucos_bin`` and compute mean metric per bin.

    ``metric_key`` uses dot notation, e.g. ``"recall.success_at_b"`` or
    ``"precision.per_state_precision"``.

    Returns ``{bin_name: {"n_cases": int, "mean": float}}``.
    """
    grouped: dict[str, list[float]] = {}
    for case_metrics in all_metrics:
        stratification = case_metrics.get("stratification") or {}
        bin_name = stratification.get("sucos_bin")
        if bin_name is None:
            continue
        value = _get_nested(case_metrics, metric_key)
        if value is None:
            continue
        grouped.setdefault(str(bin_name), []).append(float(value))

    return {
        bin_name: {"n_cases": len(values), "mean": float(np.mean(values))}
        for bin_name, values in grouped.items()
    }
