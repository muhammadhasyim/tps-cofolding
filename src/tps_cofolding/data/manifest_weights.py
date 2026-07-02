"""Shared cluster-weight helpers for corpus manifest writers."""

from __future__ import annotations

from collections import Counter
from typing import Any

__all__ = ["compute_cluster_weights", "effective_cluster_id"]


def effective_cluster_id(entry: dict[str, Any]) -> str:
    """Return the cluster key used for weighting and cluster counts."""
    cluster_id = entry.get("cluster_id")
    if cluster_id is not None:
        cluster_id = str(cluster_id).strip()
    if cluster_id:
        return cluster_id
    return f"_singleton_{entry['name']}"


def compute_cluster_weights(entries: list[dict[str, Any]]) -> dict[str, float]:
    """Inverse cluster-size weights keyed by manifest name."""
    cluster_sizes: Counter[str] = Counter()
    for entry in entries:
        cluster_sizes[effective_cluster_id(entry)] += 1

    raw: dict[str, float] = {}
    for entry in entries:
        cid = effective_cluster_id(entry)
        raw[entry["name"]] = 1.0 / max(1, cluster_sizes[cid])

    total = sum(raw.values()) or 1.0
    return {name: w / total for name, w in raw.items()}
