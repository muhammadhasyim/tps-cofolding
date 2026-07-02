"""Round 4 WS13: manifest cluster-weight helpers."""

from __future__ import annotations

from tps_cofolding.data.manifest_weights import compute_cluster_weights, effective_cluster_id


def test_effective_cluster_id_treats_whitespace_as_singleton() -> None:
    """Bug: whitespace-only cluster_id was kept verbatim instead of singleton."""
    assert effective_cluster_id({"name": "solo", "cluster_id": "   "}) == "_singleton_solo"
    assert effective_cluster_id({"name": "solo", "cluster_id": "\t"}) == "_singleton_solo"


def test_compute_cluster_weights_treats_whitespace_cluster_ids_as_singletons() -> None:
    entries = [
        {"name": "a", "cluster_id": "  "},
        {"name": "b", "cluster_id": "\t"},
    ]
    weights = compute_cluster_weights(entries)
    assert weights["a"] == weights["b"] == 0.5
