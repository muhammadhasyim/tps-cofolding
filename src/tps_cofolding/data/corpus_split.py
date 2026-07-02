"""Shared train/val/test split logic for GB99dms and MDD corpus manifests."""

from __future__ import annotations

import dataclasses
import difflib
import random
from collections import defaultdict
from typing import Any, Protocol, TypeVar

__all__ = ["SplitResult", "split_targets"]


class _SplittableTarget(Protocol):
    name: str
    split: str
    cluster_id: str
    hard_merge_key: str
    chain_sequences: dict[str, str]


T = TypeVar("T", bound=_SplittableTarget)


@dataclasses.dataclass
class SplitResult:
    """Outcome of corpus splitting with cluster and deleak metadata."""

    targets: list[Any]
    split_counts: dict[str, int]
    cluster_splits: dict[str, str]
    deleak_audit: dict[str, Any]
    similarity_edges: list[tuple[str, str]]
    hard_merge_edges: list[tuple[str, str]]


def _concat_sequences(seqs: dict[str, str]) -> str:
    if not seqs:
        return ""
    return "".join(seqs[chain_id] for chain_id in sorted(seqs))


def _sequence_similarity(a: dict[str, str], b: dict[str, str]) -> float:
    left = _concat_sequences(a)
    right = _concat_sequences(b)
    if not left or not right:
        return 0.0
    return difflib.SequenceMatcher(None, left, right, autojunk=False).ratio()


class _UnionFind:
    def __init__(self, names: list[str]) -> None:
        self._parent = {name: name for name in names}

    def find(self, name: str) -> str:
        parent = self._parent[name]
        if parent != name:
            self._parent[name] = self.find(parent)
        return self._parent[name]

    def union(self, left: str, right: str) -> None:
        root_left = self.find(left)
        root_right = self.find(right)
        if root_left != root_right:
            self._parent[root_right] = root_left


def _cluster_targets(
    targets: list[T],
    *,
    threshold: float,
) -> tuple[dict[str, str], list[tuple[str, str]], list[tuple[str, str]]]:
    names = [target.name for target in targets]
    by_name = {target.name: target for target in targets}
    uf = _UnionFind(names)

    hard_merge_edges: list[tuple[str, str]] = []
    merge_groups: dict[str, list[str]] = defaultdict(list)
    for target in targets:
        merge_groups[target.hard_merge_key or target.name].append(target.name)
    for group in merge_groups.values():
        group = sorted(group)
        for idx in range(1, len(group)):
            uf.union(group[0], group[idx])
            hard_merge_edges.append((group[0], group[idx]))

    similarity_edges: list[tuple[str, str]] = []
    for idx, left_name in enumerate(names):
        left = by_name[left_name]
        for right_name in names[idx + 1 :]:
            right = by_name[right_name]
            if _sequence_similarity(left.chain_sequences, right.chain_sequences) >= threshold:
                uf.union(left_name, right_name)
                similarity_edges.append((left_name, right_name))

    components: dict[str, list[str]] = defaultdict(list)
    for name in names:
        components[uf.find(name)].append(name)

    cluster_ids: dict[str, str] = {}
    for cluster_idx, members in enumerate(sorted(components.values(), key=min)):
        cluster_id = f"cluster_{cluster_idx:04d}"
        for member in members:
            cluster_ids[member] = cluster_id

    return cluster_ids, similarity_edges, hard_merge_edges


def _assign_cluster_splits(
    cluster_ids: dict[str, str],
    *,
    train_frac: float,
    val_frac: float,
    test_frac: float,
    seed: int,
) -> dict[str, str]:
    clusters = sorted({cluster_id for cluster_id in cluster_ids.values()})
    total_frac = train_frac + val_frac + test_frac
    if total_frac <= 0:
        raise ValueError("train_frac + val_frac + test_frac must be positive")

    rng = random.Random(seed)
    shuffled = list(clusters)
    rng.shuffle(shuffled)

    n_clusters = len(shuffled)
    n_train = int(round(n_clusters * train_frac / total_frac))
    n_val = int(round(n_clusters * val_frac / total_frac))
    n_train = min(n_train, n_clusters)
    n_val = min(n_val, max(0, n_clusters - n_train))
    n_test = max(0, n_clusters - n_train - n_val)

    cluster_splits: dict[str, str] = {}
    cursor = 0
    for split_name, count in (("train", n_train), ("val", n_val), ("test", n_test)):
        for cluster_id in shuffled[cursor : cursor + count]:
            cluster_splits[cluster_id] = split_name
        cursor += count
    for cluster_id in shuffled[cursor:]:
        cluster_splits[cluster_id] = "test"
    return cluster_splits


def _deleak_audit(
    targets: list[T],
    *,
    similarity_edges: list[tuple[str, str]],
    deleak_depth: int,
) -> dict[str, Any]:
    adjacency: dict[str, set[str]] = defaultdict(set)
    for left, right in similarity_edges:
        adjacency[left].add(right)
        adjacency[right].add(left)

    seed_nodes = sorted(
        target.name for target in targets if target.split in {"val", "test"}
    )
    leaked: set[str] = set()
    frontier = list(seed_nodes)
    for _depth in range(max(0, deleak_depth)):
        next_frontier: list[str] = []
        for node in frontier:
            if node in leaked:
                continue
            leaked.add(node)
            next_frontier.extend(sorted(adjacency.get(node, ())))
        frontier = next_frontier

    removed_train_clusters: list[str] = []
    train_clusters = {
        target.cluster_id
        for target in targets
        if target.split == "train" and target.name in leaked
    }
    if train_clusters:
        for target in targets:
            if target.cluster_id in train_clusters and target.split == "train":
                target.split = "removed"
        removed_train_clusters = sorted(train_clusters)

    return {
        "deleak_depth": deleak_depth,
        "val_test_seed_nodes": seed_nodes,
        "leaked_node_count": len(leaked),
        "removed_train_clusters": removed_train_clusters,
    }


def split_targets(
    targets: list[T],
    *,
    threshold: float,
    train_frac: float,
    val_frac: float,
    test_frac: float,
    seed: int,
    deleak_depth: int,
) -> SplitResult:
    """Cluster targets, assign splits, and run a bounded deleak audit."""
    working = list(targets)
    cluster_ids, similarity_edges, hard_merge_edges = _cluster_targets(
        working,
        threshold=threshold,
    )
    cluster_splits = _assign_cluster_splits(
        cluster_ids,
        train_frac=train_frac,
        val_frac=val_frac,
        test_frac=test_frac,
        seed=seed,
    )

    for target in working:
        target.cluster_id = cluster_ids[target.name]
        target.split = cluster_splits[target.cluster_id]

    deleak_audit = _deleak_audit(
        working,
        similarity_edges=similarity_edges,
        deleak_depth=deleak_depth,
    )

    split_counts: dict[str, int] = defaultdict(int)
    for target in working:
        split_counts[target.split] += 1

    return SplitResult(
        targets=working,
        split_counts=dict(split_counts),
        cluster_splits=cluster_splits,
        deleak_audit=deleak_audit,
        similarity_edges=similarity_edges,
        hard_merge_edges=hard_merge_edges,
    )
