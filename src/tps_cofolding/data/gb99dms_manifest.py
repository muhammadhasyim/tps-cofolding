"""GB99dms corpus manifest writer for train/val/test splits."""

from __future__ import annotations

import json
import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from tps_cofolding.data.gb99dms_catalog import Gb99dmsTarget, build_catalog
from tps_cofolding.data.gb99dms_split import SplitResult, split_targets
from tps_cofolding.data.export_yaml_gb99dms import export_targets
from tps_cofolding.data.manifest_weights import (
    compute_cluster_weights,
    effective_cluster_id as _effective_cluster_id,
)
from tps_cofolding.paths import repo_root

logger = logging.getLogger(__name__)

_REPO_ROOT = repo_root()
_DEFAULT_OUT = _REPO_ROOT / "data" / "boltz_yamls" / "gb99dms"


def write_split_manifests(
    result: SplitResult,
    *,
    out_root: Path,
    repo_root: Path,
    seed: int = 42,
) -> dict[str, Path]:
    """Write per-split manifests, YAMLs, corpus metadata, and split report."""
    out_root.mkdir(parents=True, exist_ok=True)
    split_dirs: dict[str, Path] = {}

    by_split: dict[str, list[Gb99dmsTarget]] = defaultdict(list)
    for target in result.targets:
        if target.split == "removed":
            continue
        by_split[target.split].append(target)

    for split_name, split_targets_list in sorted(by_split.items()):
        split_dir = out_root / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        export_targets(split_targets_list, split_dir, repo_root=repo_root)
        entries = [t.to_manifest_dict() for t in split_targets_list]
        manifest_path = split_dir / "manifest.json"
        manifest_path.write_text(json.dumps(entries, indent=2) + "\n")

        weights = compute_cluster_weights(entries)
        (split_dir / "cluster_weights.json").write_text(
            json.dumps(weights, indent=2) + "\n"
        )

        n_clusters = len({_effective_cluster_id(e) for e in entries})
        corpus = {
            "version": "gb99dms_v1",
            "source": "third_party/GB99dms + zenodo:8298226",
            "split_filter": [split_name],
            "seed": seed,
            "n_entries": len(entries),
            "n_unique_clusters": n_clusters,
        }
        corpus_lines = [
            f"version: {corpus['version']}",
            f"source: {corpus['source']}",
            "split_filter:",
            f"  - {split_name}",
            f"seed: {seed}",
            f"n_entries: {len(entries)}",
            f"n_unique_clusters: {n_clusters}",
            "",
        ]
        (split_dir / "gb99dms_corpus.yaml").write_text("\n".join(corpus_lines))
        split_dirs[split_name] = manifest_path

    report = {
        "seed": seed,
        "split_counts": result.split_counts,
        "cluster_splits": result.cluster_splits,
        "deleak_audit": result.deleak_audit,
        "n_similarity_edges": len(result.similarity_edges),
        "n_hard_merge_edges": len(result.hard_merge_edges),
        "clusters": _cluster_membership_report(result),
    }
    (out_root / "split_report.json").write_text(json.dumps(report, indent=2) + "\n")

    all_active = [t for t in result.targets if t.split != "removed"]
    global_weights = compute_cluster_weights([t.to_manifest_dict() for t in all_active])
    (out_root / "cluster_weights.json").write_text(
        json.dumps(global_weights, indent=2) + "\n"
    )

    return split_dirs


def _cluster_membership_report(result: SplitResult) -> dict[str, list[str]]:
    members: dict[str, list[str]] = defaultdict(list)
    for target in result.targets:
        members[target.cluster_id].append(target.name)
    return {cid: sorted(names) for cid, names in sorted(members.items())}


def build_gb99dms_manifest(
    *,
    out_root: Path | str | None = None,
    repo_root: Path | str | None = None,
    structures_root: Path | str | None = None,
    zenodo_root: Path | str | None = None,
    seed: int = 42,
    deleak_depth: int = 2,
    train_frac: float = 0.10,
    val_frac: float = 0.10,
    test_frac: float = 0.80,
    similarity_threshold: float = 0.30,
) -> SplitResult:
    """Build catalog, split, export YAMLs, and write manifests."""
    root = Path(repo_root) if repo_root is not None else _REPO_ROOT
    out = Path(out_root) if out_root is not None else _DEFAULT_OUT

    targets = build_catalog(
        structures_root=structures_root,
        zenodo_root=zenodo_root,
        repo_root=root,
    )
    result = split_targets(
        targets,
        threshold=similarity_threshold,
        train_frac=train_frac,
        val_frac=val_frac,
        test_frac=test_frac,
        seed=seed,
        deleak_depth=deleak_depth,
    )
    write_split_manifests(result, out_root=out, repo_root=root, seed=seed)
    logger.info(
        "GB99dms manifest: train=%d val=%d test=%d removed=%d",
        result.split_counts.get("train", 0),
        result.split_counts.get("val", 0),
        result.split_counts.get("test", 0),
        result.split_counts.get("removed", 0),
    )
    return result
