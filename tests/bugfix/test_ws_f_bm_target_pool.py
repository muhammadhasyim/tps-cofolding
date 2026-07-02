"""Workstream F: bm_target_pool empty pool and manifest validation."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from tps_cofolding.training.bm_target_pool import (
    LazyBmTargetRegistry,
    build_bm_target_pool_from_manifest,
    load_manifest_pdb_map,
)


def test_build_bm_target_pool_raises_on_empty_pool(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([{"name": "foo", "pdb": "1ABC"}]))
    with pytest.raises(ValueError, match="empty"):
        build_bm_target_pool_from_manifest(
            manifest,
            pool_yaml_paths=[],
            bundle_summoner=MagicMock(),
            cache_dir=tmp_path / "cache",
            pdb_dir=tmp_path / "pdb",
        )


def test_lazy_registry_raises_on_empty_pool(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([]))
    with pytest.raises(ValueError, match="empty"):
        LazyBmTargetRegistry(
            manifest,
            pool_yaml_paths=[],
            bundle_summoner=MagicMock(),
            cache_dir=tmp_path / "cache",
            pdb_dir=tmp_path / "pdb",
        )


def test_load_manifest_pdb_map_raises_on_missing_name(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([{"pdb": "1ABC"}]))
    with pytest.raises(ValueError, match="name"):
        load_manifest_pdb_map(manifest)


def test_load_manifest_pdb_map_skips_non_dict_rows(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(["bad", {"name": "foo", "pdb": "1abc"}]))
    out = load_manifest_pdb_map(manifest)
    assert out == {"foo": "1ABC"}
