"""Unit tests for TorchMD catalog and FES helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tps_cofolding.data.torchmd_catalog import build_catalog, find_target
from tps_cofolding.paths import repo_root


def test_torchmd_catalog_loads_manifest() -> None:
    root = repo_root()
    manifest = root / "data" / "boltz_yamls" / "torchmd" / "manifest.json"
    if not manifest.is_file():
        pytest.skip("torchmd manifest not present")
    catalog = build_catalog(repo_root=root)
    assert len(catalog) >= 1
    names = {entry.name for entry in catalog}
    data = json.loads(manifest.read_text())
    for item in data:
        assert item["name"] in names


def test_find_target_chignolin() -> None:
    root = repo_root()
    manifest = root / "data" / "boltz_yamls" / "torchmd" / "manifest.json"
    if not manifest.is_file():
        pytest.skip("torchmd manifest not present")
    catalog = build_catalog(repo_root=root)
    target = find_target("chignolin", repo_root=root)
    assert target.name == "chignolin"
    yaml_path = Path(target.yaml_path)
    if not yaml_path.is_absolute():
        yaml_path = root / yaml_path
    assert yaml_path.is_file()


def test_torchmd_fes_boltz_yaml_for_target() -> None:
    from tps_cofolding.evaluation.torchmd_fes import boltz_yaml_for_target

    root = repo_root()
    manifest = root / "data" / "boltz_yamls" / "torchmd" / "manifest.json"
    if not manifest.is_file():
        pytest.skip("torchmd manifest not present")
    path = boltz_yaml_for_target("chignolin", repo_root=root)
    assert path.name.endswith(".yaml")
