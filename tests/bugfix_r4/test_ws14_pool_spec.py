"""Round 4 WS14: PoolSpec manifest record helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from tps_cofolding.data.prep.pool_spec import PoolSpec


def _spec(tmp_path: Path) -> PoolSpec:
    return PoolSpec(
        name="demo",
        manifest_path=tmp_path / "manifest.json",
        yaml_dir=tmp_path / "yamls",
        prep_root=tmp_path / "prep",
        x1_dir=tmp_path / "x1",
        msa_cache_root=tmp_path / "msa",
        structure_backend="rcsb_pdb",
        msa_backend="colabfold",
    )


def test_yaml_path_for_uses_explicit_yaml_without_name(tmp_path: Path) -> None:
    """Rows may specify yaml without name when yaml is explicit."""
    spec = _spec(tmp_path)
    assert spec.yaml_path_for({"yaml": "custom.yaml"}) == tmp_path / "yamls" / "custom.yaml"


def test_yaml_path_for_raises_when_name_and_yaml_missing(tmp_path: Path) -> None:
    """Bug: missing name/yaml raised KeyError instead of a clear validation error."""
    spec = _spec(tmp_path)
    with pytest.raises(ValueError, match="name"):
        spec.yaml_path_for({})
