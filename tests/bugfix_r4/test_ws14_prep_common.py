"""Round 4 WS14: prep_common manifest loading robustness."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tps_cofolding.data.prep.prep_common import load_manifest_records


def test_load_manifest_records_rejects_non_array_json(tmp_path: Path) -> None:
    """Bug: dict-shaped manifest was returned as-is instead of failing fast."""
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"name": "solo"}), encoding="utf-8")
    with pytest.raises(ValueError, match="JSON array"):
        load_manifest_records(manifest)


def test_load_manifest_records_skips_rows_without_name(tmp_path: Path) -> None:
    """Bug: malformed rows without 'name' broke downstream prep with KeyError."""
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            [
                {"name": "good"},
                {"yaml": "orphan.yaml"},
                "not-a-dict",
            ]
        ),
        encoding="utf-8",
    )
    out = load_manifest_records(manifest)
    assert out == [{"name": "good"}]


def test_load_manifest_records_only_filter_skips_missing_name(tmp_path: Path) -> None:
    """Bug: --only filtering raised KeyError on rows missing 'name'."""
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps([{"yaml": "x.yaml"}, {"name": "target"}]),
        encoding="utf-8",
    )
    out = load_manifest_records(manifest, only={"target"})
    assert out == [{"name": "target"}]


def test_load_manifest_records_rejects_zero_n_shards(tmp_path: Path) -> None:
    """Bug: n_shards=0 raised opaque slice step cannot be zero."""
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([{"name": "a"}]), encoding="utf-8")
    with pytest.raises(ValueError, match="n_shards"):
        load_manifest_records(manifest, shard_id=0, n_shards=0)
