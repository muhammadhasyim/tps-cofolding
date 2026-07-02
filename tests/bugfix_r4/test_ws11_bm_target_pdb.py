"""Round 4 WS11: bm_target_pdb manifest loading robustness."""

from __future__ import annotations

import json
from pathlib import Path


from tps_cofolding.training.bm_target_pdb import load_manifest_clean_ops_map


def test_load_manifest_clean_ops_map_skips_rows_without_name(tmp_path: Path) -> None:
    """Bug: manifest rows missing 'name' raised KeyError and aborted parsing."""
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            [
                {"name": "good", "clean_ops": {"select_chains": "A"}},
                {"clean_ops": {"select_chains": "B"}},
                "not-a-dict",
            ]
        ),
        encoding="utf-8",
    )
    out = load_manifest_clean_ops_map(manifest)
    assert out == {"good": {"select_chains": "A"}}
