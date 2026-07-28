"""Tests for conformational coverage report."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.conformational_coverage_report import report_cell


def test_report_cell_minimal(tmp_path: Path) -> None:
    run_dir = tmp_path / "boltz2" / "chignolin" / "opes_pt"
    run_dir.mkdir(parents=True)
    (run_dir / "cell_meta.json").write_text(
        json.dumps(
            {
                "target": "chignolin",
                "model": "boltz2",
                "sampler": "opes_pt",
                "status": "done",
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "compute_cost.json").write_text(
        json.dumps({"n_model_forwards": 1000, "wall_seconds": 12.0, "method": "tps_opes_pt"}),
        encoding="utf-8",
    )
    row = report_cell(run_dir)
    assert row["n_model_forwards"] == 1000
    assert row["target"] == "chignolin"
