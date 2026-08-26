"""Tests for melt diagnostic script."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.diagnose_mek1_melt import summarize_melt


def test_summarize_melt_on_fixture() -> None:
    fixture = Path("tests/fixtures/oneopes/sample_cv_dump.json")
    dump = json.loads(fixture.read_text(encoding="utf-8"))
    out = summarize_melt(dump, pocket_idx=0, bound_cutoff=2.0)
    assert out["n_samples_pooled"] == 80
    assert isinstance(out["rows"], list)
