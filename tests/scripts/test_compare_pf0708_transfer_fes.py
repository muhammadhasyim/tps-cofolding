"""Compare transfer vs IID RMSD summaries."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO / "scripts" / "compare_pf0708_transfer_fes.py"


def _load():
    spec = importlib.util.spec_from_file_location("compare_pf0708_transfer_fes", _SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_near_target_generalizes_when_both_boxes() -> None:
    mod = _load()
    iid = {
        "n": 100,
        "min_rmsd": [1.8, 4.2],
        "frac_state_0": 0.1,
        "frac_state_1": 0.0,
        "both_boxes": False,
    }
    xfer = {
        "n": 100,
        "min_rmsd": [1.4, 1.6],
        "frac_state_0": 0.3,
        "frac_state_1": 0.2,
        "both_boxes": True,
    }
    row = mod.compare_pair(iid, xfer)
    assert row["generalization"] is True
    assert row["transfer"]["frac_le_2A"] == [0.3, 0.2]
    assert row["harder_crystal_index"] == 1


def test_beats_iid_on_harder_crystal() -> None:
    mod = _load()
    iid = {
        "n": 100,
        "min_rmsd": [1.2, 6.0],
        "frac_state_0": 0.4,
        "frac_state_1": 0.0,
        "both_boxes": False,
    }
    xfer = {
        "n": 100,
        "min_rmsd": [1.5, 3.1],
        "frac_state_0": 0.2,
        "frac_state_1": 0.0,
        "both_boxes": False,
    }
    row = mod.compare_pair(iid, xfer)
    assert row["transfer_beats_iid_on_harder_crystal"] is True
    assert row["generalization"] is True


def test_compare_root_reads_summaries(tmp_path: Path) -> None:
    mod = _load()
    rank = {
        "source": "PF0708",
        "selected": ["PF0708", "near_a", "near_b", "far_a", "far_b"],
        "near": ["near_a", "near_b"],
        "far": ["far_a", "far_b"],
    }
    (tmp_path / "target_rank.json").write_text(json.dumps(rank), encoding="utf-8")
    protein = tmp_path / "near_a" / "eval"
    (protein / "iid_fes").mkdir(parents=True)
    (protein / "xfer_step20_fes").mkdir(parents=True)
    iid = {
        "n": 100,
        "min_rmsd": [2.0, 5.0],
        "frac_state_0": 0.05,
        "frac_state_1": 0.0,
        "both_boxes": False,
    }
    xfer = {
        "n": 100,
        "min_rmsd": [1.9, 1.8],
        "frac_state_0": 0.1,
        "frac_state_1": 0.1,
        "both_boxes": True,
    }
    (protein / "iid_fes" / "rmsd_summary.json").write_text(json.dumps(iid), encoding="utf-8")
    (protein / "xfer_step20_fes" / "rmsd_summary.json").write_text(
        json.dumps(xfer), encoding="utf-8"
    )
    payload = mod.compare_root(tmp_path)
    assert payload["proteins"]["near_a"]["role"] == "near"
    assert payload["proteins"]["near_a"]["xfer_step20"]["generalization"] is True
