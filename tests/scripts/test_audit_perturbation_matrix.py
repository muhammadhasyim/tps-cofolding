"""Tests for scripts/audit_perturbation_matrix.py.

Verifies tier classification, step parsing, FES computation, and checkpoint
stability detection using synthetic fixture cv_dumps under tests/fixtures/oneopes/.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Helpers to import the script functions under test
# ---------------------------------------------------------------------------
import importlib.util
import sys


def _load_audit_script():
    script = Path(__file__).parent.parent.parent / "scripts" / "audit_perturbation_matrix.py"
    spec = importlib.util.spec_from_file_location("audit_perturbation_matrix", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_mod = _load_audit_script()
_diversity_tier = _mod._diversity_tier
_count_reversible_transitions = _mod._count_reversible_transitions
_latest_step_from_latest_file = _mod._latest_step_from_latest_file
_latest_dump = _mod._latest_dump
_second_latest_dump = _mod._second_latest_dump
assess_cell = _mod.assess_cell

FIXTURE_DIR = Path(__file__).parent.parent / "fixtures" / "oneopes"


# ---------------------------------------------------------------------------
# Unit tests: _diversity_tier
# ---------------------------------------------------------------------------

def test_diversity_tier_green():
    assert _diversity_tier(0.90, 0.10, 6) == "green"


def test_diversity_tier_yellow_low_coverage():
    assert _diversity_tier(0.60, 0.08, 5) == "yellow"


def test_diversity_tier_yellow_low_ess():
    assert _diversity_tier(0.85, 0.03, 5) == "yellow"


def test_diversity_tier_red_both_low():
    assert _diversity_tier(0.30, 0.01, 2) == "red"


def test_diversity_tier_grid_mismatch():
    # Coverage near zero but good ESS and transitions + warning → grid_mismatch
    warning = "dump grid coverage=0.0% < 90% of samples; grid=[(0,0),(4,4)]"
    assert _diversity_tier(0.0, 0.10, 8, grid_coverage_warning=warning) == "grid_mismatch"


def test_diversity_tier_no_data_missing_ess():
    assert _diversity_tier(0.80, None, 5) == "unknown"


# ---------------------------------------------------------------------------
# Unit tests: _count_reversible_transitions
# ---------------------------------------------------------------------------

def test_reversible_transitions_basic():
    # Simple A→B→A→B→A: 2 transitions
    samples = [
        {"replica_idx": 0, "mc_step": i, "cv": [float(v)], "explore_bias_kbt": 0.5}
        for i, v in enumerate([0.1, 0.1, 0.9, 0.9, 0.1, 0.1, 0.9, 0.9, 0.1, 0.1])
    ]
    t = _count_reversible_transitions(samples)
    assert t >= 2


def test_reversible_transitions_insufficient_data():
    samples = [
        {"replica_idx": 0, "mc_step": i, "cv": [float(v)], "explore_bias_kbt": 0.5}
        for i, v in enumerate([0.1, 0.9])
    ]
    assert _count_reversible_transitions(samples) == 0


# ---------------------------------------------------------------------------
# Unit tests: step parsing from LATEST file
# ---------------------------------------------------------------------------

def test_latest_step_parsing(tmp_path):
    cp = tmp_path / "checkpoints"
    cp.mkdir()
    (cp / "LATEST").write_text("step_000000025000-abcdef1234\n")
    assert _latest_step_from_latest_file(tmp_path) == 25000


def test_latest_step_parsing_zero(tmp_path):
    cp = tmp_path / "checkpoints"
    cp.mkdir()
    (cp / "LATEST").write_text("step_000000000000-abcdef1234\n")
    assert _latest_step_from_latest_file(tmp_path) == 0


def test_latest_step_missing(tmp_path):
    assert _latest_step_from_latest_file(tmp_path) is None


# ---------------------------------------------------------------------------
# Integration tests: assess_cell on fixture checkpoints
# ---------------------------------------------------------------------------

def _make_cell_dir(tmp_path: Path, dump_fixture: str, *, step: int = 10000) -> Path:
    """Build a synthetic {model}/{target}/ cell dir with one checkpoint from a fixture."""
    cell = tmp_path / "test_model" / "test_target"
    cp_dir = cell / "checkpoints" / f"step_{step:012d}-abc123def456"
    cp_dir.mkdir(parents=True)

    dump_src = FIXTURE_DIR / dump_fixture
    shutil.copy(dump_src, cp_dir / "all_replicas_cv_dump.json")
    (cell / "checkpoints" / "LATEST").write_text(cp_dir.name + "\n")

    meta = {"target": "test_target", "model": "test_model", "n_rounds": 500000, "status": "running"}
    (cell / "cell_meta.json").write_text(json.dumps(meta))

    return cell


def test_assess_cell_has_dump_and_fes(tmp_path):
    """Cell with a valid cv_dump should have metrics and FES 1D curves."""
    cell = _make_cell_dir(tmp_path, "sample_cv_dump.json", step=10000)
    result = assess_cell(cell)

    assert result["has_cv_dump"] is True
    assert result["latest_step"] == 10000
    assert result["completion_fraction"] == pytest.approx(10000 / 500000)
    assert result["grid_coverage"] == pytest.approx(0.92)
    assert result["ess_over_n_pooled"] is not None
    assert result["ess_over_n_pooled"] > 0
    assert result["reversible_transitions"] >= 1
    # Tier is yellow with only 10 samples/replica (not enough transitions for green)
    assert result["diversity_tier"] in ("green", "yellow")
    # FES 1D curves should be computed for both dump CVs
    assert len(result["fes_1d"]) == 2
    for fes in result["fes_1d"]:
        assert fes["support_fraction"] == pytest.approx(1.0)
        assert fes["ess"] is not None and fes["ess"] > 0


def test_assess_cell_grid_mismatch(tmp_path):
    cell = _make_cell_dir(tmp_path, "grid_mismatch_cv_dump.json", step=15000)
    result = assess_cell(cell)

    assert result["has_cv_dump"] is True
    assert result["grid_coverage"] == pytest.approx(0.0)
    assert result["diversity_tier"] == "grid_mismatch"
    # ESS should still be computed
    assert result["ess_over_n_pooled"] is not None
    # FES 1D should be computed (samples are outside bias grid but not missing)
    assert len(result["fes_1d"]) == 2


def test_assess_cell_no_checkpoint(tmp_path):
    cell = tmp_path / "model_a" / "target_b"
    cell.mkdir(parents=True)
    meta = {"target": "target_b", "model": "model_a", "n_rounds": 500000}
    (cell / "cell_meta.json").write_text(json.dumps(meta))

    result = assess_cell(cell)
    assert result["has_cv_dump"] is False
    assert result["latest_step"] is None
    assert result["diversity_tier"] == "no_data"


def test_assess_cell_checkpoint_stability(tmp_path):
    """Two checkpoints: stability check should compare them."""
    cell = tmp_path / "model_b" / "target_c"
    for step in [5000, 10000]:
        cp = cell / "checkpoints" / f"step_{step:012d}-xxxx"
        cp.mkdir(parents=True)
        shutil.copy(FIXTURE_DIR / "sample_cv_dump.json", cp / "all_replicas_cv_dump.json")
    (cell / "checkpoints" / "LATEST").write_text(f"step_{10000:012d}-xxxx")
    meta = {"target": "target_c", "model": "model_b", "n_rounds": 500000}
    (cell / "cell_meta.json").write_text(json.dumps(meta))

    result = assess_cell(cell)
    assert result["checkpoint_stable"] is not None
    assert result["prev_dump_step"] == 5000
    assert result["dump_step"] == 10000
