"""Phase-4 ESS gate for the variance-tempering showcase cells.

Variance tempering pays ``~ n_churn * D * (c-1)^2`` per rung, which is extensive
in system size, so a ladder that looked safe at plan time can still degenerate
once real paths are scored. This gate reads the pooled reweight FES each noise
cell writes and says whether the ladder needs tightening, in which case the fix
is a smaller ``target_kl`` rather than a wider spacing.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.check_noise_showcase_ess import (
    ESS_FAIL,
    ESS_WARN,
    MIN_ROUNDS_FOR_VERDICT,
    RETUNE_TARGET_KL,
    CellEss,
    classify_ess,
    latest_pooled_fes,
    read_cell_ess,
    retune_command,
    scan_noise_cells,
)


def _write_cell(
    root: Path,
    model: str,
    target: str,
    *,
    step: int,
    ess_pooled: float,
    ess_raw: float = 0.001,
    n_pooled: int = 800,
    filename: str = "all_replicas_noise_reweight_fes.json",
) -> Path:
    cell = root / model / target / "opes_pt"
    gen = cell / "checkpoints" / f"step_{step:012d}-abc"
    gen.mkdir(parents=True, exist_ok=True)
    (gen / filename).write_text(
        json.dumps(
            {
                "ess_over_n_pooled": ess_pooled,
                "ess_over_n_pooled_raw": ess_raw,
                "n_pooled": n_pooled,
                "tempering_mode": "fdt_tempering",
            },
        ),
        encoding="utf-8",
    )
    (cell / "checkpoints" / "LATEST").write_text(f"step_{step:012d}-abc", encoding="utf-8")
    return cell


# --- verdict classification ----------------------------------------------


def test_missing_data_is_not_a_failure() -> None:
    """A cell that has not checkpointed yet must not look like a bad ladder."""
    assert classify_ess(step=0, ess_over_n=None) == "no_data"


def test_early_rounds_are_withheld_from_judgement() -> None:
    """Weights need a few thousand rounds before the ladder can be judged."""
    verdict = classify_ess(step=MIN_ROUNDS_FOR_VERDICT - 1, ess_over_n=1e-6)
    assert verdict == "too_early"


def test_healthy_ladder_passes() -> None:
    assert classify_ess(step=5000, ess_over_n=0.5) == "ok"


def test_marginal_band_is_reported_separately() -> None:
    midpoint = 0.5 * (ESS_FAIL + ESS_WARN)
    assert classify_ess(step=5000, ess_over_n=midpoint) == "marginal"


def test_degenerate_weights_are_flagged() -> None:
    assert classify_ess(step=5000, ess_over_n=0.5 * ESS_FAIL) == "degenerate"


def test_thresholds_are_ordered() -> None:
    assert 0.0 < ESS_FAIL < ESS_WARN < 1.0


# --- filesystem scan ------------------------------------------------------


def test_latest_pooled_fes_prefers_the_newest_generation(tmp_path: Path) -> None:
    _write_cell(tmp_path, "boltz2", "chignolin", step=2000, ess_pooled=0.4)
    _write_cell(tmp_path, "boltz2", "chignolin", step=8000, ess_pooled=0.1)
    found = latest_pooled_fes(tmp_path / "boltz2" / "chignolin" / "opes_pt")
    assert found is not None
    assert "step_000000008000" in str(found)


def test_latest_pooled_fes_returns_none_for_empty_cell(tmp_path: Path) -> None:
    cell = tmp_path / "boltz2" / "kinase" / "opes_pt"
    cell.mkdir(parents=True)
    assert latest_pooled_fes(cell) is None


def test_read_cell_ess_extracts_pooled_and_raw(tmp_path: Path) -> None:
    _write_cell(tmp_path, "boltz2", "cryptic", step=4000, ess_pooled=0.33, ess_raw=0.002)
    cell = tmp_path / "boltz2" / "cryptic" / "opes_pt"
    got = read_cell_ess(cell, model="boltz2", target="cryptic")
    assert got.step == 4000
    assert got.ess_over_n_pooled == pytest.approx(0.33)
    assert got.ess_over_n_pooled_raw == pytest.approx(0.002)
    assert got.verdict == "ok"


def test_scan_covers_every_showcase_cell(tmp_path: Path) -> None:
    """All ten cells are reported even when only one has produced output."""
    _write_cell(tmp_path, "boltz2", "chignolin", step=4000, ess_pooled=0.4)
    cells = scan_noise_cells(tmp_path)
    assert len(cells) == 10
    assert {c.verdict for c in cells} == {"ok", "no_data"}


def test_scan_reads_joint_and_score_filenames_too(tmp_path: Path) -> None:
    """The gate keys on the pooled file, not on one hard-coded ladder name."""
    _write_cell(
        tmp_path,
        "boltz2",
        "mek1",
        step=4000,
        ess_pooled=0.4,
        filename="all_replicas_joint_reweight_fes.json",
    )
    cell = tmp_path / "boltz2" / "mek1" / "opes_pt"
    assert latest_pooled_fes(cell) is not None


# --- recommendation -------------------------------------------------------


def test_no_recommendation_when_ladders_are_healthy() -> None:
    cells = [
        CellEss("boltz2", "chignolin", 4000, 0.4, 0.01, 800, "ok"),
        CellEss("boltz2", "cryptic", 0, None, None, None, "no_data"),
    ]
    assert retune_command(cells) is None


def test_degenerate_cell_recommends_a_tighter_target_kl() -> None:
    """The documented fix is smaller target_kl, never a wider ladder."""
    cells = [CellEss("boltz2", "mek1", 4000, 1e-4, 1e-9, 800, "degenerate")]
    cmd = retune_command(cells)
    assert cmd is not None
    assert "generate_fdt_tempering_prod_yamls.py" in cmd
    assert f"--target-kl {RETUNE_TARGET_KL}" in cmd


def test_marginal_alone_does_not_trigger_a_retune() -> None:
    """Marginal is a watch item; retuning invalidates in-flight sampling."""
    cells = [CellEss("boltz2", "kinase", 4000, 0.5 * (ESS_FAIL + ESS_WARN), 1e-6, 800, "marginal")]
    assert retune_command(cells) is None
