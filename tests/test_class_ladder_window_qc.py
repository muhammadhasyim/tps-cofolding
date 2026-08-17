"""QC helpers for class-ladder window swap / overlap summaries."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scripts.analyze_class_ladder_window import (
    _adjacent_overlaps,
    fes_well_cv,
    judge_window_qc,
    parse_swap,
)


def test_parse_swap_reads_last_round(tmp_path: Path) -> None:
    log = tmp_path / "study.log"
    log.write_text(
        "INFO:OneOPES MC round 10 done in 1.0s (n_shoot=10 accepted=8 "
        "n_exchange=5 n_exchange_accepted=1 swap=0.20 swap_recent=0.20)\n"
        "INFO:OneOPES MC round 200 done in 8.1s (n_shoot=2600 accepted=1432 "
        "n_exchange=1200 n_exchange_accepted=371 swap=0.31 swap_recent=0.25)\n",
        encoding="utf-8",
    )
    parsed = parse_swap(log)
    assert parsed["round"] == 200
    assert parsed["swap"] == 0.31
    assert parsed["swap_recent"] == 0.25


def test_adjacent_overlaps_skip_isolated_cold() -> None:
    overlap = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.22],
            [0.0, 0.22, 1.0],
        ]
    )
    adj = _adjacent_overlaps(overlap)
    assert adj[0] == 0.0
    assert adj[1] == 0.22
    assert min(adj[1:]) > 0.05


def test_fes_well_cv_is_argmin() -> None:
    grid = np.array([0.4, 1.1, 2.0])
    fes = np.array([4.0, 0.2, 3.0])
    assert fes_well_cv(fes, grid) == 1.1


def test_judge_dense_needs_full_ladder_overlap() -> None:
    fes = np.array([2.0, 0.0, 3.0])
    ok = judge_window_qc(
        system="mek1",
        swap=0.35,
        overlap_min=0.0,
        hot_overlap_min=0.20,
        isolated_cold=False,
        fes_kbt=fes,
        well_cv=1.1,
        cv0_max=2.0,
        explode_max=5.0,
    )
    assert ok["swap_ok"]
    assert ok["overlap_ok"]
    assert ok["fes_well_ok"]
    assert ok["explode_ok"]
    assert not ok["overlap_full_ok"]
    assert not ok["within_expectation"]


def test_judge_short_window_allows_isolated_cold() -> None:
    fes = np.array([2.0, 0.0, 3.0])
    ok = judge_window_qc(
        system="mek1",
        swap=0.31,
        overlap_min=0.0,
        hot_overlap_min=0.20,
        isolated_cold=True,
        fes_kbt=fes,
        well_cv=1.1,
        cv0_max=2.0,
        explode_max=5.0,
    )
    assert ok["within_expectation"]


def test_judge_rejects_explode_and_empty_tail_well() -> None:
    fes = np.array([0.0, 12.0, 40.0])
    ok = judge_window_qc(
        system="cryptic",
        swap=0.36,
        overlap_min=0.08,
        hot_overlap_min=0.12,
        isolated_cold=False,
        fes_kbt=fes,
        well_cv=0.0,
        cv0_max=3.4,
        explode_max=2.5,
    )
    assert ok["fes_well_ok"]
    assert not ok["explode_ok"]
    assert not ok["within_expectation"]
    tail = judge_window_qc(
        system="mek1",
        swap=0.36,
        overlap_min=0.08,
        hot_overlap_min=0.12,
        isolated_cold=False,
        fes_kbt=fes,
        well_cv=0.0,
        cv0_max=1.2,
        explode_max=5.0,
    )
    assert not tail["fes_well_ok"]
    assert not tail["within_expectation"]
