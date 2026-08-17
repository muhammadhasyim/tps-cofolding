"""QC helpers for class-ladder window swap / overlap summaries."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scripts.analyze_class_ladder_window import _adjacent_overlaps, parse_swap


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
