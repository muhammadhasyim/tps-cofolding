"""Transfer-ladder ranking and two-state diversity metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tps_cofolding.evaluation.confornet_transfer_ladder import (
    SOURCE_ID,
    TransferRung,
    diversity_index,
    hypothesis_decay,
    load_ladder,
    score_ladder,
    score_rung,
    tm_distance,
    two_state_fractions,
)


def test_source_is_first_rung() -> None:
    ladder = load_ladder()
    assert ladder[0].target_id == SOURCE_ID
    assert ladder[0].tm_avg == 1.0
    assert tm_distance(ladder[0].tm_avg) == 0.0


def test_five_rungs_monotone_in_tm_distance() -> None:
    ladder = load_ladder()
    assert len(ladder) == 5
    dists = [r.tm_distance for r in ladder]
    assert dists == sorted(dists)
    assert ladder[-1].group != "membrane" or ladder[-1].tm_avg < 0.35
    assert ladder[-1].tm_distance > ladder[-2].tm_distance


def test_far_rung_is_eftu_apo_holo() -> None:
    far = load_ladder()[-1]
    assert far.target_id == "P60338"
    assert far.group == "crypticpocket"
    assert far.tau_a == 1.0


def test_diversity_index_balanced_and_collapsed() -> None:
    assert diversity_index(0.5, 0.5) == 1.0
    assert diversity_index(1.0, 0.0) == 0.0
    assert diversity_index(0.0, 0.0) == 0.0
    assert abs(diversity_index(0.8, 0.2) - 0.4) < 1e-12


def test_two_state_fractions_use_tau() -> None:
    rmsd = np.array(
        [
            [0.5, 4.0],
            [0.4, 3.5],
            [3.8, 0.6],
            [4.0, 0.5],
        ],
        dtype=np.float64,
    )
    f0, f1 = two_state_fractions(rmsd, taus=(2.0, 2.0))
    assert f0 == 0.5
    assert f1 == 0.5


def test_score_rung_reports_both_states() -> None:
    rng = np.random.default_rng(0)
    near0 = np.column_stack([rng.uniform(0.0, 1.0, 40), rng.uniform(3.0, 5.0, 40)])
    near1 = np.column_stack([rng.uniform(3.0, 5.0, 40), rng.uniform(0.0, 1.0, 40)])
    rmsd = np.vstack([near0, near1])
    scored = score_rung(rmsd, tau_a=2.0, budget=20, n_boot=50, seed=0)
    assert scored.diversity_index > 0.8
    assert scored.both_states_coverage > 0.8
    assert scored.frac_state_0 > 0.3
    assert scored.frac_state_1 > 0.3


def test_hypothesis_decay_detects_loss_of_diversity() -> None:
    rungs = [
        TransferRung(
            target_id=f"r{i}",
            group="membrane",
            tm_avg=tm,
            tm_distance=tm_distance(tm),
            usalign_seq_id=0.2,
            tau_a=2.0,
            trained_state_ref="6QV1_B",
            state_refs=("a", "b"),
        )
        for i, tm in enumerate((1.0, 0.94, 0.89, 0.82, 0.27))
    ]
    # Diversity collapses as TM-distance grows.
    rmsds = []
    for i, _rung in enumerate(rungs):
        n = 80
        p_other = max(0.0, 0.5 - 0.12 * i)
        n1 = int(round(n * p_other))
        n0 = n - n1
        block0 = np.column_stack([np.full(n0, 0.4), np.full(n0, 4.0)])
        block1 = np.column_stack([np.full(n1, 4.0), np.full(n1, 0.4)])
        rmsds.append(np.vstack([block0, block1]) if n1 else block0)

    result = score_ladder(rungs, rmsds, budget=20, n_boot=40, seed=1)
    assert result.spearman_rho < 0.0
    assert hypothesis_decay(result)
    assert result.rungs[0].diversity_index > result.rungs[-1].diversity_index


def test_hypothesis_decay_false_when_flat() -> None:
    rungs = load_ladder()
    balanced = np.array([[0.3, 4.0], [4.0, 0.3]] * 30, dtype=np.float64)
    result = score_ladder(rungs, [balanced] * 5, budget=10, n_boot=20, seed=0)
    assert not hypothesis_decay(result)


def test_manifest_paths_exist() -> None:
    root = Path(__file__).resolve().parents[1]
    for rung in load_ladder():
        for rel in rung.pdb_paths:
            assert (root / rel).is_file(), rel
        assert (root / rung.query_json).is_file(), rung.query_json
