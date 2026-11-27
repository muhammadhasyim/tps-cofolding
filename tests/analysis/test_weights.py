"""Burn-in, bias timing and the estimators (``tps_cofolding.analysis.weights``) on inputs small enough to check
by hand."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from tps_cofolding.analysis import (
    burnin_mask,
    effective_sample_size,
    load_cell,
    pre_deposit_rows,
    snis_log_weights,
    uniform_log_weights,
)
from tps_cofolding.tps.samples import ReplicaCVSample


def row(round: int, bias: float, *, cv=(0.0, 0.0), replica: int = 0, walker: int = 0, **more) -> ReplicaCVSample:
    return ReplicaCVSample(replica_idx=replica, mc_step=round, cv=tuple(cv), explore_bias_kbt=bias,
                           walker_idx=walker, **more)


# ---------------------------------------------------------------------------------------------- burn-in
def test_burnin_drops_the_first_fraction_of_each_replica() -> None:
    rounds = np.arange(1, 11)
    keep = burnin_mask(rounds, np.zeros(10, dtype=int), 0.4)
    assert keep.tolist() == [False] * 4 + [True] * 6  # rounds 5 to 10
    assert burnin_mask(rounds, np.zeros(10, dtype=int), 0.0).all()
    assert not burnin_mask(rounds, np.zeros(10, dtype=int), 1.0).any()


def test_burnin_cuts_each_replica_on_its_own_and_by_round_not_by_position() -> None:
    #                  replica 0 (5 samples, 2 dropped)   replica 1 (2 samples, 1 dropped), stored out of order
    rounds = np.array([5, 1, 4, 2, 3, 9, 8])
    replica = np.array([0, 0, 0, 0, 0, 1, 1])
    keep = burnin_mask(rounds, replica, 0.4)
    assert keep.tolist() == [True, False, True, False, True, True, False]


def test_burnin_counts_samples_so_it_can_cut_inside_a_round() -> None:
    rounds = np.repeat([1, 2, 3], 3)  # three walkers per round: 9 samples, ceil(0.4 * 9) = 4 dropped
    keep = burnin_mask(rounds, np.zeros(9, dtype=int), 0.4)
    assert keep.tolist() == [False, False, False, False, True, True, True, True, True]


def test_burnin_up_to_an_earlier_round() -> None:
    rounds = np.arange(1, 11)
    keep = burnin_mask(rounds, np.zeros(10, dtype=int), 0.4, last_round=5)
    assert keep.tolist() == [False, False, True, True, True] + [False] * 5  # of rounds 1 to 5, the last three
    assert burnin_mask(np.array([], dtype=int), np.array([], dtype=int), 0.4).shape == (0,)


# ------------------------------------------------------------------------------------------- estimators
def test_snis_weights_of_two_samples() -> None:
    """Biases 0 and ln 3: weights 1 and 3, so <A> = (A_0 + 3 A_1) / 4 and the effective sample size is 1.6."""
    rows = [row(1, 0.0), row(2, math.log(3.0))]
    lw = snis_log_weights(rows)
    np.testing.assert_allclose(np.exp(lw), [1.0, 3.0], rtol=1e-15)
    a = np.array([10.0, 20.0])
    w = np.exp(lw)
    assert (w * a).sum() / w.sum() == pytest.approx(17.5)
    assert effective_sample_size(lw) == pytest.approx(16.0 / 10.0)
    assert effective_sample_size(uniform_log_weights(7)) == pytest.approx(7.0)
    assert effective_sample_size(lw + 123.0) == pytest.approx(1.6)  # the scale of the weights does not matter
    assert effective_sample_size(np.array([])) == 0.0


def test_snis_terms_frozen_bias_scale_path_weight_and_multithermal() -> None:
    rows = [
        row(1, 2.0, tempering_mode="score"),
        row(2, 2.0, tempering_mode="score", frozen_bias_kbt=5.0),  # the frozen bias replaces the recorded one
        row(3, 2.0, tempering_mode="score", replica=1, log_path_weight=-1.0, multithermal_bias_kbt=0.5),
        row(4, 2.0, tempering_mode="score", replica=1, log_path_weight=-1.0, multithermal_bias_kbt=0.5,
            frozen_bias_kbt=3.0, frozen_total_bias_kbt=3.5),  # the frozen total holds the multithermal term
    ]
    lw = snis_log_weights(rows, tempering_mode="score", bias_scale={1: 0.5})
    #    a V + V_mt + ln W
    assert lw.tolist() == [2.0, 5.0, 0.5 * 2.0 + 0.5 - 1.0, 0.5 * 3.5 - 1.0]
    assert snis_log_weights(rows, tempering_mode="score").tolist() == [2.0, 5.0, 1.5, 2.5]


# ------------------------------------------------------------------------------------- bias before a draw
def journal_file(tmp_path: Path, rows: list[dict]) -> Path:
    path = tmp_path / "deposit_journal.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_pre_deposit_rows_takes_the_journal_value_where_the_cv_matches(tmp_path: Path) -> None:
    rows = [
        row(1, -3.0, cv=(0.1, 0.2)),                                    # replaced: -3.0 -> -4.0
        row(1, -2.0, cv=(0.3, 0.4), walker=1),                          # journal holds another CV: kept
        row(2, -1.0, cv=(0.5, 0.6)),                                    # no journal row: kept
        row(2, -5.0, cv=(0.7, 0.8), walker=1, frozen_bias_kbt=-5.0),    # frozen: untouched
        row(1, -6.0, cv=(0.9, 1.0), replica=1, multithermal_bias_kbt=0.5),  # replaced, with its multithermal bias
    ]
    journal = journal_file(tmp_path, [
        {"mc_step": 1, "replica_idx": 0, "walker_idx": 0, "cv": [0.1, 0.2], "explore_bias_kbt": -4.0},
        {"mc_step": 1, "replica_idx": 0, "walker_idx": 1, "cv": [9.9, 9.9], "explore_bias_kbt": -7.0},
        {"mc_step": 1, "replica_idx": 1, "walker_idx": 0, "cv": [0.9, 1.0], "explore_bias_kbt": -6.5,
         "multithermal_bias_kbt": 0.25},
        {"mc_step": 2, "replica_idx": 0, "walker_idx": 1, "cv": [0.7, 0.8], "explore_bias_kbt": -8.0},
        {"mc_step": 3, "replica_idx": 0, "walker_idx": 0, "cv": [0.1, 0.2], "explore_bias_kbt": -9.0},  # later round
    ])
    out, report = pre_deposit_rows(rows, journal)
    assert [r.explore_bias_kbt for r in out] == [-4.0, -2.0, -1.0, -5.0, -6.5]
    assert out[4].multithermal_bias_kbt == 0.25 and out[3] is rows[3] and out[1] is rows[1]
    assert (report.n_rows, report.n_frozen, report.n_replaced, report.n_swapped, report.n_missing) == (5, 1, 2, 1, 1)
    assert report.timing == "mixed"
    assert report.shift_kbt == {"mean": 0.75, "median": 0.75, "max": 1.0, "min": 0.5}
    assert [r.explore_bias_kbt for r in rows] == [-3.0, -2.0, -1.0, -5.0, -6.0]  # the input is not changed


def test_pre_deposit_rows_without_a_journal_or_without_need(tmp_path: Path) -> None:
    rows = [row(1, -3.0), row(2, -1.0, walker=1)]
    out, report = pre_deposit_rows(rows, tmp_path / "missing.jsonl")
    assert out == rows and report.timing == "post" and report.n_missing == 2 and report.shift_kbt is None
    out, report = pre_deposit_rows(rows, None)
    assert out == rows and report.timing == "post"
    frozen = [row(5, -3.0, frozen_bias_kbt=-3.0), row(6, 0.0, frozen_total_bias_kbt=1.0)]
    out, report = pre_deposit_rows(frozen, tmp_path / "missing.jsonl")
    assert out == frozen and report.timing == "pre" and report.n_frozen == 2 and report.n_missing == 0
    journal = journal_file(tmp_path, [{"mc_step": 1, "replica_idx": 0, "walker_idx": 0, "cv": [0.0, 0.0],
                                       "explore_bias_kbt": -3.5},
                                      {"mc_step": 2, "replica_idx": 0, "walker_idx": 1, "cv": [0.0, 0.0],
                                       "explore_bias_kbt": -1.5}])
    out, report = pre_deposit_rows(rows, journal)
    assert [r.explore_bias_kbt for r in out] == [-3.5, -1.5] and report.timing == "pre"


# ------------------------------------------------------------------------------------------ one cell
def toy_run(tmp_path: Path, samples: list[dict], *, bias: str, journal: list[dict] | None = None,
            names=("a", "b"), bias_sharing: str = "global") -> tuple[Path, dict]:
    run = tmp_path / "run"
    gen = run / "checkpoints" / "step_000000000004-toy"
    (gen / "rank_000").mkdir(parents=True)
    (gen / "all_replicas_cv_dump.json").write_text(json.dumps(
        {"stored_cv_names": list(names), "samples": samples, "bias_sharing": bias_sharing,
         "replica_ladder": [{"replica_idx": 0, "bias_scale": 1.0}]}).replace("null", "NaN"))
    if journal is not None:
        (gen / "rank_000" / "deposit_journal.jsonl").write_text("".join(json.dumps(r) + "\n" for r in journal))
    campaign = {"bias": {"method": bias}, "study": {"reshuffle_prob": 1.0 if bias == "none" else 0.0,
                                                    "fes": {"cv_names": ["b", "a"], "dump_cvs": list(names),
                                                            "burnin_fraction": 0.5}}}
    return run, campaign


def sample(round: int, cv, bias: float, walker: int = 0, replica: int = 0, **more) -> dict:
    return {"replica_idx": replica, "walker_idx": walker, "mc_step": round, "cv": list(cv), "explore_bias_kbt": bias,
            **more}


def test_load_cell_independent_draws_are_all_kept_with_equal_weight(tmp_path: Path) -> None:
    run, campaign = toy_run(tmp_path, [sample(r, (r, 10.0 * r), 0.0) for r in (1, 2, 3, 4)], bias="none")
    cell = load_cell(run, campaign)
    assert cell.kind == "independent" and cell.estimator == "uniform" and cell.burnin_fraction == 0.0
    assert cell.n == 4 and cell.ess == 4.0 and cell.weights.tolist() == [1.0] * 4
    assert cell.plane == ("b", "a")  # the campaign's plane, found by name among the stored columns
    assert cell.on_plane().tolist() == [[10.0, 1.0], [20.0, 2.0], [30.0, 3.0], [40.0, 4.0]]
    assert cell.column("a").tolist() == [1.0, 2.0, 3.0, 4.0] and cell.last_round == 4


def test_load_cell_snis_with_the_bias_before_each_draw(tmp_path: Path) -> None:
    samples = [sample(r, (0.1 * r, 0.0), b) for r, b in ((1, -9.0), (2, -8.0), (3, 0.0), (4, math.log(4.0)))]
    journal = [{"mc_step": 4, "replica_idx": 0, "walker_idx": 0, "cv": [0.4, 0.0], "explore_bias_kbt": math.log(3.0)}]
    run, campaign = toy_run(tmp_path, samples, bias="opes_explore", journal=journal)
    cell = load_cell(run, campaign, estimator="snis")
    assert cell.kind == "opes" and cell.estimator == "snis" and cell.burnin_fraction == 0.5
    assert cell.round.tolist() == [3, 4]  # the first half of the rounds is burn-in
    np.testing.assert_allclose(cell.weights, [1.0 / 3.0, 1.0], rtol=1e-15)  # round 4 with the journal's ln 3
    assert cell.ess == pytest.approx((1 + 3) ** 2 / (1 + 9))
    assert cell.info["pre_deposit"].timing == "mixed" and cell.info["pre_deposit"].n_replaced == 1
    recorded = load_cell(run, campaign, estimator="snis", bias_timing="post")
    np.testing.assert_allclose(recorded.weights, [0.25, 1.0], rtol=1e-15)  # the dump's ln 4
    everything = load_cell(run, campaign, estimator="snis", burnin_fraction=0.0, bias_timing="post")
    assert everything.n == 4 and everything.log_weights.tolist() == [-9.0, -8.0, 0.0, math.log(4.0)]


def test_load_cell_replica_limit_and_finite_plane(tmp_path: Path) -> None:
    samples = [sample(1, (0.0, 0.0), 0.0), sample(2, (1.0, None), 0.0), sample(1, (2.0, 0.0), 0.0, replica=1),
               sample(2, (3.0, 0.0), 0.0, replica=1)]
    run, campaign = toy_run(tmp_path, samples, bias="opes_composite", bias_sharing="per_group")
    cell = load_cell(run, campaign, burnin_fraction=0.0)
    assert cell.kind == "composite" and cell.estimator == "snis"
    assert cell.replica.tolist() == [0, 0]  # one bias per replica: the untempered replica alone
    assert load_cell(run, campaign, burnin_fraction=0.0, finite_plane=True).round.tolist() == [1]
    assert load_cell(run, campaign, burnin_fraction=0.0, max_replica=None).replica.tolist() == [0, 0, 1, 1]
    assert load_cell(run, campaign, max_replica=None).round.tolist() == [2, 2]  # burn-in per replica
    with pytest.raises(ValueError, match="one OPES bias"):
        load_cell(run, campaign, estimator="epoch_mbar")
    with pytest.raises(ValueError, match="estimator"):
        load_cell(run, campaign, estimator="mbar")


def test_load_cell_epoch_mbar_falls_back_to_snis_without_a_journal(tmp_path: Path) -> None:
    samples = [sample(r, (0.1 * r, 0.0), -1.0 * r) for r in (1, 2, 3, 4)]
    run, campaign = toy_run(tmp_path, samples, bias="opes_metad")
    cell = load_cell(run, campaign)  # the paper's estimator: epoch MBAR, as no kept sample is frozen
    assert cell.estimator == "snis" and "no deposit journal" in cell.info["fallback"]
    assert cell.log_weights.tolist() == [-3.0, -4.0]
    with pytest.raises(FileNotFoundError):
        load_cell(tmp_path / "nowhere", campaign)
