"""Bias-epoch MBAR for OPES cells: the journal replay and the epoch states.

A small multi-walker OPES run is simulated in the test: each round the walkers
move, every walker's row is journaled *before* the bank update with the bias
it saw (as ``_deposit_one_bucket`` does), and the bank deposits with
``update_batch``. The replay must then reproduce, to round-off, every row's
recorded bias and the live final bank, and an epoch MBAR whose samples all
come from the frozen bank must equal SNIS with the frozen bias.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tps_cofolding.evaluation.tps.deposit_journal import DepositRecord
from tps_cofolding.evaluation.tps.epoch_mbar import (
    DEFAULT_REPLAY_ATOL_KBT,
    NLIST_REPLAY_ATOL_KBT,
    ReplayMismatchError,
    assign_epoch_states,
    build_opes_epoch_mbar,
    check_replay,
    epoch_layout,
    evaluate_bank_kbt,
    fresh_bank_like,
    load_journal_records,
    replay_journal,
    replay_tolerance_kbt,
)
from tps_cofolding.evaluation.tps.deposit_journal import save_deposit_journal_jsonl
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias


def _bank(*, n_walkers: int, update_until: int | None, explore: bool = False, adaptive: bool = True) -> TorchOPESBias:
    return TorchOPESBias(
        ndim=2, kbt=2.5, barrier=12.0, biasfactor=6.0, explore=explore,
        adaptive_sigma=adaptive, adaptive_sigma_stride=4 if adaptive else None,
        sigma_min=[0.01, 0.01], fixed_sigma=None if adaptive else [0.08, 0.08],
        compression_threshold=1.0, recursive_merge=False, num_walkers=n_walkers,
        update_until=update_until, max_bias_height_kbt=1.0, deposit_weight_mode="vanilla",
    )


def simulate(*, n_walkers=5, n_steps=60, update_until=30, seed=0, explore=False, adaptive=True):
    """A live run: (final live bank, journal rows, per-sample (step, walker, cv, recorded bias, frozen bias))."""
    rng = np.random.default_rng(seed)
    bank = _bank(n_walkers=n_walkers, update_until=update_until, explore=explore, adaptive=adaptive)
    centres = rng.normal(0.0, 0.4, size=(n_walkers, 2))
    x = centres.copy()
    records, samples = [], []
    for step in range(1, n_steps + 1):
        x = centres + 0.6 * (x - centres) + rng.normal(0.0, 0.08, size=x.shape)
        cv = torch.as_tensor(x, dtype=torch.float64)
        seen = (bank.batch_evaluate(cv) / bank.kbt).numpy()
        bank.evaluate(cv[0])  # a live acceptance-step evaluation the journal does not see
        for w in range(n_walkers):
            records.append(DepositRecord(
                cv=tuple(float(v) for v in x[w]), sigma=(0.0, 0.0), mc_step=step, replica_idx=0, walker_idx=w,
                path_eps_quadratic=None, path_score_linear=None, path_score_quadratic=None, path_noise_dof=None,
                explore_bias_kbt=float(seen[w]), bias_scale=1.0, score_scale=1.0, noise_scale=1.0,
                height_scale_live=1.0, log_path_weight=0.0, source="raw",
            ))
            frozen = float(seen[w]) if update_until is not None and step > update_until else None
            samples.append((step, w, x[w].copy(), float(seen[w]), frozen))
        bank.update_batch(cv, step, walker_ids=list(range(n_walkers)))
    return bank, records, samples


def _arrays(samples):
    steps = np.array([s[0] for s in samples], dtype=np.int64)
    cv = np.array([s[2] for s in samples])
    rec = np.array([s[3] for s in samples])
    return steps, cv, rec


@pytest.mark.parametrize("explore", [False, True])
def test_replay_reproduces_every_journal_row_and_the_live_bank(explore: bool) -> None:
    live, records, samples = simulate(explore=explore)
    replay = replay_journal(records, live, snapshot_steps=[1, 10, 25])
    assert replay.n_checked == len(records)
    assert replay.max_abs_err_kbt <= 1e-10
    assert replay.final.n_kernels == live.n_kernels
    assert replay.final.counter == live.counter
    assert replay.last_deposit_step == 30 and replay.last_step == 60
    _, cv, _ = _arrays(samples)
    probe = np.random.default_rng(3).normal(0.0, 0.5, size=(500, 2))
    np.testing.assert_allclose(evaluate_bank_kbt(replay.final, probe), evaluate_bank_kbt(live, probe), atol=1e-10)
    report = check_replay(replay, live=live, live_cv=cv)
    assert report["live_bank_max_abs_err_kbt"] <= 1e-10
    assert report["atol_kbt"] == DEFAULT_REPLAY_ATOL_KBT


def test_snapshots_are_the_bank_each_round_saw() -> None:
    live, records, samples = simulate()
    replay = replay_journal(records, live, snapshot_steps=[5, 12, 29])
    steps, cv, rec = _arrays(samples)
    snap = {s: (cv[steps == s], rec[steps == s]) for s in (5, 12, 29)}
    report = check_replay(replay, snapshot_samples=snap)
    assert report["snapshot_samples_max_abs_err_kbt"] <= 1e-10
    assert report["snapshot_samples_n"] == 15


def test_frozen_samples_match_the_final_bank() -> None:
    live, records, samples = simulate()
    replay = replay_journal(records, live)
    frozen = [s for s in samples if s[4] is not None]
    report = check_replay(replay, recorded_cv=np.array([s[2] for s in frozen]),
                          recorded_kbt=np.array([s[4] for s in frozen]))
    assert report["frozen_samples_n"] == len(frozen) > 0
    assert report["frozen_samples_max_abs_err_kbt"] <= 1e-10


def test_a_corrupted_row_or_a_wrong_bank_raises() -> None:
    live, records, samples = simulate()
    bad = list(records)
    i = 3 * 5 + 2  # round 4, walker 2
    r = bad[i]
    bad[i] = DepositRecord(**{**r.__dict__, "explore_bias_kbt": r.explore_bias_kbt + 1e-3})
    with pytest.raises(ReplayMismatchError, match="journal"):
        check_replay(replay_journal(bad, live))
    other, _, _ = simulate(seed=9)
    _, cv, _ = _arrays(samples)
    with pytest.raises(ReplayMismatchError, match="live bank"):
        check_replay(replay_journal(records, live), live=other, live_cv=cv)


def test_replay_ignores_rows_after_the_freeze_like_the_live_bank() -> None:
    live, records, _ = simulate(n_steps=60, update_until=20)
    head = [r for r in records if r.mc_step <= 20]
    a, b = replay_journal(records, live), replay_journal(head, live)
    probe = np.random.default_rng(1).normal(0.0, 0.5, size=(200, 2))
    np.testing.assert_allclose(evaluate_bank_kbt(a.final, probe), evaluate_bank_kbt(b.final, probe), atol=1e-12)


def test_fresh_bank_keeps_hyperparameters_and_empties_the_bank() -> None:
    live, _, _ = simulate()
    fresh = fresh_bank_like(live)
    assert fresh.n_kernels == 0 and fresh.counter == 1 and fresh._is_first_step
    for name in ("update_until", "adaptive_sigma", "adaptive_sigma_stride", "num_walkers", "explore",
                 "max_bias_height_kbt", "compression_threshold", "recursive_merge", "biasfactor", "epsilon"):
        assert getattr(fresh, name) == getattr(live, name), name
    assert live.n_kernels > 0  # the template is untouched


def test_tolerance_is_round_off_unless_the_bank_has_a_neighbour_list() -> None:
    bank = _bank(n_walkers=2, update_until=None)
    assert replay_tolerance_kbt(bank) == DEFAULT_REPLAY_ATOL_KBT
    bank.nlist = True
    assert replay_tolerance_kbt(bank) == NLIST_REPLAY_ATOL_KBT


def test_load_journal_records_skips_rows_after_max_step(tmp_path) -> None:
    _, records, _ = simulate(n_steps=12, update_until=6)
    path = tmp_path / "deposit_journal.jsonl"
    save_deposit_journal_jsonl(path, records)
    assert len(load_journal_records(path)) == len(records)
    head = load_journal_records(path, max_step=6)
    assert len(head) == 6 * 5 and max(r.mc_step for r in head) == 6
    assert head == [r for r in records if r.mc_step <= 6]


def test_epoch_layout_and_state_assignment() -> None:
    starts, reps = epoch_layout(1, 100, 4)
    np.testing.assert_array_equal(starts, [1, 26, 51, 76])
    np.testing.assert_array_equal(reps, [13, 38, 63, 88])
    starts, reps = epoch_layout(1, 100, 4, representative="start")
    np.testing.assert_array_equal(reps, starts)
    _, reps = epoch_layout(1, 100, 4, available_steps=[1, 20, 30, 60, 99])
    np.testing.assert_array_equal(reps, [20, 30, 60, 99])
    state = assign_epoch_states(np.array([0, 1, 25, 26, 100, 101, 500]), np.array([1, 26, 51, 76]), 100)
    np.testing.assert_array_equal(state, [0, 0, 0, 1, 3, 4, 4])
    starts, _ = epoch_layout(5, 7, 10)  # fewer rounds than epochs
    np.testing.assert_array_equal(starts, [5, 6, 7])


def _epoch_mbar(live, records, samples, n_epochs=4):
    steps, cv, _ = _arrays(samples)
    jsteps = sorted({r.mc_step for r in records})
    replay = replay_journal(records, live, snapshot_steps=[])
    starts, reps = epoch_layout(jsteps[0], replay.last_deposit_step, n_epochs, available_steps=jsteps)
    replay = replay_journal(records, live, snapshot_steps=reps.tolist())
    table = build_opes_epoch_mbar(replay, starts=starts, reps=reps, steps=steps, cv=cv,
                                  bias_scale=np.ones(len(samples)), extra_n=np.zeros(len(samples)))
    return table, steps


def test_one_state_epoch_mbar_is_snis_with_the_frozen_bias() -> None:
    live, records, samples = simulate()
    table, steps = _epoch_mbar(live, records, samples)
    after = steps > 30
    res = table.solve(after)
    assert res.states.tolist() == [table.n_states - 1]  # only the final (frozen) bank holds samples
    frozen = np.array([s[4] for s in samples], dtype=object)[after].astype(np.float64)
    snis = frozen - np.logaddexp.reduce(frozen)
    np.testing.assert_allclose(res.log_weights, snis, atol=1e-10)


def test_epoch_mbar_pools_every_epoch_and_normalises() -> None:
    live, records, samples = simulate()
    table, steps = _epoch_mbar(live, records, samples, n_epochs=5)
    res = table.solve(np.ones(len(samples), dtype=bool))
    assert res.solution.converged
    assert res.states.size == 6  # five epochs and the frozen bank
    assert np.exp(np.logaddexp.reduce(res.log_weights)) == pytest.approx(1.0)
    np.testing.assert_allclose(res.weight_matrix.sum(axis=0), 1.0, atol=1e-9)
    assert len(table.drift_kbt()) == table.n_states - 1
