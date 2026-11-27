"""Composite checkpoint diagnostics must evaluate in batches, not per sample.

Every 250-round checkpoint of a composite cell (``opes_composite_pt_*``)
stalled for hours after the all-replica CV dump with one CPU thread busy and
the GPU idle. The MBAR pooled FES cross-evaluates every retained sample at
every rung, and the composite callback behind it
(:func:`per_replica_composite_bias_kbt_fn`) did that one sample at a time:
a scalar kernel ``evaluate``, a scalar multithermal ``evaluate`` and a torch
round trip for the path weight, per ``(sample, rung)``. At 114 rungs and
220k retained samples that is 2.5e7 scalar torch calls, close to five hours,
and it grew with every checkpoint. The journal-replay composite FES had the
same loop over every deposit ever made.

These tests pin the batched paths to the scalar ones they replace and forbid
the hot callback from touching the scalar path again.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tps_cofolding.io.journal import DepositRecord, MultithermalObservationRecord
from tps_cofolding.reweighting.composite import composite_reference_log_weights
from tps_cofolding.reweighting.pooled_mbar import build_reduced_potential_matrix
from tps_cofolding.tps.samples import ReplicaCVSample, path_stat_arrays
from tps_cofolding.reweighting.pooled_mbar import per_replica_composite_bias_kbt_fn
from tps_cofolding.enhanced.composite.bias import CompositeOneOPESBias
from tps_cofolding.enhanced.composite.multithermal import TorchOPESExpanded
from tps_cofolding.enhanced.opes.bias import TorchOPESBias
from tps_cofolding.enhanced.unwrap import evaluate_bias_kbt
from tps_cofolding.enhanced.tempering.path_weight import (
    PathStatSums,
    joint_tempering_log_weight_from_sums,
    joint_tempering_log_weight_from_sums_batch,
)

_KBT = 2.4943398
_DIM = 6
_RUNGS = (
    # (gamma, c): score tempering, joint tempering, and the pure-temperature
    # ladder gamma = 1/c^2 where the drift shift vanishes.
    (1.0, 1.0),
    (0.9, 1.0),
    (1.2, 1.0),
    (1.0 / 1.21, 1.1),
    (0.8, 1.3),
    (1.0, 0.9),
)


def _composite(
    score_scale: float,
    noise_scale: float,
    seed: int,
    *,
    hot: bool = True,
) -> CompositeOneOPESBias:
    kernel = TorchOPESBias(
        ndim=2,
        kbt=_KBT,
        barrier=20.0,
        biasfactor=8.0,
        pace=1,
        explore=False,
        fixed_sigma=[0.05, 0.05],
        device="cpu",
    )
    gen = torch.Generator().manual_seed(seed)
    for step in range(1, 40):
        kernel.update(torch.rand(2, generator=gen, dtype=torch.float64) * 0.5, step)
    mt = None
    if hot:
        mt = TorchOPESExpanded(
            kbt=_KBT, temp_max=400.0, pace=1, observation_steps=1, device="cpu",
        )
        mt.update(2.0, 1)
    return CompositeOneOPESBias(
        kernel=kernel,
        multithermal=mt,
        cv_names=("rmsd_a", "rmsd_b"),
        score_scale=score_scale,
        noise_scale=noise_scale,
    )


def _sums(rng: np.random.Generator) -> PathStatSums:
    eta = rng.normal(0.0, 1.0, size=_DIM)
    return PathStatSums(
        eps_quadratic=float(eta @ eta),
        linear=float(rng.normal()),
        quadratic=float(abs(rng.normal())),
        noise_dof=float(_DIM),
    )


def _samples(n_per_rung: int, rungs: int, *, drop_stats_every: int = 0) -> list[ReplicaCVSample]:
    rng = np.random.default_rng(0)
    rows: list[ReplicaCVSample] = []
    for rung in range(rungs):
        for step in range(n_per_rung):
            s = _sums(rng)
            cv = tuple(float(v) for v in rng.uniform(0.0, 0.5, size=3))
            missing = drop_stats_every and (step % drop_stats_every == 0)
            rows.append(
                ReplicaCVSample(
                    replica_idx=rung,
                    mc_step=step,
                    cv=cv,
                    explore_bias_kbt=0.0,
                    path_eps_quadratic=None if missing else s.eps_quadratic,
                    path_score_linear=None if missing else s.linear,
                    path_score_quadratic=None if missing else s.quadratic,
                    path_noise_dof=None if missing else s.noise_dof,
                    tempering_mode="score",
                ),
            )
    return rows


def test_batched_path_weight_matches_scalar_for_every_rung_family() -> None:
    rng = np.random.default_rng(1)
    sums = [_sums(rng) for _ in range(50)]
    stats = path_stat_arrays(
        [
            ReplicaCVSample(
                replica_idx=0, mc_step=i, cv=(0.0,), explore_bias_kbt=0.0,
                path_eps_quadratic=s.eps_quadratic, path_score_linear=s.linear,
                path_score_quadratic=s.quadratic, path_noise_dof=s.noise_dof,
            )
            for i, s in enumerate(sums)
        ],
    )
    assert stats.valid.all()
    for gamma, c in _RUNGS:
        got = joint_tempering_log_weight_from_sums_batch(
            stats.eps_quadratic, stats.linear, stats.quadratic, stats.noise_dof,
            score_scale=gamma, noise_scale=c,
        )
        want = np.asarray(
            [joint_tempering_log_weight_from_sums(s, score_scale=gamma, noise_scale=c) for s in sums],
        )
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-10)
        if (gamma, c) == (1.0, 1.0):
            assert np.all(got == 0.0)


def test_path_stat_arrays_marks_rows_without_drift_statistics_invalid() -> None:
    rows = _samples(6, 1, drop_stats_every=3)
    stats = path_stat_arrays(rows)
    assert stats.valid.tolist() == [row.stat_sums is not None for row in rows]
    assert np.all(stats.linear[~stats.valid] == 0.0)


def test_expanded_bias_batch_matches_scalar() -> None:
    mt = TorchOPESExpanded(kbt=_KBT, temp_max=400.0, pace=1, observation_steps=1, device="cpu")
    energies = np.linspace(-5.0, 15.0, 37)
    # Not initialised yet: zero bias on both paths.
    assert mt.evaluate(3.0) == 0.0
    assert np.all(mt.evaluate_batch(torch.as_tensor(energies)).numpy() == 0.0)
    mt.update(2.0, 1)
    mt.update(4.0, 2)
    got = mt.evaluate_batch(torch.as_tensor(energies), chunk=8).numpy()
    want = np.asarray([mt.evaluate(float(u)) for u in energies])
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)
    assert np.ptp(want) > 0.0


@pytest.mark.parametrize("gamma,c", [(0.9, 1.0), (0.8, 1.3), (1.0 / 1.21, 1.1)])
def test_composite_batch_evaluators_match_scalar(gamma: float, c: float) -> None:
    bias = _composite(gamma, c, seed=3)
    rows = _samples(40, 1, drop_stats_every=7)
    cv = np.asarray([row.cv for row in rows], dtype=np.float64)
    stats = path_stat_arrays(rows)

    kernel = bias.evaluate_kernel_kbt_batch(cv)
    np.testing.assert_allclose(
        kernel, [bias.evaluate_kernel_kbt(row.cv) for row in rows], rtol=1e-12, atol=1e-12,
    )
    assert np.ptp(kernel) > 0.0

    mt = bias.evaluate_multithermal_kbt_from_sums(
        stats.eps_quadratic, stats.linear, stats.quadratic, stats.noise_dof, valid=stats.valid,
    )
    want = np.asarray([bias.evaluate_multithermal_kbt(row.stat_sums) for row in rows])
    np.testing.assert_allclose(mt, want, rtol=1e-12, atol=1e-12)
    assert np.all(mt[~stats.valid] == 0.0)
    assert np.ptp(mt[stats.valid]) > 0.0

    cold = _composite(gamma, c, seed=4, hot=False)
    assert np.all(
        cold.evaluate_multithermal_kbt_from_sums(
            stats.eps_quadratic, stats.linear, stats.quadratic, stats.noise_dof,
        )
        == 0.0,
    )


def test_mbar_callback_is_batched_and_matches_row_by_row(monkeypatch: pytest.MonkeyPatch) -> None:
    composites = {0: _composite(1.0, 1.0, seed=1), 1: _composite(0.9, 1.0, seed=2), 2: _composite(0.8, 1.3, seed=5)}
    samples = _samples(30, 3)
    kept = samples[11:]
    cv = np.asarray([row.cv for row in kept], dtype=np.float64)
    want = {
        rung: np.asarray(
            [
                bias.evaluate_kernel_kbt(row.cv) + bias.evaluate_multithermal_kbt(row.stat_sums)
                for row in kept
            ],
        )
        for rung, bias in composites.items()
    }
    fn = per_replica_composite_bias_kbt_fn(composites, samples)

    def _forbidden(*_args, **_kwargs):
        raise AssertionError("checkpoint callback fell back to a per-sample scalar evaluation")

    # The scalar paths are what stalled production; the callback must not use them.
    monkeypatch.setattr(TorchOPESBias, "evaluate", _forbidden)
    monkeypatch.setattr(TorchOPESExpanded, "evaluate", _forbidden)
    monkeypatch.setattr(CompositeOneOPESBias, "evaluate_kernel_kbt", _forbidden)
    monkeypatch.setattr(CompositeOneOPESBias, "evaluate_multithermal_kbt", _forbidden)
    for rung in composites:
        got = fn(rung, 0, cv, rows=kept)
        np.testing.assert_allclose(got, want[rung], rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match="CV rows"):
        fn(0, 0, cv[:-1], rows=kept)


def test_reduced_potentials_match_scalar_rescoring_on_a_joint_ladder() -> None:
    ladder = [
        {"replica_idx": 0, "gamma": 1.0, "c": 1.0, "bias_scale": 1.0},
        {"replica_idx": 1, "gamma": 0.9, "c": 1.0, "bias_scale": 0.7},
        {"replica_idx": 2, "gamma": 1.0 / 1.21, "c": 1.1, "bias_scale": 1.0},
        {"replica_idx": 3, "gamma": 0.8, "c": 1.3, "bias_scale": 0.5},
    ]
    composites = {
        int(r["replica_idx"]): _composite(float(r["gamma"]), float(r["c"]), seed=10 + int(r["replica_idx"]))
        for r in ladder
    }
    samples = _samples(12, 4)
    kept = samples[5:]
    states = build_reduced_potential_matrix(
        kept, ladder=ladder, per_replica_bias_kbt_fn=per_replica_composite_bias_kbt_fn(composites, samples),
    )
    assert states.u_kn.shape == (4, len(kept))
    for k, rung in enumerate(ladder):
        bias = composites[int(rung["replica_idx"])]
        want = np.asarray(
            [
                joint_tempering_log_weight_from_sums(
                    row.stat_sums, score_scale=float(rung["gamma"]), noise_scale=float(rung["c"]),
                )
                + float(rung["bias_scale"])
                * (bias.evaluate_kernel_kbt(row.cv) + bias.evaluate_multithermal_kbt(row.stat_sums))
                for row in kept
            ],
        )
        np.testing.assert_allclose(states.u_kn[k], want, rtol=1e-12, atol=1e-10)


def _deposit(rng: np.random.Generator, *, rid: int, step: int, gamma: float, c: float, **over) -> DepositRecord:
    s = _sums(rng)
    fields = dict(
        cv=tuple(float(v) for v in rng.uniform(0.0, 0.5, size=2)),
        sigma=(0.05, 0.05),
        mc_step=step,
        replica_idx=rid,
        walker_idx=step % 2,
        path_eps_quadratic=s.eps_quadratic,
        path_score_linear=s.linear,
        path_score_quadratic=s.quadratic,
        path_noise_dof=s.noise_dof,
        explore_bias_kbt=0.0,
        bias_scale=0.8 if rid else 1.0,
        score_scale=gamma,
        noise_scale=c,
        height_scale_live=None,
        log_path_weight=None,
    )
    fields.update(over)
    return DepositRecord(**fields)


def _reference_composite_log_weights(deps, mts, *, kernels, multithermals) -> np.ndarray:
    """The per-record loop this replaces, kept verbatim as the oracle."""
    mt_by_key = {(int(r.mc_step), int(r.replica_idx), int(r.walker_idx)): r for r in mts}
    out = np.empty(len(deps))
    for i, dep in enumerate(deps):
        rid = int(dep.replica_idx)
        kernel_kbt = float(evaluate_bias_kbt(kernels[rid], torch.as_tensor(dep.cv, dtype=torch.float64)))
        mt_bias = multithermals.get(rid)
        v_mt = 0.0
        sums = dep.stat_sums
        if mt_bias is not None and bool(getattr(mt_bias, "initialized", False)) and sums is not None:
            u = -float(joint_tempering_log_weight_from_sums(sums, score_scale=dep.score_scale, noise_scale=dep.noise_scale))
            v_mt = float(mt_bias.evaluate(u)) / float(mt_bias.kbt)
        elif (int(dep.mc_step), rid, int(dep.walker_idx)) in mt_by_key and mt_bias is None:
            v_mt = float(mt_by_key[(int(dep.mc_step), rid, int(dep.walker_idx))].v_mt_kbt)
        path_w = dep.log_path_weight
        if path_w is None and sums is not None:
            path_w = float(joint_tempering_log_weight_from_sums(sums, score_scale=dep.score_scale, noise_scale=dep.noise_scale))
        out[i] = float(dep.bias_scale) * kernel_kbt + v_mt + float(path_w or 0.0)
    return out


def test_composite_journal_log_weights_match_the_record_loop() -> None:
    rng = np.random.default_rng(7)
    hot = _composite(0.8, 1.3, seed=21)          # rung 1: initialised multithermal
    cold = _composite(1.0, 1.0, seed=22, hot=False)  # rung 0: base rung
    sidecar = _composite(0.9, 1.0, seed=23, hot=False)  # rung 2: V_mt from the sidecar
    kernels = {0: cold.kernel, 1: hot.kernel, 2: sidecar.kernel}
    multithermals = {0: None, 1: hot.multithermal, 2: None}

    deps: list[DepositRecord] = []
    for step in range(30):
        deps.append(_deposit(rng, rid=0, step=step, gamma=1.0, c=1.0))
        deps.append(_deposit(rng, rid=1, step=step, gamma=0.8, c=1.3))
        deps.append(_deposit(rng, rid=2, step=step, gamma=0.9, c=1.0))
    # Recorded path weights override rescoring; missing stats mean cold + zero weight.
    deps[4] = _deposit(rng, rid=1, step=4, gamma=0.8, c=1.3, log_path_weight=-1.5)
    deps[7] = _deposit(
        rng, rid=1, step=7, gamma=0.8, c=1.3,
        path_eps_quadratic=None, path_score_linear=None, path_score_quadratic=None, path_noise_dof=None,
    )
    deps[8] = _deposit(
        rng, rid=2, step=8, gamma=0.9, c=1.0,
        path_score_linear=None, path_score_quadratic=None, log_path_weight=0.25,
    )
    mts = [
        MultithermalObservationRecord(
            cv=d.cv, mc_step=d.mc_step, replica_idx=d.replica_idx, walker_idx=d.walker_idx,
            path_eps_quadratic=1.0, path_score_linear=0.1, path_score_quadratic=0.2, path_noise_dof=6.0,
            score_scale=d.score_scale, noise_scale=d.noise_scale, u_surrogate=0.3, v_mt_kbt=float(0.1 * d.mc_step),
        )
        for d in deps
        if d.replica_idx == 2 and d.mc_step % 3 == 0
    ]
    got = composite_reference_log_weights(deps, mts, kernels=kernels, multithermals=multithermals)
    want = _reference_composite_log_weights(deps, mts, kernels=kernels, multithermals=multithermals)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-10)
    assert np.isfinite(got).all()
    # The three overrides each exercised a distinct branch.
    assert want[4] != want[5] and want[7] != want[10]
    assert composite_reference_log_weights([], mts, kernels=kernels, multithermals=multithermals).size == 0


# --- stop signals during the post-save diagnostics -------------------------


def _hooks(tmp_path, on_checkpoint):
    import random

    from tps_cofolding.io.checkpoint.hooks import CheckpointRoundHooks
    from tps_cofolding.io.checkpoint.manager import CheckpointRuntime, OneOPESCheckpointManager
    from tps_cofolding.io.checkpoint.compatibility import CompatibilitySpec

    spec = CompatibilitySpec(
        oneopes_mode="oneopes", n_replicas=1, replica_configs=({"kbt": 1.0},),
        exchange_interval=1, n_walkers_per_replica=1, master_seed=1, world_size=1,
    )
    manager = OneOPESCheckpointManager(tmp_path, compatibility=spec)
    runtime = CheckpointRuntime(driver_rng=random.Random(0), target_rounds=10)
    hooks = CheckpointRoundHooks(
        manager, runtime, interval_rounds=1, target_rounds=10, on_checkpoint=on_checkpoint,
    )
    return hooks, manager


@pytest.fixture
def _clean_signal_flags():
    from tps_cofolding.io.checkpoint.manager import OneOPESCheckpointManager

    OneOPESCheckpointManager.reset_signal_flags()
    yield OneOPESCheckpointManager
    OneOPESCheckpointManager.reset_signal_flags()


def test_usr1_during_diagnostics_stops_them_and_keeps_its_request(tmp_path, monkeypatch, _clean_signal_flags):
    """A USR1 that lands in the hook is honoured at the next round, not swallowed."""
    import random

    mgr_cls = _clean_signal_flags
    seen: list[bool] = []

    def on_checkpoint(gen_dir, state, *, should_stop):
        seen.append(should_stop())
        mgr_cls.request_checkpoint = True  # the signal handler fires mid-hook
        seen.append(should_stop())

    hooks, manager = _hooks(tmp_path, on_checkpoint)
    monkeypatch.setattr(manager, "save_generation", lambda state, runtime, **_: tmp_path / "gen")
    mgr_cls.request_checkpoint = True  # the USR1 that triggered this save
    hooks._save_sync(object(), random.Random(0), completed=5, is_final=False)
    assert seen == [False, True]
    assert mgr_cls.request_checkpoint is True
    assert hooks._should_checkpoint(6, is_final=False)


def test_term_during_diagnostics_exits_after_the_hook_returns(tmp_path, monkeypatch, _clean_signal_flags):
    import random

    mgr_cls = _clean_signal_flags
    calls: list[str] = []

    def on_checkpoint(gen_dir, state, *, should_stop):
        mgr_cls.request_exit = True
        calls.append("stop" if should_stop() else "go")

    hooks, manager = _hooks(tmp_path, on_checkpoint)
    monkeypatch.setattr(manager, "save_generation", lambda state, runtime, **_: tmp_path / "gen")
    with pytest.raises(SystemExit) as info:
        hooks._save_sync(object(), random.Random(0), completed=5, is_final=False)
    assert info.value.code == 130
    assert calls == ["stop"]


def test_legacy_two_argument_hook_still_runs(tmp_path, monkeypatch, _clean_signal_flags):
    import random

    calls: list[tuple] = []
    hooks, manager = _hooks(tmp_path, lambda gen_dir, state: calls.append((gen_dir, state)))
    monkeypatch.setattr(manager, "save_generation", lambda state, runtime, **_: tmp_path / "gen")
    hooks._save_sync("state", random.Random(0), completed=5, is_final=False)
    assert calls == [(tmp_path / "gen", "state")]
    assert _clean_signal_flags.request_checkpoint is False


def test_pooled_fes_writer_skips_remaining_estimators_once_stopped(tmp_path) -> None:
    from tps_cofolding.io.landscape_files import _write_pooled_fes_estimators

    rows = _samples(20, 2)
    ladder = [
        {"replica_idx": 0, "gamma": 1.0, "c": 1.0, "bias_scale": 1.0},
        {"replica_idx": 1, "gamma": 0.9, "c": 1.0, "bias_scale": 1.0},
    ]
    polls: list[int] = []

    def should_stop() -> bool:
        polls.append(1)
        return len(polls) > 1  # first estimator runs, the rest are skipped

    written = _write_pooled_fes_estimators(
        rows, out_dir=tmp_path, fes_cfg={"estimators": ["per_replica", "opes", "mbar"], "grid_min": 0.0, "grid_max": 0.5},
        cv_index=0, kbt=_KBT, sigma=0.01, tempering_mode="score", replica_ladder=ladder,
        run_root=tmp_path, bias_sharing="per_group", should_stop=should_stop,
    )
    assert written["per_replica"] is not None
    assert written["opes"] is None and written["mbar"] is None
    assert sorted(p.name for p in tmp_path.glob("*.json")) == ["all_replicas_score_reweight_fes.json"]
