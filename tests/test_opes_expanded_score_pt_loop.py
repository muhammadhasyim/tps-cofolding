"""Wiring tests for :class:`TorchOPESExpandedScorePT` inside ``loop.tps_step``
and ``replica_exchange``'s global-bucket deposit / cross-replica-batch gating.

The bias's own math (v(S), DeltaF update, acceptance factor) is unit-tested
in ``test_opes_expanded_score_pt.py``; these tests only check that the TPS
loop *dispatches* to the path-sums API instead of the CV-kernel one.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import torch

from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.loop import tps_step
from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig
from tps_cofolding.evaluation.tps.replica_exchange import (
    ReplicaState,
    _deposit_by_bias_group,
    advance_oneopes_round,
    can_batch_cross_replica_shoots,
    init_oneopes_state,
)
from tps_cofolding.physics.bias.opes_expanded_score_pt import TorchOPESExpandedScorePT
from tps_cofolding.physics.tilt import PathStatSums

from tests.test_tps_loop import LoopFakeKernel, _always_reactive, _terminal_x_cv


def _score_tempered_path(linear: float, quadratic: float, *, n_steps: int = 2) -> TPSPath:
    """A path with hand-set (L, Q) score-tempering sums (no drift/noise stats)."""
    return TPSPath(
        trajectory=torch.zeros(n_steps + 1, 1, 1, 3, dtype=torch.float64),
        sigmas=torch.linspace(1.0, 0.1, n_steps + 1, dtype=torch.float64),
        step_score_linear=torch.full((n_steps,), linear / n_steps, dtype=torch.float64),
        step_score_quadratic=torch.full((n_steps,), quadratic / n_steps, dtype=torch.float64),
    )


class _ScoreTemperedSuffixKernel:
    """Fake kernel whose one-step suffix carries a fixed (L, Q) increment."""

    def __init__(self, *, suffix_linear: float, suffix_quadratic: float) -> None:
        self._suffix_linear = suffix_linear
        self._suffix_quadratic = suffix_quadratic
        self.last_guide_fn = None

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    def generate_suffix(self, x_k, start_step, **kwargs):
        del start_step
        self.last_guide_fn = kwargs.get("guide_fn")
        traj = torch.cat([x_k.unsqueeze(0), x_k.unsqueeze(0).clone()], dim=0)
        return TPSPath(
            trajectory=traj,
            sigmas=torch.tensor([0.5, 0.1], dtype=torch.float64),
            step_score_linear=torch.tensor([self._suffix_linear], dtype=torch.float64),
            step_score_quadratic=torch.tensor([self._suffix_quadratic], dtype=torch.float64),
        )


@dataclass
class _TrackingExpanded(TorchOPESExpandedScorePT):
    """Spies on the path-sums API without changing the underlying math.

    ``update_from_path_sums`` is a thin wrapper over ``update_batch_from_path_sums``
    (see the base class), so overriding only the batch method also captures
    ``tps_step``'s single-observation deposit calls. Likewise
    ``compute_acceptance_factor_from_path_sums`` is now a thin wrapper over
    ``compute_acceptance_factor_from_path_sums_batch`` (``N=1``), so a scalar
    call also appends a length-1 entry to ``batch_accept_calls``.
    """

    acceptance_calls: list[tuple[PathStatSums, PathStatSums]] = field(
        default_factory=list, init=False, repr=False,
    )
    batch_accept_calls: list[tuple[list[PathStatSums], list[PathStatSums]]] = field(
        default_factory=list, init=False, repr=False,
    )
    batch_calls: list[list[PathStatSums]] = field(default_factory=list, init=False, repr=False)

    def compute_acceptance_factor_from_path_sums(self, sums_old, sums_new):
        self.acceptance_calls.append((sums_old, sums_new))
        return super().compute_acceptance_factor_from_path_sums(sums_old, sums_new)

    def compute_acceptance_factor_from_path_sums_batch(self, sums_old_batch, sums_new_batch):
        self.batch_accept_calls.append((list(sums_old_batch), list(sums_new_batch)))
        return super().compute_acceptance_factor_from_path_sums_batch(
            sums_old_batch, sums_new_batch,
        )

    def update_batch_from_path_sums(self, sums_batch, mc_step):
        self.batch_calls.append(list(sums_batch))
        super().update_batch_from_path_sums(sums_batch, mc_step)


class _BatchedScoreTemperedSuffixKernel:
    """Fake kernel: one batched suffix step with a fixed per-replica ``(L, Q)``.

    Mirrors ``_ScoreTemperedSuffixKernel`` above but accepts a batch of ``R``
    walkers in one ``generate_suffix`` call (``x_k.shape[0] == R``), so tests
    can assert the cross-replica batched shoot path
    (``replica_exchange._shoot_replicas_cross_batched``) really issues one
    model call for the whole ladder instead of ``R`` serial ``tps_step`` calls.
    """

    def __init__(self, *, suffix_linear: list[float], suffix_quadratic: list[float]) -> None:
        self._suffix_linear = list(suffix_linear)
        self._suffix_quadratic = list(suffix_quadratic)

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    def generate_suffix(self, x_k, *, start_step, **kwargs):
        del start_step, kwargs
        r = int(x_k.shape[0])
        if r != len(self._suffix_linear):
            raise ValueError(
                f"batch size {r} != configured ladder width {len(self._suffix_linear)}",
            )
        traj = torch.stack([x_k, x_k.clone()], dim=0)
        return TPSPath(
            trajectory=traj,
            sigmas=torch.tensor([0.5, 0.1], dtype=torch.float64),
            step_score_linear=torch.tensor([self._suffix_linear], dtype=torch.float64),
            step_score_quadratic=torch.tensor([self._suffix_quadratic], dtype=torch.float64),
        )


def _tracking_bias() -> _TrackingExpanded:
    return _TrackingExpanded(
        kbt=1.0,
        score_scales=[1.0, 0.5],
        noise_scales=[1.0, 1.0],
        pace=1,
        observation_steps=1,
    )


def test_tps_step_uses_path_sums_for_acceptance_and_deposit() -> None:
    """MH acceptance and the per-tick deposit both go through the path-sums
    API, on the current/candidate/committed paths -- not through ``cv_fn``."""
    current = _score_tempered_path(linear=2.0, quadratic=4.0)
    kernel = _ScoreTemperedSuffixKernel(suffix_linear=5.0, suffix_quadratic=6.0)
    bias = _tracking_bias()

    new_path, _accepted, _log_ratio, cv_committed = tps_step(
        kernel,
        current,
        bias,
        None,  # no cv_fn: bias.cvs: [] is the campaign shape this method uses
        shoot_index=1,
        reactivity_fn=_always_reactive,
        mc_step=1,
        rng=random.Random(0),
    )

    assert cv_committed is None
    assert len(bias.acceptance_calls) == 1
    sums_old, sums_new = bias.acceptance_calls[0]
    assert sums_old == current.stat_sums()
    assert sums_new != sums_old  # the candidate's rescored sums, not the current path's
    assert bias.batch_calls == [[new_path.stat_sums()]]


def test_tps_step_allows_steer_lambda_with_expanded_as_path_level_only() -> None:
    current = _score_tempered_path(linear=2.0, quadratic=4.0)
    kernel = _ScoreTemperedSuffixKernel(suffix_linear=5.0, suffix_quadratic=6.0)
    bias = _tracking_bias()
    step_diag: dict = {}

    new_path, _accepted, _log_ratio, cv_committed = tps_step(
        kernel,
        current,
        bias,
        None,
        shoot_index=1,
        reactivity_fn=_always_reactive,
        mc_step=1,
        rng=random.Random(0),
        opes_steer_lambda=0.5,
        step_diag=step_diag,
    )

    assert cv_committed is None
    assert kernel.last_guide_fn is None
    assert "opes_steer_log_rn" not in step_diag
    assert len(bias.acceptance_calls) == 1
    assert bias.batch_calls == [[new_path.stat_sums()]]


def test_can_batch_cross_replica_shoots_allowed_for_shared_expanded_bias() -> None:
    """Shoot/reshuffle rounds may batch the score-PT expanded bias's
    acceptance through ``compute_acceptance_factor_from_path_sums_batch``
    (see ``_shoot_replicas_cross_batched``) -- but only when every replica
    shares the exact same bias instance (``bias_sharing: global``), and only
    for the ``shoot``/``reshuffle`` move kinds the batched path implements."""
    kernel = LoopFakeKernel()
    shared = _tracking_bias()
    state = init_oneopes_state(
        kernel,
        _terminal_x_cv,
        (ReplicaConfig(kbt=1.0), ReplicaConfig(kbt=1.0)),
        explore_biases=(shared, shared),
    )
    assert can_batch_cross_replica_shoots(state, move_kind="shoot") is True
    assert can_batch_cross_replica_shoots(state, move_kind="reshuffle") is True
    # No move_kind (dist_shoot's caller) and "tube" (unimplemented for
    # expanded bias) both stay conservative and fall back to per-replica
    # tps_step.
    assert can_batch_cross_replica_shoots(state) is False
    assert can_batch_cross_replica_shoots(state, move_kind="tube") is False


def test_can_batch_cross_replica_shoots_disallowed_for_mismatched_expanded_biases() -> None:
    """Per-group (not global) expanded biases must never batch: each rung's
    own bias instance has its own DeltaF/counter state that a shared
    ``generate_suffix`` call cannot route acceptance through correctly."""
    kernel = LoopFakeKernel()
    state = init_oneopes_state(
        kernel,
        _terminal_x_cv,
        (ReplicaConfig(kbt=1.0), ReplicaConfig(kbt=1.0)),
        explore_biases=(_tracking_bias(), _tracking_bias()),
    )
    assert can_batch_cross_replica_shoots(state, move_kind="shoot") is False


def test_advance_oneopes_round_batches_expanded_score_pt_shoot() -> None:
    """Cross-replica batched shoot: one ``generate_suffix`` call routes MH
    acceptance through ``compute_acceptance_factor_from_path_sums_batch``,
    and the shared bucket still deposits each replica's *committed* candidate
    as one observation -- the same contract ``tps_step`` / ``_deposit_one_bucket``
    give the serial path, now reached without a per-replica Python loop."""
    kernel = _BatchedScoreTemperedSuffixKernel(
        suffix_linear=[5.0, 7.0],
        suffix_quadratic=[6.0, 8.0],
    )
    calls: list[tuple[int, int]] = []
    orig_generate_suffix = kernel.generate_suffix

    def tracking_suffix(x_k, *, start_step, **kwargs):
        calls.append((int(x_k.shape[0]), int(start_step)))
        return orig_generate_suffix(x_k, start_step=start_step, **kwargs)

    kernel.generate_suffix = tracking_suffix  # type: ignore[method-assign]

    shared = _tracking_bias()
    configs = (
        ReplicaConfig(kbt=1.0, score_scale=1.0),
        ReplicaConfig(kbt=1.0, score_scale=0.5),
    )
    init_paths = (
        _score_tempered_path(linear=2.0, quadratic=4.0),
        _score_tempered_path(linear=3.0, quadratic=5.0),
    )
    state = init_oneopes_state(
        kernel,
        _terminal_x_cv,
        configs,
        explore_biases=(shared, shared),
        init_paths=init_paths,
    )
    pre_round_sums = [rep.path.stat_sums() for rep in state.replicas]

    assert can_batch_cross_replica_shoots(state, move_kind="shoot") is True

    advance_oneopes_round(
        state,
        mc_step=1,
        kernel=kernel,
        cv_fn=_terminal_x_cv,
        exchange_interval=10,
        reactivity_fn=_always_reactive,
        rng=random.Random(0),
        collect_replica0_interval=1,
    )

    # One batched generate_suffix call for the whole ladder (k=1 is forced:
    # n_steps=2 makes rng.randint(1, 1) deterministic regardless of seed).
    assert calls == [(2, 1)]
    assert state.progress.n_shoot == 2

    committed_sums = [rep.path.stat_sums() for rep in state.replicas]

    # MH acceptance went through the batched path-sums API, never the
    # per-replica scalar one tps_step uses.
    assert shared.acceptance_calls == []
    assert len(shared.batch_accept_calls) == 1
    old_batch, new_batch = shared.batch_accept_calls[0]
    assert list(old_batch) == pre_round_sums
    # DeltaF was uninitialized going in, so every batched acceptance factor
    # is exactly 1.0 (see compute_acceptance_factor_from_path_sums_batch's
    # pre-init branch) and both candidates are accepted deterministically.
    assert list(new_batch) == committed_sums
    assert committed_sums != pre_round_sums

    # One shared bucket -> one update_batch_from_path_sums call with both
    # replicas' committed (post-acceptance) path stats.
    assert len(shared.batch_calls) == 1
    assert set(shared.batch_calls[0]) == set(committed_sums)
    # observation_steps=1 (see _tracking_bias): this tick both initializes
    # and immediately consumes DeltaF from the two-observation batch.
    assert shared.initialized
    assert torch.isfinite(shared.delta_f).all()


def test_deposit_by_bias_group_calls_update_batch_from_path_sums() -> None:
    """The shared global bucket deposits every member's *committed* path
    statistics in one ``update_batch_from_path_sums`` call, independent of
    ``cv_committed`` (which stays ``None`` for a campaign with ``bias.cvs: []``)."""
    bias = _tracking_bias()
    replicas = [
        ReplicaState(
            config=ReplicaConfig(kbt=1.0, score_scale=1.0),
            path=_score_tempered_path(linear=2.0, quadratic=4.0),
            explore_bias=bias,
        ),
        ReplicaState(
            config=ReplicaConfig(kbt=1.0, score_scale=0.5),
            path=_score_tempered_path(linear=3.0, quadratic=5.0),
            explore_bias=bias,
        ),
    ]
    assert all(rep.cv_committed is None for rep in replicas)

    branch = _deposit_by_bias_group(replicas, mc_step=1, leading_ndim=None)

    assert branch == "vanilla"
    assert len(bias.batch_calls) == 1
    assert set(bias.batch_calls[0]) == {rep.path.stat_sums() for rep in replicas}
