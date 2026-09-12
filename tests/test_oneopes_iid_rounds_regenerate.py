"""The unbiased arm draws a fresh 148-walker path every round, and accepts all.

This is the behavioural half of the IID requirement. The fake kernel stamps a
unique value into every frame of every path it emits, so a spliced path is
distinguishable from a freshly generated one: a splice keeps the old frames
below the shoot index, a regeneration does not share a single frame.
"""

from __future__ import annotations

import random

import pytest
import torch

from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig
from tps_cofolding.evaluation.tps.replica_exchange import (
    advance_oneopes_round,
    can_batch_cross_replica_shoots,
    init_oneopes_state,
)

N_WALKERS = 148
N_STEPS = 4


class _StampingKernel:
    """Fake kernel whose every emitted frame carries a unique draw stamp.

    ``generate_path`` returns a whole new path stamped with a fresh counter
    value; ``generate_suffix`` continues from ``x_k`` so that a spliced path
    still carries the previous round's stamp in its leading frames. Both record
    their calls, which is how the tests tell which branch of the round ran.
    """

    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self._draw = 0
        self.path_calls: list[int] = []
        self.suffix_calls: list[int] = []

    def _stamp(self) -> float:
        self._draw += 1
        return float(self._draw)

    def generate_path(
        self,
        *,
        batch_size: int = 1,
        score_scale: float | torch.Tensor = 1.0,
        noise_scale: float | torch.Tensor = 1.0,
        guide_fn: object | None = None,
    ) -> TPSPath:
        del score_scale, noise_scale, guide_fn
        self.path_calls.append(int(batch_size))
        traj = torch.full((N_STEPS + 1, int(batch_size), 2, 3), self._stamp())
        # Per-row stamps as well, so a row swap is visible too.
        for row in range(int(batch_size)):
            traj[:, row] += 0.001 * (row + 1)
        return TPSPath(
            trajectory=traj,
            sigmas=torch.linspace(10.0, 0.1, N_STEPS + 1),
            step_eps=torch.zeros(N_STEPS, int(batch_size), 2, 3),
            step_noise_var=torch.linspace(0.2, 0.01, N_STEPS),
        )

    def generate_suffix(
        self,
        x_k: torch.Tensor,
        start_step: int,
        *,
        batch_size: int | None = None,
        score_scale: float | torch.Tensor = 1.0,
        noise_scale: float | torch.Tensor = 1.0,
        step_eps_override: list[torch.Tensor] | None = None,
        guide_fn: object | None = None,
    ) -> TPSPath:
        del batch_size, score_scale, noise_scale, step_eps_override, guide_fn
        self.suffix_calls.append(int(start_step))
        n_suffix = N_STEPS - int(start_step)
        stamp = self._stamp()
        frames = [x_k.unsqueeze(0)]
        for _ in range(n_suffix):
            frames.append(torch.full_like(x_k, stamp).unsqueeze(0))
        return TPSPath(
            trajectory=torch.cat(frames, dim=0),
            sigmas=torch.linspace(5.0, 0.1, n_suffix + 1),
            step_eps=torch.zeros(n_suffix, *x_k.shape),
            step_noise_var=torch.linspace(0.15, 0.01, n_suffix),
        )


def _cv(terminal: torch.Tensor) -> torch.Tensor:
    return terminal.reshape(terminal.shape[0], -1)[:, :1].to(torch.float64)


def _always_reactive(_sigmas: list[float]) -> bool:
    return True


def _unbiased_state(kernel: _StampingKernel):
    """One untempered rung expanded to 148 flat slots, no bias on any of them."""
    return init_oneopes_state(
        kernel,
        _cv,
        tuple(ReplicaConfig(kbt=1.0) for _ in range(N_WALKERS)),
        explore_biases=tuple(None for _ in range(N_WALKERS)),
        slot_groups=tuple(0 for _ in range(N_WALKERS)),
    )


def _round(state, kernel: _StampingKernel, mc_step: int, *, reshuffle_prob: float):
    advance_oneopes_round(
        state,
        mc_step=mc_step,
        kernel=kernel,
        cv_fn=_cv,
        exchange_interval=0,
        reactivity_fn=_always_reactive,
        rng=random.Random(1234 + mc_step),
        reshuffle_prob=reshuffle_prob,
    )


def _trajectories(state) -> torch.Tensor:
    return torch.cat([rep.path.trajectory for rep in state.replicas], dim=1)


def test_an_unbiased_ladder_is_batch_eligible() -> None:
    """The batched reshuffle branch is the one that has to carry this arm."""
    kernel = _StampingKernel()
    state = _unbiased_state(kernel)
    assert can_batch_cross_replica_shoots(
        state, n_walkers_per_replica=1, move_kind="shoot",
    )


def test_every_round_regenerates_the_whole_path() -> None:
    kernel = _StampingKernel()
    state = _unbiased_state(kernel)
    kernel.path_calls.clear()

    previous = _trajectories(state).clone()
    for mc_step in range(1, 6):
        _round(state, kernel, mc_step, reshuffle_prob=1.0)
        current = _trajectories(state)
        assert current.shape == previous.shape
        # Not one frame survives: no prefix is carried over, so successive
        # rounds are independent draws rather than a shooting chain.
        assert not torch.isclose(current, previous).any()
        previous = current.clone()

    assert kernel.suffix_calls == []
    # Chunked by TPS_CROSS_REPLICA_SHOOT_BATCH, so what matters is that every
    # walker was redrawn once per round and nothing was left behind.
    assert sum(kernel.path_calls) == N_WALKERS * 5


def test_every_walker_is_accepted_every_round() -> None:
    kernel = _StampingKernel()
    state = _unbiased_state(kernel)
    for mc_step in range(1, 4):
        before = state.progress.n_shoot
        _round(state, kernel, mc_step, reshuffle_prob=1.0)
        assert state.progress.n_shoot - before == N_WALKERS
    assert state.progress.n_shoot == N_WALKERS * 3
    assert state.progress.n_shoot_accepted == state.progress.n_shoot


def test_no_walker_slot_is_skipped() -> None:
    """Per-replica counters, not just the ladder total.

    ``_advance_shoot_stage`` has a ``continue`` for a ``None`` bias with more
    than one walker per replica; this pins that the unbiased arm does not reach
    it, which it does not because MW expands to one flat slot per walker.
    """
    kernel = _StampingKernel()
    state = _unbiased_state(kernel)
    _round(state, kernel, 1, reshuffle_prob=1.0)
    per_replica = state.progress.per_replica
    assert len(per_replica) == N_WALKERS
    assert all(rep["n_shoot"] == 1 for rep in per_replica)
    assert all(rep["n_shoot_accepted"] == 1 for rep in per_replica)


def test_a_shooting_round_would_have_reused_the_prefix() -> None:
    """The contrast: at reshuffle_prob 0 the leading frames survive the round.

    Without this, the previous tests could pass against a kernel that happened
    never to repeat a value, rather than against real regeneration.
    """
    kernel = _StampingKernel()
    state = _unbiased_state(kernel)
    before = _trajectories(state).clone()
    _round(state, kernel, 1, reshuffle_prob=0.0)
    after = _trajectories(state)

    assert kernel.suffix_calls, "expected a suffix-splice round"
    shoot_index = kernel.suffix_calls[0]
    assert torch.equal(after[: shoot_index + 1], before[: shoot_index + 1])


def test_a_shooting_round_still_accepts_everything_without_a_bias() -> None:
    """Acceptance 1 is not what makes the arm IID -- regeneration is.

    A shooting round with no bias also accepts every walker, which is exactly
    why the acceptance counter alone cannot be trusted as the IID check.
    """
    kernel = _StampingKernel()
    state = _unbiased_state(kernel)
    _round(state, kernel, 1, reshuffle_prob=0.0)
    assert state.progress.n_shoot_accepted == state.progress.n_shoot == N_WALKERS


def test_the_cv_streams_still_fill_without_a_bias() -> None:
    """The artifact layer must not be bias-gated.

    ``_shoot_replicas_cross_batched`` skips ``cv_new`` entirely when no replica
    carries a bias, so ``cv_committed`` is never refreshed on this arm. The
    collector has to recompute CVs from the live terminals instead, or the
    unbiased arm would dump stale values -- this pins that it does.
    """
    kernel = _StampingKernel()
    state = _unbiased_state(kernel)
    n_rounds = 3
    for mc_step in range(1, n_rounds + 1):
        advance_oneopes_round(
            state,
            mc_step=mc_step,
            kernel=kernel,
            cv_fn=_cv,
            exchange_interval=0,
            reactivity_fn=_always_reactive,
            rng=random.Random(99 + mc_step),
            reshuffle_prob=1.0,
            collect_replica0_interval=1,
        )

    assert len(state.replica0_samples) == N_WALKERS * n_rounds
    assert len(state.all_replica_samples) == N_WALKERS * n_rounds
    assert len(state.replica0_terminals) == N_WALKERS * n_rounds
    assert all(
        all(float(v) == float(v) for v in sample.cv)  # not NaN
        for sample in state.replica0_samples
    )
    # Each round's CVs come from that round's freshly drawn terminals, so the
    # stream moves; a stale ``cv_committed`` read would repeat round 1 forever.
    first_round = {tuple(float(v) for v in s.cv) for s in state.replica0_samples[:N_WALKERS]}
    last_round = {tuple(float(v) for v in s.cv) for s in state.replica0_samples[-N_WALKERS:]}
    assert first_round.isdisjoint(last_round)


def test_the_round_is_batched_not_serial(monkeypatch: pytest.MonkeyPatch) -> None:
    """148 walkers cost one call per chunk, never 148 serial calls.

    The chunk width is ``TPS_CROSS_REPLICA_SHOOT_BATCH`` (default 8), which is
    the knob the ConforNet benchmark sweeps against VRAM. Pinned here at both
    the default and the full ladder width so a regression to per-walker calls
    fails loudly.
    """
    kernel = _StampingKernel()
    state = _unbiased_state(kernel)
    kernel.path_calls.clear()
    _round(state, kernel, 1, reshuffle_prob=1.0)
    assert sum(kernel.path_calls) == N_WALKERS
    assert max(kernel.path_calls) == 8
    assert len(kernel.path_calls) == 19

    monkeypatch.setenv("TPS_CROSS_REPLICA_SHOOT_BATCH", str(N_WALKERS))
    wide = _StampingKernel()
    wide_state = _unbiased_state(wide)
    wide.path_calls.clear()
    _round(wide_state, wide, 1, reshuffle_prob=1.0)
    assert wide.path_calls == [N_WALKERS]
