"""Resume/state parity tests for stateful OneOPES runners."""

from __future__ import annotations

import copy
import random

import pytest
import torch

from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig
from tps_cofolding.evaluation.tps.replica_exchange import (
    OneOPESRunState,
    advance_oneopes_round,
    init_oneopes_state,
    run_oneopes,
    run_oneopes_batched,
)

from tests.test_replica_exchange import MockBias
from tests.test_tps_loop import LoopFakeKernel, _always_reactive, _terminal_x_cv


def _replica_configs() -> tuple[ReplicaConfig, ReplicaConfig]:
    return (ReplicaConfig(kbt=1.0), ReplicaConfig(kbt=1.0))


def _advance_kwargs(
    kernel: LoopFakeKernel | RandomDrawKernel,
    explore: MockBias,
    *,
    exchange_interval: int = 2,
) -> dict:
    return {
        "kernel": kernel,
        "cv_fn": _terminal_x_cv,
        "exchange_interval": exchange_interval,
        "explore_bias": explore,
        "reactivity_fn": _always_reactive,
        "collect_replica0_interval": 1,
    }


def _terminal_tensor(replica_state) -> torch.Tensor:
    return replica_state.path.terminal.detach().cpu()


def _assert_states_match(full: OneOPESRunState, split: OneOPESRunState) -> None:
    assert full.completed_round == split.completed_round
    assert full.exchange_round == split.exchange_round
    assert full.progress.n_shoot == split.progress.n_shoot
    assert full.progress.n_shoot_accepted == split.progress.n_shoot_accepted
    assert full.progress.n_exchange == split.progress.n_exchange
    assert full.progress.n_exchange_accepted == split.progress.n_exchange_accepted
    assert full.progress.per_replica == split.progress.per_replica
    assert (full.event_stats or []) == (split.event_stats or [])
    assert len(full.replica0_terminals) == len(split.replica0_terminals)
    for left, right in zip(full.replica0_terminals, split.replica0_terminals, strict=True):
        assert torch.equal(left, right)
    assert len(full.replica0_samples) == len(split.replica0_samples)
    for left, right in zip(full.replica0_samples, split.replica0_samples, strict=True):
        assert left == right
    assert len(full.all_replica_samples) == len(split.all_replica_samples)
    for left, right in zip(full.all_replica_samples, split.all_replica_samples, strict=True):
        assert left == right
    assert len(full.replicas) == len(split.replicas)
    for left_rep, right_rep in zip(full.replicas, split.replicas, strict=True):
        assert torch.equal(_terminal_tensor(left_rep), _terminal_tensor(right_rep))
        assert left_rep.cv_committed == right_rep.cv_committed


def test_advance_oneopes_resume_matches_uninterrupted() -> None:
    n_first, n_second = 4, 3
    seed = 123
    kernel = LoopFakeKernel(terminal_shift=0.5)
    configs = _replica_configs()
    explore = MockBias(scale=0.15)
    init_paths = tuple(kernel.generate_path(batch_size=1) for _ in range(len(configs)))
    adv = _advance_kwargs(kernel, explore)

    state_full = init_oneopes_state(
        kernel,
        _terminal_x_cv,
        configs,
        explore_bias=explore,
        init_paths=init_paths,
    )
    rng_full = random.Random(seed)
    for mc_step in range(1, n_first + n_second + 1):
        advance_oneopes_round(state_full, mc_step, rng=rng_full, **adv)

    state_split = init_oneopes_state(
        kernel,
        _terminal_x_cv,
        configs,
        explore_bias=explore,
        init_paths=init_paths,
    )
    rng_split = random.Random(seed)
    for mc_step in range(1, n_first + 1):
        advance_oneopes_round(state_split, mc_step, rng=rng_split, **adv)
    for mc_step in range(n_first + 1, n_first + n_second + 1):
        advance_oneopes_round(state_split, mc_step, rng=rng_split, **adv)

    _assert_states_match(state_full, state_split)
    assert rng_full.getstate() == rng_split.getstate()
    assert rng_full.random() == pytest.approx(rng_split.random())


def test_run_oneopes_resume_matches_uninterrupted() -> None:
    n_first, n_second = 5, 2
    seed = 7
    kernel = LoopFakeKernel()
    configs = _replica_configs()
    explore = MockBias(scale=0.1)
    init_paths = tuple(kernel.generate_path(batch_size=1) for _ in range(len(configs)))

    rng_full = random.Random(seed)
    full = run_oneopes(
        kernel,
        _terminal_x_cv,
        configs,
        n_rounds=n_first + n_second,
        exchange_interval=2,
        explore_bias=explore,
        reactivity_fn=_always_reactive,
        init_paths=init_paths,
        rng=rng_full,
        collect_replica0_interval=1,
    )

    state = init_oneopes_state(
        kernel,
        _terminal_x_cv,
        configs,
        explore_bias=explore,
        init_paths=init_paths,
    )
    rng_split = random.Random(seed)
    run_oneopes(
        kernel,
        _terminal_x_cv,
        configs,
        n_rounds=n_first,
        exchange_interval=2,
        explore_bias=explore,
        reactivity_fn=_always_reactive,
        rng=rng_split,
        initial_state=state,
        collect_replica0_interval=1,
    )
    split = run_oneopes(
        kernel,
        _terminal_x_cv,
        configs,
        n_rounds=n_second,
        exchange_interval=2,
        explore_bias=explore,
        reactivity_fn=_always_reactive,
        rng=rng_split,
        initial_state=state,
        collect_replica0_interval=1,
    )

    assert full.stats == split.stats
    assert full.progress == split.progress
    assert len(full.replica0_terminals) == len(split.replica0_terminals)
    for left, right in zip(full.replica0_terminals, split.replica0_terminals, strict=True):
        assert torch.equal(left, right)
        assert left.device.type == "cpu"
    for left_rep, right_rep in zip(full.replicas, split.replicas, strict=True):
        assert torch.equal(
            left_rep.path.terminal.detach().cpu(),
            right_rep.path.terminal.detach().cpu(),
        )
    assert rng_full.getstate() == rng_split.getstate()
    assert rng_full.random() == pytest.approx(rng_split.random())


def test_run_oneopes_resume_does_not_regenerate_paths() -> None:
    kernel = LoopFakeKernel()
    configs = (ReplicaConfig(kbt=1.0),)
    explore = MockBias(scale=0.0)
    init_paths = (kernel.generate_path(batch_size=1),)
    state = init_oneopes_state(
        kernel,
        _terminal_x_cv,
        configs,
        explore_bias=explore,
        init_paths=init_paths,
    )
    generate_calls = {"count": 0}
    real_generate = kernel.generate_path

    def _counting_generate(*, batch_size: int = 1):
        generate_calls["count"] += 1
        return real_generate(batch_size=batch_size)

    kernel.generate_path = _counting_generate  # type: ignore[method-assign]
    run_oneopes(
        kernel,
        _terminal_x_cv,
        configs,
        n_rounds=2,
        exchange_interval=10,
        explore_bias=explore,
        reactivity_fn=_always_reactive,
        initial_state=state,
        rng=random.Random(0),
    )
    assert generate_calls["count"] == 0


def test_round_hooks_fire_in_order() -> None:
    kernel = LoopFakeKernel()
    configs = _replica_configs()
    explore = MockBias(scale=0.05)
    init_paths = tuple(kernel.generate_path(batch_size=1) for _ in range(len(configs)))
    calls: list[tuple[str, int, bool]] = []

    class _Hooks:
        def before_round(self, mc_step: int, is_final: bool) -> None:
            calls.append(("before", mc_step, is_final))

        def after_round(self, state: OneOPESRunState, rng: random.Random) -> None:
            del rng
            calls.append(("after", state.completed_round, False))

    hooks = _Hooks()
    run_oneopes(
        kernel,
        _terminal_x_cv,
        configs,
        n_rounds=3,
        exchange_interval=2,
        explore_bias=explore,
        reactivity_fn=_always_reactive,
        init_paths=init_paths,
        seed=0,
        hooks=hooks,
    )
    assert ("before", 1, False) in calls
    assert ("before", 3, True) in calls
    assert calls.count(("after", 1, False)) == 1
    assert calls.count(("after", 3, False)) == 1


def test_run_oneopes_batched_resume_matches_uninterrupted() -> None:
    n_first, n_second = 2, 2
    seed = 11
    kernel = LoopFakeKernel()
    configs = (ReplicaConfig(kbt=2.5),)
    explore = MockBias(scale=0.2)
    init_paths = (kernel.generate_path(batch_size=1),)

    rng_full = random.Random(seed)
    full = run_oneopes_batched(
        kernel,
        _terminal_x_cv,
        configs,
        n_rounds=n_first + n_second,
        exchange_interval=10,
        n_walkers_per_replica=1,
        explore_bias=explore,
        reactivity_fn=_always_reactive,
        init_paths=init_paths,
        rng=rng_full,
    )

    state = init_oneopes_state(
        kernel,
        _terminal_x_cv,
        configs,
        explore_bias=explore,
        init_paths=init_paths,
    )
    rng_split = random.Random(seed)
    run_oneopes_batched(
        kernel,
        _terminal_x_cv,
        configs,
        n_rounds=n_first,
        exchange_interval=10,
        n_walkers_per_replica=1,
        explore_bias=explore,
        reactivity_fn=_always_reactive,
        rng=rng_split,
        initial_state=state,
    )
    split = run_oneopes_batched(
        kernel,
        _terminal_x_cv,
        configs,
        n_rounds=n_second,
        exchange_interval=10,
        n_walkers_per_replica=1,
        explore_bias=explore,
        reactivity_fn=_always_reactive,
        rng=rng_split,
        initial_state=state,
    )

    assert full.stats == split.stats
    assert full.progress == split.progress
    assert rng_full.getstate() == rng_split.getstate()


def test_checkpoint_deepcopy_resume_matches_uninterrupted() -> None:
    n_first, n_second = 3, 4
    seed = 99
    kernel = LoopFakeKernel(terminal_shift=0.25)
    configs = _replica_configs()
    explore = MockBias(scale=0.12)
    init_paths = tuple(kernel.generate_path(batch_size=1) for _ in range(len(configs)))
    adv = _advance_kwargs(kernel, explore)

    state_full = init_oneopes_state(
        kernel,
        _terminal_x_cv,
        configs,
        explore_bias=explore,
        init_paths=init_paths,
    )
    rng_full = random.Random(seed)
    for mc_step in range(1, n_first + n_second + 1):
        advance_oneopes_round(state_full, mc_step, rng=rng_full, **adv)

    state_split = init_oneopes_state(
        kernel,
        _terminal_x_cv,
        configs,
        explore_bias=explore,
        init_paths=init_paths,
    )
    rng_split = random.Random(seed)
    for mc_step in range(1, n_first + 1):
        advance_oneopes_round(state_split, mc_step, rng=rng_split, **adv)
    restored = copy.deepcopy(state_split)
    for mc_step in range(n_first + 1, n_first + n_second + 1):
        advance_oneopes_round(restored, mc_step, rng=rng_split, **adv)

    _assert_states_match(state_full, restored)
