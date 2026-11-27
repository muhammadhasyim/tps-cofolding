"""Detailed balance for the multiple-walker (``replicas.mode: mw``) ladder.

The claim under test is that adding walkers to a rung changes only bookkeeping,
not the Metropolis algebra: an intra-rung swap is exactly free, a cross-rung
swap is the same four-term Eq. 3 plus path-weight expression it always was, and
the proposal that picks the pairs is symmetric.
"""

from __future__ import annotations

import math
import random

import pytest
import torch

from tps_cofolding.tps.path import TPSPath
from tps_cofolding.campaign.replicas import MW_MODE, ReplicaConfig
from tps_cofolding.tps.layout import expand_mw_slots, mw_slot_group_indices
from tps_cofolding.tps.state import ReplicaState
from tps_cofolding.enhanced.replica_exchange.sweep import (
    _assert_pairs_are_disjoint_and_adjacent,
    attempt_replica_swaps_batched,
    exchange_pair_proposals,
    replica_swap_log_accepts,
)
from tps_cofolding.enhanced.replica_exchange.acceptance import (
    _bias_swap_log_accepts,
    _eq3_bias_vanishes,
    _tempering_swap_log_accepts,
    attempt_replica_swap,
)
from tps_cofolding.tps.layout import group_slots, slot_group_indices
from tps_cofolding.enhanced.opes.scaled_explore import ScaledExploreBias
from tps_cofolding.enhanced.tempering.path_weight import PathStatSums, joint_tempering_log_weight_from_sums

from tests.test_replica_exchange import MockBias
from tests.test_tps_loop import _terminal_x_cv

KBT = 2.5


def _path(terminal_x: float, linear: float, *, n_steps: int = 3) -> TPSPath:
    """Batch-1 path with the ``(E, L, Q, D)`` sums a rescore needs."""
    traj = torch.zeros(n_steps + 1, 1, 1, 3)
    traj[-1, 0, 0, 0] = float(terminal_x)
    return TPSPath(
        trajectory=traj,
        sigmas=torch.linspace(1.0, 0.1, n_steps + 1),
        step_score_linear=torch.full((n_steps,), float(linear), dtype=torch.float64),
        step_score_quadratic=torch.full((n_steps,), 1.5, dtype=torch.float64),
    )


def _path_sums(path: TPSPath) -> PathStatSums:
    sums = path.stat_sum_tensors()
    assert sums is not None
    eps, linear, quadratic, dof = (float(t) for t in sums)
    return PathStatSums(
        eps_quadratic=eps, linear=linear, quadratic=quadratic, noise_dof=dof,
    )


def _mw_layout(
    group_sizes: tuple[int, ...],
    *,
    gammas: tuple[float, ...],
    bias_scales: tuple[float, ...] | None = None,
    terminals: tuple[float, ...] | None = None,
    linears: tuple[float, ...] | None = None,
    shared_bias: bool = False,
) -> list[ReplicaState]:
    """Slots for a group ladder, one distinct bias per group unless shared."""
    n_slots = sum(group_sizes)
    scales = bias_scales if bias_scales is not None else (1.0,) * len(group_sizes)
    xs = terminals if terminals is not None else tuple(0.3 * i for i in range(n_slots))
    ls = linears if linears is not None else tuple(0.5 + 0.4 * i for i in range(n_slots))
    one_bias = MockBias(scale=0.7)
    group_biases = [
        one_bias if shared_bias else MockBias(scale=0.3 * (g + 1))
        for g in range(len(group_sizes))
    ]
    replicas: list[ReplicaState] = []
    slot = 0
    for g, n in enumerate(group_sizes):
        base = group_biases[g]
        bias = (
            base
            if abs(scales[g] - 1.0) <= 1e-12
            else ScaledExploreBias(base, bias_scale=scales[g])
        )
        for w in range(n):
            replicas.append(
                ReplicaState(
                    config=ReplicaConfig(
                        kbt=KBT,
                        score_scale=gammas[g],
                        tempering_mode=MW_MODE,
                    ),
                    path=_path(xs[slot], ls[slot]),
                    cv_committed=torch.tensor([xs[slot]]),
                    explore_bias=bias,
                    group_idx=g,
                    walker_idx=w,
                ),
            )
            slot += 1
    return replicas


def _evaluate(bias: object, cv: object) -> float:
    return bias.evaluate(cv)  # type: ignore[attr-defined]


def test_slot_expansion_is_group_major() -> None:
    groups = (
        ReplicaConfig(kbt=KBT, score_scale=1.0, n_walkers=3),
        ReplicaConfig(kbt=KBT, score_scale=0.9, n_walkers=1),
        ReplicaConfig(kbt=KBT, score_scale=0.8, n_walkers=2),
    )
    slots = expand_mw_slots(groups)
    assert len(slots) == 6
    assert [s.score_scale for s in slots] == [1.0, 1.0, 1.0, 0.9, 0.8, 0.8]
    assert mw_slot_group_indices(groups) == (0, 0, 0, 1, 2, 2)


def test_group_slots_rejects_scrambled_layout() -> None:
    replicas = _mw_layout((2, 2), gammas=(1.0, 0.9))
    replicas[1].group_idx = 1
    replicas[2].group_idx = 0
    with pytest.raises(ValueError, match="group-major"):
        group_slots(replicas)


def test_intra_group_swap_log_accept_is_exactly_zero() -> None:
    """Same target and the same bias object: both bracketed terms vanish."""
    replicas = _mw_layout((3, 1), gammas=(1.0, 0.9))
    pairs = [(0, 1), (1, 2)]
    bias_terms = _bias_swap_log_accepts(
        replicas,
        pairs,
        explore_bias=None,
        cv_fn=_terminal_x_cv,
        evaluate_fn=_evaluate,
    )
    path_terms = _tempering_swap_log_accepts(replicas, pairs)
    assert torch.allclose(bias_terms, torch.zeros_like(bias_terms), atol=0.0)
    assert torch.allclose(path_terms, torch.zeros_like(path_terms), atol=1e-12)


def test_intra_group_swap_is_free_even_under_a_scaled_wrapper() -> None:
    """A rung's walkers share the wrapper too, so the scale cancels as well."""
    replicas = _mw_layout(
        (2, 1), gammas=(1.0, 0.9), bias_scales=(1.4, 1.0),
    )
    assert isinstance(replicas[0].explore_bias, ScaledExploreBias)
    assert replicas[0].explore_bias is replicas[1].explore_bias
    terms = _bias_swap_log_accepts(
        replicas,
        [(0, 1)],
        explore_bias=None,
        cv_fn=_terminal_x_cv,
        evaluate_fn=_evaluate,
    )
    assert float(terms[0]) == pytest.approx(0.0, abs=0.0)


def test_distinct_group_biases_do_not_take_the_vanish_shortcut() -> None:
    """Per-group biases must route through the general four-term branch."""
    replicas = _mw_layout((3, 1, 1), gammas=(1.0, 0.9, 0.8))
    assert _eq3_bias_vanishes(replicas, None) is False
    # One bias for the whole ladder is the case that legitimately vanishes.
    shared = _mw_layout((3, 1, 1), gammas=(1.0, 0.9, 0.8), shared_bias=True)
    assert _eq3_bias_vanishes(shared, None) is True


def test_cross_group_swap_matches_hand_computed_four_term_ratio() -> None:
    group_sizes = (2, 1)
    gammas = (1.0, 0.85)
    terminals = (0.2, 0.6, 1.1)
    linears = (0.4, 0.9, 1.7)
    replicas = _mw_layout(
        group_sizes,
        gammas=gammas,
        terminals=terminals,
        linears=linears,
    )
    a, b = 1, 2  # walker 1 of the base rung against the single hot walker
    bias_a = replicas[a].explore_bias
    bias_b = replicas[b].explore_bias
    cv_a = _terminal_x_cv(replicas[a].path.terminal)
    cv_b = _terminal_x_cv(replicas[b].path.terminal)
    expected_bias = (
        _evaluate(bias_a, cv_a)
        - _evaluate(bias_a, cv_b)
        + _evaluate(bias_b, cv_b)
        - _evaluate(bias_b, cv_a)
    ) / KBT
    sums_a = _path_sums(replicas[a].path)
    sums_b = _path_sums(replicas[b].path)

    def w(sums: PathStatSums, gamma: float) -> float:
        return float(
            joint_tempering_log_weight_from_sums(sums, score_scale=gamma, noise_scale=1.0),
        )

    g_a, g_b = gammas[0], gammas[1]
    expected_path = (
        w(sums_a, g_a) + w(sums_b, g_b) - w(sums_b, g_a) - w(sums_a, g_b)
    )

    pairs, log_accepts = replica_swap_log_accepts(
        replicas,
        exchange_round=0,
        explore_bias=None,
        cv_fn=_terminal_x_cv,
        evaluate_fn=_evaluate,
        pairs=[(a, b)],
    )
    assert pairs == [(a, b)]
    assert float(log_accepts[0]) == pytest.approx(expected_bias + expected_path, abs=1e-10)
    # Guard against the four terms silently collapsing to something simpler.
    assert expected_bias != pytest.approx(0.0)
    assert expected_path != pytest.approx(0.0)


def test_cross_group_swap_matches_the_two_replica_serial_path() -> None:
    """A multi-walker rung must not change the pair's own acceptance value."""
    replicas = _mw_layout((3, 1), gammas=(1.0, 0.88))
    _, batched = replica_swap_log_accepts(
        replicas,
        exchange_round=0,
        explore_bias=None,
        cv_fn=_terminal_x_cv,
        evaluate_fn=_evaluate,
        pairs=[(2, 3)],
    )
    fresh = _mw_layout((3, 1), gammas=(1.0, 0.88))
    _, serial = attempt_replica_swap(
        fresh[2],
        fresh[3],
        explore_bias=None,
        cv_fn=_terminal_x_cv,
        evaluate_fn=_evaluate,
        rng=random.Random(0),
    )
    assert float(batched[0]) == pytest.approx(serial, abs=1e-10)


def test_forward_and_reverse_log_ratios_sum_to_zero() -> None:
    """Antisymmetry under relabelling the two sides of the proposal."""
    replicas = _mw_layout((2, 2), gammas=(1.0, 0.9))
    _, forward = replica_swap_log_accepts(
        replicas,
        exchange_round=0,
        explore_bias=None,
        cv_fn=_terminal_x_cv,
        evaluate_fn=_evaluate,
        pairs=[(1, 2)],
    )
    swapped = _mw_layout((2, 2), gammas=(1.0, 0.9))
    left, right = swapped[1], swapped[2]
    left.path, right.path = right.path, left.path
    left.cv_committed, right.cv_committed = right.cv_committed, left.cv_committed
    _, reverse = replica_swap_log_accepts(
        swapped,
        exchange_round=0,
        explore_bias=None,
        cv_fn=_terminal_x_cv,
        evaluate_fn=_evaluate,
        pairs=[(1, 2)],
    )
    assert float(forward[0]) + float(reverse[0]) == pytest.approx(0.0, abs=1e-10)


def test_pair_proposals_are_group_adjacent_disjoint_and_staggered() -> None:
    group_sizes = (4, 1, 2, 3)
    replicas = _mw_layout(group_sizes, gammas=(1.0, 0.95, 0.9, 0.85))
    groups = slot_group_indices(replicas)
    rng = random.Random(11)
    for exchange_round in range(8):
        pairs = exchange_pair_proposals(
            replicas, exchange_round=exchange_round, rng=rng,
        )
        _assert_pairs_are_disjoint_and_adjacent(replicas, pairs)
        rung_pairs = sorted({(groups[a], groups[b]) for a, b in pairs})
        expected = (
            [(0, 1), (2, 3)] if exchange_round % 2 == 0 else [(1, 2)]
        )
        assert rung_pairs == expected
        # min(n_i, n_j) proposals per interface.
        counts = {rp: 0 for rp in expected}
        for a, b in pairs:
            counts[(groups[a], groups[b])] += 1
        for i, j in expected:
            assert counts[(i, j)] == min(group_sizes[i], group_sizes[j])


def test_pair_proposals_reject_an_intra_group_pair() -> None:
    replicas = _mw_layout((3, 1), gammas=(1.0, 0.9))
    with pytest.raises(ValueError, match="adjacent replicas"):
        _assert_pairs_are_disjoint_and_adjacent(replicas, [(0, 1)])


def test_pair_proposals_reject_a_reused_slot() -> None:
    replicas = _mw_layout((2, 2), gammas=(1.0, 0.9))
    with pytest.raises(ValueError, match="disjoint"):
        _assert_pairs_are_disjoint_and_adjacent(replicas, [(0, 2), (0, 3)])


def test_every_base_walker_gets_a_turn_at_the_interface() -> None:
    """The base rung must not hand its whole interface to one walker."""
    replicas = _mw_layout((6, 1), gammas=(1.0, 0.9))
    rng = random.Random(3)
    handoff: set[int] = set()
    for exchange_round in range(0, 120, 2):
        pairs = exchange_pair_proposals(
            replicas, exchange_round=exchange_round, rng=rng,
        )
        assert len(pairs) == 1
        handoff.add(pairs[0][0])
    assert handoff == set(range(6))


def test_single_walker_ladder_reduces_to_the_old_neighbour_sweep() -> None:
    replicas = _mw_layout((1,) * 6, gammas=tuple(1.0 - 0.03 * i for i in range(6)))
    assert exchange_pair_proposals(replicas, exchange_round=0) == [(0, 1), (2, 3), (4, 5)]
    assert exchange_pair_proposals(replicas, exchange_round=1) == [(1, 2), (3, 4)]


def test_batched_mw_sweep_matches_serial_under_fixed_uniforms() -> None:
    group_sizes = (3, 1, 1, 1)
    gammas = (1.0, 0.94, 0.88, 0.82)
    pinned = [(2, 3), (4, 5)]

    def make() -> list[ReplicaState]:
        return _mw_layout(group_sizes, gammas=gammas)

    scratch = make()
    _, logs = replica_swap_log_accepts(
        scratch,
        exchange_round=0,
        explore_bias=None,
        cv_fn=_terminal_x_cv,
        evaluate_fn=_evaluate,
        pairs=pinned,
    )
    serial_logs = [float(v) for v in logs]

    uniforms = torch.tensor([0.13, 0.87], dtype=torch.float64)
    serial = make()
    serial_accepted: list[bool] = []
    for (a, b), log_a, u in zip(pinned, serial_logs, uniforms.tolist(), strict=True):
        accepted = True if log_a >= 0.0 else math.log(u) < log_a
        if accepted:
            left, right = serial[a], serial[b]
            left.path, right.path = right.path, left.path
            left.cv_committed, right.cv_committed = (
                right.cv_committed,
                left.cv_committed,
            )
        serial_accepted.append(accepted)

    batched = make()
    results = attempt_replica_swaps_batched(
        batched,
        exchange_round=0,
        explore_bias=None,
        cv_fn=_terminal_x_cv,
        evaluate_fn=_evaluate,
        rng=random.Random(5),
        uniforms=uniforms,
        pairs=pinned,
    )
    assert [pair for pair, _, _ in results] == pinned
    assert [acc for _, acc, _ in results] == serial_accepted
    for left, right in zip(serial, batched, strict=True):
        assert torch.equal(left.path.trajectory, right.path.trajectory)
        assert torch.equal(left.cv_committed, right.cv_committed)
