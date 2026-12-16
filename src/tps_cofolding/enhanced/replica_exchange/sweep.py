"""Deterministic even-odd (DEO) replica-exchange sweeps and disjoint pair proposals.

Paper: Eqs. (17)-(18) [eq:main-swap-ratio, eq:main-swap];
SI Alg. S6 [alg:replica-exchange].
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
import torch

from tps_cofolding.tps.metropolis import _device_uniforms
from tps_cofolding.tps.phase_timing import record_host_read
from tps_cofolding.enhanced.base import CVValue, EnhancedSamplingBias
from tps_cofolding.enhanced.opes.scaled_explore import _notify_explore_walker_discontinuity
from tps_cofolding.tps.state import ReplicaState, _replica_path_device
from tps_cofolding.tps.layout import group_slots, slot_group_indices
from tps_cofolding.enhanced.replica_exchange.acceptance import (
    _bias_swap_log_accepts,
    _conditioning_swap_log_path,
    _replica_pair_can_exchange,
    _tempering_swap_log_accepts,
    pair_uses_terminal_reshoot,
)

__all__ = [
    "attempt_replica_swaps_batched",
    "exchange_pair_proposals",
    "replica_swap_log_accepts",
]


def replica_swap_log_accepts(
    replicas: Sequence[ReplicaState],
    *,
    exchange_round: int,
    explore_bias: EnhancedSamplingBias | None,
    cv_fn: Callable[[torch.Tensor], CVValue],
    evaluate_fn: Callable[[EnhancedSamplingBias, CVValue], float] | None = None,
    leading_ndim: int | None = None,
    aux_cv_names: tuple[str, ...] = (),
    path_density_fn: Callable[..., float] | None = None,
    terminal_reshoot_dgamma: float | None = None,
    rng: random.Random | None = None,
    pairs: Sequence[tuple[int, int]] | None = None,
) -> tuple[list[tuple[int, int]], torch.Tensor]:
    """Staggered neighbour-replica ``log_accept = Delta V_{ij} + Delta l_{ij}`` as a ``[P]`` tensor.

    Paper: Eqs. (17)-(18) [eq:main-swap-ratio, eq:main-swap]; SI Alg. S6 [alg:replica-exchange].

    ``pairs`` pins the proposal for reproducibility tests; otherwise pairs come
    from :func:`exchange_pair_proposals`.
    """
    if pairs is None:
        proposed = exchange_pair_proposals(
            replicas, exchange_round=exchange_round, rng=rng,
        )
    else:
        proposed = [(int(a), int(b)) for a, b in pairs]
    _assert_pairs_are_disjoint_and_adjacent(replicas, proposed)
    kept = [
        (a, b)
        for a, b in proposed
        if _replica_pair_can_exchange(replicas[a], replicas[b])
    ]
    device = _replica_path_device(replicas)
    if not kept:
        return [], torch.zeros(0, dtype=torch.float64, device=device)
    log_accept = _bias_swap_log_accepts(
        replicas,
        kept,
        explore_bias=explore_bias,
        cv_fn=cv_fn,
        evaluate_fn=evaluate_fn,
        leading_ndim=leading_ndim,
        aux_cv_names=aux_cv_names,
    )
    # Terminal-reshoot pairs omit path-generation weights; see pair_uses_terminal_reshoot.
    path_mask = torch.tensor(
        [
            not pair_uses_terminal_reshoot(
                replicas[a],
                replicas[b],
                dgamma_min=terminal_reshoot_dgamma,
            )
            for a, b in kept
        ],
        dtype=torch.bool,
        device=log_accept.device,
    )
    path_terms = _tempering_swap_log_accepts(replicas, kept)
    log_accept = log_accept + torch.where(
        path_mask, path_terms, torch.zeros_like(path_terms),
    )
    if path_density_fn is not None:
        cond = [
            (
                0.0
                if pair_uses_terminal_reshoot(
                    replicas[a],
                    replicas[b],
                    dgamma_min=terminal_reshoot_dgamma,
                )
                else _conditioning_swap_log_path(
                    replicas[a],
                    replicas[b],
                    path_density_fn=path_density_fn,
                )
            )
            for a, b in kept
        ]
        log_accept = log_accept + torch.tensor(
            cond, dtype=torch.float64, device=log_accept.device,
        )
    return kept, log_accept


def attempt_replica_swaps_batched(
    replicas: Sequence[ReplicaState],
    *,
    exchange_round: int,
    explore_bias: EnhancedSamplingBias | None,
    cv_fn: Callable[[torch.Tensor], CVValue],
    evaluate_fn: Callable[[EnhancedSamplingBias, CVValue], float] | None = None,
    rng: random.Random | None = None,
    leading_ndim: int | None = None,
    aux_cv_names: tuple[str, ...] = (),
    path_density_fn: Callable[..., float] | None = None,
    terminal_reshoot_dgamma: float | None = None,
    uniforms: torch.Tensor | None = None,
    pairs: Sequence[tuple[int, int]] | None = None,
) -> list[tuple[tuple[int, int], bool, float]]:
    """Execute one DEO Metropolis swap sweep; accepted disjoint pairs exchange path and CV.

    Paper: Eq. (18) [eq:main-swap]; SI Alg. S6 [alg:replica-exchange].
    """
    rng = rng or random.Random()
    kept, log_accepts = replica_swap_log_accepts(
        replicas,
        exchange_round=exchange_round,
        explore_bias=explore_bias,
        cv_fn=cv_fn,
        evaluate_fn=evaluate_fn,
        leading_ndim=leading_ndim,
        aux_cv_names=aux_cv_names,
        path_density_fn=path_density_fn,
        terminal_reshoot_dgamma=terminal_reshoot_dgamma,
        rng=rng,
        pairs=pairs,
    )
    results: list[tuple[tuple[int, int], bool, float]] = []
    if not kept:
        return results
    if uniforms is None:
        uniforms = _device_uniforms(
            (len(kept),), log_accepts.device, log_accepts.dtype, rng,
        )
    else:
        uniforms = uniforms.to(device=log_accepts.device, dtype=log_accepts.dtype)
    accepted = (log_accepts >= 0) | (
        torch.log(uniforms.clamp(min=1e-300)) < log_accepts
    )
    # Two reads for every pair in the sweep, independent of pair count.
    record_host_read("exchange.accepts", 2)
    acc_host = accepted.tolist()
    log_host = log_accepts.detach().tolist()
    for pair, acc, log_accept in zip(kept, acc_host, log_host, strict=True):
        if acc:
            left = replicas[pair[0]]
            right = replicas[pair[1]]
            left.path, right.path = right.path, left.path
            left.cv_committed, right.cv_committed = (
                right.cv_committed,
                left.cv_committed,
            )
            _notify_explore_walker_discontinuity(left.explore_bias, left.walker_idx)
            _notify_explore_walker_discontinuity(right.explore_bias, right.walker_idx)
        results.append((pair, bool(acc), float(log_accept)))
    return results


def _exchange_pair_starts(n_replicas: int, *, exchange_round: int) -> range:
    """Staggered even/odd neighbour pairs of the replica-exchange sweeps."""
    offset = 0 if exchange_round % 2 == 0 else 1
    return range(offset, n_replicas - 1, 2)


def exchange_pair_proposals(
    replicas: Sequence[ReplicaState],
    *,
    exchange_round: int,
    rng: random.Random | None = None,
) -> list[tuple[int, int]]:
    """Disjoint slot pairs to attempt this sweep, staggered over replica index.

    With one walker per replica this is the historical even/odd neighbour sweep. A
    multi-walker replica changes two things:

    * The stagger runs over the *replica* index, not the slot index. Laying 10 base
      walkers out first and pairing neighbouring slots would make nine of ten
      proposals intra-replica -- free, and therefore pointless -- while a single
      walker owned the whole base/hot interface.
    * Each replica's walkers are permuted uniformly, then the first
      ``min(n_i, n_j)`` are paired across the interface. Every walker is equally
      likely to be the one that hands off.

    The proposal distribution is a function of the layout and the round only,
    never of the configuration, so it is symmetric and a plain Metropolis
    acceptance is the correct test. Pairs within one sweep are disjoint, so the
    sweep is a product of commuting Metropolis updates on separate coordinate
    blocks and each one preserving the target is enough for the sweep to.

    ``rng=None`` keeps each replica's walkers in slot order, which is what the
    single-walker case reduces to and what a reproducibility test wants.
    """
    groups = group_slots(replicas)
    if len(groups) < 2:
        return []
    offset = 0 if int(exchange_round) % 2 == 0 else 1
    pairs: list[tuple[int, int]] = []
    for g in range(offset, len(groups) - 1, 2):
        left_slots = list(groups[g])
        right_slots = list(groups[g + 1])
        if rng is not None:
            rng.shuffle(left_slots)
            rng.shuffle(right_slots)
        for a, b in zip(left_slots, right_slots, strict=False):
            pairs.append((int(a), int(b)))
    return pairs


def _assert_pairs_are_disjoint_and_adjacent(
    replicas: Sequence[ReplicaState],
    pairs: Sequence[tuple[int, int]],
) -> None:
    """Guard the two properties the swap ratio's correctness rests on."""
    groups = slot_group_indices(replicas)
    seen: set[int] = set()
    for a, b in pairs:
        if a in seen or b in seen:
            raise ValueError(
                f"exchange pairs must be disjoint; slot reused in {(a, b)} (pairs={list(pairs)})",
            )
        seen.add(int(a))
        seen.add(int(b))
        if abs(int(groups[a]) - int(groups[b])) != 1:
            raise ValueError(
                f"exchange pairs must join adjacent replicas; slots {(a, b)} are on "
                f"replicas {(groups[a], groups[b])}",
            )
