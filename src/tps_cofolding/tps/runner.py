"""Initial state and the loop over rounds that every method runs through."""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any
import torch

from tps_cofolding.tps.path import TPSForwardKernel, TPSPath
from tps_cofolding.tps.phase_timing import get_round_timer, notify_round_complete
from tps_cofolding.campaign.replicas import ReplicaConfig
from tps_cofolding.enhanced.base import CVValue, EnhancedSamplingBias
from tps_cofolding.tps.state import (
    RunProgress,
    RunResult,
    RunState,
    ReplicaState,
    RoundHooks,
    RoundSettings,
    _empty_run_progress,
    _result_from_state,
)
from tps_cofolding.tps.layout import group_slots
from tps_cofolding.tps.generation import _can_batch_initial_seeding, _seed_initial_paths
from tps_cofolding.tps.round import advance_round

logger = logging.getLogger(__name__)

__all__ = [
    "format_live_cv_snapshot",
    "format_mc_round_progress",
    "init_run_state",
    "run_oneopes",
    "run_oneopes_batched",
    "run_replica_exchange",
    "run_rounds",
]


def _resolve_explore_list(
    configs: Sequence[ReplicaConfig],
    *,
    explore_bias: EnhancedSamplingBias | None,
    explore_biases: Sequence[EnhancedSamplingBias | None] | None,
    shared_explore: bool,
) -> tuple[EnhancedSamplingBias | None, ...]:
    n_replicas = len(configs)
    if explore_biases is None:
        if shared_explore and explore_bias is not None:
            return tuple(explore_bias for _ in configs)
        if explore_bias is not None:
            return tuple(explore_bias for _ in configs)
        return tuple(None for _ in configs)
    explore_list = tuple(explore_biases)
    if len(explore_list) != n_replicas:
        raise ValueError(
            f"explore_biases length {len(explore_list)} != n_replicas {n_replicas}",
        )
    return explore_list


def _resolve_auxiliary_biases_list(
    configs: Sequence[ReplicaConfig],
    auxiliary_biases_list: Sequence[Sequence[EnhancedSamplingBias]] | None,
) -> tuple[tuple[EnhancedSamplingBias, ...], ...]:
    if auxiliary_biases_list is None:
        return tuple(() for _ in configs)
    aux_list = tuple(tuple(aux) for aux in auxiliary_biases_list)
    if len(aux_list) != len(configs):
        raise ValueError(
            f"auxiliary_biases_list length {len(aux_list)} != n_replicas {len(configs)}",
        )
    return aux_list


def init_run_state(
    kernel: TPSForwardKernel,
    cv_fn: Callable[[torch.Tensor], CVValue],
    replica_configs: Sequence[ReplicaConfig],
    *,
    explore_bias: EnhancedSamplingBias | None = None,
    explore_biases: Sequence[EnhancedSamplingBias | None] | None = None,
    auxiliary_biases_list: Sequence[Sequence[EnhancedSamplingBias]] | None = None,
    init_paths: Sequence[TPSPath] | None = None,
    shared_explore: bool = False,
    n_walkers_per_replica: int = 1,
    score_tempering: bool = False,
    noise_tempering: bool = False,
    slot_groups: Sequence[int] | None = None,
    move_schedule: str = "composed",
    exchange_prob: float = 0.5,
    deposit_timing: str = "inline",
) -> RunState:
    """Initialize walker paths and return a fresh run state.

    ``replica_configs`` is one entry per *walker*. Under ``replicas.mode: mw``
    that means a replica's config is repeated once per walker and ``slot_groups``
    says which replica each entry came from; leaving ``slot_groups`` unset makes
    every walker its own replica, which is what every other mode wants.
    """
    configs = tuple(replica_configs)
    if not configs:
        raise ValueError("replica_configs must be non-empty")
    # Configs built by hand (rather than parsed from a replicas: block) carry no
    # mode, so fall back to the caller's flags. Stamping here means every later
    # consumer -- weights, swaps, checkpoints -- resolves the same (gamma, c).
    fallback_mode = (
        "score_tempering"
        if score_tempering
        else "noise_tempering_edm"
        if noise_tempering
        else None
    )
    if fallback_mode is not None:
        configs = tuple(
            cfg if cfg.tempering_mode is not None
            else replace(cfg, tempering_mode=fallback_mode)
            for cfg in configs
        )

    n_replicas = len(configs)
    W = int(n_walkers_per_replica)
    if W < 1:
        raise ValueError("n_walkers_per_replica must be >= 1")

    explore_list = _resolve_explore_list(
        configs,
        explore_bias=explore_bias,
        explore_biases=explore_biases,
        shared_explore=shared_explore,
    )
    aux_list = _resolve_auxiliary_biases_list(configs, auxiliary_biases_list)

    if init_paths is None:
        batch_ok = _can_batch_initial_seeding(configs, n_walkers_per_replica=W)
        logger.info(
            "Generating %d initial paths (%s)",
            n_replicas,
            "batched cross-replica" if batch_ok else "serial per-slot",
        )
        seed_t0 = time.perf_counter()
        init_paths = _seed_initial_paths(
            kernel,
            configs,
            n_walkers_per_replica=W,
        )
        logger.info(
            "Initial paths generated in %.1fs",
            time.perf_counter() - seed_t0,
        )
    elif len(init_paths) != n_replicas:
        raise ValueError(
            f"init_paths length {len(init_paths)} != n_replicas {n_replicas}",
        )

    if slot_groups is None:
        groups = tuple(range(n_replicas))
    else:
        groups = tuple(int(g) for g in slot_groups)
        if len(groups) != n_replicas:
            raise ValueError(
                f"slot_groups length {len(groups)} != n_replicas {n_replicas}",
            )
    walker_of_slot: list[int] = []
    seen_per_group: dict[int, int] = {}
    for g in groups:
        walker_of_slot.append(seen_per_group.get(g, 0))
        seen_per_group[g] = seen_per_group.get(g, 0) + 1

    replicas: list[ReplicaState] = []
    for cfg, path, exp_bias, aux_biases, group_idx, walker_idx in zip(
        configs, init_paths, explore_list, aux_list, groups, walker_of_slot, strict=True,
    ):
        cv0 = cv_fn(path.terminal) if exp_bias is not None else None
        replicas.append(
            ReplicaState(
                config=cfg,
                path=path,
                cv_committed=cv0,
                explore_bias=exp_bias,
                auxiliary_biases=aux_biases,
                group_idx=int(group_idx),
                walker_idx=int(walker_idx),
            ),
        )
    # Raises on a scrambled or gapped layout before any sampling happens.
    group_slots(replicas)

    return RunState(
        replicas=replicas,
        completed_round=0,
        exchange_round=0,
        replica0_terminals=[],
        replica0_samples=[],
        all_replica_samples=[],
        progress=_empty_run_progress(n_replicas),
        event_stats=[],
        move_schedule=str(move_schedule),
        exchange_prob=float(exchange_prob),
        deposit_timing=str(deposit_timing),
    )


init_oneopes_state = init_run_state  # old name, kept for the tests


def _cv_floats(cv: CVValue | None, *, n: int = 2) -> list[float] | None:
    """Leading ``n`` scalars from a committed CV, or ``None`` if missing."""
    if cv is None:
        return None
    if isinstance(cv, torch.Tensor):
        flat = cv.detach().reshape(-1).cpu()
    else:
        flat = torch.as_tensor(cv).reshape(-1)
    if int(flat.numel()) == 0:
        return None
    return [float(flat[i]) for i in range(min(n, int(flat.numel())))]


def _recent_swap_frac(state: RunState, *, n_rounds: int) -> float | None:
    """Accepted-exchange fraction over the last ``n_rounds`` of event stats."""
    events = state.event_stats or []
    if not events or n_rounds <= 0:
        return None
    last_step = max(int(event.get("step", 0)) for event in events)
    cutoff = last_step - n_rounds + 1
    swaps = [
        event
        for event in events
        if event.get("move") == "exchange" and int(event.get("step", 0)) >= cutoff
    ]
    if not swaps:
        return None
    n_accepted = sum(1 for event in swaps if event.get("accepted"))
    return n_accepted / len(swaps)


def format_mc_round_progress(
    progress: RunProgress,
    *,
    mc_step: int,
    elapsed_s: float,
    n_replica0_samples: int,
    n_all_replica_samples: int | None = None,
    recent_swap: float | None = None,
) -> str:
    """One-line MC progress including cumulative and recent swap rates."""
    swap_frac = (
        progress.n_exchange_accepted / progress.n_exchange
        if progress.n_exchange
        else 0.0
    )
    parts = [
        # The words of this line are read by ROUND_LINE of analysis/compute.py, from the logs of the paper's runs.
        f"OneOPES MC round {mc_step} done in {elapsed_s:.1f}s",
        f"(n_shoot={progress.n_shoot} accepted={progress.n_shoot_accepted}",
        f"n_exchange={progress.n_exchange}",
        f"n_exchange_accepted={progress.n_exchange_accepted}",
        f"swap={swap_frac:.2f}",
        f"local_rounds={progress.n_local_rounds}",
        f"exchange_rounds={progress.n_exchange_rounds}",
    ]
    if recent_swap is not None:
        parts.append(f"swap_recent={recent_swap:.2f}")
    parts.append(f"replica0_samples={n_replica0_samples}")
    if n_all_replica_samples is not None:
        parts.append(f"all_replica_samples={n_all_replica_samples})")
    else:
        parts[-1] = f"{parts[-1]})"
    return " ".join(parts)


def format_live_cv_snapshot(
    replicas: Sequence[ReplicaState],
    *,
    n_cv: int = 2,
) -> str:
    """Per-replica committed CVs plus coordinate-wise min/max span."""
    if not replicas:
        return ""
    rows: list[str] = []
    values: list[list[float]] = []
    for idx, replica in enumerate(replicas):
        gamma = float(replica.config.score_scale)
        cvs = _cv_floats(replica.cv_committed, n=n_cv)
        if cvs is None:
            rows.append(f"r{idx}[γ={gamma:.2f}]=na")
            continue
        values.append(cvs)
        joined = ",".join(f"{val:.2f}" for val in cvs)
        rows.append(f"r{idx}[γ={gamma:.2f}]=[{joined}]")
    span = ""
    if values:
        n_dim = min(len(row) for row in values)
        spans = [
            f"{min(row[dim] for row in values):.2f}-{max(row[dim] for row in values):.2f}"
            for dim in range(n_dim)
        ]
        span = f" span=[{','.join(spans)}]"
    return "live_cv " + " ".join(rows) + span


def run_rounds(
    state: RunState,
    kernel: TPSForwardKernel,
    cv_fn: Callable[[torch.Tensor], CVValue],
    n_rounds: int,
    settings: RoundSettings,
    *,
    rng: random.Random,
    hooks: RoundHooks | None = None,
) -> RunState:
    """Advance ``state`` by ``n_rounds`` rounds, calling ``hooks`` around each and logging progress."""
    if n_rounds < 0:
        raise ValueError("n_rounds must be >= 0")
    if n_rounds == 0:
        return state
    start = state.completed_round
    end = start + n_rounds
    for mc_step in range(start + 1, end + 1):
        is_final = mc_step == end
        if hooks is not None:
            hooks.before_round(mc_step, is_final)
        round_t0 = time.perf_counter()
        advance_round(state, mc_step, kernel, cv_fn, settings, rng=rng)
        if hooks is not None:
            with get_round_timer().phase("checkpoint"):
                hooks.after_round(state, rng)
        elapsed_s = time.perf_counter() - round_t0
        get_round_timer().finish_round(mc_step, wall_s=round(elapsed_s, 6))
        notify_round_complete(mc_step)
        if mc_step <= 3 or mc_step % 10 == 0 or mc_step % 100 == 0:
            logger.info(
                format_mc_round_progress(
                    state.progress,
                    mc_step=mc_step,
                    elapsed_s=elapsed_s,
                    n_replica0_samples=len(state.replica0_samples),
                    n_all_replica_samples=(
                        len(state.all_replica_samples)
                        if len(state.replicas) > 1
                        else None
                    ),
                    recent_swap=_recent_swap_frac(state, n_rounds=10),
                )
            )
            live_cv = format_live_cv_snapshot(state.replicas)
            if live_cv:
                logger.info(live_cv)
    return state


def run_replica_exchange(
    kernel: TPSForwardKernel,
    cv_fn: Callable[[torch.Tensor], CVValue],
    replica_configs: Sequence[ReplicaConfig],
    n_rounds: int,
    settings: RoundSettings,
    *,
    explore_biases: Sequence[EnhancedSamplingBias | None] | None = None,
    auxiliary_biases_list: Sequence[Sequence[EnhancedSamplingBias]] | None = None,
    init_paths: Sequence[TPSPath] | None = None,
    seed: int | None = None,
    rng: random.Random | None = None,
    initial_state: RunState | None = None,
    hooks: RoundHooks | None = None,
    noise_tempering: bool = False,
    slot_groups: Sequence[int] | None = None,
) -> RunResult:
    """Run every replica's paths for ``n_rounds`` rounds with local moves, deposits and exchanges.

    Starts from ``initial_state`` (a resumed or prepared state) or from fresh initial paths. With
    ``settings.n_walkers_per_replica`` above one, each replica moves that many walkers as one batch; that form
    takes no auxiliary biases, no tempered ladder and no slot groups.
    """
    W = int(settings.n_walkers_per_replica)
    if W < 1:
        raise ValueError("n_walkers_per_replica must be >= 1")
    if W == 1 and settings.exchange_interval < 0:
        raise ValueError("exchange_interval must be >= 0")
    configs = tuple(replica_configs)
    if not configs:
        raise ValueError("replica_configs must be non-empty")
    rng = rng if rng is not None else random.Random(seed)

    if W > 1:
        if settings.score_tempering or noise_tempering or settings.tempering_mode is not None:
            raise ValueError(
                "n_walkers_per_replica > 1 does not run tempered ladders; use replicas[].n_walkers",
            )
        aux_list = _resolve_auxiliary_biases_list(configs, auxiliary_biases_list)
        if any(aux_list):
            raise ValueError(
                "n_walkers>1 with auxiliary biases requires per-walker "
                "tps_step (not implemented in batched walkers); use n_walkers=1",
            )

    if initial_state is None:
        if W > 1:
            state = init_run_state(
                kernel,
                cv_fn,
                configs,
                explore_bias=settings.explore_bias,
                explore_biases=explore_biases,
                auxiliary_biases_list=auxiliary_biases_list,
                init_paths=init_paths,
                shared_explore=settings.shared_explore,
                n_walkers_per_replica=W,
                move_schedule=settings.move_schedule,
                exchange_prob=settings.exchange_prob,
                deposit_timing=settings.deposit_timing,
            )
        else:
            state = init_run_state(
                kernel,
                cv_fn,
                configs,
                explore_bias=settings.explore_bias,
                explore_biases=explore_biases,
                auxiliary_biases_list=auxiliary_biases_list,
                init_paths=init_paths,
                shared_explore=settings.shared_explore,
                score_tempering=settings.score_tempering,
                noise_tempering=noise_tempering,
                slot_groups=slot_groups,
                move_schedule=settings.move_schedule,
                exchange_prob=settings.exchange_prob,
                deposit_timing=settings.deposit_timing,
            )
    else:
        state = initial_state
        if len(state.replicas) != len(configs):
            raise ValueError(
                f"initial_state has {len(state.replicas)} replicas != "
                f"{len(configs)} replica_configs",
            )

    run_rounds(state, kernel, cv_fn, n_rounds, settings, rng=rng, hooks=hooks)
    return _result_from_state(
        state,
        explore_bias=settings.explore_bias,
        shared_explore=settings.shared_explore,
    )


def run_oneopes(
    kernel: TPSForwardKernel,
    cv_fn: Callable[[torch.Tensor], CVValue],
    replica_configs: Sequence[ReplicaConfig],
    n_rounds: int,
    exchange_interval: int,
    *,
    explore_biases: Sequence[EnhancedSamplingBias | None] | None = None,
    auxiliary_biases_list: Sequence[Sequence[EnhancedSamplingBias]] | None = None,
    init_paths: Sequence[TPSPath] | None = None,
    seed: int | None = None,
    rng: random.Random | None = None,
    initial_state: RunState | None = None,
    hooks: RoundHooks | None = None,
    noise_tempering: bool = False,
    slot_groups: Sequence[int] | None = None,
    **settings: Any,
) -> RunResult:
    """:func:`run_replica_exchange` with one walker per slot and the round settings as keywords."""
    return run_replica_exchange(
        kernel,
        cv_fn,
        replica_configs,
        n_rounds,
        RoundSettings(exchange_interval=exchange_interval, **settings),
        explore_biases=explore_biases,
        auxiliary_biases_list=auxiliary_biases_list,
        init_paths=init_paths,
        seed=seed,
        rng=rng,
        initial_state=initial_state,
        hooks=hooks,
        noise_tempering=noise_tempering,
        slot_groups=slot_groups,
    )


def run_oneopes_batched(
    kernel: TPSForwardKernel,
    cv_fn: Callable[[torch.Tensor], CVValue],
    replica_configs: Sequence[ReplicaConfig],
    n_rounds: int,
    exchange_interval: int,
    n_walkers_per_replica: int,
    *,
    explore_biases: Sequence[EnhancedSamplingBias | None] | None = None,
    auxiliary_biases_list: Sequence[Sequence[EnhancedSamplingBias]] | None = None,
    init_paths: Sequence[TPSPath] | None = None,
    seed: int | None = None,
    rng: random.Random | None = None,
    initial_state: RunState | None = None,
    hooks: RoundHooks | None = None,
    **settings: Any,
) -> RunResult:
    """:func:`run_replica_exchange` with ``n_walkers_per_replica`` walkers batched in each replica, keywords."""
    W = int(n_walkers_per_replica)
    if W < 1:
        raise ValueError("n_walkers_per_replica must be >= 1")
    if W == 1:
        return run_oneopes(
            kernel,
            cv_fn,
            replica_configs,
            n_rounds,
            exchange_interval,
            explore_biases=explore_biases,
            auxiliary_biases_list=auxiliary_biases_list,
            init_paths=init_paths,
            seed=seed,
            rng=rng,
            initial_state=initial_state,
            hooks=hooks,
            **settings,
        )
    return run_replica_exchange(
        kernel,
        cv_fn,
        replica_configs,
        n_rounds,
        RoundSettings(exchange_interval=exchange_interval, n_walkers_per_replica=W, **settings),
        explore_biases=explore_biases,
        auxiliary_biases_list=auxiliary_biases_list,
        init_paths=init_paths,
        seed=seed,
        rng=rng,
        initial_state=initial_state,
        hooks=hooks,
    )
