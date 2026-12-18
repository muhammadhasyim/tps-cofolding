"""Single-round TPS / OPES / replica-exchange transition step.

Paper: Eqs. (16)-(18) [eq:main-replica-target, eq:main-swap-ratio, eq:main-swap];
SI Algs. S4, S6 [alg:tps-opes, alg:replica-exchange].
"""

from __future__ import annotations

import random
from collections.abc import Callable
from typing import Any
import torch

from tps_cofolding.tps.path import TPSForwardKernel
from tps_cofolding.tps.shoot_index import ShootIndexConfig
from tps_cofolding.cvs.batch import _cv_batch
from tps_cofolding.tps.single_walker import run_tps_walkers, tps_step
from tps_cofolding.tps.phase_timing import get_round_timer
from tps_cofolding.enhanced.base import CVValue
from tps_cofolding.enhanced.unwrap import _leading_cv_for_bias
from tps_cofolding.tps.state import RunState, RoundSettings
from tps_cofolding.tps.layout import slot_group_indices
from tps_cofolding.tps.generation import _shoot_tempering_kwargs
from tps_cofolding.enhanced.opes.deposit import (
    _deposit_by_bias_group,
    _deposit_shared_from_state,
    _journal_and_update_single,
    batched_deposit_slots,
)
from tps_cofolding.enhanced.replica_exchange.sweep import attempt_replica_swaps_batched
from tps_cofolding.tps.recording import (
    _maybe_collect_replica0,
    _maybe_dump_all_walker_structures,
    _prefetch_collect_payload,
)
from tps_cofolding.tps.local_moves import (
    _live_pcn_config,
    _pcn_replicas_cross_batched,
    _record_shoot_event,
    _shoot_replicas_cross_batched,
    _shooting_bias_for_replica,
    can_batch_cross_replica_shoots,
)

__all__ = [
    "advance_oneopes_round",
    "advance_round",
]


def _record_exchange_event(
    state: RunState,
    *,
    mc_step: int,
    pair_start: int,
    accepted: bool,
    log_accept: float,
    move: str = "exchange",
    replica_pair: tuple[int, int] | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    progress = state.progress
    progress.n_exchange += 1
    if accepted:
        progress.n_exchange_accepted += 1
    if state.event_stats is not None:
        event: dict[str, Any] = {
            "step": mc_step,
            "replica_pair": replica_pair if replica_pair is not None else (pair_start, pair_start + 1),
            "accepted": accepted,
            "move": move,
            "log_ratio": log_accept,
        }
        if extra:
            event.update(extra)
        state.event_stats.append(event)


def _draw_round_move(
    rng: random.Random,
    *,
    reshuffle_prob: float,
    pcn_prob: float = 0.0,
    move_schedule: str = "composed",
    exchange_prob: float = 0.5,
) -> str:
    """Choose this round's move: 'reshuffle', 'pcn', 'shoot' or 'exchange'.

    'composed' returns only 'reshuffle'/'shoot' (the legacy per-round local-move
    coin); the caller still gates the exchange sweep by its own
    mc_step % interval check, so more than one stage can run in the same round.

    'mixture' draws exactly one move for the whole round from a categorical
    over {reshuffle, pcn, shoot, exchange}, implementing the mixture transition
    kernel ``R^mix_sigma = p_rs L_rs + p_sh L_sh + p_ex S_sigma``
    (SI Alg. S6 [alg:replica-exchange]).
    """
    if move_schedule not in ("composed", "mixture"):
        raise ValueError(
            f"move_schedule must be 'composed' or 'mixture', got {move_schedule!r}",
        )
    if move_schedule == "composed":
        rp = float(reshuffle_prob)
        tp = float(pcn_prob)
        if rp + tp > 1.0 + 1e-12:
            raise ValueError(
                f"reshuffle_prob + pcn_prob must be <= 1; "
                f"got {rp} + {tp}",
            )
        u = rng.random()
        if rp > 0.0 and u < rp:
            return "reshuffle"
        if tp > 0.0 and u < rp + tp:
            return "pcn"
        return "shoot"

    p_ex = float(exchange_prob)
    if not (0.0 < p_ex < 1.0):
        raise ValueError(
            f"exchange_prob must be in (0, 1) for move_schedule='mixture', got {p_ex}",
        )
    rp = float(reshuffle_prob)
    tp = float(pcn_prob)
    if rp + tp > 1.0 + 1e-12:
        raise ValueError(
            f"reshuffle_prob + pcn_prob must be <= 1 for "
            f"move_schedule='mixture'; got {rp} + {tp}",
        )
    p_exchange = p_ex
    p_reshuffle = (1.0 - p_ex) * rp
    p_pcn = (1.0 - p_ex) * tp
    p_shoot = (1.0 - p_ex) * (1.0 - rp - tp)

    categories: list[tuple[str, float]] = [
        ("reshuffle", p_reshuffle),
        ("pcn", p_pcn),
        ("shoot", p_shoot),
        ("exchange", p_exchange),
    ]

    u = rng.random()
    cdf = 0.0
    selected = categories[-1][0]
    for name, w in categories:
        cdf += w
        if u <= cdf:
            selected = name
            break
    return selected


def advance_oneopes_round(
    state: RunState,
    mc_step: int,
    kernel: TPSForwardKernel,
    cv_fn: Callable[[torch.Tensor], CVValue],
    exchange_interval: int,
    *,
    rng: random.Random,
    **settings: Any,
) -> None:
    """:func:`advance_round` with the round settings as keywords (the fields of :class:`RoundSettings`)."""
    advance_round(
        state,
        mc_step,
        kernel,
        cv_fn,
        RoundSettings(exchange_interval=exchange_interval, **settings),
        rng=rng,
    )


def advance_round(
    state: RunState,
    mc_step: int,
    kernel: TPSForwardKernel,
    cv_fn: Callable[[torch.Tensor], CVValue],
    settings: RoundSettings,
    *,
    rng: random.Random,
) -> None:
    """Advance the coupled replica-exchange ensemble by one round at ``mc_step``.

    Paper: Eqs. (16)-(18) [eq:main-replica-target, eq:main-swap-ratio, eq:main-swap];
    SI Alg. S6 [alg:replica-exchange].
    """
    exchange_interval = settings.exchange_interval
    explore_bias = settings.explore_bias
    evaluate_fn = settings.evaluate_fn
    reshuffle_prob = settings.reshuffle_prob
    pcn_prob = settings.pcn_prob
    pcn_config = settings.pcn_config
    collect_replica0_interval = settings.collect_replica0_interval
    shared_explore = settings.shared_explore
    leading_ndim = settings.leading_ndim
    aux_cv_names = settings.aux_cv_names
    n_walkers_per_replica = settings.n_walkers_per_replica
    shoot_min_frac = settings.shoot_min_frac
    shoot_index_config = settings.shoot_index_config
    score_tempering = settings.score_tempering
    tempering_mode = settings.tempering_mode
    record_terminal_clash_count = settings.record_terminal_clash_count
    sparse_confidence_collector = settings.sparse_confidence_collector
    terminal_reshoot_dgamma = settings.terminal_reshoot_dgamma
    move_schedule = settings.move_schedule
    exchange_prob = settings.exchange_prob
    deposit_timing = settings.deposit_timing
    structure_dump = settings.structure_dump
    if exchange_interval < 0:
        raise ValueError("exchange_interval must be >= 0")
    expected = state.completed_round + 1
    if mc_step != expected:
        raise ValueError(
            f"mc_step {mc_step} must equal completed_round + 1 ({expected})",
        )
    if deposit_timing not in ("inline", "end_of_round"):
        raise ValueError(
            f"deposit_timing must be 'inline' or 'end_of_round'; got {deposit_timing!r}",
        )
    if deposit_timing == "end_of_round":
        if int(n_walkers_per_replica) != 1:
            raise ValueError(
                "deposit_timing='end_of_round' requires n_walkers_per_replica == 1; "
                f"got {n_walkers_per_replica}",
            )
        if any(rep.auxiliary_biases for rep in state.replicas):
            raise ValueError(
                "deposit_timing='end_of_round' requires no replica to have "
                "auxiliary_biases (batched shoot paths cannot suppress "
                "per-replica composite deposits)",
            )

    W = int(n_walkers_per_replica)
    shared_for_exchange = explore_bias if shared_explore else None
    move_kind = _draw_round_move(
        rng,
        reshuffle_prob=reshuffle_prob,
        pcn_prob=pcn_prob,
        move_schedule=move_schedule,
        exchange_prob=exchange_prob,
    )
    do_reshuffle = move_kind == "reshuffle"
    do_pcn = move_kind == "pcn"
    do_local_move = move_schedule != "mixture" or move_kind in (
        "reshuffle",
        "pcn",
        "shoot",
    )
    do_exchange_sweep = (
        move_kind == "exchange"
        if move_schedule == "mixture"
        else (exchange_interval > 0 and mc_step % exchange_interval == 0)
    )
    batched_slots = batched_deposit_slots(state.replicas)
    timer = get_round_timer()

    device = state.replicas[0].path.trajectory.device
    if do_local_move:
        state.progress.n_local_rounds += 1
        with timer.phase("shoot"):
            move = _advance_shoot_stage(
                state,
                mc_step=mc_step,
                kernel=kernel,
                cv_fn=cv_fn,
                rng=rng,
                leading_ndim=leading_ndim,
                aux_cv_names=aux_cv_names,
                shoot_min_frac=shoot_min_frac,
                shoot_index_config=shoot_index_config,
                reshuffle_prob=reshuffle_prob,
                do_reshuffle=do_reshuffle,
                do_pcn=do_pcn,
                pcn_config=pcn_config,
                batched_slots=batched_slots,
                n_walkers_per_replica=W,
                deposit_bias=(deposit_timing == "inline"),
            )
    else:
        move = move_kind
    timer.note(move=move)

    if do_exchange_sweep:
        state.progress.n_exchange_rounds += 1

    sweep_round = state.exchange_round
    if do_exchange_sweep:
        with timer.phase("exchange"):
            groups = slot_group_indices(state.replicas)
            for pair, swapped, log_accept in attempt_replica_swaps_batched(
                state.replicas,
                exchange_round=sweep_round,
                explore_bias=shared_for_exchange,
                cv_fn=cv_fn,
                evaluate_fn=evaluate_fn,
                rng=rng,
                leading_ndim=leading_ndim,
                aux_cv_names=aux_cv_names,
                terminal_reshoot_dgamma=terminal_reshoot_dgamma,
            ):
                _record_exchange_event(
                    state,
                    mc_step=mc_step,
                    pair_start=pair[0],
                    accepted=swapped,
                    log_accept=log_accept,
                    replica_pair=pair,
                    extra=(
                        {"rung_pair": (int(groups[pair[0]]), int(groups[pair[1]]))}
                        if groups[pair[0]] != pair[0] or groups[pair[1]] != pair[1]
                        else None
                    ),
                )

    if do_exchange_sweep:
        state.exchange_round += 1

    collect_pool, collect_handle = _prefetch_collect_payload(
        state,
        cv_fn,
        mc_step=mc_step,
        collect_replica0_interval=collect_replica0_interval,
    )

    if deposit_timing == "end_of_round" and do_local_move:
        with timer.phase("deposit"):
            for r_idx, rep in enumerate(state.replicas):
                if r_idx in batched_slots:
                    continue
                bias = _shooting_bias_for_replica(rep, rep.explore_bias)
                if bias is None or rep.cv_committed is None:
                    continue
                committed = rep.cv_committed
                cv_dep = (
                    _leading_cv_for_bias(committed, leading_ndim=leading_ndim)
                    if isinstance(committed, torch.Tensor)
                    else committed
                )
                _journal_and_update_single(
                    state.deposit_journal,
                    replica=rep,
                    slot=r_idx,
                    bias=bias,
                    cv=cv_dep,
                    mc_step=mc_step,
                    leading_ndim=leading_ndim,
                    multithermal_journal=state.multithermal_journal,
                )
            _deposit_by_bias_group(
                state.replicas,
                mc_step=mc_step,
                leading_ndim=leading_ndim,
                deposit_weight_mode=state.deposit_weight_mode,
                replica_ladder=state.replica_ladder,
                mbar_live_payload=state.mbar_live_payload,
                mbar_live_ess_min=state.mbar_live_ess_min,
                mbar_live_overlap_min=state.mbar_live_overlap_min,
                deposit_journal=state.deposit_journal,
                expanded_journal=state.expanded_journal,
                multithermal_journal=state.multithermal_journal,
            )
            from tps_cofolding.tps.local_moves import _deposit_auxiliary_biases

            _deposit_auxiliary_biases(state.replicas, cv_fallback=None, mc_step=mc_step)

    with timer.phase("collect"):
        prefetched_cvs = None
        prefetched_host = None
        if collect_pool is not None and collect_handle is not None:
            payload = collect_pool.wait(collect_handle)
            if isinstance(payload, tuple) and len(payload) == 2:
                prefetched_cvs, prefetched_host = payload
        _maybe_collect_replica0(
            state,
            cv_fn,
            mc_step=mc_step,
            collect_replica0_interval=collect_replica0_interval,
            leading_ndim=leading_ndim,
            score_tempering=score_tempering,
            tempering_mode=tempering_mode,
            record_terminal_clash_count=record_terminal_clash_count,
            sparse_confidence_collector=sparse_confidence_collector,
            cvs_batch=prefetched_cvs,
            terminals_host=prefetched_host,
        )
        _maybe_dump_all_walker_structures(
            state,
            mc_step=mc_step,
            structure_dump=structure_dump,
            score_tempering=score_tempering,
        )
    state.completed_round = mc_step


def _advance_shoot_stage(
    state: RunState,
    *,
    mc_step: int,
    kernel: TPSForwardKernel,
    cv_fn: Callable[[torch.Tensor], CVValue],
    rng: random.Random,
    leading_ndim: int | None,
    aux_cv_names: tuple[str, ...],
    shoot_min_frac: float,
    shoot_index_config: ShootIndexConfig | None,
    reshuffle_prob: float,
    do_reshuffle: bool,
    do_pcn: bool = False,
    pcn_config: Any | None = None,
    batched_slots: Any,
    n_walkers_per_replica: int,
    deposit_bias: bool = True,
) -> str:
    """The shoot stage of one round: batched or per-replica."""
    if do_pcn:
        pcn_config = _live_pcn_config(state, pcn_config)
    W = int(n_walkers_per_replica)
    pcn_batch_ok = (
        do_pcn
        and not do_reshuffle
        and can_batch_cross_replica_shoots(state, n_walkers_per_replica=W, move_kind="pcn")
        and all(
            rep.path.step_eps is not None and rep.path.step_noise_var is not None
            for rep in state.replicas
        )
    )
    if pcn_batch_ok:
        _pcn_replicas_cross_batched(
            state,
            mc_step=mc_step,
            kernel=kernel,
            cv_fn=cv_fn,
            rng=rng,
            leading_ndim=leading_ndim,
            shoot_min_frac=shoot_min_frac,
            shoot_index_config=shoot_index_config,
            pcn_config=pcn_config,
            deposit_bias=deposit_bias,
        )
        return "pcn"
    if (
        do_reshuffle
        and can_batch_cross_replica_shoots(
            state, n_walkers_per_replica=W, move_kind="reshuffle",
        )
    ):
        _shoot_replicas_cross_batched(
            state,
            mc_step=mc_step,
            kernel=kernel,
            cv_fn=cv_fn,
            rng=rng,
            leading_ndim=leading_ndim,
            shoot_min_frac=shoot_min_frac,
            shoot_index_config=shoot_index_config,
            reshuffle=True,
            deposit_bias=deposit_bias,
            pcn_config=pcn_config,
        )
        return "reshuffle"
    if (
        not do_reshuffle
        and not do_pcn
        and can_batch_cross_replica_shoots(
            state,
            n_walkers_per_replica=W,
            move_kind="shoot",
        )
    ):
        _shoot_replicas_cross_batched(
            state,
            mc_step=mc_step,
            kernel=kernel,
            cv_fn=cv_fn,
            rng=rng,
            leading_ndim=leading_ndim,
            shoot_min_frac=shoot_min_frac,
            shoot_index_config=shoot_index_config,
            deposit_bias=deposit_bias,
            pcn_config=pcn_config,
        )
        return "shoot"
    else:
        if do_reshuffle:
            move_name = "reshuffle"
        elif do_pcn:
            move_name = "pcn"
        else:
            move_name = "shoot"
        for r_idx, replica in enumerate(state.replicas):
            exp_bias = replica.explore_bias
            shooting_bias = _shooting_bias_for_replica(replica, exp_bias)
            if shooting_bias is None and W > 1:
                continue
            if W == 1:
                replica.path, accepted, log_ratio, replica.cv_committed = tps_step(
                    kernel,
                    replica.path,
                    shooting_bias,
                    cv_fn,
                    mc_step=mc_step,
                    cv_committed=replica.cv_committed,
                    rng=rng,
                    auxiliary_biases=replica.auxiliary_biases,
                    leading_ndim=leading_ndim,
                    aux_cv_names=aux_cv_names,
                    reshuffle=do_reshuffle,
                    pcn=do_pcn,
                    pcn_config=pcn_config,
                    shoot_min_frac=shoot_min_frac,
                    shoot_index_config=shoot_index_config,
                    deposit_bias=deposit_bias and (r_idx not in batched_slots),
                    **_shoot_tempering_kwargs(replica.config),
                )
                _record_shoot_event(
                    state,
                    mc_step=mc_step,
                    replica_idx=r_idx,
                    accepted=accepted,
                    log_ratio=log_ratio,
                    move=move_name,
                )
            else:
                # Walker batches sample reshuffle inside run_tps_walkers.
                replica.path, _, walker_stats = run_tps_walkers(
                    kernel,
                    W,
                    init_path=replica.path,
                    n_rounds=1,
                    opes_bias=shooting_bias,
                    cv_fn=cv_fn,
                    reshuffle_prob=(1.0 if do_reshuffle else 0.0),
                    pcn_prob=(1.0 if do_pcn else 0.0),
                    pcn_config=pcn_config,
                    mc_step_start=mc_step - 1,
                    rng=rng,
                    shoot_min_frac=shoot_min_frac,
                    shoot_index_config=shoot_index_config,
                )
                if exp_bias is not None:
                    replica.cv_committed = _cv_batch(cv_fn, replica.path.terminal)
                last_stat = walker_stats[-1] if walker_stats else {}
                acc_list = last_stat.get("accepted_mask")
                lr_list = last_stat.get("log_ratios")
                if isinstance(acc_list, list) and len(acc_list) == W:
                    for w_idx, acc_w in enumerate(acc_list):
                        lr_w = (
                            float(lr_list[w_idx])
                            if isinstance(lr_list, list) and w_idx < len(lr_list)
                            else None
                        )
                        _record_shoot_event(
                            state,
                            mc_step=mc_step,
                            replica_idx=r_idx,
                            accepted=bool(acc_w),
                            log_ratio=lr_w,
                            n_walkers=1,
                            move=move_name,
                        )
                else:
                    _record_shoot_event(
                        state,
                        mc_step=mc_step,
                        replica_idx=r_idx,
                        accepted=bool(last_stat.get("accepted", True)),
                        log_ratio=last_stat.get("log_ratio"),
                        n_walkers=W,
                        move=move_name,
                    )
        if deposit_bias and batched_slots and W == 1:
            _deposit_shared_from_state(
                state,
                mc_step=mc_step,
                leading_ndim=leading_ndim,
            )
        return move_name
