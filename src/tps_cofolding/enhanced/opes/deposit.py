"""Step-locked OPES kernel and multithermal deposits grouped by shared bias bucket.

Paper: Eq. (12) [eq:main-opes-kde], Eq. (19) [eq:main-bias-total];
SI Algs. S3, S4, S6 [alg:opes-deposit, alg:tps-opes, alg:replica-exchange].
"""

from __future__ import annotations

import logging
import inspect
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any
import torch

from tps_cofolding.tps.path import _path_stat_sums, _path_stat_sums_batch
from tps_cofolding.io.journal import DepositRecord, ExpandedObservationRecord, MultithermalObservationRecord
from tps_cofolding.enhanced.opes.deposit_records import (
    append_deposit_records,
    append_expanded_observation_records,
    append_multithermal_observation_records,
)
from tps_cofolding.tps.phase_timing import get_round_timer, record_host_read
from tps_cofolding.enhanced.base import CVValue, EnhancedSamplingBias
from tps_cofolding.enhanced.unwrap import (
    as_composite_kernel_expanded_bias,
    as_composite_bias,
    as_expanded_score_pt_bias,
)
from tps_cofolding.enhanced.opes.scaled_explore import _unwrap_explore
from tps_cofolding.enhanced.unwrap import _leading_cv_tensor
from tps_cofolding.tps.state import RunState, ReplicaState

logger = logging.getLogger(__name__)

__all__ = [
    "batched_deposit_slots",
    "deposit_bias_buckets",
]


_SHARED_BATCH_DEPOSIT_LOGGED = False


def deposit_bias_buckets(
    replicas: Sequence[ReplicaState],
) -> tuple[tuple[int, ...], ...]:
    """Slot indices grouped by the bias instance they deposit kernels into.

    Buckets are keyed by the *unwrapped* explore bias, because a
    :class:`ScaledExploreBias` owns no kernels: several replicas reading one OPES
    instance through different scales must still deposit into it once. Slots
    without an explore bias are dropped. Order is first appearance, so a
    group-major layout yields buckets in ladder order.

    A bucket wider than one slot is a genuine multiple-walker deposit and gets a
    single ``update_batch`` call, i.e. one pace tick and one Zed refresh for the
    whole bucket. A bucket of one keeps the plain per-slot ``update`` it has
    always used.
    """
    buckets: list[list[int]] = []
    index_of: dict[int, int] = {}
    for slot, rep in enumerate(replicas):
        inner = _unwrap_explore(rep.explore_bias)
        if inner is None:
            continue
        key = id(inner)
        if key not in index_of:
            index_of[key] = len(buckets)
            buckets.append([])
        buckets[index_of[key]].append(slot)
    return tuple(tuple(bucket) for bucket in buckets)


def batched_deposit_slots(replicas: Sequence[ReplicaState]) -> frozenset[int]:
    """Slots whose deposit a batched multi-walker update already covers.

    The caller must not also call ``update`` on these, or every walker in the
    bucket would deposit twice.
    """
    return frozenset(
        slot
        for bucket in deposit_bias_buckets(replicas)
        if len(bucket) > 1
        for slot in bucket
    )


def _record_kernel_journal(
    journal: list[DepositRecord] | None,
    *,
    inner: Any,
    kept: Sequence[ReplicaState],
    slots: Sequence[int] | None,
    mc_step: int,
    height_scales: torch.Tensor | None,
    leading_ndim: int | None,
    deposit_weight_branch: str | None = None,
    after_update: bool,
) -> None:
    """Append one raw walker row before the bank update. Merge does not replace."""
    if journal is None or after_update:
        return
    append_deposit_records(
        journal,
        kept=kept,
        slots=slots,
        mc_step=mc_step,
        height_scales=height_scales,
        leading_ndim=leading_ndim,
        inner=inner,
        deposit_weight_branch=deposit_weight_branch,
    )


def _journal_and_update_single(
    journal: list[DepositRecord] | None,
    *,
    replica: ReplicaState,
    slot: int,
    bias: EnhancedSamplingBias,
    cv: CVValue,
    mc_step: int,
    leading_ndim: int | None,
    multithermal_journal: list[MultithermalObservationRecord] | None = None,
    deposit_weight_branch: str | None = None,
) -> None:
    """Record one single-slot deposit, then call ``bias.update`` unchanged."""
    kept = replica if replica.cv_committed is not None else replace(replica, cv_committed=cv)
    inner = _unwrap_explore(bias)
    composite = as_composite_bias(inner)
    kernel = composite.kernel if composite is not None else (inner if inner is not None else bias)
    _record_kernel_journal(
        journal,
        inner=kernel,
        kept=(kept,),
        slots=(int(slot),),
        mc_step=mc_step,
        height_scales=None,
        leading_ndim=leading_ndim,
        deposit_weight_branch=deposit_weight_branch,
        after_update=False,
    )
    if composite is not None:
        append_multithermal_observation_records(
            multithermal_journal,
            kept=(kept,),
            slots=(int(slot),),
            mc_step=mc_step,
            leading_ndim=leading_ndim,
            bias=composite.multithermal,
            score_scale=float(composite.score_scale),
            noise_scale=float(composite.noise_scale),
        )
        composite.update(cv, mc_step, sums_committed=_path_stat_sums(replica.path))
        _record_kernel_journal(
            journal,
            inner=kernel,
            kept=(kept,),
            slots=(int(slot),),
            mc_step=mc_step,
            height_scales=None,
            leading_ndim=leading_ndim,
            deposit_weight_branch=deposit_weight_branch,
            after_update=True,
        )
        return
    bias.update(cv, mc_step)
    _record_kernel_journal(
        journal,
        inner=kernel,
        kept=(kept,),
        slots=(int(slot),),
        mc_step=mc_step,
        height_scales=None,
        leading_ndim=leading_ndim,
        deposit_weight_branch=deposit_weight_branch,
        after_update=True,
    )


def _deposit_one_bucket(
    replicas: Sequence[ReplicaState],
    bucket: Sequence[int],
    *,
    mc_step: int,
    leading_ndim: int | None,
    deposit_weight_mode: str = "vanilla",
    replica_ladder: Sequence[Mapping[str, Any]] | None = None,
    mbar_live_payload: dict[str, Any] | None = None,
    mbar_live_ess_min: float = 0.01,
    mbar_live_overlap_min: float = 0.0,
    deposit_journal: list[DepositRecord] | None = None,
    expanded_journal: list[ExpandedObservationRecord] | None = None,
    multithermal_journal: list[MultithermalObservationRecord] | None = None,
) -> str:
    """Deposit one bucket's committed CVs (``[W_bucket, D]``) into its shared bias.

    Paper: Eq. (12) [eq:main-opes-kde], Eq. (19) [eq:main-bias-total];
    SI Alg. S3 [alg:opes-deposit], SI Alg. S6 [alg:replica-exchange].
    """
    members = [replicas[int(slot)] for slot in bucket]
    inner = _unwrap_explore(members[0].explore_bias)
    if inner is None:
        return "vanilla"

    composite = as_composite_kernel_expanded_bias(inner)
    if composite is not None:
        kept_slots = [
            int(slot) for slot in bucket if replicas[int(slot)].cv_committed is not None
        ]
        kept = [replicas[slot] for slot in kept_slots]
        if kept:
            cv_batch = torch.stack(
                [
                    _leading_cv_tensor(rep.cv_committed, leading_ndim=leading_ndim)
                    for rep in kept
                ],
                dim=0,
            )
            height_scales = None
            branch = "vanilla"
            mode = str(deposit_weight_mode or "vanilla").strip().lower()
            if mode != "vanilla":
                from tps_cofolding.enhanced.opes.live_heights import (
                    compute_deposit_height_scales,
                    mbar_live_from_state_dict,
                )

                height_scales, branch = compute_deposit_height_scales(
                    kept,
                    deposit_weight_mode=mode,
                    ladder=replica_ladder or [],
                    mbar_live=mbar_live_from_state_dict(mbar_live_payload),
                    leading_ndim=leading_ndim,
                    ess_min=float(mbar_live_ess_min),
                    overlap_min=float(mbar_live_overlap_min),
                )
            _record_kernel_journal(
                deposit_journal,
                inner=composite.kernel,
                kept=kept,
                slots=kept_slots,
                mc_step=mc_step,
                height_scales=height_scales,
                leading_ndim=leading_ndim,
                deposit_weight_branch=branch,
                after_update=False,
            )
            append_multithermal_observation_records(
                multithermal_journal,
                kept=kept,
                slots=kept_slots,
                mc_step=mc_step,
                leading_ndim=leading_ndim,
                bias=composite.multithermal,
                score_scale=float(composite.score_scale),
                noise_scale=float(composite.noise_scale),
            )
            sums_batch = _path_stat_sums_batch([rep.path for rep in kept])
            composite.update_batch(
                cv_batch,
                mc_step,
                sums_batch=sums_batch,
                height_scales=height_scales,
                walker_ids=[int(rep.walker_idx) for rep in kept],
            )
            _record_kernel_journal(
                deposit_journal,
                inner=composite.kernel,
                kept=kept,
                slots=kept_slots,
                mc_step=mc_step,
                height_scales=height_scales,
                leading_ndim=leading_ndim,
                deposit_weight_branch=branch,
                after_update=True,
            )
        return branch

    expanded = as_expanded_score_pt_bias(inner)
    if expanded is not None and composite is None:
        # OPES-Expanded score-PT deposits from path statistics, not CV
        # kernels: every member's *committed* path (whichever the per-replica
        # tps_step accepted or held) contributes one observation to the
        # shared DeltaF update at this MC tick. Journal v(S) *before* DeltaF
        # moves, so a replay against the checkpointed (final) DeltaF can
        # recover log w_k = v(S_k)/kBT + log W_{r_k}(S_k).
        append_expanded_observation_records(
            expanded_journal,
            kept=members,
            slots=bucket,
            mc_step=mc_step,
            leading_ndim=leading_ndim,
            bias=expanded,
        )
        sums_batch = _path_stat_sums_batch([replicas[int(slot)].path for slot in bucket])
        expanded.update_batch_from_path_sums(sums_batch, mc_step)
        return "vanilla"

    kept_slots = [
        int(slot) for slot in bucket if replicas[int(slot)].cv_committed is not None
    ]
    kept = [replicas[slot] for slot in kept_slots]
    if not kept:
        return "vanilla"
    cv_batch = torch.stack(
        [
            _leading_cv_tensor(rep.cv_committed, leading_ndim=leading_ndim)
            for rep in kept
        ],
        dim=0,
    )

    height_scales = None
    branch = "vanilla"
    mode = str(deposit_weight_mode or "vanilla").strip().lower()
    if mode != "vanilla":
        from tps_cofolding.enhanced.opes.live_heights import compute_deposit_height_scales, mbar_live_from_state_dict

        # Scales are normalized within the bucket, which is the right scope: they
        # set relative kernel heights inside one bias, and buckets are separate
        # biases whose heights never compete.
        height_scales, branch = compute_deposit_height_scales(
            kept,
            deposit_weight_mode=mode,
            ladder=replica_ladder or [],
            mbar_live=mbar_live_from_state_dict(mbar_live_payload),
            leading_ndim=leading_ndim,
            ess_min=float(mbar_live_ess_min),
            overlap_min=float(mbar_live_overlap_min),
        )

    _record_kernel_journal(
        deposit_journal,
        inner=inner,
        kept=kept,
        slots=kept_slots,
        mc_step=mc_step,
        height_scales=height_scales,
        leading_ndim=leading_ndim,
        after_update=False,
    )

    update_batch = getattr(inner, "update_batch", None)
    if callable(update_batch):
        batch_kwargs: dict[str, Any] = {"height_scales": height_scales}
        try:
            if "walker_ids" in inspect.signature(update_batch).parameters:
                batch_kwargs["walker_ids"] = [int(rep.walker_idx) for rep in kept]
        except (TypeError, ValueError):
            pass
        update_batch(cv_batch, mc_step, **batch_kwargs)
    else:
        scales = [1.0] * int(cv_batch.shape[0])
        if height_scales is not None:
            record_host_read("deposit.height_scales", 1)
            scales = [float(v) for v in height_scales.detach().reshape(-1).cpu().tolist()]
        for i, row in enumerate(cv_batch):
            inner.update(row, mc_step, height_scale=scales[i])
    _record_kernel_journal(
        deposit_journal,
        inner=inner,
        kept=kept,
        slots=kept_slots,
        mc_step=mc_step,
        height_scales=height_scales,
        leading_ndim=leading_ndim,
        after_update=True,
    )
    return branch


def _deposit_by_bias_group(
    replicas: Sequence[ReplicaState],
    *,
    mc_step: int,
    leading_ndim: int | None,
    deposit_weight_mode: str = "vanilla",
    replica_ladder: Sequence[Mapping[str, Any]] | None = None,
    mbar_live_payload: dict[str, Any] | None = None,
    mbar_live_ess_min: float = 0.01,
    mbar_live_overlap_min: float = 0.0,
    deposit_journal: list[DepositRecord] | None = None,
    expanded_journal: list[ExpandedObservationRecord] | None = None,
    multithermal_journal: list[MultithermalObservationRecord] | None = None,
) -> str:
    """Deposit each multi-walker bias bucket once via ``update_batch``.

    Single-slot buckets are left to the caller's per-slot ``update``, which is
    what they have always used and what keeps this a no-op for every ladder
    where each replica owns its own bias.
    """
    global _SHARED_BATCH_DEPOSIT_LOGGED
    buckets = [b for b in deposit_bias_buckets(replicas) if len(b) > 1]
    if not buckets:
        return "vanilla"
    branch = "vanilla"
    for bucket in buckets:
        branch = _deposit_one_bucket(
            replicas,
            bucket,
            mc_step=mc_step,
            leading_ndim=leading_ndim,
            deposit_weight_mode=deposit_weight_mode,
            replica_ladder=replica_ladder,
            mbar_live_payload=mbar_live_payload,
            mbar_live_ess_min=mbar_live_ess_min,
            mbar_live_overlap_min=mbar_live_overlap_min,
            deposit_journal=deposit_journal,
            expanded_journal=expanded_journal,
            multithermal_journal=multithermal_journal,
        )
    if not _SHARED_BATCH_DEPOSIT_LOGGED:
        logger.info(
            "Batched explore deposit via update_batch "
            "(buckets=%s, one pace tick per bucket per MC round, branch=%s)",
            [len(b) for b in buckets],
            branch,
        )
        _SHARED_BATCH_DEPOSIT_LOGGED = True
    return branch


def _deposit_shared_from_state(
    state: RunState,
    *,
    mc_step: int,
    leading_ndim: int | None,
) -> None:
    # ``deposit`` is nested inside ``shoot``; the round total counts it once.
    with get_round_timer().phase("deposit"):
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
