"""The journal record of every deposit, built from the replicas."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
import numpy as np
import torch

from tps_cofolding.enhanced.unwrap import as_composite_bias
from tps_cofolding.enhanced.unwrap import evaluate_bias_kbt, evaluate_bias_kbt_batch
from tps_cofolding.enhanced.tempering.path_weight import PathStatSums, joint_tempering_log_weight_from_sums
from tps_cofolding.io.journal import DepositRecord, ExpandedObservationRecord, MultithermalObservationRecord

__all__ = [
    "append_deposit_records",
    "append_expanded_observation_records",
    "append_multithermal_observation_records",
]


def append_multithermal_observation_records(
    journal: list[MultithermalObservationRecord] | None,
    *,
    kept: Sequence[Any],
    slots: Sequence[int] | None,
    mc_step: int,
    leading_ndim: int | None,
    bias: Any,
    score_scale: float,
    noise_scale: float,
) -> None:
    """Append one :class:`MultithermalObservationRecord` per walker in ``kept``.

    ``bias`` is the (already unwrapped) :class:`TorchOPESExpanded`. ``journal is
    None`` or ``bias is None`` is a no-op.
    """
    if journal is None or bias is None:
        return
    for i, rep in enumerate(kept):
        sums = _replica_stat_sums(rep)
        if sums is None:
            continue
        slot = int(slots[i]) if slots is not None and i < len(slots) else i
        group = getattr(rep, "group_idx", None)
        replica_idx = int(group) if group is not None else slot
        u_surr = -float(
            joint_tempering_log_weight_from_sums(
                sums,
                score_scale=float(score_scale),
                noise_scale=float(noise_scale),
            ),
        )
        v_mt = 0.0
        if bool(getattr(bias, "initialized", False)):
            v_mt = float(bias.evaluate(u_surr)) / float(bias.kbt)
        journal.append(
            MultithermalObservationRecord(
                cv=_cv_tuple(getattr(rep, "cv_committed", None), ndim=leading_ndim or 0),
                mc_step=int(mc_step),
                replica_idx=replica_idx,
                walker_idx=int(getattr(rep, "walker_idx", 0) or 0),
                path_eps_quadratic=float(sums.eps_quadratic),
                path_score_linear=float(sums.linear),
                path_score_quadratic=float(sums.quadratic),
                path_noise_dof=float(sums.noise_dof),
                score_scale=float(score_scale),
                noise_scale=float(noise_scale),
                u_surrogate=u_surr,
                v_mt_kbt=v_mt,
            ),
        )


def append_expanded_observation_records(
    journal: list[ExpandedObservationRecord] | None,
    *,
    kept: Sequence[Any],
    slots: Sequence[int] | None,
    mc_step: int,
    leading_ndim: int | None,
    bias: Any,
) -> None:
    """Append one :class:`ExpandedObservationRecord` per walker in ``kept``.

    ``bias`` is the (already unwrapped) ``TorchOPESExpandedScorePT``; ``v_kbt``
    is evaluated from each walker's *own* path statistics before the caller's
    ``update_batch_from_path_sums`` call advances ``DeltaF``. ``journal is
    None`` is a no-op, matching :func:`append_deposit_records`.
    """
    if journal is None:
        return
    for i, rep in enumerate(kept):
        sums = _replica_stat_sums(rep)
        if sums is None:
            continue
        slot = int(slots[i]) if slots is not None and i < len(slots) else i
        group = getattr(rep, "group_idx", None)
        replica_idx = int(group) if group is not None else slot
        cfg = getattr(rep, "config", None)
        tp = getattr(cfg, "tempering_params", None)
        if tp is not None:
            score_scale, noise_scale = float(tp[0]), float(tp[1])
        else:
            score_scale = float(getattr(cfg, "score_scale", 1.0) or 1.0)
            noise_scale = float(getattr(cfg, "noise_scale", 1.0) or 1.0)
        journal.append(
            ExpandedObservationRecord(
                cv=_cv_tuple(getattr(rep, "cv_committed", None), ndim=leading_ndim or 0),
                mc_step=int(mc_step),
                replica_idx=replica_idx,
                walker_idx=int(getattr(rep, "walker_idx", 0) or 0),
                path_eps_quadratic=float(sums.eps_quadratic),
                path_score_linear=float(sums.linear),
                path_score_quadratic=float(sums.quadratic),
                path_noise_dof=float(sums.noise_dof),
                score_scale=score_scale,
                noise_scale=noise_scale,
                v_kbt=float(bias.evaluate_from_sums(sums)) / float(bias.kbt),
            ),
        )


def append_deposit_records(
    journal: list[DepositRecord] | None,
    *,
    kept: Sequence[Any],
    slots: Sequence[int] | None = None,
    mc_step: int,
    height_scales: torch.Tensor | None,
    leading_ndim: int | None,
    inner: Any,
    deposit_weight_branch: str | None = None,
) -> None:
    """Append one raw record per kept walker. ``journal is None`` is a no-op."""
    if journal is None:
        return
    ndim = int(leading_ndim) if leading_ndim is not None else int(getattr(inner, "ndim", 0) or 0)
    sigma = _sigma_tuple(inner, ndim=ndim)
    # Batch the per-walker host syncs that used to run inside the loop below:
    # `height_scales[i].item()` (one CPU round-trip per row) and
    # `_explore_bias_kbt` (one scalar `bias.evaluate(cv).item()` GPU launch
    # per row). `kept` walkers in one call always share the same replica's
    # `explore_bias` object (see `ReplicaState.explore_bias`), which is
    # exactly `inner`, so one `evaluate_bias_kbt_batch(inner, cv_batch)` call
    # is equivalent to the old per-row `evaluate_bias_kbt(rep.explore_bias, cv)`
    # loop -- not an approximation.
    scales_list: list[float] | None = None
    if height_scales is not None:
        scales_list = height_scales.detach().to(dtype=torch.float64).cpu().reshape(-1).tolist()
    cv_tuples = [_cv_tuple(getattr(rep, "cv_committed", None), ndim=ndim) for rep in kept]
    from tps_cofolding.enhanced.unwrap import _has_static_funnel_walls

    has_walls_or_aux = any(
        (getattr(rep, "explore_bias", None) is not None and _has_static_funnel_walls(rep.explore_bias))
        or bool(getattr(rep, "auxiliary_biases", ()))
        for rep in kept
    )
    explore_bias_kbt_values = _explore_bias_kbt_batch(kept, leading_ndim=leading_ndim, inner=inner)
    kernel_bias_kbt_values = (
        _kernel_only_bias_kbt_batch(kept, leading_ndim=leading_ndim, inner=inner)
        if has_walls_or_aux
        else explore_bias_kbt_values
    )
    for i, rep in enumerate(kept):
        slot = int(slots[i]) if slots is not None and i < len(slots) else i
        group = getattr(rep, "group_idx", None)
        replica_idx = int(group) if group is not None else slot
        cfg = getattr(rep, "config", None)
        tp = getattr(cfg, "tempering_params", None)
        if tp is not None:
            score_scale, noise_scale = float(tp[0]), float(tp[1])
        else:
            score_scale = float(getattr(cfg, "score_scale", 1.0) or 1.0)
            noise_scale = float(getattr(cfg, "noise_scale", 1.0) or 1.0)
        bias_scale = float(getattr(cfg, "bias_scale", 1.0) or 1.0)
        sums = _replica_stat_sums(rep)
        log_w = None
        if sums is not None:
            log_w = float(
                joint_tempering_log_weight_from_sums(
                    sums,
                    score_scale=score_scale,
                    noise_scale=noise_scale,
                ),
            )
        height = 1.0
        if scales_list is not None and i < len(scales_list):
            height = float(scales_list[i])
        composite = as_composite_bias(getattr(rep, "explore_bias", None))
        if composite is None:
            composite = as_composite_bias(inner)
        mt_kbt = (
            float(composite.evaluate_multithermal_kbt(sums))
            if composite is not None
            else None
        )
        journal.append(
            DepositRecord(
                cv=cv_tuples[i],
                sigma=sigma,
                mc_step=int(mc_step),
                replica_idx=replica_idx,
                walker_idx=int(getattr(rep, "walker_idx", 0) or 0),
                path_eps_quadratic=None if sums is None else float(sums.eps_quadratic),
                path_score_linear=None if sums is None else float(sums.linear),
                path_score_quadratic=None if sums is None else float(sums.quadratic),
                path_noise_dof=None if sums is None else float(sums.noise_dof),
                explore_bias_kbt=float(explore_bias_kbt_values[i]),
                bias_scale=bias_scale,
                score_scale=score_scale,
                noise_scale=noise_scale,
                height_scale_live=height,
                log_path_weight=log_w,
                deposit_weight_branch=deposit_weight_branch,
                kernel_bias_kbt=float(kernel_bias_kbt_values[i]),
                multithermal_bias_kbt=mt_kbt,
                source="raw",
            ),
        )


def _cv_tuple(cv: Any, *, ndim: int) -> tuple[float, ...]:
    if cv is None:
        return tuple(0.0 for _ in range(max(0, ndim)))
    if isinstance(cv, torch.Tensor):
        vals = [float(v) for v in cv.detach().cpu().reshape(-1).tolist()]
    else:
        vals = [float(v) for v in np.asarray(cv, dtype=np.float64).reshape(-1)]
    if ndim > 0:
        vals = vals[:ndim]
    return tuple(vals)


def _sigma_tuple(inner: Any, *, ndim: int) -> tuple[float, ...]:
    fn = getattr(inner, "_deposition_sigma", None)
    if callable(fn):
        sig = fn()
        if isinstance(sig, torch.Tensor):
            return tuple(float(v) for v in sig.detach().cpu().reshape(-1).tolist())
    return tuple(0.0 for _ in range(max(0, ndim)))


def _replica_stat_sums(rep: Any) -> PathStatSums | None:
    path = getattr(rep, "path", None)
    fn = getattr(path, "stat_sums", None)
    if not callable(fn):
        return None
    sums = fn()
    if sums is None:
        return None
    return sums


def _explore_bias_kbt(rep: Any, *, leading_ndim: int | None) -> float:
    from tps_cofolding.enhanced.unwrap import _has_static_funnel_walls

    explore = getattr(rep, "explore_bias", None)
    committed = getattr(rep, "cv_committed", None)
    if explore is None or committed is None:
        return 0.0
    cv = committed
    if (
        isinstance(committed, torch.Tensor)
        and leading_ndim is not None
        and not _has_static_funnel_walls(explore)
    ):
        cv = committed.reshape(-1)[: int(leading_ndim)]
    try:
        total = float(evaluate_bias_kbt(explore, cv, mc_step=0))
    except (TypeError, ValueError, RuntimeError):
        total = 0.0
    for aux in getattr(rep, "auxiliary_biases", ()) or ():
        if hasattr(aux, "evaluate"):
            try:
                v = float(aux.evaluate(committed))
                kbt_aux = float(getattr(aux, "kbt", getattr(explore, "kbt", 1.0)) or 1.0)
                if kbt_aux > 0.0:
                    total += v / kbt_aux
            except (TypeError, ValueError, RuntimeError):
                pass
    return total


def _kernel_only_bias_kbt_batch(
    kept: Sequence[Any],
    *,
    leading_ndim: int | None,
    inner: Any,
) -> list[float]:
    """Evaluate bare OPES kernel bank ``inner`` on leading CVs without walls or auxiliary biases."""
    n = len(kept)
    if inner is None:
        return [0.0] * n
    rows: list[np.ndarray | None] = [None] * n
    valid = [False] * n
    for i, rep in enumerate(kept):
        committed = getattr(rep, "cv_committed", None)
        if committed is None:
            continue
        cv = committed
        if isinstance(committed, torch.Tensor) and leading_ndim is not None:
            cv = committed.reshape(-1)[: int(leading_ndim)]
        arr = (
            cv.detach().cpu().reshape(-1).to(dtype=torch.float64).numpy()
            if isinstance(cv, torch.Tensor)
            else np.asarray(cv, dtype=np.float64).reshape(-1)
        )
        if leading_ndim is not None:
            arr = arr[: int(leading_ndim)]
        rows[i] = arr
        valid[i] = True
    if not any(valid):
        return [0.0] * n
    widths = {row.shape[0] for row, ok in zip(rows, valid, strict=True) if ok}
    if len(widths) != 1:
        out: list[float] = []
        for rep in kept:
            committed = getattr(rep, "cv_committed", None)
            if committed is None:
                out.append(0.0)
                continue
            cv = committed.reshape(-1)[: int(leading_ndim)] if (isinstance(committed, torch.Tensor) and leading_ndim is not None) else committed
            try:
                out.append(float(evaluate_bias_kbt(inner, cv, mc_step=0)))
            except (TypeError, ValueError, RuntimeError):
                out.append(0.0)
        return out
    width = widths.pop()
    cv_arr = np.zeros((n, width), dtype=np.float64)
    for i, row in enumerate(rows):
        if valid[i] and row is not None:
            cv_arr[i] = row
    try:
        values = evaluate_bias_kbt_batch(inner, cv_arr)
    except (TypeError, ValueError, RuntimeError):
        return [0.0] * n
    return [float(values[i]) if valid[i] else 0.0 for i in range(n)]


def _explore_bias_kbt_batch(
    kept: Sequence[Any],
    *,
    leading_ndim: int | None,
    inner: Any,
) -> list[float]:
    """Batched sibling of :func:`_explore_bias_kbt` for one deposit group."""
    from tps_cofolding.enhanced.unwrap import _has_static_funnel_walls

    n = len(kept)
    has_aux = any(bool(getattr(rep, "auxiliary_biases", ())) for rep in kept)
    if has_aux:
        return [_explore_bias_kbt(rep, leading_ndim=leading_ndim) for rep in kept]
    has_walls = any(
        getattr(rep, "explore_bias", None) is not None
        and _has_static_funnel_walls(rep.explore_bias)
        for rep in kept
    )
    eval_target = kept[0].explore_bias if (has_walls and kept) else inner
    rows: list[np.ndarray | None] = [None] * n
    valid = [False] * n
    for i, rep in enumerate(kept):
        committed = getattr(rep, "cv_committed", None)
        if eval_target is None or committed is None:
            continue
        cv = committed
        if isinstance(committed, torch.Tensor) and leading_ndim is not None and not has_walls:
            cv = committed.reshape(-1)[: int(leading_ndim)]
        if isinstance(cv, torch.Tensor):
            arr = cv.detach().cpu().reshape(-1).to(dtype=torch.float64).numpy()
        else:
            arr = np.asarray(cv, dtype=np.float64).reshape(-1)
        rows[i] = arr
        valid[i] = True
    if not any(valid):
        return [0.0] * n
    widths = {row.shape[0] for row, ok in zip(rows, valid, strict=True) if ok}
    if len(widths) != 1:
        return [_explore_bias_kbt(rep, leading_ndim=leading_ndim) for rep in kept]
    width = widths.pop()
    cv_arr = np.zeros((n, width), dtype=np.float64)
    for i, row in enumerate(rows):
        if valid[i]:
            cv_arr[i] = row
    try:
        values = evaluate_bias_kbt_batch(eval_target, cv_arr)
    except (TypeError, ValueError, RuntimeError):
        return [_explore_bias_kbt(rep, leading_ndim=leading_ndim) for rep in kept]
    return [float(values[i]) if valid[i] else 0.0 for i in range(n)]
