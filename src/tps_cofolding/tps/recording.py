"""What a round records: samples of every replica, structure dumps."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
import numpy as np
import torch

from tps_cofolding.cvs.batch import _cv_batch
from tps_cofolding.tps.path import _path_stat_sums
from tps_cofolding.tps.samples import PATH_STAT_FIELDS, Replica0Sample, ReplicaCVSample
from tps_cofolding.cvs.batch import collecting_samples
from tps_cofolding.tps.phase_timing import record_host_read
from tps_cofolding.io.structures import StructureDumpRuntime, snapshot_structures_dir, write_all_walker_snapshot
from tps_cofolding.enhanced.base import CVValue
from tps_cofolding.enhanced.unwrap import as_composite_bias
from tps_cofolding.enhanced.unwrap import evaluate_bias_kbt
from tps_cofolding.enhanced.opes.scaled_explore import _unwrap_opes_bias
from tps_cofolding.enhanced.unwrap import _leading_cv_for_bias
from tps_cofolding.tps.state import (
    RunState,
    ReplicaState,
    _cv_tuple,
    _exchange_terminal,
    _stack_replica_terminals,
)
from tps_cofolding.tps.layout import slot_group_indices


def _explore_bias_kbt_from_cv(
    replica: ReplicaState,
    cv_full: CVValue,
    *,
    mc_step: int,
    leading_ndim: int | None = None,
) -> tuple[tuple[float, ...], float]:
    """Instantaneous bias from a precomputed CV (explore V/kBT + aux restraints).

    Auxiliary harmonic restraints (``bias.method: restraint``) must be included so
    ``log w = explore_bias_kbt (+ path weight)`` recovers the model marginal.
    """
    from tps_cofolding.enhanced.unwrap import _has_static_funnel_walls

    explore = replica.explore_bias
    cv_eval = (
        cv_full
        if (explore is not None and _has_static_funnel_walls(explore))
        else _leading_cv_for_bias(cv_full, leading_ndim=leading_ndim)
    )
    bias_kbt = 0.0
    if explore is not None:
        if hasattr(explore, "evaluate"):
            bias_kbt = evaluate_bias_kbt(explore, cv_eval, mc_step=mc_step)
    for aux in replica.auxiliary_biases:
        if hasattr(aux, "evaluate"):
            v = float(aux.evaluate(cv_full))  # type: ignore[attr-defined]
            kbt_aux = float(getattr(aux, "kbt", getattr(explore, "kbt", 1.0)) or 1.0)
            if kbt_aux <= 0.0:
                raise ValueError(f"auxiliary bias kbt must be positive; got {kbt_aux}")
            bias_kbt += v / kbt_aux
    return _cv_tuple(cv_full), float(bias_kbt)


def _replica0_explore_bias_kbt(
    replica: ReplicaState,
    cv_fn: Callable[[torch.Tensor], CVValue],
    *,
    mc_step: int,
    leading_ndim: int | None = None,
    cv_full: CVValue | None = None,
) -> tuple[tuple[float, ...], float]:
    """Instantaneous bias for reweighting: explore V/kBT plus any auxiliary restraints."""
    if cv_full is None:
        cv_full = cv_fn(_exchange_terminal(replica.path))
    return _explore_bias_kbt_from_cv(
        replica,
        cv_full,
        mc_step=mc_step,
        leading_ndim=leading_ndim,
    )


def _single_walker_path_for_sample(path: Any) -> Any:
    if int(path.trajectory.shape[1]) > 1:
        from tps_cofolding.tps.splicing import batched_suffix_for_replica

        return batched_suffix_for_replica(path, 0)
    return path


def _path_log_weight_for_sample(
    replica: "ReplicaState",
    *,
    score_tempering: bool = False,
) -> float | None:
    """Rescore the path weight at this replica's resolved ``(gamma, c)``."""
    gamma, c = replica.config.tempering_params
    path = _single_walker_path_for_sample(replica.path)
    if score_tempering or path.has_score_tempering_stats:
        return path.joint_tempering_log_weight(
            score_scale=gamma, noise_scale=c,
        )
    if path.has_joint_tempering_stats:
        return path.joint_tempering_log_weight(
            score_scale=gamma, noise_scale=c,
        )
    # Path predates the joint statistics: fall back to the accumulated
    # per-step variance channel, which is what those runs recorded.
    lpw = float(path.log_path_weight)
    if abs(lpw) > 1e-12 or abs(c - 1.0) > 1e-12:
        return lpw
    return None


def _path_stat_fields(replica: "ReplicaState") -> dict[str, float | None]:
    """Persist the path's ``(E, L, Q, D)`` sums onto the sample record.

    The collapsed ``log_path_weight`` only scores the path at the replica that
    generated it. Carrying the four sums instead lets a downstream estimator
    rescore the same sample at every other replica, which is what a multi-state
    estimator needs and what no amount of post-processing can recover once the
    :class:`TPSPath` is discarded.
    """
    sums = _single_walker_path_for_sample(replica.path).stat_sums()
    if sums is None:
        return dict.fromkeys(PATH_STAT_FIELDS)
    return {
        "path_eps_quadratic": sums.eps_quadratic,
        "path_score_linear": sums.linear,
        "path_score_quadratic": sums.quadratic,
        "path_noise_dof": sums.noise_dof,
    }


def _multithermal_is_static(composite: Any, *, mc_step: int) -> bool:
    """True when a composite bias has no multithermal half or its multithermal half is frozen."""
    if composite is None or getattr(composite, "multithermal", None) is None:
        return True
    mt_until = getattr(composite.multithermal, "update_until", None)
    return mt_until is not None and int(mc_step) > int(mt_until)


def _frozen_bias_kbt_if_static(
    replica: ReplicaState,
    *,
    mc_step: int,
    live_bias_kbt: float,
) -> float | None:
    """Return static bias when deposits are frozen (``update_until`` passed)."""
    explore = replica.explore_bias
    if explore is None:
        return None
    opes = _unwrap_opes_bias(explore)
    update_until = getattr(opes, "update_until", None)
    if update_until is None:
        return None
    if int(mc_step) > int(update_until):
        return float(live_bias_kbt)
    return None


def _record_replica_sample(
    replica: ReplicaState,
    cv_fn: Callable[[torch.Tensor], CVValue],
    *,
    replica_idx: int,
    mc_step: int,
    leading_ndim: int | None,
    out: list[ReplicaCVSample],
    score_tempering: bool = False,
    tempering_mode: str | None = None,
    cv_full: CVValue | None = None,
) -> None:
    cv_tuple, bias_kbt = _replica0_explore_bias_kbt(
        replica,
        cv_fn,
        mc_step=mc_step,
        leading_ndim=leading_ndim,
        cv_full=cv_full,
    )
    composite = as_composite_bias(replica.explore_bias)
    kernel_kbt = None
    mt_kbt = 0.0
    if composite is not None:
        kernel_kbt = composite.evaluate_kernel_kbt(
            _leading_cv_for_bias(cv_full if cv_full is not None else cv_tuple, leading_ndim=leading_ndim),
        )
        mt_kbt = composite.evaluate_multithermal_kbt(_path_stat_sums(replica.path))
    frozen = _frozen_bias_kbt_if_static(
        replica, mc_step=mc_step, live_bias_kbt=float(bias_kbt),
    )
    frozen_total = (
        float(frozen) + float(mt_kbt)
        if frozen is not None and _multithermal_is_static(composite, mc_step=mc_step)
        else None
    )
    out.append(
        ReplicaCVSample(
            replica_idx=int(replica_idx),
            mc_step=int(mc_step),
            cv=cv_tuple,
            explore_bias_kbt=float(bias_kbt),
            log_path_weight=_path_log_weight_for_sample(
                replica, score_tempering=score_tempering,
            ),
            replica_score_scale=float(replica.config.score_scale),
            tempering_mode=tempering_mode,
            frozen_bias_kbt=frozen,
            walker_idx=int(replica.walker_idx),
            multithermal_bias_kbt=float(mt_kbt),
            kernel_bias_kbt=kernel_kbt,
            frozen_total_bias_kbt=frozen_total,
            **_path_stat_fields(replica),
        ),
    )


def _record_replica0_sample(
    replica: ReplicaState,
    cv_fn: Callable[[torch.Tensor], CVValue],
    *,
    mc_step: int,
    leading_ndim: int | None,
    out: list[Replica0Sample],
    score_tempering: bool = False,
    tempering_mode: str | None = None,
    clash_count: float | None = None,
    mean_plddt: float | None = None,
    ligand_iptm: float | None = None,
    cv_full: CVValue | None = None,
) -> None:
    cv_tuple, bias_kbt = _replica0_explore_bias_kbt(
        replica,
        cv_fn,
        mc_step=mc_step,
        leading_ndim=leading_ndim,
        cv_full=cv_full,
    )
    composite = as_composite_bias(replica.explore_bias)
    kernel_kbt = None
    mt_kbt = 0.0
    if composite is not None:
        kernel_kbt = composite.evaluate_kernel_kbt(
            _leading_cv_for_bias(cv_tuple, leading_ndim=leading_ndim),
        )
        mt_kbt = composite.evaluate_multithermal_kbt(_path_stat_sums(replica.path))
    frozen = _frozen_bias_kbt_if_static(
        replica, mc_step=mc_step, live_bias_kbt=float(bias_kbt),
    )
    frozen_total = (
        float(frozen) + float(mt_kbt)
        if frozen is not None and _multithermal_is_static(composite, mc_step=mc_step)
        else None
    )
    out.append(
        Replica0Sample(
            mc_step=int(mc_step),
            cv=cv_tuple,
            explore_bias_kbt=float(bias_kbt),
            log_path_weight=_path_log_weight_for_sample(
                replica, score_tempering=score_tempering,
            ),
            replica_score_scale=float(replica.config.score_scale),
            tempering_mode=tempering_mode,
            frozen_bias_kbt=frozen,
            clash_count=clash_count,
            mean_plddt=mean_plddt,
            ligand_iptm=ligand_iptm,
            walker_idx=int(replica.walker_idx),
            multithermal_bias_kbt=float(mt_kbt),
            kernel_bias_kbt=kernel_kbt,
            frozen_total_bias_kbt=frozen_total,
            **_path_stat_fields(replica),
        ),
    )


def _prefetch_collect_payload(
    state: RunState,
    cv_fn: Callable[[torch.Tensor], CVValue],
    *,
    mc_step: int,
    collect_replica0_interval: int,
):
    """Start CV + host-terminal copies on a side stream when collect is due.

    Deposit (CPU OPES) can run while this handle is in flight. Callers that
    skip collect this round get ``(None, None)``.
    """
    from tps_cofolding.tps.stream_pool import StreamPool, stream_prefetch_enabled

    if collect_replica0_interval <= 0 or mc_step % collect_replica0_interval != 0:
        return None, None
    if not state.replicas or not stream_prefetch_enabled():
        return None, None
    terminals = _stack_replica_terminals(state.replicas)
    pool = StreamPool()

    def _payload() -> tuple[torch.Tensor, torch.Tensor]:
        # Set inside the payload: it may run on the stream pool's worker.
        with collecting_samples():
            cvs = _cv_batch(cv_fn, terminals)
        host = terminals.detach().cpu()
        return cvs, host

    return pool, pool.prefetch(_payload)


def _maybe_collect_replica0(
    state: RunState,
    cv_fn: Callable[[torch.Tensor], CVValue],
    *,
    mc_step: int,
    collect_replica0_interval: int,
    leading_ndim: int | None,
    score_tempering: bool = False,
    tempering_mode: str | None = None,
    record_terminal_clash_count: bool = True,
    sparse_confidence_collector: Any | None = None,
    cvs_batch: torch.Tensor | None = None,
    terminals_host: torch.Tensor | None = None,
) -> None:
    if collect_replica0_interval <= 0 or mc_step % collect_replica0_interval != 0:
        return
    groups = slot_group_indices(state.replicas)
    # Every walker on the base replica samples the base distribution, so all of them belong
    # in the replica-0 stream. Confidence rescoring stays on one walker: the
    # collector counts its own calls, so scoring all of them would silently
    # multiply the model evaluations per round.
    base_slots = [slot for slot, g in enumerate(groups) if g == 0]
    n_slots = len(state.replicas)
    terminals_dev: torch.Tensor | None = None
    if n_slots > 0 and (cvs_batch is None or terminals_host is None or record_terminal_clash_count):
        terminals_dev = _stack_replica_terminals(state.replicas)
        if cvs_batch is None:
            with collecting_samples():
                cvs_batch = _cv_batch(cv_fn, terminals_dev)
        if terminals_host is None:
            record_host_read("collect.terminals", 1)
            terminals_host = terminals_dev.detach().cpu()
    elif terminals_host is not None:
        record_host_read("collect.terminals", 1)
    clash_by_base: dict[int, float] | None = None
    if record_terminal_clash_count and base_slots:
        from tps_cofolding.cvs.contacts import clash_count_batch

        base_idx_t = torch.tensor(
            base_slots,
            device=(terminals_dev.device if terminals_dev is not None else terminals_host.device),  # type: ignore[union-attr]
            dtype=torch.long,
        )
        base_coords = (
            terminals_dev.index_select(0, base_idx_t)
            if terminals_dev is not None
            else terminals_host.index_select(0, base_idx_t)  # type: ignore[union-attr]
        )
        batch_clashes = clash_count_batch(base_coords)
        clash_by_base = dict(zip(base_slots, batch_clashes, strict=True))
    for slot in base_slots:
        replica = state.replicas[slot]
        if terminals_host is not None:
            terminal = terminals_host[slot]
        else:
            terminal = replica.path.terminal.detach().cpu()
        # The row can view the all-replica host batch. Keep only this terminal's
        # storage, rather than retaining every replica for each history entry.
        state.replica0_terminals.append(terminal.clone())
        clash_val: float | None = None
        mean_plddt: float | None = None
        ligand_iptm: float | None = None
        if record_terminal_clash_count:
            if clash_by_base is not None and slot in clash_by_base:
                clash_val = clash_by_base[slot]
            else:
                from tps_cofolding.tps.single_walker import _terminal_clash_count

                clash_val = float(_terminal_clash_count(terminal))
        if sparse_confidence_collector is not None and slot == base_slots[0]:
            sparse_diag = sparse_confidence_collector.maybe_score(terminal)
            if sparse_diag is not None:
                mean_plddt = sparse_diag.get("mean_plddt")
                ligand_iptm = sparse_diag.get("ligand_iptm")
                if clash_val is None and "clash_count" in sparse_diag:
                    clash_val = float(sparse_diag["clash_count"])
        _record_replica0_sample(
            replica,
            cv_fn,
            mc_step=mc_step,
            leading_ndim=leading_ndim,
            out=state.replica0_samples,
            score_tempering=score_tempering,
            tempering_mode=tempering_mode,
            clash_count=clash_val,
            mean_plddt=mean_plddt,
            ligand_iptm=ligand_iptm,
            cv_full=None if cvs_batch is None else cvs_batch[slot],
        )
    if len(state.replicas) > 1:
        for r_idx, replica in enumerate(state.replicas):
            _record_replica_sample(
                replica,
                cv_fn,
                replica_idx=int(groups[r_idx]),
                mc_step=mc_step,
                leading_ndim=leading_ndim,
                out=state.all_replica_samples,
                score_tempering=score_tempering,
                tempering_mode=tempering_mode,
                cv_full=None if cvs_batch is None else cvs_batch[r_idx],
            )


def _maybe_dump_all_walker_structures(
    state: RunState,
    *,
    mc_step: int,
    structure_dump: StructureDumpRuntime | None,
    score_tempering: bool = False,
) -> None:
    """Write every flat-slot terminal when ``mc_step`` hits the dump cadence.

    This is independent of ``collect_replica0_interval`` (base-replica samples
    only) and of checkpoint generation cadence. Coordinates of hot-replica
    walkers are kept; ``_maybe_collect_replica0`` still discards them.
    """
    if structure_dump is None:
        return
    settings = structure_dump.settings
    interval = int(settings.interval_rounds)
    if interval < 1 or int(mc_step) % interval != 0:
        return
    if str(settings.scope) != "all_walkers":
        raise ValueError(
            f"unsupported structure_dump.scope {settings.scope!r}; "
            "expected 'all_walkers'",
        )
    groups = slot_group_indices(state.replicas)
    if not state.replicas:
        return
    record_host_read("structure_dump.terminals", 1)
    coords = _stack_replica_terminals(state.replicas).detach().cpu().numpy()
    n_walkers = coords.shape[0]
    replica_idx = np.asarray(groups, dtype=np.int32)
    walker_idx = np.asarray(
        [int(rep.walker_idx) for rep in state.replicas], dtype=np.int32,
    )
    step = np.full(n_walkers, int(mc_step), dtype=np.int32)
    score_scale = np.asarray(
        [float(rep.config.score_scale) for rep in state.replicas], dtype=np.float64,
    )
    noise_scale = np.asarray(
        [float(rep.config.noise_scale) for rep in state.replicas], dtype=np.float64,
    )
    beta_scale = np.asarray(
        [
            float("nan") if rep.config.beta_scale is None else float(rep.config.beta_scale)
            for rep in state.replicas
        ],
        dtype=np.float64,
    )
    log_w: list[float] = []
    for replica in state.replicas:
        weight = _path_log_weight_for_sample(
            replica, score_tempering=score_tempering,
        )
        log_w.append(float("nan") if weight is None else float(weight))
    write_all_walker_snapshot(
        snapshot_structures_dir(structure_dump.checkpoint_root, mc_step),
        coords=coords,
        replica_idx=replica_idx,
        walker_idx=walker_idx,
        mc_step=step,
        score_scale=score_scale,
        log_path_weight=np.asarray(log_w, dtype=np.float64),
        formats=settings.formats,
        topology=structure_dump.topology,
        n_struct=structure_dump.n_struct,
        noise_scale=noise_scale,
        beta_scale=beta_scale,
        mmcif_walkers=settings.mmcif_walkers,
    )
