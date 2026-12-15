"""Run state to and from the stored payload."""

from __future__ import annotations

from typing import Any, Sequence
import torch

from tps_cofolding.io.journal import (
    expanded_records_from_payload,
    expanded_records_to_payload,
    multithermal_records_from_payload,
    multithermal_records_to_payload,
    records_from_payload,
    records_to_payload,
)
from tps_cofolding.tps.path import TPSPath
from tps_cofolding.tps.samples import PATH_STAT_FIELDS, Replica0Sample, ReplicaCVSample
from tps_cofolding.campaign.replicas import ReplicaConfig
from tps_cofolding.tps.state import RunProgress, RunState, ReplicaState
from tps_cofolding.io.checkpoint.bias_graph import BiasGraphCheckpoint, BiasNodeRecord, build_bias_graph_checkpoint
from tps_cofolding.io.checkpoint.rng_state import RNGSnapshot
from tps_cofolding.io.checkpoint.compatibility import CheckpointError

__all__ = [
    "pack_run_state_payload",
    "unpack_run_state_payload",
]


SCHEMA_VERSION = 2


def _cpu_tensor(value: torch.Tensor | None) -> torch.Tensor | None:
    if value is None:
        return None
    return value.detach().cpu().clone()


def _terminal_payload_tensor(value: torch.Tensor, *, borrow_compact_cpu: bool) -> torch.Tensor:
    # Only the blocking save hook may borrow live history. Views into the full
    # replica batch must still be compacted: torch.save writes backing storage.
    if (borrow_compact_cpu and value.device.type == "cpu"
        and value.layout == torch.strided and value.is_contiguous()
        and value.storage_offset() == 0
        and value.untyped_storage().nbytes() == value.numel() * value.element_size()):
        return value.detach()
    return _cpu_tensor(value)


def _cv_to_payload(cv: Any) -> list[float] | None:
    if cv is None:
        return None
    if isinstance(cv, torch.Tensor):
        return [float(v) for v in cv.detach().reshape(-1).tolist()]
    if isinstance(cv, (list, tuple)):
        return [float(v) for v in cv]
    return [float(cv)]


def _cv_from_payload(payload: list[float] | None) -> torch.Tensor | None:
    if payload is None:
        return None
    return torch.tensor(payload, dtype=torch.float64)


def _serialize_bias_graph(checkpoint: BiasGraphCheckpoint) -> dict[str, Any]:
    return {
        "nodes": {
            node_id: {
                "node_id": record.node_id,
                "node_type": record.node_type,
                "state": record.state,
                "inner_id": record.inner_id,
                "replica_kbt": record.replica_kbt,
                "bias_scale": record.bias_scale,
                "cv_index": record.cv_index,
            }
            for node_id, record in checkpoint.nodes.items()
        },
        "replica_slots": checkpoint.replica_slots,
    }


def _deserialize_bias_graph(data: dict[str, Any]) -> BiasGraphCheckpoint:
    nodes = {
        node_id: BiasNodeRecord(**record)
        for node_id, record in data.get("nodes", {}).items()
    }
    return BiasGraphCheckpoint(
        nodes=nodes,
        replica_slots=list(data.get("replica_slots", [])),
    )


def _serialize_replica_config(config: ReplicaConfig) -> dict[str, Any]:
    return {
        "kbt": float(config.kbt),
        "bias_scale": float(config.bias_scale),
        "score_scale": float(config.score_scale),
        "noise_scale": float(config.noise_scale),
        "beta_scale": config.beta_scale,
        "temperature_scale": config.temperature_scale,
        "tempering_mode": config.tempering_mode,
        "multithermal_temp_max": config.multithermal_temp_max,
        "n_walkers": int(config.n_walkers),
    }


def _deserialize_replica_config(data: dict[str, Any]) -> ReplicaConfig:
    temp_max = data.get("multithermal_temp_max")
    tau = data.get("temperature_scale")
    beta = data.get("beta_scale")
    return ReplicaConfig(
        kbt=float(data["kbt"]),
        multithermal_temp_max=float(temp_max) if temp_max is not None else None,
        bias_scale=float(data.get("bias_scale", 1.0)),
        score_scale=float(data.get("score_scale", 1.0)),
        noise_scale=float(data.get("noise_scale", 1.0)),
        beta_scale=float(beta) if beta is not None else None,
        temperature_scale=float(tau) if tau is not None else None,
        tempering_mode=data.get("tempering_mode"),
        n_walkers=int(data.get("n_walkers", 1)),
    )


def _serialize_progress(progress: RunProgress) -> dict[str, Any]:
    return {
        "n_shoot": int(progress.n_shoot),
        "n_shoot_accepted": int(progress.n_shoot_accepted),
        "n_exchange": int(progress.n_exchange),
        "n_exchange_accepted": int(progress.n_exchange_accepted),
        "per_replica": list(progress.per_replica),
        "n_local_rounds": int(progress.n_local_rounds),
        "n_exchange_rounds": int(progress.n_exchange_rounds),
    }


def _deserialize_progress(data: dict[str, Any]) -> RunProgress:
    return RunProgress(
        n_shoot=int(data.get("n_shoot", 0)),
        n_shoot_accepted=int(data.get("n_shoot_accepted", 0)),
        n_exchange=int(data.get("n_exchange", 0)),
        n_exchange_accepted=int(data.get("n_exchange_accepted", 0)),
        per_replica=list(data.get("per_replica", [])),
        n_local_rounds=int(data.get("n_local_rounds", 0)),
        n_exchange_rounds=int(data.get("n_exchange_rounds", 0)),
    )


def _path_payload_from_replica_path(path: TPSPath) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "trajectory": _cpu_tensor(path.trajectory),
        "sigmas": _cpu_tensor(path.sigmas),
    }
    for key in (
        "step_logw",
        "step_score_linear",
        "step_score_quadratic",
        "step_eps_quadratic",
        "step_noise_dof",
        "step_tilt_logw",
        "step_eps",
        "step_noise_var",
        "step_rot",
        "step_trans",
        "step_quat",
        "step_tilt_dir",
        "step_tilt_shift",
        "step_noise_scale",
        "step_shell_quadratic",
        "step_virial",
    ):
        val = getattr(path, key)
        if val is not None:
            payload[key] = _cpu_tensor(val)
    if path.step_aug_identity:
        payload["step_aug_identity"] = True
    return payload


def _path_from_payload(rep_data: dict[str, Any]) -> TPSPath:
    traj = rep_data["trajectory"]
    sigmas = rep_data["sigmas"]
    if not isinstance(traj, torch.Tensor):
        traj = torch.as_tensor(traj)
    if not isinstance(sigmas, torch.Tensor):
        sigmas = torch.as_tensor(sigmas)

    def _optional_tensor(key: str) -> torch.Tensor | None:
        raw = rep_data.get(key)
        if raw is None:
            return None
        if isinstance(raw, torch.Tensor):
            return raw
        return torch.as_tensor(raw, dtype=torch.float64)

    return TPSPath(
        trajectory=traj,
        sigmas=sigmas,
        step_eps=_optional_tensor("step_eps"),
        step_noise_var=_optional_tensor("step_noise_var"),
        step_rot=_optional_tensor("step_rot"),
        step_trans=_optional_tensor("step_trans"),
        step_quat=_optional_tensor("step_quat"),
        step_aug_identity=bool(rep_data.get("step_aug_identity", False)),
        step_logw=_optional_tensor("step_logw"),
        step_score_linear=_optional_tensor("step_score_linear"),
        step_score_quadratic=_optional_tensor("step_score_quadratic"),
        step_eps_quadratic=_optional_tensor("step_eps_quadratic"),
        step_noise_dof=_optional_tensor("step_noise_dof"),
        step_tilt_logw=_optional_tensor("step_tilt_logw"),
        step_tilt_dir=_optional_tensor("step_tilt_dir"),
        step_tilt_shift=_optional_tensor("step_tilt_shift"),
        step_noise_scale=_optional_tensor("step_noise_scale"),
        step_shell_quadratic=_optional_tensor("step_shell_quadratic"),
        step_virial=_optional_tensor("step_virial"),
    )


def pack_run_state_payload(
    run_state: RunState,
    *,
    rng_snapshot: RNGSnapshot | None = None,
    bias_graph: BiasGraphCheckpoint | None = None,
    evaluator_caches: Sequence[dict[str, Any]] | None = None,
    borrow_compact_cpu_terminals: bool = False,
) -> dict[str, Any]:
    """Pack state into CPU tensors and primitives, cloning tensors by default.

    ``borrow_compact_cpu_terminals`` is reserved for blocking serialization:
    borrowed tensors must not be mutated until serialization finishes.
    """
    if bias_graph is None:
        bias_graph = build_bias_graph_checkpoint(run_state.replicas)

    replicas_payload: list[dict[str, Any]] = []
    for replica in run_state.replicas:
        path_payload: dict[str, Any] = {
            **_path_payload_from_replica_path(replica.path),
            "cv_committed": _cv_to_payload(replica.cv_committed),
        }
        entry: dict[str, Any] = {
            "config": _serialize_replica_config(replica.config),
            **path_payload,
        }
        if replica.group_idx is not None:
            entry["group_idx"] = int(replica.group_idx)
            entry["walker_idx"] = int(replica.walker_idx)
        replicas_payload.append(entry)

    def _sample_fields(sample: Any) -> dict[str, Any]:
        payload = {
            "mc_step": int(sample.mc_step),
            "cv": list(sample.cv),
            "explore_bias_kbt": float(sample.explore_bias_kbt),
        }
        if int(getattr(sample, "walker_idx", 0)):
            payload["walker_idx"] = int(sample.walker_idx)
        lpw = getattr(sample, "log_path_weight", None)
        if lpw is not None:
            payload["log_path_weight"] = float(lpw)
        rss = getattr(sample, "replica_score_scale", None)
        if rss is not None:
            payload["replica_score_scale"] = float(rss)
        tm = getattr(sample, "tempering_mode", None)
        if tm is not None:
            payload["tempering_mode"] = str(tm)
        cc = getattr(sample, "clash_count", None)
        if cc is not None:
            payload["clash_count"] = float(cc)
        mp = getattr(sample, "mean_plddt", None)
        if mp is not None:
            payload["mean_plddt"] = float(mp)
        li = getattr(sample, "ligand_iptm", None)
        if li is not None:
            payload["ligand_iptm"] = float(li)
        for name in PATH_STAT_FIELDS:
            stat = getattr(sample, name, None)
            if stat is not None:
                payload[name] = float(stat)
        for name in (
            "multithermal_bias_kbt",
            "kernel_bias_kbt",
            "frozen_total_bias_kbt",
            "frozen_bias_kbt",
        ):
            val = getattr(sample, name, None)
            if val is not None:
                payload[name] = float(val)
        return payload

    samples_payload = [_sample_fields(sample) for sample in run_state.replica0_samples]
    all_samples_payload = [
        {
            "replica_idx": int(sample.replica_idx),
            **_sample_fields(sample),
        }
        for sample in run_state.all_replica_samples
    ]

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "completed_round": int(run_state.completed_round),
        "exchange_round": int(run_state.exchange_round),
        "replicas": replicas_payload,
        "replica0_terminals": [
            _terminal_payload_tensor(t, borrow_compact_cpu=borrow_compact_cpu_terminals)
            for t in run_state.replica0_terminals
        ],
        "replica0_samples": samples_payload,
        "all_replica_samples": all_samples_payload,
        "progress": _serialize_progress(run_state.progress),
        "bias_graph": _serialize_bias_graph(bias_graph),
    }
    if run_state.event_stats is not None:
        payload["event_stats"] = list(run_state.event_stats)
    controller = getattr(run_state, "pcn_rho_controller", None)
    if controller is not None and hasattr(controller, "state_dict"):
        payload["pcn_rho_controller"] = controller.state_dict()
    if rng_snapshot is not None:
        payload["rng"] = rng_snapshot.to_dict()
    if evaluator_caches:
        payload["evaluator_caches"] = list(evaluator_caches)
    if getattr(run_state, "deposit_weight_mode", "vanilla") != "vanilla":
        payload["deposit_weight_mode"] = str(run_state.deposit_weight_mode)
    if getattr(run_state, "replica_ladder", None):
        payload["replica_ladder"] = list(run_state.replica_ladder)
    if getattr(run_state, "mbar_live_payload", None):
        payload["mbar_live_payload"] = dict(run_state.mbar_live_payload)
    payload["mbar_live_ess_min"] = float(getattr(run_state, "mbar_live_ess_min", 0.01))
    payload["mbar_live_overlap_min"] = float(getattr(run_state, "mbar_live_overlap_min", 0.0))
    if getattr(run_state, "move_schedule", "composed") != "composed":
        payload["move_schedule"] = str(run_state.move_schedule)
    if getattr(run_state, "exchange_prob", 0.5) != 0.5:
        payload["exchange_prob"] = float(run_state.exchange_prob)
    if getattr(run_state, "deposit_timing", "inline") != "inline":
        payload["deposit_timing"] = str(run_state.deposit_timing)
    journal = getattr(run_state, "deposit_journal", None) or []
    if journal:
        payload["deposit_journal"] = records_to_payload(journal)
    expanded_journal = getattr(run_state, "expanded_journal", None) or []
    if expanded_journal:
        payload["expanded_journal"] = expanded_records_to_payload(expanded_journal)
    multithermal_journal = getattr(run_state, "multithermal_journal", None) or []
    if multithermal_journal:
        payload["multithermal_journal"] = multithermal_records_to_payload(multithermal_journal)
    return payload


def load_bias_graph_from_checkpoint_payload(
    payload: dict[str, Any],
) -> tuple[BiasGraphCheckpoint, int, tuple[int, ...]]:
    """Extract the bias graph, completed round, and slot->replica map.

    Lighter than :func:`unpack_run_state_payload` when only the bias history
    is wanted -- e.g. evaluating the biases of old generation checkpoints -- since it skips reconstructing every replica's
    path and sample history, which is most of the payload's size.

    Returns
    -------
    tuple
        ``(bias_graph, completed_round, replica_of_slot)``.
        ``bias_graph.replica_slots`` and ``replica_of_slot`` are both indexed by
        *slot* (flattened per-walker position), not by ladder replica: under
        ``replicas.mode: mw`` several slots share one replica, and
        ``replica_of_slot[slot]`` is that slot's replica
        (``ReplicaCVSample.replica_idx``'s indexing), falling back to the
        slot index itself when the payload recorded no ``group_idx`` --
        mirroring :func:`~tps_cofolding.tps.layout.slot_group_indices`.
    """
    schema = int(payload.get("schema_version", 0))
    if schema != SCHEMA_VERSION:
        raise CheckpointError(f"unsupported state.pt schema_version={schema}")
    bias_graph = _deserialize_bias_graph(payload["bias_graph"])
    replica_of_slot = tuple(
        int(rep_data.get("group_idx", slot))
        for slot, rep_data in enumerate(payload.get("replicas", []))
    )
    return bias_graph, int(payload.get("completed_round", 0)), replica_of_slot


def unpack_run_state_payload(payload: dict[str, Any]) -> tuple[RunState, BiasGraphCheckpoint]:
    """Restore :class:`RunState` and bias graph from a checkpoint payload."""
    schema = int(payload.get("schema_version", 0))
    if schema != SCHEMA_VERSION:
        raise CheckpointError(f"unsupported state.pt schema_version={schema}")

    replicas: list[ReplicaState] = []
    for rep_data in payload.get("replicas", []):
        group_idx = rep_data.get("group_idx")
        replicas.append(
            ReplicaState(
                config=_deserialize_replica_config(rep_data["config"]),
                path=_path_from_payload(rep_data),
                cv_committed=_cv_from_payload(rep_data.get("cv_committed")),
                group_idx=int(group_idx) if group_idx is not None else None,
                walker_idx=int(rep_data.get("walker_idx", 0)),
            ),
        )

    def _optional_float(item: dict[str, Any], key: str) -> float | None:
        val = item.get(key)
        return float(val) if val is not None else None

    samples = [
        Replica0Sample(
            mc_step=int(item["mc_step"]),
            cv=tuple(float(v) for v in item["cv"]),
            explore_bias_kbt=float(item["explore_bias_kbt"]),
            log_path_weight=_optional_float(item, "log_path_weight"),
            replica_score_scale=_optional_float(item, "replica_score_scale"),
            tempering_mode=item.get("tempering_mode"),
            clash_count=_optional_float(item, "clash_count"),
            mean_plddt=_optional_float(item, "mean_plddt"),
            ligand_iptm=_optional_float(item, "ligand_iptm"),
            walker_idx=int(item.get("walker_idx", 0)),
            multithermal_bias_kbt=_optional_float(item, "multithermal_bias_kbt"),
            kernel_bias_kbt=_optional_float(item, "kernel_bias_kbt"),
            frozen_total_bias_kbt=_optional_float(item, "frozen_total_bias_kbt"),
            frozen_bias_kbt=_optional_float(item, "frozen_bias_kbt"),
            **{name: _optional_float(item, name) for name in PATH_STAT_FIELDS},
        )
        for item in payload.get("replica0_samples", [])
    ]

    all_samples = [
        ReplicaCVSample(
            replica_idx=int(item["replica_idx"]),
            mc_step=int(item["mc_step"]),
            cv=tuple(float(v) for v in item["cv"]),
            explore_bias_kbt=float(item["explore_bias_kbt"]),
            log_path_weight=_optional_float(item, "log_path_weight"),
            replica_score_scale=_optional_float(item, "replica_score_scale"),
            tempering_mode=item.get("tempering_mode"),
            clash_count=_optional_float(item, "clash_count"),
            mean_plddt=_optional_float(item, "mean_plddt"),
            ligand_iptm=_optional_float(item, "ligand_iptm"),
            walker_idx=int(item.get("walker_idx", 0)),
            multithermal_bias_kbt=_optional_float(item, "multithermal_bias_kbt"),
            kernel_bias_kbt=_optional_float(item, "kernel_bias_kbt"),
            frozen_total_bias_kbt=_optional_float(item, "frozen_total_bias_kbt"),
            frozen_bias_kbt=_optional_float(item, "frozen_bias_kbt"),
            **{name: _optional_float(item, name) for name in PATH_STAT_FIELDS},
        )
        for item in payload.get("all_replica_samples", [])
    ]

    terminals_raw = payload.get("replica0_terminals", [])
    terminals = [
        t if isinstance(t, torch.Tensor) else torch.as_tensor(t)
        for t in terminals_raw
    ]

    run_state = RunState(
        replicas=replicas,
        completed_round=int(payload["completed_round"]),
        exchange_round=int(payload["exchange_round"]),
        replica0_terminals=terminals,
        replica0_samples=samples,
        all_replica_samples=all_samples,
        progress=_deserialize_progress(payload.get("progress", {})),
        event_stats=payload.get("event_stats"),
        deposit_weight_mode=str(payload.get("deposit_weight_mode", "vanilla")),
        replica_ladder=payload.get("replica_ladder"),
        mbar_live_payload=payload.get("mbar_live_payload"),
        mbar_live_ess_min=float(payload.get("mbar_live_ess_min", 0.01)),
        mbar_live_overlap_min=float(payload.get("mbar_live_overlap_min", 0.0)),
        move_schedule=str(payload.get("move_schedule", "composed")),
        exchange_prob=float(payload.get("exchange_prob", 0.5)),
        deposit_timing=str(payload.get("deposit_timing", "inline")),
        deposit_journal=records_from_payload(payload.get("deposit_journal") or []),
        expanded_journal=expanded_records_from_payload(payload.get("expanded_journal") or []),
        multithermal_journal=multithermal_records_from_payload(
            payload.get("multithermal_journal") or [],
        ),
    )
    raw_ctrl = payload.get("pcn_rho_controller")
    if raw_ctrl:
        from tps_cofolding.tps.shooting import PCNRhoController

        controller = PCNRhoController()
        controller.load_state_dict(raw_ctrl)
        run_state.pcn_rho_controller = controller
    bias_graph = _deserialize_bias_graph(payload.get("bias_graph", {}))
    return run_state, bias_graph
