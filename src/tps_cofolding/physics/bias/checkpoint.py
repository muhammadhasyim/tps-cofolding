"""Bias graph checkpoint adapters for OneOPES continuation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from tps_cofolding.evaluation.tps.replica_exchange import (
    ReplicaState,
    ScaledExploreBias,
)
from tps_cofolding.physics.bias import EnhancedSamplingBias
from tps_cofolding.physics.bias.composite_kernel_expanded import (
    CompositeOpesBias,
)
from tps_cofolding.physics.bias.opes_expanded_gpu import TorchOPESExpanded
from tps_cofolding.physics.bias.opes_expanded_score_pt import TorchOPESExpandedScorePT
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.bias.slice_cv_bias import SliceCVBias
from tps_cofolding.physics.bias.umbrella import HarmonicUmbrellaBias

__all__ = [
    "BiasGraphCheckpoint",
    "BiasNodeRecord",
    "build_bias_graph_checkpoint",
    "group_of_replica_from_bias_graph",
    "restore_bias_graph_checkpoint",
    "CheckpointError",
]


class CheckpointError(RuntimeError):
    """Raised when checkpoint data is incompatible with the live runtime."""


@dataclass
class BiasNodeRecord:
    node_id: str
    node_type: str
    state: dict[str, Any] | None = None
    inner_id: str | None = None
    replica_kbt: float | None = None
    bias_scale: float | None = None
    cv_index: int | None = None


@dataclass
class BiasGraphCheckpoint:
    nodes: dict[str, BiasNodeRecord] = field(default_factory=dict)
    replica_slots: list[dict[str, str | None]] = field(default_factory=list)


def _node_id(obj: object) -> str:
    return f"obj_{id(obj)}"


def _serialize_bias(bias: EnhancedSamplingBias, registry: dict[int, str]) -> str:
    oid = id(bias)
    if oid in registry:
        return registry[oid]
    node_id = _node_id(bias)
    registry[oid] = node_id
    return node_id


def _register_torch_opes(
    bias: TorchOPESBias,
    *,
    nodes: dict[str, BiasNodeRecord],
    registry: dict[int, str],
) -> str:
    node_id = _serialize_bias(bias, registry)
    if node_id not in nodes:
        nodes[node_id] = BiasNodeRecord(
            node_id=node_id,
            node_type="TorchOPESBias",
            state=bias.state_dict(),
        )
    return node_id


def _register_node(
    bias: EnhancedSamplingBias,
    *,
    nodes: dict[str, BiasNodeRecord],
    registry: dict[int, str],
) -> str:
    if isinstance(bias, TorchOPESBias):
        return _register_torch_opes(bias, nodes=nodes, registry=registry)
    if isinstance(bias, CompositeOpesBias):
        kernel_id = _register_torch_opes(bias.kernel, nodes=nodes, registry=registry)
        mt_id = None
        if bias.multithermal is not None:
            mt_id = _register_node(bias.multithermal, nodes=nodes, registry=registry)
        node_id = _serialize_bias(bias, registry)
        if node_id not in nodes:
            nodes[node_id] = BiasNodeRecord(
                node_id=node_id,
                node_type="CompositeOpesBias",
                inner_id=kernel_id,
                state={
                    "cv_names": list(bias.cv_names),
                    "score_scale": float(bias.score_scale),
                    "noise_scale": float(bias.noise_scale),
                    "multithermal_id": mt_id,
                },
            )
        return node_id
    if isinstance(bias, TorchOPESExpanded):
        node_id = _serialize_bias(bias, registry)
        if node_id not in nodes:
            nodes[node_id] = BiasNodeRecord(
                node_id=node_id,
                node_type="TorchOPESExpanded",
                state=bias.state_dict(),
            )
        return node_id
    if isinstance(bias, TorchOPESExpandedScorePT):
        node_id = _serialize_bias(bias, registry)
        if node_id not in nodes:
            nodes[node_id] = BiasNodeRecord(
                node_id=node_id,
                node_type="TorchOPESExpandedScorePT",
                state=bias.state_dict(),
            )
        return node_id
    if isinstance(bias, ScaledExploreBias):
        inner_id = _register_node(bias.inner, nodes=nodes, registry=registry)
        node_id = _serialize_bias(bias, registry)
        nodes[node_id] = BiasNodeRecord(
            node_id=node_id,
            node_type="ScaledExploreBias",
            inner_id=inner_id,
            bias_scale=float(bias.bias_scale),
        )
        return node_id
    if isinstance(bias, SliceCVBias):
        inner_id = _register_node(bias.inner, nodes=nodes, registry=registry)
        node_id = _serialize_bias(bias, registry)
        nodes[node_id] = BiasNodeRecord(
            node_id=node_id,
            node_type="SliceCVBias",
            inner_id=inner_id,
            cv_index=int(bias.cv_index),
        )
        return node_id
    if isinstance(bias, HarmonicUmbrellaBias):
        node_id = _serialize_bias(bias, registry)
        if node_id not in nodes:
            nodes[node_id] = BiasNodeRecord(
                node_id=node_id,
                node_type="HarmonicUmbrellaBias",
                state={
                    "center": float(bias.center),
                    "kappa": float(bias.kappa),
                    "kbt": float(bias.kbt),
                    "samples": list(bias.samples),
                },
            )
        return node_id

    from tps_cofolding.physics.bias.walls import CompositeBias

    if isinstance(bias, CompositeBias):
        main_id = _register_node(bias.main, nodes=nodes, registry=registry)
        node_id = _serialize_bias(bias, registry)
        if node_id not in nodes:
            nodes[node_id] = BiasNodeRecord(
                node_id=node_id,
                node_type="CompositeBias",
                inner_id=main_id,
                state={
                    "walls": [
                        {
                            "cv_index": int(w.cv_index),
                            "at": float(w.at),
                            "kappa": float(w.kappa),
                            "kind": str(w.kind),
                            "kbt": float(w.kbt),
                        }
                        for w in bias.walls
                    ],
                    "cv_names": list(bias.cv_names),
                    "main_ndim": int(bias.main_ndim),
                },
            )
        return node_id

    from tps_cofolding.physics.bias.plumed_composite import PlumedCompositeBias

    if isinstance(bias, PlumedCompositeBias):
        node_id = _serialize_bias(bias, registry)
        if node_id not in nodes:
            nodes[node_id] = BiasNodeRecord(
                node_id=node_id,
                node_type="PlumedCompositeBias",
                state={
                    "replica_index": bias.replica_index,
                    "work_dir": str(bias.work_dir),
                    "mc_step": int(getattr(bias, "_mc_step", 0)),
                    "replay_log": list(getattr(bias, "_replay_log", [])),
                },
            )
        return node_id

    raise CheckpointError(f"unsupported mutable bias type for checkpoint: {type(bias)!r}")


def build_bias_graph_checkpoint(replicas: list[ReplicaState]) -> BiasGraphCheckpoint:
    """Serialize bias object graph with shared-inner deduplication."""
    nodes: dict[str, BiasNodeRecord] = {}
    registry: dict[int, str] = {}
    slots: list[dict[str, str | None]] = []

    for rep in replicas:
        slot: dict[str, str | None] = {
            "explore": None,
            "multithermal": None,
            "aux": [],
        }
        if rep.explore_bias is not None:
            slot["explore"] = _register_node(rep.explore_bias, nodes=nodes, registry=registry)
        aux_ids: list[str] = []
        for aux in rep.auxiliary_biases:
            aux_ids.append(_register_node(aux, nodes=nodes, registry=registry))
        slot["aux"] = aux_ids
        slots.append(slot)

    return BiasGraphCheckpoint(nodes=nodes, replica_slots=slots)


def restore_bias_graph_checkpoint(
    checkpoint: BiasGraphCheckpoint,
    *,
    device: str = "cpu",
) -> dict[str, EnhancedSamplingBias]:
    """Rebuild bias objects preserving shared-inner aliasing."""
    built: dict[str, EnhancedSamplingBias] = {}
    nodes = checkpoint.nodes

    # Build leaves first.
    for node_id, record in nodes.items():
        if record.node_type in {"TorchOPESBias", "TorchOPESExpanded", "TorchOPESExpandedScorePT"}:
            if record.state is None:
                raise CheckpointError(f"node {node_id} missing state payload")
            if record.node_type == "TorchOPESBias":
                built[node_id] = TorchOPESBias.from_state_dict(record.state, device=device)
            elif record.node_type == "TorchOPESExpanded":
                built[node_id] = TorchOPESExpanded.from_state_dict(record.state, device=device)
            else:
                built[node_id] = TorchOPESExpandedScorePT.from_state_dict(
                    record.state, device=device,
                )
        elif record.node_type == "HarmonicUmbrellaBias":
            if record.state is None:
                raise CheckpointError(f"node {node_id} missing state payload")
            umb = HarmonicUmbrellaBias(
                center=float(record.state["center"]),
                kappa=float(record.state["kappa"]),
                kbt=float(record.state["kbt"]),
            )
            umb._samples = list(record.state.get("samples") or [])
            built[node_id] = umb

    # Wrappers second.
    for node_id, record in nodes.items():
        if node_id in built:
            continue
        if record.node_type == "ScaledExploreBias":
            if record.inner_id is None or record.inner_id not in built:
                raise CheckpointError(f"ScaledExploreBias {node_id} missing inner")
            built[node_id] = ScaledExploreBias(
                built[record.inner_id],
                bias_scale=float(record.bias_scale or 1.0),
            )
        elif record.node_type == "KbtRescaledBias":
            raise CheckpointError(
                "thermal KbtRescaledBias checkpoints are unsupported; "
                "rebuild without multithermal bias wrappers",
            )
        elif record.node_type == "SliceCVBias":
            if record.inner_id is None or record.inner_id not in built:
                raise CheckpointError(f"SliceCVBias {node_id} missing inner")
            built[node_id] = SliceCVBias(
                built[record.inner_id],
                cv_index=int(record.cv_index or 0),
            )
        elif record.node_type in {"CompositeOpesBias", "CompositeOneOPESBias"}:
            if record.inner_id is None or record.inner_id not in built:
                raise CheckpointError(
                    f"CompositeOpesBias {node_id} missing kernel",
                )
            if record.state is None:
                raise CheckpointError(
                    f"CompositeOpesBias {node_id} missing state payload",
                )
            kernel = built[record.inner_id]
            if not isinstance(kernel, TorchOPESBias):
                raise CheckpointError(
                    f"CompositeOpesBias {node_id} kernel type mismatch",
                )
            mt_id = record.state.get("multithermal_id")
            multithermal = None
            if mt_id is not None:
                if mt_id not in built:
                    raise CheckpointError(
                        f"CompositeOpesBias {node_id} missing multithermal",
                    )
                multithermal = built[mt_id]
                if not isinstance(multithermal, TorchOPESExpanded):
                    raise CheckpointError(
                        f"CompositeOpesBias {node_id} multithermal type mismatch",
                    )
            built[node_id] = CompositeOpesBias(
                kernel=kernel,
                multithermal=multithermal,
                cv_names=tuple(record.state.get("cv_names") or ()),
                score_scale=float(record.state.get("score_scale", 1.0)),
                noise_scale=float(record.state.get("noise_scale", 1.0)),
            )
        elif record.node_type == "CompositeBias":
            from tps_cofolding.physics.bias.walls import CompositeBias, OneSidedWallBias

            if record.inner_id is None or record.inner_id not in built:
                raise CheckpointError(f"CompositeBias {node_id} missing main")
            if record.state is None:
                raise CheckpointError(f"CompositeBias {node_id} missing state payload")
            walls = [
                OneSidedWallBias(
                    cv_index=int(w["cv_index"]),
                    at=float(w["at"]),
                    kappa=float(w["kappa"]),
                    kind=str(w["kind"]),
                    kbt=float(w["kbt"]),
                )
                for w in record.state["walls"]
            ]
            built[node_id] = CompositeBias(
                main=built[record.inner_id],
                walls=walls,
                cv_names=tuple(record.state["cv_names"]),
                main_ndim=int(record.state["main_ndim"]),
            )
        elif record.node_type == "PlumedCompositeBias":
            raise CheckpointError(
                "PlumedCompositeBias must be rebuilt via native PLUMED restart path",
            )
        else:
            raise CheckpointError(f"unknown node type {record.node_type!r}")

    # Validate alias topology: one inner id must map to one object.
    inner_to_obj: dict[str, int] = {}
    for node_id, record in nodes.items():
        if record.inner_id is None:
            continue
        obj = built.get(node_id)
        inner = built.get(record.inner_id)
        if obj is None or inner is None:
            continue
        if isinstance(obj, (ScaledExploreBias, SliceCVBias)):
            if obj.inner is not inner:
                raise CheckpointError(f"alias mismatch rebuilding node {node_id}")
        from tps_cofolding.physics.bias.walls import CompositeBias

        if isinstance(obj, CompositeBias):
            if obj.main is not inner:
                raise CheckpointError(f"alias mismatch rebuilding node {node_id}")

    return built


def group_of_replica_from_bias_graph(checkpoint: BiasGraphCheckpoint) -> dict[int, int]:
    """Infer Explore-sharing groups directly from the serialized object graph.

    Two rungs are the same group -- the unit
    :func:`~tps_cofolding.evaluation.tps.itre.solve_itre_offsets` must solve
    one shared ``c(t)`` for -- iff their checkpoint's explore-bias node
    resolves to the identical *leaf* node, i.e. they literally deposit into
    the same live kernel bank at save time (:func:`build_bias_graph_checkpoint`
    deduplicates leaves by ``id(obj)``). Wrapper nodes such as
    ``ScaledExploreBias`` are per-replica even when they share an inner
    kernel bank (each rung's own scale is a distinct object), so the wrapper
    id alone is not the group key: this follows ``inner_id`` down to the leaf
    before grouping.

    Reading the topology straight off what was serialized is correct
    regardless of ``replicas.bias_sharing`` config, and needs no knowledge of
    it. A rung with no explore bias at all gets its own singleton (negative)
    group id, since there is nothing to share.
    """

    def _leaf(node_id: str) -> str:
        seen: set[str] = set()
        current = node_id
        while current not in seen:
            seen.add(current)
            record = checkpoint.nodes.get(current)
            if record is None or record.inner_id is None:
                return current
            current = record.inner_id
        raise CheckpointError(f"cyclic bias node chain starting at {node_id!r}")

    groups: dict[int, int] = {}
    node_to_group: dict[str, int] = {}
    next_singleton = -1
    for replica_idx, slot in enumerate(checkpoint.replica_slots):
        node_id = slot.get("explore")
        if node_id is None:
            groups[replica_idx] = next_singleton
            next_singleton -= 1
            continue
        leaf_id = _leaf(node_id)
        if leaf_id not in node_to_group:
            node_to_group[leaf_id] = len(node_to_group)
        groups[replica_idx] = node_to_group[leaf_id]
    return groups


def attach_bias_graph_to_replicas(
    replicas: list[ReplicaState],
    checkpoint: BiasGraphCheckpoint,
    built: dict[str, EnhancedSamplingBias],
) -> None:
    """Attach rebuilt bias handles to replica slots."""
    if len(replicas) != len(checkpoint.replica_slots):
        raise CheckpointError("replica count mismatch during bias restore")

    for rep, slot in zip(replicas, checkpoint.replica_slots, strict=True):
        explore_id = slot.get("explore")
        rep.explore_bias = built.get(explore_id) if explore_id else None
        # Ignore legacy "multithermal" slot if present in older checkpoints.
        aux_ids = slot.get("aux") or []
        rep.auxiliary_biases = tuple(built[aid] for aid in aux_ids if aid in built)
