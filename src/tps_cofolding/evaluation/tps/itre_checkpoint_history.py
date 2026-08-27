"""Group-aware bias history for ITRE, built from generation checkpoints.

ITRE (:mod:`tps_cofolding.evaluation.tps.itre`) needs a causally ordered
sequence of archived biases, one per Explore-sharing group, to build its
cross-epoch evaluator. The dedicated archive in
:mod:`tps_cofolding.evaluation.tps.bias_epochs` is the intended source, but a
run that never set ``fes.bias_epoch_stride`` has nothing there. The ordinary
generation checkpoints under ``checkpoints/step_*`` already carry the full
bias graph at every surviving checkpoint (pruned by ``keep_last``), and that
is enough to build a coarse epoch grid without touching the live run at all.

This is a strictly coarser time grid than a dedicated bias-epoch archive
would give (checkpoint stride, not deposit-tracking stride), which weakens
the quasi-equilibrium-per-epoch assumption ITRE relies on -- see the module
docstring of :mod:`tps_cofolding.evaluation.tps.itre`. Treat results built
from this module as a first-pass, coarse-epoch estimate, not a substitute
for archiving epochs going forward.
"""

from __future__ import annotations

import gc
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from tps_cofolding.evaluation.tps.bias_epochs import BiasEpoch, assign_sample_epochs
from tps_cofolding.evaluation.tps.oneopes_checkpoint import (
    CheckpointError,
    load_bias_graph_from_checkpoint_payload,
)
from tps_cofolding.evaluation.tps.oneopes_fes import ReplicaCVSample
from tps_cofolding.physics.bias import EnhancedSamplingBias
from tps_cofolding.physics.bias.checkpoint import (
    group_of_replica_from_bias_graph,
    restore_bias_graph_checkpoint,
)

__all__ = [
    "GenerationBiasHistory",
    "GenerationCheckpointRef",
    "assign_sample_epochs_from_history",
    "build_generation_bias_history",
    "discover_generation_checkpoints",
    "peek_rung_groups",
]


@dataclass(frozen=True)
class GenerationCheckpointRef:
    """One surviving generation's completed round and rank-0 state shard."""

    mc_step: int
    state_path: Path


def discover_generation_checkpoints(root: Path | str) -> list[GenerationCheckpointRef]:
    """Surviving generation checkpoints under ``root/checkpoints``, oldest first.

    Only directories with both a readable ``manifest.json`` (for the true
    ``completed_round``) and a rank-0 state shard are returned; anything mid
    write or already pruned is silently skipped, matching how
    :meth:`~tps_cofolding.evaluation.tps.oneopes_checkpoint.CheckpointManager.prune_old_generations`
    already tolerates partial directories.
    """
    checkpoint_root = Path(root) / "checkpoints"
    if not checkpoint_root.is_dir():
        return []
    refs: list[GenerationCheckpointRef] = []
    for child in sorted(checkpoint_root.iterdir()):
        if not child.is_dir():
            continue
        manifest_path = child / "manifest.json"
        state_path = child / "rank_000" / "state.pt"
        if not manifest_path.is_file() or not state_path.is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        mc_step = manifest.get("completed_round")
        if mc_step is None:
            continue
        refs.append(GenerationCheckpointRef(mc_step=int(mc_step), state_path=state_path))
    refs.sort(key=lambda ref: ref.mc_step)
    return refs


def peek_rung_groups(root: Path | str) -> dict[int, int]:
    """Read Explore-sharing groups from the oldest surviving checkpoint.

    Loads one ``state.pt`` only long enough to deserialize the bias graph
    (no bias objects are restored). Empty when no generation checkpoint
    survives.
    """
    refs = discover_generation_checkpoints(root)
    if not refs:
        return {}
    payload = torch.load(refs[0].state_path, map_location="cpu", weights_only=True)
    bias_graph, _completed_round, rung_of_slot = load_bias_graph_from_checkpoint_payload(
        payload,
    )
    del payload
    return _rung_group_of_replica(group_of_replica_from_bias_graph(bias_graph), rung_of_slot)


def _rung_group_of_replica(
    slot_to_bias_group: dict[int, int],
    rung_of_slot: Sequence[int],
) -> dict[int, int]:
    """Compose slot->bias-group with slot->rung into rung->bias-group.

    ``group_of_replica_from_bias_graph`` and ``rung_of_slot`` are both
    indexed by *slot* (see :func:`~tps_cofolding.evaluation.tps.oneopes_checkpoint.load_bias_graph_from_checkpoint_payload`),
    but :class:`~tps_cofolding.evaluation.tps.oneopes_fes.ReplicaCVSample.replica_idx`
    is indexed by *rung*: under ``replicas.mode: mw`` several slots (walkers)
    share one rung, so this must reduce, not just relabel.
    """
    rung_group: dict[int, int] = {}
    for slot, rung in enumerate(rung_of_slot):
        bias_group = slot_to_bias_group[slot]
        if rung in rung_group and rung_group[rung] != bias_group:
            raise CheckpointError(
                f"rung {rung} spans two different bias-sharing groups "
                f"({rung_group[rung]} and {bias_group}) across its own walkers; "
                "the checkpoint's group_idx and bias-graph topology disagree",
            )
        rung_group[rung] = bias_group
    return rung_group


@dataclass(frozen=True)
class GenerationBiasHistory:
    """Causally ordered, group-keyed bias history built from checkpoints.

    Attributes
    ----------
    epoch_mc_steps :
        MC step recorded at each epoch, same order as ``bias_by_group``.
    bias_by_group :
        ``bias_by_group[epoch][group]`` is that group's live explore-bias
        object at that epoch -- any wrapper
        :func:`~tps_cofolding.physics.bias.reweighting.evaluate_bias_kbt_batch`
        understands.
    group_of_replica :
        Group id per *rung* (matching
        :attr:`~tps_cofolding.evaluation.tps.oneopes_fes.ReplicaCVSample.replica_idx`),
        read from the object graph
        (:func:`~tps_cofolding.physics.bias.checkpoint.group_of_replica_from_bias_graph`)
        and the checkpoint's own rung labels, and required to be identical at
        every surviving checkpoint.
    """

    epoch_mc_steps: tuple[int, ...]
    bias_by_group: tuple[dict[int, EnhancedSamplingBias], ...]
    group_of_replica: dict[int, int]

    @property
    def n_epochs(self) -> int:
        return len(self.epoch_mc_steps)

    def as_bias_epochs(self) -> list[BiasEpoch]:
        """Adapt to the ``Sequence[BiasEpoch]`` shape ``assign_sample_epochs`` takes.

        ``path`` is a placeholder: this history's biases are already live
        objects, never (re)loaded from a kernel-only snapshot file.
        """
        return [
            BiasEpoch(index=i, mc_step=step, path=Path("."))
            for i, step in enumerate(self.epoch_mc_steps)
        ]


def build_generation_bias_history(
    root: Path | str,
    *,
    device: str = "cpu",
    keep_groups: Sequence[int] | None = None,
) -> GenerationBiasHistory:
    """Build :class:`GenerationBiasHistory` from ``root``'s surviving checkpoints.

    Returns an empty history (``n_epochs == 0``) when no generation
    checkpoints survive, rather than failing: the caller should treat that as
    "nothing to correct" and fall back to the ordinary single-epoch estimator.

    ``keep_groups`` restores only those Explore-sharing groups (rung-indexed
    group ids from ``group_of_replica``). Per-group MW ladders have one kernel
    bank per rung; loading every bank at every surviving checkpoint is the
    dominant memory cost of a coarse retroactive history and is unnecessary
    when the caller only needs r0 / group-0 (ITRE + ``opes_r0``).

    Raises
    ------
    tps_cofolding.evaluation.tps.oneopes_checkpoint.CheckpointError
        If the Explore-sharing topology (which replica shares a bias with
        which) differs between two surviving checkpoints: that would mean
        the ladder was reconfigured mid-run, which this coarse retroactive
        history has no way to reconcile.
    """
    refs = discover_generation_checkpoints(root)
    if not refs:
        return GenerationBiasHistory(epoch_mc_steps=(), bias_by_group=(), group_of_replica={})

    epoch_mc_steps: list[int] = []
    bias_by_group: list[dict[int, EnhancedSamplingBias]] = []
    group_of_replica: dict[int, int] | None = None
    wanted = None if keep_groups is None else {int(g) for g in keep_groups}
    for ref in refs:
        payload = torch.load(ref.state_path, map_location="cpu", weights_only=True)
        bias_graph, completed_round, rung_of_slot = load_bias_graph_from_checkpoint_payload(
            payload,
        )
        del payload
        slot_groups = group_of_replica_from_bias_graph(bias_graph)
        groups = _rung_group_of_replica(slot_groups, rung_of_slot)
        if group_of_replica is None:
            group_of_replica = groups
        elif groups != group_of_replica:
            raise CheckpointError(
                f"Explore-sharing topology changed at step {completed_round}: "
                f"{groups} != {group_of_replica}",
            )
        built = restore_bias_graph_checkpoint(bias_graph, device=device)
        by_group: dict[int, EnhancedSamplingBias] = {}
        for slot, group in slot_groups.items():
            if group in by_group:
                continue
            if wanted is not None and group not in wanted:
                continue
            node_id = bias_graph.replica_slots[slot].get("explore")
            if node_id is None:
                continue
            by_group[group] = built[node_id]
        del built
        epoch_mc_steps.append(completed_round)
        bias_by_group.append(by_group)
        gc.collect()

    return GenerationBiasHistory(
        epoch_mc_steps=tuple(epoch_mc_steps),
        bias_by_group=tuple(bias_by_group),
        group_of_replica=group_of_replica or {},
    )


def assign_sample_epochs_from_history(
    rows: Sequence[ReplicaCVSample],
    history: GenerationBiasHistory,
) -> np.ndarray:
    """Label each sample with the checkpoint epoch active at its ``mc_step``."""
    return assign_sample_epochs(rows, history.as_bias_epochs())
