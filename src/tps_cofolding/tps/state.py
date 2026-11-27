"""Run state, progress, result, round settings and round hooks."""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable
import torch

from tps_cofolding.tps.path import TPSPath
from tps_cofolding.io.journal import DepositRecord, ExpandedObservationRecord, MultithermalObservationRecord
from tps_cofolding.tps.samples import Replica0Sample, ReplicaCVSample
from tps_cofolding.campaign.replicas import ReplicaConfig
from tps_cofolding.enhanced.base import CVValue, EnhancedSamplingBias

__all__ = [
    "RunProgress",
    "RunResult",
    "RunState",
    "RoundHooks",
    "RoundSettings",
    "ReplicaState",
]


@dataclass
class ReplicaState:
    """One walker's TPS path and thermodynamic target.

    Under ``replicas.mode: mw`` several of these share a replica: they carry the
    same ``config`` and the same ``explore_bias`` object, and ``group_idx``
    records which replica that is. Every other mode gives each replica one walker, so
    a slot and a replica coincide and ``group_idx`` is just the list position.
    """

    config: ReplicaConfig
    path: TPSPath
    cv_committed: CVValue | None = None
    explore_bias: EnhancedSamplingBias | None = None
    auxiliary_biases: tuple[EnhancedSamplingBias, ...] = field(default_factory=tuple)
    #: Ladder replica this walker belongs to. ``None`` means "my own replica", which
    #: is what every single-walker-per-replica mode wants.
    group_idx: int | None = None
    #: Position within the replica, for sample provenance only. Walkers in a group
    #: are exchangeable, so nothing about the dynamics may depend on this.
    walker_idx: int = 0


@dataclass
class RunProgress:
    """Move counters of a run (shooting moves and exchanges)."""

    n_shoot: int
    n_shoot_accepted: int
    n_exchange: int
    n_exchange_accepted: int
    per_replica: list[dict[str, int]]
    #: Rounds in which the local-move stage (shoot or reshuffle) actually ran.
    n_local_rounds: int = 0
    #: Rounds in which the exchange sweep actually
    #: ran (incremented once per round even if both fired, e.g. under
    #: ``move_schedule="composed"``).
    n_exchange_rounds: int = 0


OneOPESProgress = RunProgress  # old name, kept for the tests


@dataclass
class RunState:
    """Checkpointable replica-exchange runner state between MC rounds."""

    replicas: list[ReplicaState]
    completed_round: int
    exchange_round: int
    replica0_terminals: list[torch.Tensor]
    replica0_samples: list[Replica0Sample]
    all_replica_samples: list[ReplicaCVSample]
    progress: RunProgress
    event_stats: list[dict[str, Any]] | None = None
    deposit_weight_mode: str = "vanilla"
    replica_ladder: list[dict[str, Any]] | None = None
    mbar_live_payload: dict[str, Any] | None = None
    mbar_live_ess_min: float = 0.01
    mbar_live_overlap_min: float = 0.0
    move_schedule: str = "composed"
    exchange_prob: float = 0.5
    deposit_timing: str = "inline"
    #: Observational sidecar. Recording must not change live kernel heights.
    deposit_journal: list[DepositRecord] = field(default_factory=list)
    #: Parallel sidecar for ``opes_expanded_score_pt``: one row per path
    #: observation, ``v(S)`` evaluated before that tick's DeltaF update.
    expanded_journal: list[ExpandedObservationRecord] = field(default_factory=list)
    #: Sidecar for paper-faithful composite multithermal observations.
    multithermal_journal: list[MultithermalObservationRecord] = field(default_factory=list)
    #: Adaptive correlation of the shooting move. Persisted with bias state, not the fingerprint.
    pcn_rho_controller: Any | None = None


OneOPESRunState = RunState  # old name, kept for the tests


@dataclass(frozen=True)
class RoundSettings:
    """Settings of a round that stay fixed through a run, handed to the round loop as one object.

    The collaborators of a round (kernel, CV function, random-number generator, run state and hooks) stay
    arguments. ``n_walkers_per_replica`` above one batches that many walkers inside each replica.
    """

    #: Rounds between exchange sweeps under ``move_schedule="composed"``; 0 never exchanges.
    exchange_interval: int = 0
    #: One explore bias for every replica (``shared_explore``); per-replica stacks live on the replica states.
    explore_bias: EnhancedSamplingBias | None = None
    shared_explore: bool = False
    evaluate_fn: Callable[[EnhancedSamplingBias, CVValue], float] | None = None
    reshuffle_prob: float = 0.0
    pcn_prob: float = 0.0
    pcn_config: Any | None = None
    collect_replica0_interval: int = 1
    leading_ndim: int | None = None
    aux_cv_names: tuple[str, ...] = ()
    n_walkers_per_replica: int = 1
    shoot_min_frac: float = 0.0
    shoot_index_config: Any | None = None
    score_tempering: bool = False
    tempering_mode: str | None = None
    record_terminal_clash_count: bool = True
    sparse_confidence_collector: Any | None = None
    terminal_reshoot_dgamma: float | None = None
    move_schedule: str = "composed"
    exchange_prob: float = 0.5
    deposit_timing: str = "inline"
    structure_dump: Any | None = None

@runtime_checkable
class RoundHooks(Protocol):
    """Optional callbacks invoked around each replica-exchange MC round."""

    def before_round(self, mc_step: int, is_final: bool) -> None: ...

    def after_round(self, state: RunState, rng: random.Random) -> None: ...


@dataclass(frozen=True)
class RunResult:
    """What a run of replica exchange returns."""

    replicas: tuple[ReplicaState, ...]
    replica0_terminals: list[torch.Tensor]
    stats: list[dict[str, Any]]
    explore_bias: EnhancedSamplingBias | None
    replica0_samples: tuple[Replica0Sample, ...] = ()
    all_replica_samples: tuple[ReplicaCVSample, ...] = ()
    progress: RunProgress | None = None
    #: Copied off the run state so end-of-run landscape writers, which only ever see
    #: the result, can build the same composite and multithermal leaves the
    #: per-checkpoint writers build from the live state.
    deposit_journal: list[DepositRecord] = field(default_factory=list)
    multithermal_journal: list[MultithermalObservationRecord] = field(
        default_factory=list,
    )


OneOPESResult = RunResult  # old name, kept for the tests


def _replica_bias_stack(
    replica: ReplicaState,
    *,
    shared_explore_bias: EnhancedSamplingBias | None = None,
) -> tuple[EnhancedSamplingBias, ...]:
    """Ordered per-replica bias stack (explore + auxiliary)."""
    stack: list[EnhancedSamplingBias] = []
    if shared_explore_bias is not None:
        stack.append(shared_explore_bias)
    elif replica.explore_bias is not None:
        stack.append(replica.explore_bias)
    stack.extend(replica.auxiliary_biases)
    return tuple(stack)


def _exchange_terminal(path: TPSPath) -> torch.Tensor:
    """Representative terminal frame for replica-exchange energy evaluation."""
    term = path.terminal
    if term.shape[0] > 1:
        return term[0:1]
    return term


def _exchange_terminal_n3(path: TPSPath) -> torch.Tensor:
    """``(N, 3)`` terminal used when stacking a walker batch for ``_cv_batch``."""
    term = _exchange_terminal(path)
    if term.dim() == 3 and int(term.shape[0]) == 1:
        return term[0]
    if term.dim() == 2:
        return term
    raise ValueError(
        f"expected terminal (N, 3) or (1, N, 3); got {tuple(term.shape)}",
    )


def _cv_tuple(cv: CVValue) -> tuple[float, ...]:
    if isinstance(cv, torch.Tensor):
        return tuple(float(v) for v in cv.detach().reshape(-1).tolist())
    if isinstance(cv, (list, tuple)):
        return tuple(float(v) for v in cv)
    return (float(cv),)


def _replica_path_device(replicas: Sequence[ReplicaState]) -> torch.device:
    if not replicas:
        return torch.device("cpu")
    return replicas[0].path.trajectory.device


def _empty_run_progress(n_replicas: int) -> RunProgress:
    return RunProgress(
        n_shoot=0,
        n_shoot_accepted=0,
        n_exchange=0,
        n_exchange_accepted=0,
        per_replica=[{"n_shoot": 0, "n_shoot_accepted": 0} for _ in range(n_replicas)],
    )


def _stack_replica_terminals(replicas: Sequence[ReplicaState]) -> torch.Tensor:
    """Stack every replica terminal as ``(R, N, 3)`` without a host sync."""
    if not replicas:
        raise ValueError("replicas must be non-empty")
    return torch.stack(
        [_exchange_terminal_n3(rep.path) for rep in replicas],
        dim=0,
    )


def _result_from_state(
    state: RunState,
    *,
    explore_bias: EnhancedSamplingBias | None,
    shared_explore: bool,
) -> RunResult:
    explore_list = tuple(r.explore_bias for r in state.replicas)
    return RunResult(
        replicas=tuple(state.replicas),
        replica0_terminals=list(state.replica0_terminals),
        stats=list(state.event_stats or []),
        explore_bias=explore_bias if shared_explore else explore_list[0],
        replica0_samples=tuple(state.replica0_samples),
        all_replica_samples=tuple(state.all_replica_samples),
        progress=state.progress,
        deposit_journal=list(state.deposit_journal),
        multithermal_journal=list(state.multithermal_journal),
    )
