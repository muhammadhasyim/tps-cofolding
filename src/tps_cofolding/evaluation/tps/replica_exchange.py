"""OneOPES-style TPS replica exchange (per-replica local bias stacks)."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import torch

from tps_cofolding.evaluation.tps.kernel import TPSForwardKernel, TPSPath
from tps_cofolding.evaluation.tps.loop import run_tps_walkers, tps_step
from tps_cofolding.evaluation.tps.oneopes_fes import Replica0Sample
from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig
from tps_cofolding.physics.bias import CVValue, EnhancedSamplingBias
from tps_cofolding.physics.bias.reweighting import evaluate_bias_kbt

__all__ = [
    "OneOPESProgress",
    "OneOPESResult",
    "OneOPESRunState",
    "KbtRescaledBias",
    "RoundHooks",
    "ScaledExploreBias",
    "Replica0Sample",
    "ReplicaConfig",
    "ReplicaState",
    "advance_oneopes_round",
    "attempt_replica_swap",
    "combined_bias_energy",
    "init_oneopes_state",
    "replica_total_bias",
    "run_oneopes",
    "run_oneopes_batched",
]


def _rescale_acceptance_factor(
    factor: torch.Tensor,
    *,
    bias_kbt: float,
    replica_kbt: float,
) -> torch.Tensor:
    """Rescale ``exp(-dV/kT_replica)`` from a factor evaluated at ``bias_kbt``."""
    if bias_kbt == replica_kbt:
        return factor
    ratio = bias_kbt / replica_kbt
    return factor ** ratio


def _replica_pair_can_exchange(left: ReplicaState, right: ReplicaState) -> bool:
    """Hamiltonian replica exchange (Eq. 3) requires matched replica kBT."""
    return math.isclose(float(left.config.kbt), float(right.config.kbt))


@dataclass
class KbtRescaledBias:
    """Wrap a shared explore bias so shooting uses each replica's ``kBT``."""

    inner: EnhancedSamplingBias
    replica_kbt: float

    def _inner_kbt(self) -> float:
        return float(getattr(self.inner, "kbt", self.replica_kbt))

    def compute_acceptance_factor(
        self,
        cv_old: CVValue,
        cv_new: CVValue,
    ) -> torch.Tensor:
        factor = self.inner.compute_acceptance_factor(cv_old, cv_new)
        if not isinstance(factor, torch.Tensor):
            factor = torch.tensor(float(factor), dtype=torch.float64)
        return _rescale_acceptance_factor(
            factor,
            bias_kbt=self._inner_kbt(),
            replica_kbt=float(self.replica_kbt),
        )

    def compute_acceptance_factor_batch(
        self,
        cv_old: torch.Tensor,
        cv_new: torch.Tensor,
    ) -> torch.Tensor:
        batch_fn = getattr(self.inner, "compute_acceptance_factor_batch", None)
        if batch_fn is None:
            raise RuntimeError("KbtRescaledBias batch acceptance requires torch OPES inner bias")
        factor = batch_fn(cv_old, cv_new)
        return _rescale_acceptance_factor(
            factor,
            bias_kbt=self._inner_kbt(),
            replica_kbt=float(self.replica_kbt),
        )

    def update(self, cv_committed: CVValue, mc_step: int) -> None:
        self.inner.update(cv_committed, mc_step)

    @property
    def n_kernels(self) -> int:
        return int(getattr(self.inner, "n_kernels", 0))

    @property
    def kbt(self) -> float:
        return float(self.replica_kbt)


@dataclass
class ScaledExploreBias:
    """Wrap a shared explore bias with per-replica scale (CV-space tempering)."""

    inner: EnhancedSamplingBias
    bias_scale: float = 1.0

    def evaluate(self, cv: CVValue) -> float:
        val = self.inner.evaluate(cv)  # type: ignore[attr-defined]
        if isinstance(val, torch.Tensor):
            return float((float(self.bias_scale) * val).reshape(()).item())
        return float(self.bias_scale) * float(val)

    def compute_acceptance_factor(
        self,
        cv_old: CVValue,
        cv_new: CVValue,
    ) -> torch.Tensor:
        factor = self.inner.compute_acceptance_factor(cv_old, cv_new)
        if not isinstance(factor, torch.Tensor):
            factor = torch.tensor(float(factor), dtype=torch.float64)
        return factor ** float(self.bias_scale)

    def compute_acceptance_factor_batch(
        self,
        cv_old: torch.Tensor,
        cv_new: torch.Tensor,
    ) -> torch.Tensor:
        batch_fn = getattr(self.inner, "compute_acceptance_factor_batch", None)
        if batch_fn is None:
            raise RuntimeError(
                "ScaledExploreBias batch acceptance requires torch OPES inner bias",
            )
        factor = batch_fn(cv_old, cv_new)
        return factor ** float(self.bias_scale)

    def update(self, cv_committed: CVValue, mc_step: int) -> None:
        self.inner.update(cv_committed, mc_step)

    @property
    def n_kernels(self) -> int:
        return int(getattr(self.inner, "n_kernels", 0))

    @property
    def kbt(self) -> float:
        return float(getattr(self.inner, "kbt", 1.0))


@dataclass
class ReplicaState:
    """One replica's TPS path and thermodynamic target."""

    config: ReplicaConfig
    path: TPSPath
    cv_committed: CVValue | None = None
    explore_bias: EnhancedSamplingBias | None = None
    multithermal_bias: EnhancedSamplingBias | None = None
    auxiliary_biases: tuple[EnhancedSamplingBias, ...] = field(default_factory=tuple)


@dataclass
class OneOPESProgress:
    """Aggregated OneOPES move counters (shoot + exchange)."""

    n_shoot: int
    n_shoot_accepted: int
    n_exchange: int
    n_exchange_accepted: int
    per_replica: list[dict[str, int]]


@dataclass
class OneOPESRunState:
    """Checkpointable OneOPES runner state between MC rounds."""

    replicas: list[ReplicaState]
    completed_round: int
    exchange_round: int
    replica0_terminals: list[torch.Tensor]
    replica0_samples: list[Replica0Sample]
    progress: OneOPESProgress
    event_stats: list[dict[str, Any]] | None = None


@runtime_checkable
class RoundHooks(Protocol):
    """Optional callbacks invoked around each OneOPES MC round."""

    def before_round(self, mc_step: int, is_final: bool) -> None: ...

    def after_round(self, state: OneOPESRunState, rng: random.Random) -> None: ...


@dataclass(frozen=True)
class OneOPESResult:
    """Collected OneOPES replica-exchange outputs."""

    replicas: tuple[ReplicaState, ...]
    replica0_terminals: list[torch.Tensor]
    stats: list[dict[str, Any]]
    explore_bias: EnhancedSamplingBias | None
    replica0_samples: tuple[Replica0Sample, ...] = ()
    progress: OneOPESProgress | None = None


def _side_effect_free_evaluate(
    bias: EnhancedSamplingBias,
    cv: CVValue,
) -> float:
    """Evaluate bias at ``cv`` without depositing kernels or advancing PACE."""
    if hasattr(bias, "evaluate"):
        return float(bias.evaluate(cv))  # type: ignore[attr-defined]
    raise TypeError(f"bias {type(bias)!r} has no side-effect-free evaluate()")


def _is_multithermal_bias(bias: EnhancedSamplingBias) -> bool:
    from tps_cofolding.physics.bias.opes_expanded_gpu import TorchOPESExpanded
    from tps_cofolding.physics.bias.plumed_composite import PlumedCompositeBias

    if isinstance(bias, (TorchOPESExpanded, PlumedCompositeBias)):
        return getattr(bias, "_has_multithermal", False) or isinstance(
            bias, TorchOPESExpanded,
        )
    return False


def _is_composite_bias(bias: EnhancedSamplingBias) -> bool:
    from tps_cofolding.physics.bias.plumed_composite import PlumedCompositeBias

    return isinstance(bias, PlumedCompositeBias)


def _aux_values_from_cv(
    cv: CVValue,
    replica: ReplicaState,
    *,
    leading_ndim: int,
    aux_cv_names: tuple[str, ...],
) -> dict[str, float] | None:
    if not aux_cv_names or not replica.auxiliary_biases:
        return None
    if isinstance(cv, torch.Tensor):
        flat = cv.detach().reshape(-1).tolist()
    elif isinstance(cv, (list, tuple)):
        flat = [float(v) for v in cv]
    else:
        return None
    out: dict[str, float] = {}
    for idx, name in enumerate(aux_cv_names):
        col = leading_ndim + idx
        if col < len(flat):
            out[str(name)] = float(flat[col])
    return out or None


def _bias_energy(
    bias: EnhancedSamplingBias | None,
    cv: CVValue | None,
    *,
    energy: float | None = None,
    aux_values: dict[str, float] | None = None,
    evaluate_fn: Callable[[EnhancedSamplingBias, CVValue], float] | None = None,
) -> float:
    if bias is None or cv is None:
        return 0.0
    if _is_composite_bias(bias):
        return float(
            bias.evaluate(cv, energy=energy, aux_values=aux_values),  # type: ignore[attr-defined]
        )
    if _is_multithermal_bias(bias):
        if energy is None:
            raise ValueError("multithermal bias requires physical energy for evaluation")
        if hasattr(bias, "evaluate"):
            return float(bias.evaluate(energy))  # type: ignore[attr-defined]
    if evaluate_fn is not None:
        return float(evaluate_fn(bias, cv))
    return _side_effect_free_evaluate(bias, cv)


def _physical_energy(
    energy_fn: Callable[[torch.Tensor], CVValue] | None,
    x: torch.Tensor,
) -> float:
    if energy_fn is None:
        return 0.0
    energy_cv = energy_fn(x)
    if isinstance(energy_cv, torch.Tensor):
        return float(energy_cv.reshape(-1)[0].item())
    return float(energy_cv)


def _replica_bias_stack(
    replica: ReplicaState,
    *,
    shared_explore_bias: EnhancedSamplingBias | None = None,
) -> tuple[EnhancedSamplingBias, ...]:
    """Ordered per-replica bias stack (explore + auxiliary + multithermal)."""
    stack: list[EnhancedSamplingBias] = []
    if shared_explore_bias is not None:
        stack.append(shared_explore_bias)
    elif replica.explore_bias is not None:
        stack.append(replica.explore_bias)
    stack.extend(replica.auxiliary_biases)
    if replica.multithermal_bias is not None:
        stack.append(replica.multithermal_bias)
    return tuple(stack)


def _exchange_terminal(path: TPSPath) -> torch.Tensor:
    """Representative terminal frame for replica-exchange energy evaluation."""
    term = path.terminal
    if term.shape[0] > 1:
        return term[0:1]
    return term


def _cv_tuple(cv: CVValue) -> tuple[float, ...]:
    if isinstance(cv, torch.Tensor):
        return tuple(float(v) for v in cv.detach().reshape(-1).tolist())
    if isinstance(cv, (list, tuple)):
        return tuple(float(v) for v in cv)
    return (float(cv),)


def _leading_cv_for_bias(
    cv: CVValue,
    *,
    leading_ndim: int | None,
) -> CVValue:
    if leading_ndim is None or not isinstance(cv, torch.Tensor):
        return cv
    flat = cv.detach().reshape(-1)
    if flat.numel() <= int(leading_ndim):
        return cv
    return flat[: int(leading_ndim)]


def _replica0_explore_bias_kbt(
    replica: ReplicaState,
    cv_fn: Callable[[torch.Tensor], CVValue],
    *,
    mc_step: int,
    leading_ndim: int | None = None,
) -> tuple[tuple[float, ...], float]:
    """Instantaneous leading OPES-Explore bias at replica 0 (paper reweighting weight)."""
    cv_full = cv_fn(_exchange_terminal(replica.path))
    cv_leading = _leading_cv_for_bias(cv_full, leading_ndim=leading_ndim)
    explore = replica.explore_bias
    if explore is None:
        return _cv_tuple(cv_full), 0.0
    from tps_cofolding.physics.bias.plumed_composite import PlumedCompositeBias

    if isinstance(explore, PlumedCompositeBias):
        bias_kbt = float(explore.evaluate(cv_leading, step=mc_step)) / float(explore.kbt)
    elif hasattr(explore, "evaluate"):
        bias_kbt = evaluate_bias_kbt(explore, cv_leading, mc_step=mc_step)
    else:
        bias_kbt = 0.0
    return _cv_tuple(cv_full), float(bias_kbt)


def _record_replica0_sample(
    replica: ReplicaState,
    cv_fn: Callable[[torch.Tensor], CVValue],
    *,
    mc_step: int,
    leading_ndim: int | None,
    out: list[Replica0Sample],
) -> None:
    cv_tuple, bias_kbt = _replica0_explore_bias_kbt(
        replica,
        cv_fn,
        mc_step=mc_step,
        leading_ndim=leading_ndim,
    )
    out.append(
        Replica0Sample(
            mc_step=int(mc_step),
            cv=cv_tuple,
            explore_bias_kbt=float(bias_kbt),
        ),
    )


def replica_total_bias(
    replica: ReplicaState,
    x: torch.Tensor,
    *,
    cv_fn: Callable[[torch.Tensor], CVValue],
    energy_fn: Callable[[torch.Tensor], CVValue] | None = None,
    evaluate_fn: Callable[[EnhancedSamplingBias, CVValue], float] | None = None,
    shared_explore_bias: EnhancedSamplingBias | None = None,
    leading_ndim: int | None = None,
    aux_cv_names: tuple[str, ...] = (),
) -> float:
    """Return Ū_i(x) = U(x) + V_i^TOT(x) for OneOPES Eq. 3 exchange."""
    cv = cv_fn(x)
    energy_val: float | None = None
    if energy_fn is not None:
        energy_cv = energy_fn(x)
        energy_val = (
            float(energy_cv.reshape(-1)[0].item())
            if isinstance(energy_cv, torch.Tensor)
            else float(energy_cv)
        )
    n_leading = leading_ndim
    if n_leading is None and isinstance(cv, torch.Tensor):
        n_leading = int(cv.reshape(-1).numel()) - len(aux_cv_names)
    elif n_leading is None:
        n_leading = 1
    aux_values = _aux_values_from_cv(
        cv,
        replica,
        leading_ndim=int(n_leading),
        aux_cv_names=aux_cv_names,
    )
    total = 0.0
    for bias in _replica_bias_stack(replica, shared_explore_bias=shared_explore_bias):
        if _is_composite_bias(bias):
            bias_cv = cv
        elif bias is replica.multithermal_bias or _is_multithermal_bias(bias):
            if energy_val is None:
                raise ValueError(
                    "multithermal replica requires energy_fn for exchange energies",
                )
            if hasattr(bias, "evaluate"):
                total += float(bias.evaluate(energy_val))  # type: ignore[attr-defined]
            elif evaluate_fn is not None:
                total += float(evaluate_fn(bias, energy_val))
            continue
        else:
            bias_cv = cv
        total += _bias_energy(
            bias,
            bias_cv,
            energy=energy_val,
            aux_values=aux_values,
            evaluate_fn=evaluate_fn,
        )
    if energy_val is not None:
        total += energy_val
    return total


def combined_bias_energy(
    *,
    explore_bias: EnhancedSamplingBias | None,
    multithermal_bias: EnhancedSamplingBias | None,
    path: TPSPath,
    cv_fn: Callable[[torch.Tensor], CVValue],
    energy_fn: Callable[[torch.Tensor], CVValue] | None = None,
    cv_committed: CVValue | None = None,
    evaluate_fn: Callable[[EnhancedSamplingBias, CVValue], float] | None = None,
) -> float:
    """Legacy helper: explore + multithermal bias at the replica terminal."""
    replica = ReplicaState(
        config=ReplicaConfig(kbt=1.0),
        path=path,
        cv_committed=cv_committed,
        multithermal_bias=multithermal_bias,
    )
    return replica_total_bias(
        replica,
        _exchange_terminal(path),
        cv_fn=cv_fn,
        energy_fn=energy_fn,
        evaluate_fn=evaluate_fn,
        shared_explore_bias=explore_bias,
    )


def attempt_replica_swap(
    left: ReplicaState,
    right: ReplicaState,
    *,
    explore_bias: EnhancedSamplingBias | None,
    cv_fn: Callable[[torch.Tensor], CVValue],
    energy_fn: Callable[[torch.Tensor], CVValue] | None = None,
    evaluate_fn: Callable[[EnhancedSamplingBias, CVValue], float] | None = None,
    rng: random.Random | None = None,
    leading_ndim: int | None = None,
    aux_cv_names: tuple[str, ...] = (),
) -> tuple[bool, float]:
    """Metropolis swap using OneOPES Eq. 3 cross-term acceptance."""
    rng = rng or random.Random()
    kbt = float(left.config.kbt)
    if not math.isclose(kbt, float(right.config.kbt)):
        raise ValueError(
            "OneOPES Eq. 3 exchange expects equal kBT replicas; "
            f"got {left.config.kbt} and {right.config.kbt}",
        )
    beta = 1.0 / kbt

    x_left = _exchange_terminal(left.path)
    x_right = _exchange_terminal(right.path)

    u_left_at_left = replica_total_bias(
        left, x_left, cv_fn=cv_fn, energy_fn=energy_fn, evaluate_fn=evaluate_fn,
        shared_explore_bias=explore_bias,
        leading_ndim=leading_ndim,
        aux_cv_names=aux_cv_names,
    )
    u_left_at_right = replica_total_bias(
        left, x_right, cv_fn=cv_fn, energy_fn=energy_fn, evaluate_fn=evaluate_fn,
        shared_explore_bias=explore_bias,
        leading_ndim=leading_ndim,
        aux_cv_names=aux_cv_names,
    )
    u_right_at_left = replica_total_bias(
        right, x_left, cv_fn=cv_fn, energy_fn=energy_fn, evaluate_fn=evaluate_fn,
        shared_explore_bias=explore_bias,
        leading_ndim=leading_ndim,
        aux_cv_names=aux_cv_names,
    )
    u_right_at_right = replica_total_bias(
        right, x_right, cv_fn=cv_fn, energy_fn=energy_fn, evaluate_fn=evaluate_fn,
        shared_explore_bias=explore_bias,
        leading_ndim=leading_ndim,
        aux_cv_names=aux_cv_names,
    )

    log_accept = beta * (
        -u_left_at_right + u_left_at_left - u_right_at_left + u_right_at_right
    )
    if log_accept >= 0.0:
        accepted = True
    else:
        accepted = math.log(rng.random()) < log_accept

    if accepted:
        left.path, right.path = right.path, left.path
        left.cv_committed, right.cv_committed = right.cv_committed, left.cv_committed

    return accepted, log_accept


def _exchange_pair_starts(n_replicas: int, *, exchange_round: int) -> range:
    """Staggered even/odd neighbor pairs (OneOPES replica-exchange sweeps)."""
    offset = 0 if exchange_round % 2 == 0 else 1
    return range(offset, n_replicas - 1, 2)


def _empty_oneopes_progress(n_replicas: int) -> OneOPESProgress:
    return OneOPESProgress(
        n_shoot=0,
        n_shoot_accepted=0,
        n_exchange=0,
        n_exchange_accepted=0,
        per_replica=[{"n_shoot": 0, "n_shoot_accepted": 0} for _ in range(n_replicas)],
    )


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


def _resolve_multithermal_biases(
    configs: Sequence[ReplicaConfig],
    multithermal_biases: Sequence[EnhancedSamplingBias | None] | None,
) -> tuple[EnhancedSamplingBias | None, ...]:
    if multithermal_biases is None:
        return tuple(None for _ in configs)
    mt_list = list(multithermal_biases)
    if len(mt_list) != len(configs):
        raise ValueError(
            f"multithermal_biases length {len(mt_list)} != n_replicas {len(configs)}",
        )
    return tuple(mt_list)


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


def _shooting_bias_for_replica(
    replica: ReplicaState,
    explore_bias: EnhancedSamplingBias | None,
) -> EnhancedSamplingBias | None:
    from tps_cofolding.physics.bias.plumed_composite import PlumedCompositeBias

    if explore_bias is None:
        return None
    if isinstance(explore_bias, PlumedCompositeBias):
        return explore_bias
    return KbtRescaledBias(explore_bias, replica.config.kbt)


def _record_shoot_event(
    state: OneOPESRunState,
    *,
    mc_step: int,
    replica_idx: int,
    accepted: bool,
    log_ratio: float | None,
    n_walkers: int = 1,
) -> None:
    progress = state.progress
    progress.n_shoot += 1
    if accepted:
        progress.n_shoot_accepted += 1
    per_rep = progress.per_replica[replica_idx]
    per_rep["n_shoot"] += 1
    if accepted:
        per_rep["n_shoot_accepted"] += 1
    if state.event_stats is not None:
        event: dict[str, Any] = {
            "step": mc_step,
            "replica": replica_idx,
            "accepted": accepted,
            "move": "shoot",
        }
        if log_ratio is not None:
            event["log_ratio"] = log_ratio
        if n_walkers != 1:
            event["n_walkers"] = n_walkers
        state.event_stats.append(event)


def _record_exchange_event(
    state: OneOPESRunState,
    *,
    mc_step: int,
    pair_start: int,
    accepted: bool,
    log_accept: float,
) -> None:
    progress = state.progress
    progress.n_exchange += 1
    if accepted:
        progress.n_exchange_accepted += 1
    if state.event_stats is not None:
        state.event_stats.append(
            {
                "step": mc_step,
                "replica_pair": (pair_start, pair_start + 1),
                "accepted": accepted,
                "move": "exchange",
                "log_ratio": log_accept,
            },
        )


def _maybe_collect_replica0(
    state: OneOPESRunState,
    cv_fn: Callable[[torch.Tensor], CVValue],
    *,
    mc_step: int,
    collect_replica0_interval: int,
    leading_ndim: int | None,
) -> None:
    if collect_replica0_interval <= 0 or mc_step % collect_replica0_interval != 0:
        return
    state.replica0_terminals.append(state.replicas[0].path.terminal.detach().cpu())
    _record_replica0_sample(
        state.replicas[0],
        cv_fn,
        mc_step=mc_step,
        leading_ndim=leading_ndim,
        out=state.replica0_samples,
    )


def _oneopes_result_from_state(
    state: OneOPESRunState,
    *,
    explore_bias: EnhancedSamplingBias | None,
    shared_explore: bool,
) -> OneOPESResult:
    explore_list = tuple(r.explore_bias for r in state.replicas)
    return OneOPESResult(
        replicas=tuple(state.replicas),
        replica0_terminals=list(state.replica0_terminals),
        stats=list(state.event_stats or []),
        explore_bias=explore_bias if shared_explore else explore_list[0],
        replica0_samples=tuple(state.replica0_samples),
        progress=state.progress,
    )


def init_oneopes_state(
    kernel: TPSForwardKernel,
    cv_fn: Callable[[torch.Tensor], CVValue],
    replica_configs: Sequence[ReplicaConfig],
    *,
    explore_bias: EnhancedSamplingBias | None = None,
    explore_biases: Sequence[EnhancedSamplingBias | None] | None = None,
    multithermal_biases: Sequence[EnhancedSamplingBias | None] | None = None,
    auxiliary_biases_list: Sequence[Sequence[EnhancedSamplingBias]] | None = None,
    init_paths: Sequence[TPSPath] | None = None,
    shared_explore: bool = False,
    n_walkers_per_replica: int = 1,
) -> OneOPESRunState:
    """Initialize replica paths and return a fresh OneOPES checkpoint state."""
    configs = tuple(replica_configs)
    if not configs:
        raise ValueError("replica_configs must be non-empty")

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
    mt_biases = _resolve_multithermal_biases(configs, multithermal_biases)
    aux_list = _resolve_auxiliary_biases_list(configs, auxiliary_biases_list)

    if init_paths is None:
        init_paths = tuple(kernel.generate_path(batch_size=W) for _ in range(n_replicas))
    elif len(init_paths) != n_replicas:
        raise ValueError(
            f"init_paths length {len(init_paths)} != n_replicas {n_replicas}",
        )

    replicas: list[ReplicaState] = []
    for cfg, path, exp_bias, mt_bias, aux_biases in zip(
        configs, init_paths, explore_list, mt_biases, aux_list, strict=True,
    ):
        cv0 = cv_fn(path.terminal) if exp_bias is not None else None
        replicas.append(
            ReplicaState(
                config=cfg,
                path=path,
                cv_committed=cv0,
                explore_bias=exp_bias,
                multithermal_bias=mt_bias,
                auxiliary_biases=aux_biases,
            ),
        )

    return OneOPESRunState(
        replicas=replicas,
        completed_round=0,
        exchange_round=0,
        replica0_terminals=[],
        replica0_samples=[],
        progress=_empty_oneopes_progress(n_replicas),
        event_stats=[],
    )


def advance_oneopes_round(
    state: OneOPESRunState,
    mc_step: int,
    kernel: TPSForwardKernel,
    cv_fn: Callable[[torch.Tensor], CVValue],
    exchange_interval: int,
    *,
    explore_bias: EnhancedSamplingBias | None = None,
    energy_fn: Callable[[torch.Tensor], CVValue] | None = None,
    evaluate_fn: Callable[[EnhancedSamplingBias, CVValue], float] | None = None,
    basin_fn: Callable[[torch.Tensor], bool] | None = None,
    reactivity_fn: Callable[[list[float]], bool] | None = None,
    reshuffle_prob: float = 0.0,
    rng: random.Random,
    collect_replica0_interval: int = 1,
    shared_explore: bool = False,
    leading_ndim: int | None = None,
    aux_cv_names: tuple[str, ...] = (),
    n_walkers_per_replica: int = 1,
) -> None:
    """Advance OneOPES by exactly one MC round at absolute ``mc_step``."""
    if exchange_interval < 1:
        raise ValueError("exchange_interval must be >= 1")
    expected = state.completed_round + 1
    if mc_step != expected:
        raise ValueError(
            f"mc_step {mc_step} must equal completed_round + 1 ({expected})",
        )

    n_replicas = len(state.replicas)
    W = int(n_walkers_per_replica)
    shared_for_exchange = explore_bias if shared_explore else None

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
                basin_fn=basin_fn,
                reactivity_fn=reactivity_fn,
                mc_step=mc_step,
                cv_committed=replica.cv_committed,
                rng=rng,
                auxiliary_biases=replica.auxiliary_biases,
                aux_bias=replica.multithermal_bias,
                energy_fn=energy_fn,
                kbt=replica.config.kbt,
                leading_ndim=leading_ndim,
                aux_cv_names=aux_cv_names,
            )
            _record_shoot_event(
                state,
                mc_step=mc_step,
                replica_idx=r_idx,
                accepted=accepted,
                log_ratio=log_ratio,
            )
        else:
            replica.path, _, _ = run_tps_walkers(
                kernel,
                W,
                init_path=replica.path,
                n_rounds=1,
                opes_bias=shooting_bias,
                cv_fn=cv_fn,
                basin_fn=basin_fn,
                reactivity_fn=reactivity_fn,
                reshuffle_prob=reshuffle_prob,
                mc_step_start=mc_step - 1,
                rng=rng,
                energy_fn=energy_fn,
            )
            if exp_bias is not None:
                from tps_cofolding.evaluation.tps.loop import _cv_batch

                replica.cv_committed = _cv_batch(cv_fn, replica.path.terminal)
            _record_shoot_event(
                state,
                mc_step=mc_step,
                replica_idx=r_idx,
                accepted=True,
                log_ratio=None,
                n_walkers=W,
            )

    if mc_step % exchange_interval == 0:
        for pair_start in _exchange_pair_starts(n_replicas, exchange_round=state.exchange_round):
            left = state.replicas[pair_start]
            right = state.replicas[pair_start + 1]
            if not _replica_pair_can_exchange(left, right):
                continue
            swapped, log_accept = attempt_replica_swap(
                left,
                right,
                explore_bias=shared_for_exchange,
                cv_fn=cv_fn,
                energy_fn=energy_fn,
                evaluate_fn=evaluate_fn,
                rng=rng,
                leading_ndim=leading_ndim,
                aux_cv_names=aux_cv_names,
            )
            _record_exchange_event(
                state,
                mc_step=mc_step,
                pair_start=pair_start,
                accepted=swapped,
                log_accept=log_accept,
            )
        state.exchange_round += 1

    _maybe_collect_replica0(
        state,
        cv_fn,
        mc_step=mc_step,
        collect_replica0_interval=collect_replica0_interval,
        leading_ndim=leading_ndim,
    )
    state.completed_round = mc_step


def _run_oneopes_rounds(
    state: OneOPESRunState,
    kernel: TPSForwardKernel,
    cv_fn: Callable[[torch.Tensor], CVValue],
    n_rounds: int,
    exchange_interval: int,
    *,
    explore_bias: EnhancedSamplingBias | None = None,
    energy_fn: Callable[[torch.Tensor], CVValue] | None = None,
    evaluate_fn: Callable[[EnhancedSamplingBias, CVValue], float] | None = None,
    basin_fn: Callable[[torch.Tensor], bool] | None = None,
    reactivity_fn: Callable[[list[float]], bool] | None = None,
    reshuffle_prob: float = 0.0,
    rng: random.Random,
    collect_replica0_interval: int = 1,
    shared_explore: bool = False,
    leading_ndim: int | None = None,
    aux_cv_names: tuple[str, ...] = (),
    n_walkers_per_replica: int = 1,
    hooks: RoundHooks | None = None,
) -> OneOPESRunState:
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
        advance_oneopes_round(
            state,
            mc_step,
            kernel,
            cv_fn,
            exchange_interval,
            explore_bias=explore_bias,
            energy_fn=energy_fn,
            evaluate_fn=evaluate_fn,
            basin_fn=basin_fn,
            reactivity_fn=reactivity_fn,
            reshuffle_prob=reshuffle_prob,
            rng=rng,
            collect_replica0_interval=collect_replica0_interval,
            shared_explore=shared_explore,
            leading_ndim=leading_ndim,
            aux_cv_names=aux_cv_names,
            n_walkers_per_replica=n_walkers_per_replica,
        )
        if hooks is not None:
            hooks.after_round(state, rng)
    return state


def run_oneopes(
    kernel: TPSForwardKernel,
    cv_fn: Callable[[torch.Tensor], CVValue],
    replica_configs: Sequence[ReplicaConfig],
    n_rounds: int,
    exchange_interval: int,
    *,
    explore_bias: EnhancedSamplingBias | None = None,
    explore_biases: Sequence[EnhancedSamplingBias | None] | None = None,
    multithermal_biases: Sequence[EnhancedSamplingBias | None] | None = None,
    auxiliary_biases_list: Sequence[Sequence[EnhancedSamplingBias]] | None = None,
    energy_fn: Callable[[torch.Tensor], CVValue] | None = None,
    init_paths: Sequence[TPSPath] | None = None,
    evaluate_fn: Callable[[EnhancedSamplingBias, CVValue], float] | None = None,
    basin_fn: Callable[[torch.Tensor], bool] | None = None,
    reactivity_fn: Callable[[list[float]], bool] | None = None,
    reshuffle_prob: float = 0.0,
    seed: int | None = None,
    rng: random.Random | None = None,
    collect_replica0_interval: int = 1,
    shared_explore: bool = False,
    leading_ndim: int | None = None,
    aux_cv_names: tuple[str, ...] = (),
    initial_state: OneOPESRunState | None = None,
    hooks: RoundHooks | None = None,
) -> OneOPESResult:
    """Run N parallel TPS paths with per-replica local bias stacks and periodic swaps."""
    if exchange_interval < 1:
        raise ValueError("exchange_interval must be >= 1")
    configs = tuple(replica_configs)
    if not configs:
        raise ValueError("replica_configs must be non-empty")

    rng = rng if rng is not None else random.Random(seed)

    if initial_state is None:
        state = init_oneopes_state(
            kernel,
            cv_fn,
            configs,
            explore_bias=explore_bias,
            explore_biases=explore_biases,
            multithermal_biases=multithermal_biases,
            auxiliary_biases_list=auxiliary_biases_list,
            init_paths=init_paths,
            shared_explore=shared_explore,
        )
    else:
        state = initial_state
        if len(state.replicas) != len(configs):
            raise ValueError(
                f"initial_state has {len(state.replicas)} replicas != "
                f"{len(configs)} replica_configs",
            )

    _run_oneopes_rounds(
        state,
        kernel,
        cv_fn,
        n_rounds,
        exchange_interval,
        explore_bias=explore_bias,
        energy_fn=energy_fn,
        evaluate_fn=evaluate_fn,
        basin_fn=basin_fn,
        reactivity_fn=reactivity_fn,
        reshuffle_prob=reshuffle_prob,
        rng=rng,
        collect_replica0_interval=collect_replica0_interval,
        shared_explore=shared_explore,
        leading_ndim=leading_ndim,
        aux_cv_names=aux_cv_names,
        hooks=hooks,
    )
    return _oneopes_result_from_state(
        state,
        explore_bias=explore_bias,
        shared_explore=shared_explore,
    )


def run_oneopes_batched(
    kernel: TPSForwardKernel,
    cv_fn: Callable[[torch.Tensor], CVValue],
    replica_configs: Sequence[ReplicaConfig],
    n_rounds: int,
    exchange_interval: int,
    n_walkers_per_replica: int,
    *,
    explore_bias: EnhancedSamplingBias | None = None,
    explore_biases: Sequence[EnhancedSamplingBias | None] | None = None,
    multithermal_biases: Sequence[EnhancedSamplingBias | None] | None = None,
    auxiliary_biases_list: Sequence[Sequence[EnhancedSamplingBias]] | None = None,
    energy_fn: Callable[[torch.Tensor], CVValue] | None = None,
    init_paths: Sequence[TPSPath] | None = None,
    evaluate_fn: Callable[[EnhancedSamplingBias, CVValue], float] | None = None,
    basin_fn: Callable[[torch.Tensor], bool] | None = None,
    reactivity_fn: Callable[[list[float]], bool] | None = None,
    reshuffle_prob: float = 0.0,
    seed: int | None = None,
    rng: random.Random | None = None,
    collect_replica0_interval: int = 1,
    shared_explore: bool = False,
    leading_ndim: int | None = None,
    aux_cv_names: tuple[str, ...] = (),
    initial_state: OneOPESRunState | None = None,
    hooks: RoundHooks | None = None,
) -> OneOPESResult:
    """OneOPES with ``W`` batched walkers per replica and neighbor exchanges."""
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
            explore_bias=explore_bias,
            explore_biases=explore_biases,
            multithermal_biases=multithermal_biases,
            auxiliary_biases_list=auxiliary_biases_list,
            energy_fn=energy_fn,
            init_paths=init_paths,
            evaluate_fn=evaluate_fn,
            basin_fn=basin_fn,
            reactivity_fn=reactivity_fn,
            reshuffle_prob=reshuffle_prob,
            seed=seed,
            rng=rng,
            collect_replica0_interval=collect_replica0_interval,
            shared_explore=shared_explore,
            leading_ndim=leading_ndim,
            aux_cv_names=aux_cv_names,
            initial_state=initial_state,
            hooks=hooks,
        )

    configs = tuple(replica_configs)
    if not configs:
        raise ValueError("replica_configs must be non-empty")
    rng = rng if rng is not None else random.Random(seed)

    mt_biases = _resolve_multithermal_biases(configs, multithermal_biases)
    aux_list = _resolve_auxiliary_biases_list(configs, auxiliary_biases_list)
    has_aux_or_mt = any(mt is not None for mt in mt_biases) or any(aux_list)
    if has_aux_or_mt and W > 1:
        raise ValueError(
            "n_walkers>1 with auxiliary or multithermal biases requires per-walker "
            "tps_step (not implemented in batched walkers); use n_walkers=1",
        )

    if initial_state is None:
        state = init_oneopes_state(
            kernel,
            cv_fn,
            configs,
            explore_bias=explore_bias,
            explore_biases=explore_biases,
            multithermal_biases=multithermal_biases,
            auxiliary_biases_list=auxiliary_biases_list,
            init_paths=init_paths,
            shared_explore=shared_explore,
            n_walkers_per_replica=W,
        )
    else:
        state = initial_state
        if len(state.replicas) != len(configs):
            raise ValueError(
                f"initial_state has {len(state.replicas)} replicas != "
                f"{len(configs)} replica_configs",
            )

    _run_oneopes_rounds(
        state,
        kernel,
        cv_fn,
        n_rounds,
        exchange_interval,
        explore_bias=explore_bias,
        energy_fn=energy_fn,
        evaluate_fn=evaluate_fn,
        basin_fn=basin_fn,
        reactivity_fn=reactivity_fn,
        reshuffle_prob=reshuffle_prob,
        rng=rng,
        collect_replica0_interval=collect_replica0_interval,
        shared_explore=shared_explore,
        leading_ndim=leading_ndim,
        aux_cv_names=aux_cv_names,
        n_walkers_per_replica=W,
        hooks=hooks,
    )
    return _oneopes_result_from_state(
        state,
        explore_bias=explore_bias,
        shared_explore=shared_explore,
    )
