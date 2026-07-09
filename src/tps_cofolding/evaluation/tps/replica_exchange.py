"""OneOPES-style TPS replica exchange (shared explore bias + multithermal replicas)."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

from tps_cofolding.evaluation.tps.kernel import TPSForwardKernel, TPSPath
from tps_cofolding.evaluation.tps.loop import run_tps_walkers, tps_step
from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig
from tps_cofolding.physics.bias import CVValue, EnhancedSamplingBias

__all__ = [
    "OneOPESResult",
    "KbtRescaledBias",
    "ReplicaConfig",
    "ReplicaState",
    "attempt_replica_swap",
    "combined_bias_energy",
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
class ReplicaState:
    """One replica's TPS path and thermodynamic target."""

    config: ReplicaConfig
    path: TPSPath
    cv_committed: CVValue | None = None
    explore_bias: EnhancedSamplingBias | None = None
    multithermal_bias: EnhancedSamplingBias | None = None
    auxiliary_biases: tuple[EnhancedSamplingBias, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class OneOPESResult:
    """Collected OneOPES replica-exchange outputs."""

    replicas: tuple[ReplicaState, ...]
    replica0_terminals: list[torch.Tensor]
    stats: list[dict[str, Any]]
    explore_bias: EnhancedSamplingBias | None


def _side_effect_free_evaluate(
    bias: EnhancedSamplingBias,
    cv: CVValue,
) -> float:
    """Evaluate bias at ``cv`` without depositing kernels or advancing PACE."""
    if hasattr(bias, "evaluate"):
        return float(bias.evaluate(cv))  # type: ignore[attr-defined]
    raise TypeError(f"bias {type(bias)!r} has no side-effect-free evaluate()")


def _bias_energy(
    bias: EnhancedSamplingBias | None,
    cv: CVValue | None,
    *,
    evaluate_fn: Callable[[EnhancedSamplingBias, CVValue], float] | None = None,
) -> float:
    if bias is None or cv is None:
        return 0.0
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


def replica_total_bias(
    replica: ReplicaState,
    x: torch.Tensor,
    *,
    cv_fn: Callable[[torch.Tensor], CVValue],
    energy_fn: Callable[[torch.Tensor], CVValue] | None = None,
    evaluate_fn: Callable[[EnhancedSamplingBias, CVValue], float] | None = None,
    shared_explore_bias: EnhancedSamplingBias | None = None,
) -> float:
    """Return V_i^TOT(x) for OneOPES Eq. 3 exchange (plus U only via multithermal bias CV)."""
    cv = cv_fn(x)
    total = 0.0
    for bias in _replica_bias_stack(replica, shared_explore_bias=shared_explore_bias):
        if bias is replica.multithermal_bias:
            if energy_fn is None:
                raise ValueError(
                    "multithermal replica requires energy_fn for exchange energies",
                )
            bias_cv = energy_fn(x)
        else:
            bias_cv = cv
        total += _bias_energy(bias, bias_cv, evaluate_fn=evaluate_fn)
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
    )
    u_left_at_right = replica_total_bias(
        left, x_right, cv_fn=cv_fn, energy_fn=energy_fn, evaluate_fn=evaluate_fn,
        shared_explore_bias=explore_bias,
    )
    u_right_at_left = replica_total_bias(
        right, x_left, cv_fn=cv_fn, energy_fn=energy_fn, evaluate_fn=evaluate_fn,
        shared_explore_bias=explore_bias,
    )
    u_right_at_right = replica_total_bias(
        right, x_right, cv_fn=cv_fn, energy_fn=energy_fn, evaluate_fn=evaluate_fn,
        shared_explore_bias=explore_bias,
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


def run_oneopes(
    kernel: TPSForwardKernel,
    cv_fn: Callable[[torch.Tensor], CVValue],
    replica_configs: Sequence[ReplicaConfig],
    n_rounds: int,
    exchange_interval: int,
    *,
    explore_bias: EnhancedSamplingBias | None = None,
    multithermal_biases: Sequence[EnhancedSamplingBias | None] | None = None,
    energy_fn: Callable[[torch.Tensor], CVValue] | None = None,
    init_paths: Sequence[TPSPath] | None = None,
    evaluate_fn: Callable[[EnhancedSamplingBias, CVValue], float] | None = None,
    basin_fn: Callable[[torch.Tensor], bool] | None = None,
    reactivity_fn: Callable[[list[float]], bool] | None = None,
    reshuffle_prob: float = 0.0,
    seed: int | None = None,
    rng: random.Random | None = None,
    collect_replica0_interval: int = 1,
) -> OneOPESResult:
    """Run N parallel TPS paths with shared explore bias and periodic replica swaps."""
    if n_rounds < 1:
        raise ValueError("n_rounds must be >= 1")
    if exchange_interval < 1:
        raise ValueError("exchange_interval must be >= 1")
    configs = tuple(replica_configs)
    if not configs:
        raise ValueError("replica_configs must be non-empty")

    rng = rng if rng is not None else random.Random(seed)
    n_replicas = len(configs)

    if multithermal_biases is None:
        mt_biases: tuple[EnhancedSamplingBias | None, ...] = tuple(None for _ in configs)
    else:
        mt_list = list(multithermal_biases)
        if len(mt_list) != n_replicas:
            raise ValueError(
                f"multithermal_biases length {len(mt_list)} != n_replicas {n_replicas}",
            )
        mt_biases = tuple(mt_list)

    if init_paths is None:
        init_paths = tuple(kernel.generate_path(batch_size=1) for _ in range(n_replicas))
    else:
        if len(init_paths) != n_replicas:
            raise ValueError(
                f"init_paths length {len(init_paths)} != n_replicas {n_replicas}",
            )

    replicas: list[ReplicaState] = []
    for idx, (cfg, path, mt_bias) in enumerate(zip(configs, init_paths, mt_biases, strict=True)):
        cv0 = cv_fn(path.terminal) if explore_bias is not None else None
        replicas.append(
            ReplicaState(
                config=cfg,
                path=path,
                cv_committed=cv0,
                multithermal_bias=mt_bias,
            ),
        )

    stats: list[dict[str, Any]] = []
    replica0_terminals: list[torch.Tensor] = []
    exchange_round = 0

    for mc_step in range(1, n_rounds + 1):
        for r_idx, replica in enumerate(replicas):
            shooting_bias = (
                KbtRescaledBias(explore_bias, replica.config.kbt)
                if explore_bias is not None
                else None
            )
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
                aux_bias=replica.multithermal_bias,
                energy_fn=energy_fn,
                kbt=replica.config.kbt,
            )
            stats.append(
                {
                    "step": mc_step,
                    "replica": r_idx,
                    "accepted": accepted,
                    "move": "shoot",
                    "log_ratio": log_ratio,
                },
            )

        if mc_step % exchange_interval == 0:
            for pair_start in _exchange_pair_starts(n_replicas, exchange_round=exchange_round):
                swapped, log_accept = attempt_replica_swap(
                    replicas[pair_start],
                    replicas[pair_start + 1],
                    explore_bias=explore_bias,
                    cv_fn=cv_fn,
                    energy_fn=energy_fn,
                    evaluate_fn=evaluate_fn,
                    rng=rng,
                )
                stats.append(
                    {
                        "step": mc_step,
                        "replica_pair": (pair_start, pair_start + 1),
                        "accepted": swapped,
                        "move": "exchange",
                        "log_ratio": log_accept,
                    },
                )
            exchange_round += 1

        if collect_replica0_interval > 0 and mc_step % collect_replica0_interval == 0:
            replica0_terminals.append(replicas[0].path.terminal.detach().clone())

    return OneOPESResult(
        replicas=tuple(replicas),
        replica0_terminals=replica0_terminals,
        stats=stats,
        explore_bias=explore_bias,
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
            multithermal_biases=multithermal_biases,
            energy_fn=energy_fn,
            init_paths=init_paths,
            evaluate_fn=evaluate_fn,
            basin_fn=basin_fn,
            reactivity_fn=reactivity_fn,
            reshuffle_prob=reshuffle_prob,
            seed=seed,
            rng=rng,
            collect_replica0_interval=collect_replica0_interval,
        )

    configs = tuple(replica_configs)
    n_replicas = len(configs)
    rng = rng if rng is not None else random.Random(seed)

    if explore_biases is None:
        if shared_explore and explore_bias is not None:
            explore_list: tuple[EnhancedSamplingBias | None, ...] = tuple(
                explore_bias for _ in configs
            )
        elif explore_bias is not None:
            explore_list = tuple(explore_bias for _ in configs)
        else:
            explore_list = tuple(None for _ in configs)
    else:
        explore_list = tuple(explore_biases)
        if len(explore_list) != n_replicas:
            raise ValueError(
                f"explore_biases length {len(explore_list)} != n_replicas {n_replicas}",
            )

    if multithermal_biases is None:
        mt_biases: tuple[EnhancedSamplingBias | None, ...] = tuple(None for _ in configs)
    else:
        mt_list = list(multithermal_biases)
        if len(mt_list) != n_replicas:
            raise ValueError(
                f"multithermal_biases length {len(mt_list)} != n_replicas {n_replicas}",
            )
        mt_biases = tuple(mt_list)

    if init_paths is None:
        init_paths = tuple(kernel.generate_path(batch_size=W) for _ in range(n_replicas))
    elif len(init_paths) != n_replicas:
        raise ValueError(
            f"init_paths length {len(init_paths)} != n_replicas {n_replicas}",
        )

    replicas: list[ReplicaState] = []
    for idx, (cfg, path, exp_bias, mt_bias) in enumerate(
        zip(configs, init_paths, explore_list, mt_biases, strict=True),
    ):
        cv0 = cv_fn(path.terminal) if exp_bias is not None else None
        replicas.append(
            ReplicaState(
                config=cfg,
                path=path,
                cv_committed=cv0,
                explore_bias=exp_bias,
                multithermal_bias=mt_bias,
            ),
        )

    stats: list[dict[str, Any]] = []
    replica0_terminals: list[torch.Tensor] = []
    exchange_round = 0

    for mc_step in range(1, n_rounds + 1):
        for r_idx, replica in enumerate(replicas):
            shooting_bias = (
                KbtRescaledBias(explore_list[r_idx], replica.config.kbt)
                if explore_list[r_idx] is not None
                else None
            )
            if shooting_bias is None:
                continue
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
            if explore_list[r_idx] is not None:
                from tps_cofolding.evaluation.tps.loop import _cv_batch

                replica.cv_committed = _cv_batch(cv_fn, replica.path.terminal)
            stats.append(
                {
                    "step": mc_step,
                    "replica": r_idx,
                    "accepted": True,
                    "move": "shoot",
                    "n_walkers": W,
                },
            )

        if mc_step % exchange_interval == 0:
            for pair_start in _exchange_pair_starts(n_replicas, exchange_round=exchange_round):
                swapped, log_accept = attempt_replica_swap(
                    replicas[pair_start],
                    replicas[pair_start + 1],
                    explore_bias=explore_list[pair_start] if shared_explore else None,
                    cv_fn=cv_fn,
                    energy_fn=energy_fn,
                    evaluate_fn=evaluate_fn,
                    rng=rng,
                )
                stats.append(
                    {
                        "step": mc_step,
                        "replica_pair": (pair_start, pair_start + 1),
                        "accepted": swapped,
                        "move": "exchange",
                        "log_ratio": log_accept,
                    },
                )
            exchange_round += 1

        if collect_replica0_interval > 0 and mc_step % collect_replica0_interval == 0:
            replica0_terminals.append(replicas[0].path.terminal.detach().clone())

    shared_explore_bias = explore_bias if shared_explore else explore_list[0]
    return OneOPESResult(
        replicas=tuple(replicas),
        replica0_terminals=replica0_terminals,
        stats=stats,
        explore_bias=shared_explore_bias,
    )
