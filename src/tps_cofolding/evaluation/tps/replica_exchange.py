"""OneOPES-style TPS replica exchange (shared explore bias + multithermal replicas)."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from tps_cofolding.evaluation.tps.kernel import TPSForwardKernel, TPSPath
from tps_cofolding.evaluation.tps.loop import tps_step
from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig
from tps_cofolding.physics.bias import CVValue, EnhancedSamplingBias

__all__ = [
    "OneOPESResult",
    "KbtRescaledBias",
    "ReplicaConfig",
    "ReplicaState",
    "attempt_replica_swap",
    "combined_bias_energy",
    "run_oneopes",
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
    multithermal_bias: EnhancedSamplingBias | None = None


@dataclass(frozen=True)
class OneOPESResult:
    """Collected OneOPES replica-exchange outputs."""

    replicas: tuple[ReplicaState, ...]
    replica0_terminals: list[torch.Tensor]
    stats: list[dict[str, Any]]
    explore_bias: EnhancedSamplingBias | None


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
    if hasattr(bias, "evaluate"):
        return float(bias.evaluate(cv))  # type: ignore[attr-defined]
    return 0.0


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
    """Return explore + multithermal bias energy for replica-exchange swaps."""
    cv = cv_committed if cv_committed is not None else cv_fn(path.terminal)
    total = _bias_energy(explore_bias, cv, evaluate_fn=evaluate_fn)
    if multithermal_bias is not None:
        if energy_fn is None:
            raise ValueError("multithermal replica requires energy_fn for exchange energies")
        energy_cv = energy_fn(path.terminal)
        total += _bias_energy(multithermal_bias, energy_cv, evaluate_fn=evaluate_fn)
    return total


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
    """Metropolis swap of two replica paths using combined bias energies."""
    rng = rng or random.Random()
    beta_left = 1.0 / float(left.config.kbt)
    beta_right = 1.0 / float(right.config.kbt)

    u_left = combined_bias_energy(
        explore_bias=explore_bias,
        multithermal_bias=left.multithermal_bias,
        path=left.path,
        cv_fn=cv_fn,
        energy_fn=energy_fn,
        cv_committed=left.cv_committed,
        evaluate_fn=evaluate_fn,
    )
    u_right = combined_bias_energy(
        explore_bias=explore_bias,
        multithermal_bias=right.multithermal_bias,
        path=right.path,
        cv_fn=cv_fn,
        energy_fn=energy_fn,
        cv_committed=right.cv_committed,
        evaluate_fn=evaluate_fn,
    )

    # Parallel-tempering acceptance for exchanging configurations.
    log_accept = (beta_left - beta_right) * (u_right - u_left)
    if log_accept >= 0.0:
        accepted = True
    else:
        accepted = math.log(rng.random()) < log_accept

    if accepted:
        left.path, right.path = right.path, left.path
        left.cv_committed, right.cv_committed = right.cv_committed, left.cv_committed

    return accepted, log_accept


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
            for pair_start in range(0, n_replicas - 1, 2):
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

        if collect_replica0_interval > 0 and mc_step % collect_replica0_interval == 0:
            replica0_terminals.append(replicas[0].path.terminal.detach().clone())

    return OneOPESResult(
        replicas=tuple(replicas),
        replica0_terminals=replica0_terminals,
        stats=stats,
        explore_bias=explore_bias,
    )
