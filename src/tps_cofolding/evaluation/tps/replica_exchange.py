"""OneOPES-style TPS replica exchange (per-replica local bias stacks)."""

from __future__ import annotations

import logging
import math
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import torch

from tps_cofolding.evaluation.tps.kernel import TPSForwardKernel, TPSPath
from tps_cofolding.evaluation.tps.loop import (
    _DEFAULT_SIGMA_A,
    _DEFAULT_SIGMA_B,
    _cv_batch,
    _is_reactive,
    _metropolis_mask,
    _sample_shoot_index,
    _sigmas_list,
    _splice_path,
    _splice_sigmas_list,
    batched_suffix_for_replica,
    run_tps_walkers,
    tps_step,
)
from tps_cofolding.evaluation.tps.oneopes_fes import Replica0Sample, ReplicaCVSample
from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig
from tps_cofolding.physics.bias import CVValue, EnhancedSamplingBias
from tps_cofolding.physics.bias.reweighting import evaluate_bias_kbt

logger = logging.getLogger(__name__)

__all__ = [
    "OneOPESProgress",
    "OneOPESResult",
    "OneOPESRunState",
    "KbtRescaledBias",
    "RoundHooks",
    "ScaledExploreBias",
    "Replica0Sample",
    "ReplicaCVSample",
    "ReplicaConfig",
    "ReplicaState",
    "advance_oneopes_round",
    "attempt_replica_swap",
    "can_batch_cross_replica_shoots",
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


def _replica_pair_can_exchange(
    left: ReplicaState,
    right: ReplicaState,
    *,
    energy_fn: Callable[[torch.Tensor], CVValue] | None = None,
) -> bool:
    """Allow isothermal Eq. 3 swaps, or temperature RE when ``energy_fn`` is set."""
    if math.isclose(float(left.config.kbt), float(right.config.kbt)):
        return True
    return energy_fn is not None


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
    """Wrap a shared explore bias with per-replica scale (CV-space tempering).

    When ``inner`` is a :class:`~tps_cofolding.physics.bias.walls.CompositeBias`,
    only the OPES/main factor is raised to ``bias_scale``; static walls stay at
    base ``kBT`` (restraining funnel / z walls must not be tempered).
    """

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
        from tps_cofolding.physics.bias.walls import CompositeBias

        scale = float(self.bias_scale)
        if isinstance(self.inner, CompositeBias):
            main_old = cv_old
            main_new = cv_new
            if isinstance(cv_old, torch.Tensor):
                main_old = cv_old.reshape(-1)[: int(self.inner.main_ndim)]
            if isinstance(cv_new, torch.Tensor):
                main_new = cv_new.reshape(-1)[: int(self.inner.main_ndim)]
            factor = self.inner.main.compute_acceptance_factor(main_old, main_new)
            if not isinstance(factor, torch.Tensor):
                factor = torch.tensor(float(factor), dtype=torch.float64)
            factor = factor ** scale
            for wall in self.inner.walls:
                factor = factor * wall.compute_acceptance_factor(cv_old, cv_new)
            return factor

        factor = self.inner.compute_acceptance_factor(cv_old, cv_new)
        if not isinstance(factor, torch.Tensor):
            factor = torch.tensor(float(factor), dtype=torch.float64)
        return factor ** scale

    def compute_acceptance_factor_batch(
        self,
        cv_old: torch.Tensor,
        cv_new: torch.Tensor,
    ) -> torch.Tensor:
        from tps_cofolding.physics.bias.walls import CompositeBias

        scale = float(self.bias_scale)
        if isinstance(self.inner, CompositeBias):
            # Batch path is explore-only; walls applied per-row if needed.
            main_old = cv_old[..., : int(self.inner.main_ndim)]
            main_new = cv_new[..., : int(self.inner.main_ndim)]
            batch_fn = getattr(self.inner.main, "compute_acceptance_factor_batch", None)
            if batch_fn is None:
                raise RuntimeError(
                    "ScaledExploreBias batch acceptance requires torch OPES main bias",
                )
            factor = batch_fn(main_old, main_new) ** scale
            if self.inner.walls:
                wall_factors = []
                for i in range(int(cv_old.shape[0])):
                    wf = torch.tensor(1.0, dtype=torch.float64)
                    for wall in self.inner.walls:
                        wf = wf * wall.compute_acceptance_factor(cv_old[i], cv_new[i])
                    wall_factors.append(wf)
                factor = factor * torch.stack(wall_factors)
            return factor

        batch_fn = getattr(self.inner, "compute_acceptance_factor_batch", None)
        if batch_fn is None:
            raise RuntimeError(
                "ScaledExploreBias batch acceptance requires torch OPES inner bias",
            )
        factor = batch_fn(cv_old, cv_new)
        return factor ** scale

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
    all_replica_samples: list[ReplicaCVSample]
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
    all_replica_samples: tuple[ReplicaCVSample, ...] = ()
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


def _unwrap_to_composite_bias(
    bias: EnhancedSamplingBias,
) -> "CompositeBias | None":
    from tps_cofolding.physics.bias.walls import CompositeBias

    current: EnhancedSamplingBias | None = bias
    for _ in range(8):
        if current is None:
            return None
        if isinstance(current, CompositeBias):
            return current
        if isinstance(current, ScaledExploreBias):
            current = current.inner
            continue
        if isinstance(current, KbtRescaledBias):
            current = current.inner
            continue
        break
    return None


def _is_plumed_composite_bias(bias: EnhancedSamplingBias) -> bool:
    from tps_cofolding.physics.bias.plumed_composite import PlumedCompositeBias

    return isinstance(bias, PlumedCompositeBias)


def _has_static_funnel_walls(bias: EnhancedSamplingBias) -> bool:
    comp = _unwrap_to_composite_bias(bias)
    return comp is not None and bool(comp.walls)


def _is_composite_bias(bias: EnhancedSamplingBias) -> bool:
    return _is_plumed_composite_bias(bias) or _has_static_funnel_walls(bias)


def _cv_for_shoot_bias(
    bias: EnhancedSamplingBias,
    cv: CVValue,
    *,
    leading_ndim: int | None,
) -> CVValue:
    """Return CV values passed to ``compute_acceptance_factor`` during shoots."""
    if _is_composite_bias(bias):
        return cv
    return _leading_cv_for_bias(cv, leading_ndim=leading_ndim)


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
    if _is_plumed_composite_bias(bias):
        return float(
            bias.evaluate(cv, energy=energy, aux_values=aux_values),  # type: ignore[attr-defined]
        )
    if _has_static_funnel_walls(bias):
        return float(bias.evaluate(cv))  # type: ignore[attr-defined]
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
    if leading_ndim is None:
        return cv
    n_lead = int(leading_ndim)
    if isinstance(cv, torch.Tensor):
        flat = cv.detach().reshape(-1)
        if flat.numel() <= n_lead:
            return cv
        return flat[:n_lead]
    if isinstance(cv, (list, tuple)):
        if len(cv) <= n_lead:
            return cv
        return tuple(cv[:n_lead])
    return cv


def _replica0_explore_bias_kbt(
    replica: ReplicaState,
    cv_fn: Callable[[torch.Tensor], CVValue],
    *,
    mc_step: int,
    leading_ndim: int | None = None,
) -> tuple[tuple[float, ...], float]:
    """Instantaneous bias for reweighting: explore V/kBT plus any auxiliary restraints.

    Auxiliary harmonic umbrellas (``cv_umbrella``) must be included so
    ``log w = explore_bias_kbt (+ path weight)`` recovers the model marginal.
    """
    cv_full = cv_fn(_exchange_terminal(replica.path))
    cv_leading = _leading_cv_for_bias(cv_full, leading_ndim=leading_ndim)
    explore = replica.explore_bias
    bias_kbt = 0.0
    if explore is not None:
        from tps_cofolding.physics.bias.plumed_composite import PlumedCompositeBias

        if isinstance(explore, PlumedCompositeBias):
            bias_kbt = float(explore.evaluate(cv_leading, step=mc_step)) / float(explore.kbt)
        elif hasattr(explore, "evaluate"):
            bias_kbt = evaluate_bias_kbt(explore, cv_leading, mc_step=mc_step)
    for aux in replica.auxiliary_biases:
        if hasattr(aux, "evaluate"):
            v = float(aux.evaluate(cv_full))  # type: ignore[attr-defined]
            kbt_aux = float(getattr(aux, "kbt", getattr(explore, "kbt", 1.0)) or 1.0)
            if kbt_aux <= 0.0:
                raise ValueError(f"auxiliary bias kbt must be positive; got {kbt_aux}")
            bias_kbt += v / kbt_aux
    return _cv_tuple(cv_full), float(bias_kbt)


def _physical_energy_at_terminal(
    replica: ReplicaState,
    energy_fn: Callable[[torch.Tensor], CVValue] | None,
) -> float | None:
    if energy_fn is None:
        return None
    energy_cv = energy_fn(_exchange_terminal(replica.path))
    if isinstance(energy_cv, torch.Tensor):
        return float(energy_cv.reshape(-1)[0].detach().cpu().item())
    return float(energy_cv)


def _path_log_weight_for_sample(
    replica: "ReplicaState",
    *,
    score_tempering: bool = False,
) -> float | None:
    """Rescore path weight at the replica's current ``score_scale`` / ``noise_scale``."""
    if score_tempering or replica.path.has_score_tempering_stats:
        return replica.path.score_tempering_log_weight(float(replica.config.score_scale))
    lpw = float(replica.path.log_path_weight)
    if abs(lpw) > 1e-12 or float(replica.config.noise_scale) != 1.0:
        return lpw
    return None


def _score_tempering_swap_log_path(left: "ReplicaState", right: "ReplicaState") -> float:
    gi = float(left.config.score_scale)
    gj = float(right.config.score_scale)
    if math.isclose(gi, gj, rel_tol=0.0, abs_tol=1e-12):
        return 0.0
    needs_stats = (
        not math.isclose(gi, 1.0, rel_tol=0.0, abs_tol=1e-12)
        or not math.isclose(gj, 1.0, rel_tol=0.0, abs_tol=1e-12)
    )
    if needs_stats:
        if not left.path.has_score_tempering_stats or not right.path.has_score_tempering_stats:
            raise RuntimeError(
                "score-tempering replica exchange requires rescorable path statistics "
                f"when score_scale differs ({gi}, {gj})",
            )
    w_ii = left.path.score_tempering_log_weight(gi)
    w_ij = left.path.score_tempering_log_weight(gj)
    w_ji = right.path.score_tempering_log_weight(gi)
    w_jj = right.path.score_tempering_log_weight(gj)
    return w_ii + w_jj - w_ji - w_ij


def _record_replica_sample(
    replica: ReplicaState,
    cv_fn: Callable[[torch.Tensor], CVValue],
    *,
    replica_idx: int,
    mc_step: int,
    leading_ndim: int | None,
    out: list[ReplicaCVSample],
    energy_fn: Callable[[torch.Tensor], CVValue] | None = None,
    score_tempering: bool = False,
    tempering_mode: str | None = None,
) -> None:
    cv_tuple, bias_kbt = _replica0_explore_bias_kbt(
        replica,
        cv_fn,
        mc_step=mc_step,
        leading_ndim=leading_ndim,
    )
    out.append(
        ReplicaCVSample(
            replica_idx=int(replica_idx),
            mc_step=int(mc_step),
            cv=cv_tuple,
            explore_bias_kbt=float(bias_kbt),
            physical_energy=_physical_energy_at_terminal(replica, energy_fn),
            replica_kbt=float(replica.config.kbt),
            log_path_weight=_path_log_weight_for_sample(
                replica, score_tempering=score_tempering,
            ),
            replica_score_scale=float(replica.config.score_scale),
            tempering_mode=tempering_mode,
        ),
    )


def _record_replica0_sample(
    replica: ReplicaState,
    cv_fn: Callable[[torch.Tensor], CVValue],
    *,
    mc_step: int,
    leading_ndim: int | None,
    out: list[Replica0Sample],
    energy_fn: Callable[[torch.Tensor], CVValue] | None = None,
    score_tempering: bool = False,
    tempering_mode: str | None = None,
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
            physical_energy=_physical_energy_at_terminal(replica, energy_fn),
            replica_kbt=float(replica.config.kbt),
            log_path_weight=_path_log_weight_for_sample(
                replica, score_tempering=score_tempering,
            ),
            replica_score_scale=float(replica.config.score_scale),
            tempering_mode=tempering_mode,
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
            bias_cv = _leading_cv_for_bias(cv, leading_ndim=n_leading)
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
    """Metropolis swap: isothermal Eq. 3, or temperature RE on ``H=U+V``."""
    rng = rng or random.Random()
    kbt_left = float(left.config.kbt)
    kbt_right = float(right.config.kbt)
    x_left = _exchange_terminal(left.path)
    x_right = _exchange_terminal(right.path)

    if not math.isclose(kbt_left, kbt_right):
        if energy_fn is None:
            raise ValueError(
                "Temperature replica exchange (unequal kBT) requires energy_fn; "
                f"got kbt={kbt_left} and {kbt_right}",
            )
        if kbt_left <= 0.0 or kbt_right <= 0.0:
            raise ValueError(
                f"replica kBT must be positive; got {kbt_left} and {kbt_right}",
            )
        # Same Hamiltonian H=U+V for both rungs; β_i = 1/k_B T_i.
        h_left = replica_total_bias(
            left,
            x_left,
            cv_fn=cv_fn,
            energy_fn=energy_fn,
            evaluate_fn=evaluate_fn,
            shared_explore_bias=explore_bias,
            leading_ndim=leading_ndim,
            aux_cv_names=aux_cv_names,
        )
        h_right = replica_total_bias(
            left,
            x_right,
            cv_fn=cv_fn,
            energy_fn=energy_fn,
            evaluate_fn=evaluate_fn,
            shared_explore_bias=explore_bias,
            leading_ndim=leading_ndim,
            aux_cv_names=aux_cv_names,
        )
        beta_left = 1.0 / kbt_left
        beta_right = 1.0 / kbt_right
        log_accept = (beta_left - beta_right) * (h_left - h_right)
    else:
        beta = 1.0 / kbt_left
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

    log_accept += _score_tempering_swap_log_path(left, right)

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


def can_batch_cross_replica_shoots(
    state: OneOPESRunState,
    *,
    n_walkers_per_replica: int = 1,
    energy_fn: Callable[[torch.Tensor], CVValue] | None = None,
    reshuffle_prob: float = 0.0,
) -> bool:
    """True when one round can use a single batched ``generate_suffix``.

    Requires walker dim 1, no energy / multithermal / aux biases, and at least
    two replicas with matching path lengths.

    ``reshuffle_prob`` is accepted for API compatibility but ignored here:
    callers decide per-round whether to reshuffle (which skips batching) vs
    shoot (which may still batch). A nonzero YAML reshuffle rate must not
    disable cross-replica batching on every shoot round.
    """
    del reshuffle_prob  # eligibility is structural; reshuffle is per-round
    if int(n_walkers_per_replica) != 1:
        return False
    if energy_fn is not None:
        return False
    replicas = state.replicas
    if len(replicas) < 2:
        return False
    noise_scales = {float(rep.config.noise_scale) for rep in replicas}
    if len(noise_scales) != 1:
        return False
    score_scales = {float(rep.config.score_scale) for rep in replicas}
    if len(score_scales) != 1:
        return False
    if any(rep.path.has_score_tempering_stats for rep in replicas):
        return False
    L0 = replicas[0].path.n_steps
    for replica in replicas:
        if replica.path.trajectory.shape[1] != 1:
            return False
        if replica.path.n_steps != L0:
            return False
        if replica.multithermal_bias is not None:
            return False
        if replica.auxiliary_biases:
            return False
    return True


def _replica_accept_factors(
    shooting_biases: Sequence[EnhancedSamplingBias | None],
    cv_old: torch.Tensor,
    cv_new: torch.Tensor,
    *,
    leading_ndim: int | None,
) -> torch.Tensor:
    """Per-replica Metropolis factors ``(R,)`` from (possibly scaled) explore biases."""
    r = cv_old.shape[0]
    factors: list[torch.Tensor] = []
    for i in range(r):
        bias = shooting_biases[i]
        if bias is None:
            factors.append(torch.ones((), dtype=torch.float64, device=cv_old.device))
            continue
        old_i = _cv_for_shoot_bias(bias, cv_old[i], leading_ndim=leading_ndim)
        new_i = _cv_for_shoot_bias(bias, cv_new[i], leading_ndim=leading_ndim)
        factor = bias.compute_acceptance_factor(old_i, new_i)
        if not isinstance(factor, torch.Tensor):
            factor = torch.tensor(float(factor), dtype=torch.float64, device=cv_old.device)
        factors.append(factor.reshape(()).to(dtype=torch.float64))
    return torch.stack(factors)


_BATCHED_REPLICA_SHOOT_LOGGED = False
_SHARED_BATCH_DEPOSIT_LOGGED = False


def _shared_scaled_explore_inner(
    replicas: Sequence[ReplicaState],
) -> EnhancedSamplingBias | None:
    """Return the shared OPES inner if every replica uses the same ScaledExploreBias.inner."""
    inners: list[EnhancedSamplingBias] = []
    for rep in replicas:
        bias = rep.explore_bias
        if not isinstance(bias, ScaledExploreBias):
            return None
        inners.append(bias.inner)
    if not inners:
        return None
    first = inners[0]
    if all(inner is first for inner in inners):
        return first
    return None


def _shared_explore_inner(
    replicas: Sequence[ReplicaState],
) -> EnhancedSamplingBias | None:
    """Shared explore bias for CV-tempering (scaled wrappers) or thermal tempering."""
    scaled = _shared_scaled_explore_inner(replicas)
    if scaled is not None:
        return scaled
    biases = [rep.explore_bias for rep in replicas]
    if not biases or any(b is None for b in biases):
        return None
    first = biases[0]
    if first is not None and all(b is first for b in biases):
        return first
    return None


def _leading_cv_tensor(
    cv: CVValue,
    *,
    leading_ndim: int | None,
    device: torch.device | None = None,
) -> torch.Tensor:
    led = _leading_cv_for_bias(cv, leading_ndim=leading_ndim)
    if isinstance(led, torch.Tensor):
        t = led.reshape(-1).to(dtype=torch.float64)
    else:
        t = torch.as_tensor(led, dtype=torch.float64).reshape(-1)
    if device is not None:
        t = t.to(device=device)
    return t


def _deposit_shared_explore_batch(
    replicas: Sequence[ReplicaState],
    *,
    mc_step: int,
    leading_ndim: int | None,
) -> bool:
    """Deposit once into a shared explore bias via ``update_batch``.

    Returns True when deposition was handled (caller must skip per-replica
    ``update``). Uses multi-walker semantics: one pace gate / Zed refresh for
    all replica committed CVs.
    """
    global _SHARED_BATCH_DEPOSIT_LOGGED
    inner = _shared_explore_inner(replicas)
    if inner is None:
        return False

    rows: list[torch.Tensor] = []
    for rep in replicas:
        committed = rep.cv_committed
        if committed is None:
            continue
        rows.append(_leading_cv_tensor(committed, leading_ndim=leading_ndim))
    if not rows:
        return True

    cv_batch = torch.stack(rows, dim=0)
    if not _SHARED_BATCH_DEPOSIT_LOGGED:
        logger.info(
            "OneOPES shared explore deposit via update_batch "
            "(n_replicas=%d, one pace tick per MC round)",
            len(replicas),
        )
        _SHARED_BATCH_DEPOSIT_LOGGED = True

    update_batch = getattr(inner, "update_batch", None)
    if callable(update_batch):
        update_batch(cv_batch, mc_step)
    else:
        # Mock / non-torch shared inners: still one logical deposit call stream.
        for row in cv_batch:
            inner.update(row, mc_step)
    return True


def _shoot_replicas_cross_batched(
    state: OneOPESRunState,
    *,
    mc_step: int,
    kernel: TPSForwardKernel,
    cv_fn: Callable[[torch.Tensor], CVValue],
    rng: random.Random,
    basin_fn: Callable[[torch.Tensor], bool] | None,
    reactivity_fn: Callable[[list[float]], bool] | None,
    leading_ndim: int | None,
    shoot_min_frac: float = 0.0,
) -> None:
    """One shared shoot index ``k``; one batched suffix for all replicas."""
    global _BATCHED_REPLICA_SHOOT_LOGGED
    replicas = state.replicas
    r = len(replicas)
    shared_deposit = _shared_explore_inner(replicas) is not None
    if not _BATCHED_REPLICA_SHOOT_LOGGED:
        logger.info(
            "OneOPES: batching cross-replica generate_suffix (n_replicas=%d, shared shoot index)",
            r,
        )
        _BATCHED_REPLICA_SHOOT_LOGGED = True
    L = replicas[0].path.n_steps
    k = (
        _sample_shoot_index(L, rng, shoot_min_frac=shoot_min_frac)
        if L > 1
        else max(L, 0)
    )

    x_k = torch.cat([rep.path.trajectory[k] for rep in replicas], dim=0)  # (R, N, 3)
    suffix = kernel.generate_suffix(x_k, start_step=k)
    if suffix.trajectory.shape[1] != r:
        raise RuntimeError(
            f"batched generate_suffix returned walker dim {suffix.trajectory.shape[1]} "
            f"!= n_replicas {r}",
        )

    shooting_biases = [
        _shooting_bias_for_replica(rep, rep.explore_bias) for rep in replicas
    ]

    # Shared sigma ladder for this k (identical schedule across replicas).
    suffix_sigmas = _sigmas_list(suffix)
    prefix_sigmas = _sigmas_list(replicas[0].path)
    candidate_sigmas = _splice_sigmas_list(prefix_sigmas, suffix_sigmas, k)
    reactive = _is_reactive(
        candidate_sigmas,
        sigma_a_range=_DEFAULT_SIGMA_A,
        sigma_b_range=_DEFAULT_SIGMA_B,
        reactivity_fn=reactivity_fn,
    )

    cv_old_list: list[torch.Tensor] = []
    for rep, bias in zip(replicas, shooting_biases, strict=True):
        if bias is None:
            cv_old_list.append(torch.zeros(1, device=x_k.device, dtype=torch.float64))
            continue
        needs_full = _is_composite_bias(bias)
        if rep.cv_committed is None:
            rep.cv_committed = cv_fn(rep.path.terminal)
        elif needs_full:
            flat = rep.cv_committed.reshape(-1) if isinstance(
                rep.cv_committed, torch.Tensor,
            ) else torch.as_tensor(rep.cv_committed).reshape(-1)
            if int(flat.numel()) <= int(leading_ndim or 0):
                rep.cv_committed = cv_fn(rep.path.terminal)
        cv_t = rep.cv_committed
        if not isinstance(cv_t, torch.Tensor):
            cv_t = torch.as_tensor(cv_t, dtype=torch.float64, device=x_k.device)
        cv_old_list.append(cv_t.reshape(-1).to(device=x_k.device, dtype=torch.float64))
    cv_old = torch.stack(cv_old_list, dim=0)

    if not reactive:
        for r_idx, (rep, bias) in enumerate(zip(replicas, shooting_biases, strict=True)):
            if bias is not None and not shared_deposit:
                bias.update(
                    _leading_cv_for_bias(cv_old[r_idx], leading_ndim=leading_ndim),
                    mc_step,
                )
            _record_shoot_event(
                state,
                mc_step=mc_step,
                replica_idx=r_idx,
                accepted=False,
                log_ratio=float("-inf"),
            )
        if shared_deposit:
            _deposit_shared_explore_batch(
                replicas,
                mc_step=mc_step,
                leading_ndim=leading_ndim,
            )
        return

    candidates: list[TPSPath] = []
    for r_idx, rep in enumerate(replicas):
        suffix_i = batched_suffix_for_replica(suffix, r_idx)
        candidates.append(_splice_path(rep.path, suffix_i, k))

    cand_terminals = torch.cat([c.terminal for c in candidates], dim=0)  # (R, N, 3)
    basin_ok = [True] * r
    if basin_fn is not None:
        basin_ok = [bool(basin_fn(cand_terminals[i : i + 1])) for i in range(r)]

    any_bias = any(b is not None for b in shooting_biases)
    accepted_mask = list(basin_ok)
    log_ratios = [0.0 if ok else float("-inf") for ok in basin_ok]
    cv_new: torch.Tensor | None = None
    if any_bias:
        cv_new = _cv_batch(cv_fn, cand_terminals)
        factors = _replica_accept_factors(
            shooting_biases,
            cv_old,
            cv_new,
            leading_ndim=leading_ndim,
        )
        metro, log_ratios = _metropolis_mask(factors, rng)
        accepted_mask = [bool(metro[i] and basin_ok[i]) for i in range(r)]

    for r_idx, rep in enumerate(replicas):
        accepted = bool(accepted_mask[r_idx])
        bias = shooting_biases[r_idx]
        if accepted:
            rep.path = candidates[r_idx]
            if bias is not None and cv_new is not None:
                rep.cv_committed = cv_new[r_idx]
        if bias is not None and not shared_deposit:
            committed = rep.cv_committed
            if committed is None:
                committed = cv_old[r_idx]
            if isinstance(committed, torch.Tensor):
                bias.update(
                    _leading_cv_for_bias(committed, leading_ndim=leading_ndim),
                    mc_step,
                )
            else:
                bias.update(committed, mc_step)
        _record_shoot_event(
            state,
            mc_step=mc_step,
            replica_idx=r_idx,
            accepted=accepted,
            log_ratio=log_ratios[r_idx],
        )
    if shared_deposit:
        _deposit_shared_explore_batch(
            replicas,
            mc_step=mc_step,
            leading_ndim=leading_ndim,
        )


def _record_shoot_event(
    state: OneOPESRunState,
    *,
    mc_step: int,
    replica_idx: int,
    accepted: bool,
    log_ratio: float | None,
    n_walkers: int = 1,
    move: str = "shoot",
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
            "move": str(move),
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
    energy_fn: Callable[[torch.Tensor], CVValue] | None = None,
    score_tempering: bool = False,
    tempering_mode: str | None = None,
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
        energy_fn=energy_fn,
        score_tempering=score_tempering,
        tempering_mode=tempering_mode,
    )
    if len(state.replicas) > 1:
        for r_idx, replica in enumerate(state.replicas):
            _record_replica_sample(
                replica,
                cv_fn,
                replica_idx=r_idx,
                mc_step=mc_step,
                leading_ndim=leading_ndim,
                out=state.all_replica_samples,
                energy_fn=energy_fn,
                score_tempering=score_tempering,
                tempering_mode=tempering_mode,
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
        all_replica_samples=tuple(state.all_replica_samples),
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
    score_tempering: bool = False,
    noise_tempering: bool = False,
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
        if score_tempering:
            init_paths = tuple(
                kernel.generate_path(
                    batch_size=W,
                    score_scale=float(cfg.score_scale),
                )
                for cfg in configs
            )
        elif noise_tempering:
            init_paths = tuple(
                kernel.generate_path(
                    batch_size=W,
                    noise_scale=float(cfg.noise_scale),
                )
                for cfg in configs
            )
        else:
            init_paths = tuple(kernel.generate_path(batch_size=W) for _ in configs)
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
        all_replica_samples=[],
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
    shoot_min_frac: float = 0.0,
    path_mh_log_ratio_fn: Callable[[Any, Any, int], float] | None = None,
    score_tempering: bool = False,
    tempering_mode: str | None = None,
) -> None:
    """Advance OneOPES by exactly one MC round at absolute ``mc_step``."""
    if exchange_interval < 0:
        raise ValueError("exchange_interval must be >= 0")
    expected = state.completed_round + 1
    if mc_step != expected:
        raise ValueError(
            f"mc_step {mc_step} must equal completed_round + 1 ({expected})",
        )

    n_replicas = len(state.replicas)
    W = int(n_walkers_per_replica)
    shared_for_exchange = explore_bias if shared_explore else None
    do_reshuffle = float(reshuffle_prob) > 0.0 and rng.random() < float(reshuffle_prob)
    shared_deposit = _shared_explore_inner(state.replicas) is not None

    if (
        not do_reshuffle
        and path_mh_log_ratio_fn is None
        and can_batch_cross_replica_shoots(
            state,
            n_walkers_per_replica=W,
            energy_fn=energy_fn,
        )
    ):
        _shoot_replicas_cross_batched(
            state,
            mc_step=mc_step,
            kernel=kernel,
            cv_fn=cv_fn,
            rng=rng,
            basin_fn=basin_fn,
            reactivity_fn=reactivity_fn,
            leading_ndim=leading_ndim,
            shoot_min_frac=shoot_min_frac,
        )
    else:
        move_name = "reshuffle" if do_reshuffle else "shoot"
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
                    reshuffle=do_reshuffle,
                    shoot_min_frac=shoot_min_frac,
                    deposit_bias=not shared_deposit,
                    path_mh_log_ratio_fn=path_mh_log_ratio_fn,
                    noise_scale=float(replica.config.noise_scale),
                    score_scale=float(replica.config.score_scale),
                )
                _record_shoot_event(
                    state,
                    mc_step=mc_step,
                    replica_idx=r_idx,
                    accepted=accepted,
                    log_ratio=log_ratio,
                    move=move_name,
                )
            else:
                # Walker batches sample reshuffle inside run_tps_walkers.
                replica.path, _, _ = run_tps_walkers(
                    kernel,
                    W,
                    init_path=replica.path,
                    n_rounds=1,
                    opes_bias=shooting_bias,
                    cv_fn=cv_fn,
                    basin_fn=basin_fn,
                    reactivity_fn=reactivity_fn,
                    reshuffle_prob=(1.0 if do_reshuffle else float(reshuffle_prob)),
                    mc_step_start=mc_step - 1,
                    rng=rng,
                    energy_fn=energy_fn,
                    shoot_min_frac=shoot_min_frac,
                )
                if exp_bias is not None:
                    replica.cv_committed = _cv_batch(cv_fn, replica.path.terminal)
                _record_shoot_event(
                    state,
                    mc_step=mc_step,
                    replica_idx=r_idx,
                    accepted=True,
                    log_ratio=None,
                    n_walkers=W,
                    move=move_name,
                )
        if shared_deposit and W == 1:
            _deposit_shared_explore_batch(
                state.replicas,
                mc_step=mc_step,
                leading_ndim=leading_ndim,
            )

    if exchange_interval > 0 and mc_step % exchange_interval == 0:
        for pair_start in _exchange_pair_starts(n_replicas, exchange_round=state.exchange_round):
            left = state.replicas[pair_start]
            right = state.replicas[pair_start + 1]
            if not _replica_pair_can_exchange(left, right, energy_fn=energy_fn):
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
        energy_fn=energy_fn,
        score_tempering=score_tempering,
        tempering_mode=tempering_mode,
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
    shoot_min_frac: float = 0.0,
    hooks: RoundHooks | None = None,
    path_mh_log_ratio_fn: Callable[[Any, Any, int], float] | None = None,
    score_tempering: bool = False,
    tempering_mode: str | None = None,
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
        round_t0 = time.perf_counter()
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
            shoot_min_frac=shoot_min_frac,
            path_mh_log_ratio_fn=path_mh_log_ratio_fn,
            score_tempering=score_tempering,
            tempering_mode=tempering_mode,
        )
        if hooks is not None:
            hooks.after_round(state, rng)
        elapsed_s = time.perf_counter() - round_t0
        if mc_step <= 3 or mc_step % 10 == 0 or mc_step % 100 == 0:
            prog = state.progress
            if len(state.replicas) > 1:
                logger.info(
                    "OneOPES MC round %d done in %.1fs "
                    "(n_shoot=%d accepted=%d n_exchange=%d "
                    "replica0_samples=%d all_replica_samples=%d)",
                    mc_step,
                    elapsed_s,
                    prog.n_shoot,
                    prog.n_shoot_accepted,
                    prog.n_exchange,
                    len(state.replica0_samples),
                    len(state.all_replica_samples),
                )
            else:
                logger.info(
                    "OneOPES MC round %d done in %.1fs "
                    "(n_shoot=%d accepted=%d n_exchange=%d replica0_samples=%d)",
                    mc_step,
                    elapsed_s,
                    prog.n_shoot,
                    prog.n_shoot_accepted,
                    prog.n_exchange,
                    len(state.replica0_samples),
                )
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
    shoot_min_frac: float = 0.0,
    initial_state: OneOPESRunState | None = None,
    hooks: RoundHooks | None = None,
    path_mh_log_ratio_fn: Callable[[Any, Any, int], float] | None = None,
    score_tempering: bool = False,
    noise_tempering: bool = False,
    tempering_mode: str | None = None,
) -> OneOPESResult:
    """Run N parallel TPS paths with per-replica local bias stacks and periodic swaps."""
    if exchange_interval < 0:
        raise ValueError("exchange_interval must be >= 0")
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
            score_tempering=score_tempering,
            noise_tempering=noise_tempering,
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
        shoot_min_frac=shoot_min_frac,
        hooks=hooks,
        path_mh_log_ratio_fn=path_mh_log_ratio_fn,
        score_tempering=score_tempering,
        tempering_mode=tempering_mode,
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
    shoot_min_frac: float = 0.0,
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
        shoot_min_frac=shoot_min_frac,
        hooks=hooks,
    )
    return _oneopes_result_from_state(
        state,
        explore_bias=explore_bias,
        shared_explore=shared_explore,
    )
