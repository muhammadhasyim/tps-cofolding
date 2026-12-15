"""OneOPES-style TPS replica exchange (per-replica local bias stacks)."""

from __future__ import annotations

import inspect
import logging
import math
import os
import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np
import torch

from tps_cofolding.evaluation.tps.kernel import TPSForwardKernel, TPSPath
from tps_cofolding.evaluation.tps.particle_gibbs import (
    csmc_replica_chunk_size,
    csmc_suffix_update_batch,
    format_csmc_cohort_log,
    partition_csmc_cohorts,
    require_csmc_split_wired,
    resolve_replica_particle_n,
)

if TYPE_CHECKING:
    from tps_cofolding.physics.bias.walls import CompositeBias
from tps_cofolding.evaluation.tps.loop import (
    ShootIndexConfig,
    _cv_batch,
    _device_uniforms,
    _metropolis_mask,
    _path_stat_sums,
    _sample_shoot_index,
    _sigmas_list,
    _splice_path,
    _splice_sigmas_list,
    batched_suffix_for_replica,
    concat_paths_along_batch,
    run_tps_walkers,
    tps_step,
)
from tps_cofolding.evaluation.tps.deposit_journal import (
    DepositRecord,
    ExpandedObservationRecord,
    MultithermalObservationRecord,
    append_deposit_records,
    append_expanded_observation_records,
    append_multithermal_observation_records,
)
from tps_cofolding.evaluation.tps.oneopes_fes import (
    PATH_STAT_FIELDS,
    Replica0Sample,
    ReplicaCVSample,
)
from tps_cofolding.physics.cv.eval_context import collecting_samples
from tps_cofolding.evaluation.tps.phase_timing import (
    get_round_timer,
    notify_round_complete,
    record_host_read,
)
from tps_cofolding.evaluation.tps.replica_config import RegrowExchangeConfig, ReplicaConfig
from tps_cofolding.evaluation.tps.structure_dump import (
    StructureDumpRuntime,
    snapshot_structures_dir,
    write_all_walker_snapshot,
)
from tps_cofolding.physics.bias import CVValue, EnhancedSamplingBias
from tps_cofolding.physics.bias.introspection import (
    as_composite_kernel_expanded_bias,
    as_composite_oneopes_bias,
    as_expanded_score_pt_bias,
)
from tps_cofolding.physics.bias.reweighting import evaluate_bias_kbt
from tps_cofolding.physics.tilt import (
    drift_shift_scale,
    joint_tempering_log_weight_from_sum_tensors,
    joint_tempering_log_weight_from_sums,
)

logger = logging.getLogger(__name__)

__all__ = [
    "OneOPESProgress",
    "OneOPESResult",
    "OneOPESRunState",
    "RoundHooks",
    "ScaledExploreBias",
    "Replica0Sample",
    "ReplicaCVSample",
    "RegrowExchangeConfig",
    "ReplicaConfig",
    "ReplicaState",
    "advance_oneopes_round",
    "attempt_replica_swap",
    "attempt_replica_swaps_batched",
    "batched_deposit_slots",
    "can_batch_cross_replica_shoots",
    "cross_replica_shoot_batch_cap",
    "deposit_bias_buckets",
    "exchange_pair_proposals",
    "group_slots",
    "pair_uses_terminal_reshoot",
    "replica_swap_log_accepts",
    "format_live_cv_snapshot",
    "format_mc_round_progress",
    "init_oneopes_state",
    "replica_total_bias",
    "slot_group_indices",
    "run_oneopes",
    "run_oneopes_batched",
    "run_oneopes_distributed_worker",
]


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
                # One vectorized call per wall over all R rows, instead of an
                # R-row Python loop calling the scalar per-row
                # `compute_acceptance_factor` once per (row, wall) pair.
                wall_factor = torch.ones_like(factor)
                for wall in self.inner.walls:
                    wall_factor = wall_factor * wall.compute_acceptance_factor_batch(
                        cv_old, cv_new,
                    )
                factor = factor * wall_factor
            return factor

        batch_fn = getattr(self.inner, "compute_acceptance_factor_batch", None)
        if batch_fn is None:
            raise RuntimeError(
                "ScaledExploreBias batch acceptance requires torch OPES inner bias",
            )
        factor = batch_fn(cv_old, cv_new)
        return factor ** scale

    def evaluate_batch(self, cv: torch.Tensor) -> torch.Tensor:
        """``bias_scale * V(cv)`` on ``(P, D)`` CVs, shape ``(P,)``.

        Uses the inner ``evaluate_batch`` when present (torch OPES). Mocks and
        other scalar inners fall back to stacked ``evaluate``.
        """
        from tps_cofolding.physics.bias.walls import CompositeBias

        scale = float(self.bias_scale)
        if isinstance(self.inner, CompositeBias):
            main_cv = cv[..., : int(self.inner.main_ndim)]
            ev = getattr(self.inner.main, "evaluate_batch", None)
            if callable(ev):
                val = ev(main_cv) * scale
            else:
                val = torch.stack(
                    [
                        _as_bias_value_tensor(self.inner.main.evaluate(main_cv[i]), device=cv.device)
                        * scale
                        for i in range(int(cv.shape[0]))
                    ],
                )
            if self.inner.walls:
                # One vectorized call per wall over all R rows, instead of an
                # R-row Python loop.
                wall_sum = torch.zeros_like(val)
                for wall in self.inner.walls:
                    wall_sum = wall_sum + wall.evaluate_batch(cv).to(
                        dtype=val.dtype, device=val.device,
                    )
                val = val + wall_sum
            return val
        ev = getattr(self.inner, "evaluate_batch", None)
        if callable(ev):
            return ev(cv) * scale
        return torch.stack(
            [
                _as_bias_value_tensor(self.inner.evaluate(cv[i]), device=cv.device) * scale
                for i in range(int(cv.shape[0]))
            ],
        )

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
    """One walker's TPS path and thermodynamic target.

    Under ``replicas.mode: mw`` several of these share a rung: they carry the
    same ``config`` and the same ``explore_bias`` object, and ``group_idx``
    records which rung that is. Every other mode gives each rung one walker, so
    a slot and a rung coincide and ``group_idx`` is just the list position.
    """

    config: ReplicaConfig
    path: TPSPath
    cv_committed: CVValue | None = None
    explore_bias: EnhancedSamplingBias | None = None
    auxiliary_biases: tuple[EnhancedSamplingBias, ...] = field(default_factory=tuple)
    #: Ladder rung this walker belongs to. ``None`` means "my own rung", which
    #: is what every single-walker-per-rung mode wants.
    group_idx: int | None = None
    #: Position within the rung, for sample provenance only. Walkers in a group
    #: are exchangeable, so nothing about the dynamics may depend on this.
    walker_idx: int = 0


@dataclass
class OneOPESProgress:
    """Aggregated OneOPES move counters (shoot + exchange)."""

    n_shoot: int
    n_shoot_accepted: int
    n_exchange: int
    n_exchange_accepted: int
    per_replica: list[dict[str, int]]
    #: Rounds in which the local-move stage (shoot or reshuffle) actually ran.
    n_local_rounds: int = 0
    #: Rounds in which the exchange sweep and/or the regrow sweep actually
    #: ran (incremented once per round even if both fired, e.g. under
    #: ``move_schedule="composed"``).
    n_exchange_rounds: int = 0


@dataclass
class OneOPESRunState:
    """Checkpointable replica-exchange runner state between MC rounds."""

    replicas: list[ReplicaState]
    completed_round: int
    exchange_round: int
    replica0_terminals: list[torch.Tensor]
    replica0_samples: list[Replica0Sample]
    all_replica_samples: list[ReplicaCVSample]
    progress: OneOPESProgress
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
    #: Adaptive pCN correlation. Persisted with bias state, not the fingerprint.
    pcn_rho_controller: Any | None = None


@runtime_checkable
class RoundHooks(Protocol):
    """Optional callbacks invoked around each replica-exchange MC round."""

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
    #: Copied off the run state so end-of-run FES writers, which only ever see
    #: the result, can build the same composite and multithermal leaves the
    #: per-checkpoint writers build from the live state.
    deposit_journal: list[DepositRecord] = field(default_factory=list)
    multithermal_journal: list[MultithermalObservationRecord] = field(
        default_factory=list,
    )


def _side_effect_free_evaluate(
    bias: EnhancedSamplingBias,
    cv: CVValue,
) -> float:
    """Evaluate bias at ``cv`` without depositing kernels or advancing PACE."""
    if hasattr(bias, "evaluate"):
        return float(bias.evaluate(cv))  # type: ignore[attr-defined]
    raise TypeError(f"bias {type(bias)!r} has no side-effect-free evaluate()")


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


def _bias_uses_full_cv(bias: EnhancedSamplingBias) -> bool:
    """True when evaluate/update must see dump extras (walls or MultiCV aux)."""
    if _is_composite_bias(bias):
        return True
    from tps_cofolding.physics.bias.slice_cv_bias import SliceCVBias

    return isinstance(bias, SliceCVBias)


def _cv_for_shoot_bias(
    bias: EnhancedSamplingBias,
    cv: CVValue,
    *,
    leading_ndim: int | None,
) -> CVValue:
    """Return CV values passed to ``compute_acceptance_factor`` during shoots."""
    if _bias_uses_full_cv(bias):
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


def _path_weight_surrogate(
    path: TPSPath,
    score_scale: float,
    noise_scale: float,
) -> float:
    """Scalar energy analogue ``u = -log W`` at ``(score_scale, noise_scale)``."""
    return -float(
        joint_tempering_log_weight_from_sums(
            _path_stat_sums(path),
            score_scale=float(score_scale),
            noise_scale=float(noise_scale),
        ),
    )


def _bias_energy(
    bias: EnhancedSamplingBias | None,
    cv: CVValue | None,
    *,
    energy: float | None = None,
    aux_values: dict[str, float] | None = None,
    evaluate_fn: Callable[[EnhancedSamplingBias, CVValue], float] | None = None,
    sums: Any | None = None,
) -> float:
    if bias is None or cv is None:
        return 0.0
    composite = as_composite_oneopes_bias(bias)
    if composite is not None:
        return float(composite.evaluate(cv, sums=sums))
    if _is_plumed_composite_bias(bias):
        return float(
            bias.evaluate(cv, energy=energy, aux_values=aux_values),  # type: ignore[attr-defined]
        )
    if _has_static_funnel_walls(bias):
        return float(bias.evaluate(cv))  # type: ignore[attr-defined]
    if evaluate_fn is not None:
        return float(evaluate_fn(bias, cv))
    return _side_effect_free_evaluate(bias, cv)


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


def _leading_cv_for_bias(
    cv: CVValue,
    *,
    leading_ndim: int | None,
) -> CVValue:
    if leading_ndim is None:
        return cv
    n_lead = int(leading_ndim)
    if isinstance(cv, torch.Tensor):
        if cv.ndim >= 2:
            if int(cv.shape[-1]) <= n_lead:
                return cv
            return cv[..., :n_lead]
        flat = cv.detach().reshape(-1)
        if flat.numel() <= n_lead:
            return cv
        return flat[:n_lead]
    if isinstance(cv, (list, tuple)):
        if len(cv) <= n_lead:
            return cv
        return tuple(cv[:n_lead])
    return cv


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


def _can_batch_initial_seeding(
    configs: Sequence[ReplicaConfig],
    *,
    n_walkers_per_replica: int,
) -> bool:
    """True when initial paths can be seeded in one cross-replica launch."""
    if int(n_walkers_per_replica) != 1:
        return False
    if len(configs) < 2:
        return False
    noise_scales = {float(cfg.noise_scale) for cfg in configs}
    return len(noise_scales) == 1


def _seed_initial_paths(
    kernel: TPSForwardKernel,
    configs: Sequence[ReplicaConfig],
    *,
    n_walkers_per_replica: int,
) -> tuple[TPSPath, ...]:
    """Generate one initial path per slot, batching when eligible."""
    W = int(n_walkers_per_replica)
    n_replicas = len(configs)
    if _can_batch_initial_seeding(configs, n_walkers_per_replica=W):
        score_scale, noise_scale = _rung_scale_tensors(configs, device=kernel.device)
        batched = _generate_path_chunked(
            kernel,
            batch_size=n_replicas,
            score_scale=score_scale,
            noise_scale=noise_scale,
        )
        if batched.trajectory.shape[1] != n_replicas:
            raise RuntimeError(
                f"batched initial generate_path returned walker dim "
                f"{batched.trajectory.shape[1]} != n_replicas {n_replicas}",
            )
        return tuple(
            batched_suffix_for_replica(batched, r_idx) for r_idx in range(n_replicas)
        )
    return tuple(
        kernel.generate_path(batch_size=W, **_sampler_tempering_kwargs(cfg))
        for cfg in configs
    )


def _sampler_tempering_kwargs(config: ReplicaConfig) -> dict[str, float]:
    """Knobs to hand the sampler for this rung, omitting the untempered ones.

    An omitted knob is the sampler default, so a fixed-variance rung keeps its
    historical single-``score_scale`` call shape. A rung that tempers the
    variance must state ``gamma`` too: the sampler's default ``gamma = 1`` means
    a drift shift of ``c^2 - 1``, so passing ``noise_scale`` alone would move the
    drift as well as the variance.
    """
    gamma, c = config.tempering_params
    kwargs: dict[str, float] = {}
    if abs(c - 1.0) > 1e-15:
        kwargs["noise_scale"] = c
        kwargs["score_scale"] = gamma
    elif abs(drift_shift_scale(score_scale=gamma, noise_scale=c)) > 1e-15:
        kwargs["score_scale"] = gamma
    return kwargs


def _shoot_tempering_kwargs(config: ReplicaConfig) -> dict[str, float]:
    """Both knobs, resolved. ``run_tps`` always takes them, unlike the kernels."""
    gamma, c = config.tempering_params
    return {"score_scale": gamma, "noise_scale": c}


def _rung_scale_tensors(
    configs: Sequence[ReplicaConfig],
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resolved ``(gamma, c)`` of each rung as ``(R,)`` float64 tensors.

    The raw ``score_scale`` field is not the sampler's ``gamma`` under
    ``preset: noise``: it stays 1 while ``gamma = 1 / c^2``. A batched launch
    fed the raw field draws a noise rung with the mean shift ``c^2 - 1`` that
    its swap weights assume absent.
    """
    params = [cfg.tempering_params for cfg in configs]
    return (
        torch.tensor([float(g) for g, _ in params], device=device, dtype=torch.float64),
        torch.tensor([float(c) for _, c in params], device=device, dtype=torch.float64),
    )


def _path_log_weight_for_sample(
    replica: "ReplicaState",
    *,
    score_tempering: bool = False,
) -> float | None:
    """Rescore the path weight at this replica's resolved ``(gamma, c)``."""
    gamma, c = replica.config.tempering_params
    if score_tempering or replica.path.has_score_tempering_stats:
        return replica.path.joint_tempering_log_weight(
            score_scale=gamma, noise_scale=c,
        )
    if replica.path.has_joint_tempering_stats:
        return replica.path.joint_tempering_log_weight(
            score_scale=gamma, noise_scale=c,
        )
    # Path predates the joint statistics: fall back to the accumulated
    # per-step variance channel, which is what those runs recorded.
    lpw = float(replica.path.log_path_weight)
    if abs(lpw) > 1e-12 or abs(c - 1.0) > 1e-12:
        return lpw
    return None


def _path_stat_fields(replica: "ReplicaState") -> dict[str, float | None]:
    """Persist the path's ``(E, L, Q, D)`` sums onto the sample record.

    The collapsed ``log_path_weight`` only scores the path at the rung that
    generated it. Carrying the four sums instead lets a downstream estimator
    rescore the same sample at every other rung, which is what a multi-state
    estimator needs and what no amount of post-processing can recover once the
    :class:`TPSPath` is discarded.
    """
    sums = replica.path.stat_sums()
    if sums is None:
        return dict.fromkeys(PATH_STAT_FIELDS)
    return {
        "path_eps_quadratic": sums.eps_quadratic,
        "path_score_linear": sums.linear,
        "path_score_quadratic": sums.quadratic,
        "path_noise_dof": sums.noise_dof,
    }


def _assert_tempering_swap_stats(left: "ReplicaState", right: "ReplicaState") -> None:
    """Raise if a neighbour pair is missing the stats the cross term needs."""
    gi, ci = left.config.tempering_params
    gj, cj = right.config.tempering_params
    if math.isclose(gi, gj, rel_tol=0.0, abs_tol=1e-12) and math.isclose(
        ci, cj, rel_tol=0.0, abs_tol=1e-12,
    ):
        return
    needs_variance_stats = any(abs(c - 1.0) > 1e-15 for c in (ci, cj))
    needs_drift_stats = any(
        abs(drift_shift_scale(score_scale=g, noise_scale=c)) > 1e-15
        for g, c in ((gi, ci), (gj, cj))
    )
    for name, state in (("left", left), ("right", right)):
        if needs_variance_stats and not state.path.has_joint_tempering_stats:
            raise RuntimeError(
                f"replica exchange across noise scales needs {name} path "
                "step_eps_quadratic / step_noise_dof; got none "
                f"(rungs ({gi}, {ci}) and ({gj}, {cj}))",
            )
        if needs_drift_stats and not state.path.has_score_tempering_stats:
            raise RuntimeError(
                f"replica exchange across drift shifts needs {name} path "
                "step_score_linear / step_score_quadratic; got none "
                f"(rungs ({gi}, {ci}) and ({gj}, {cj}))",
            )


def _tempering_swap_log_path(left: "ReplicaState", right: "ReplicaState") -> float:
    """``W_i(X_i) + W_j(X_j) - W_i(X_j) - W_j(X_i)`` across two joint rungs.

    Valid across differing ``c`` because ``attempt_replica_swap`` exchanges whole
    :class:`TPSPath` objects, i.e. the extended state ``(X, eta)``, so each
    weight is a rescoring of a frozen noise realisation rather than a change of
    variables through the Heun map.
    """
    gi, ci = left.config.tempering_params
    gj, cj = right.config.tempering_params
    if math.isclose(gi, gj, rel_tol=0.0, abs_tol=1e-12) and math.isclose(
        ci, cj, rel_tol=0.0, abs_tol=1e-12,
    ):
        return 0.0
    _assert_tempering_swap_stats(left, right)

    def _w(state: "ReplicaState", gamma: float, c: float) -> float:
        return state.path.joint_tempering_log_weight(score_scale=gamma, noise_scale=c)

    return (
        _w(left, gi, ci)
        + _w(right, gj, cj)
        - _w(right, gi, ci)
        - _w(left, gj, cj)
    )


def _score_tempering_swap_log_path(left: "ReplicaState", right: "ReplicaState") -> float:
    """Fixed-variance alias kept so the ``c = 1`` path stays exercised by name."""
    return _tempering_swap_log_path(left, right)


def _conditioning_swap_log_path(
    left: "ReplicaState",
    right: "ReplicaState",
    *,
    path_density_fn: Callable[..., float] | None = None,
) -> float:
    """Level-A/B cross-conditioning RN correction for replica exchange.

    ``Δlog W_cond = log P^{c_i}(X_j) + log P^{c_j}(X_i)
                    - log P^{c_i}(X_i) - log P^{c_j}(X_j)``

    When ``conditioning_id`` matches (or ``path_density_fn`` is None), returns 0.
    Cross terms cost ``2L`` denoiser calls when ``path_density_fn`` is supplied.
    """
    ci = str(getattr(left.config, "conditioning_id", "full_msa"))
    cj = str(getattr(right.config, "conditioning_id", "full_msa"))
    if ci == cj:
        return 0.0
    if path_density_fn is None:
        raise RuntimeError(
            "cross-conditioning replica exchange requires path_density_fn when "
            f"conditioning_id differs ({ci!r} vs {cj!r})",
        )
    # Own-terms may be cached on the path; cross terms always need evaluation.
    log_pii = path_density_fn(left.path, conditioning_id=ci)
    log_pjj = path_density_fn(right.path, conditioning_id=cj)
    log_pij = path_density_fn(left.path, conditioning_id=cj)   # X_i under c_j
    log_pji = path_density_fn(right.path, conditioning_id=ci)  # X_j under c_i
    return float(log_pij + log_pji - log_pii - log_pjj)


def _unwrap_opes_bias(bias: Any) -> Any:
    """Return the underlying :class:`TorchOPESBias` if wrapped."""
    from tps_cofolding.physics.bias.walls import CompositeBias

    cur = bias
    if isinstance(cur, ScaledExploreBias):
        cur = cur.inner
    if isinstance(cur, CompositeBias):
        cur = cur.main
    return cur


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
    composite = as_composite_oneopes_bias(replica.explore_bias)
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
    frozen_total = None if frozen is None else float(frozen) + float(mt_kbt)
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
    composite = as_composite_oneopes_bias(replica.explore_bias)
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
    frozen_total = None if frozen is None else float(frozen) + float(mt_kbt)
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


def replica_total_bias(
    replica: ReplicaState,
    x: torch.Tensor,
    *,
    cv_fn: Callable[[torch.Tensor], CVValue],
    evaluate_fn: Callable[[EnhancedSamplingBias, CVValue], float] | None = None,
    shared_explore_bias: EnhancedSamplingBias | None = None,
    leading_ndim: int | None = None,
    aux_cv_names: tuple[str, ...] = (),
    path: TPSPath | None = None,
) -> float:
    """Return V_i^TOT(x) (explore + auxiliary) for isothermal OneOPES Eq. 3 exchange."""
    sums = None if path is None else _path_stat_sums(path)
    return _replica_total_bias_from_cv(
        replica,
        cv_fn(x),
        evaluate_fn=evaluate_fn,
        shared_explore_bias=shared_explore_bias,
        leading_ndim=leading_ndim,
        aux_cv_names=aux_cv_names,
        sums=sums,
    )


def _replica_total_bias_from_cv(
    replica: ReplicaState,
    cv: CVValue,
    *,
    evaluate_fn: Callable[[EnhancedSamplingBias, CVValue], float] | None = None,
    shared_explore_bias: EnhancedSamplingBias | None = None,
    leading_ndim: int | None = None,
    aux_cv_names: tuple[str, ...] = (),
    sums: Any | None = None,
) -> float:
    """``replica_total_bias`` after the CV of ``x`` has already been evaluated."""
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
        if _bias_uses_full_cv(bias):
            bias_cv = cv
        else:
            bias_cv = _leading_cv_for_bias(cv, leading_ndim=n_leading)
        total += _bias_energy(
            bias,
            bias_cv,
            aux_values=aux_values,
            evaluate_fn=evaluate_fn,
            sums=sums,
        )
    return total


def slot_group_indices(replicas: Sequence[ReplicaState]) -> tuple[int, ...]:
    """Ladder rung of each walker, in slot order.

    A walker with no ``group_idx`` is its own rung, so the fallback is the slot
    position. That keeps every single-walker mode on exactly the indices it used
    before groups existed.
    """
    return tuple(
        int(rep.group_idx) if rep.group_idx is not None else int(i)
        for i, rep in enumerate(replicas)
    )


def group_slots(replicas: Sequence[ReplicaState]) -> tuple[tuple[int, ...], ...]:
    """Slot indices belonging to each rung, in ladder order.

    Raises when the layout is not group-major and contiguous. That ordering is
    not cosmetic: neighbour exchange walks the rung index, and the checkpoint
    layout guard compares walker counts positionally, so a scrambled slot order
    would silently pair the wrong rungs.
    """
    groups = slot_group_indices(replicas)
    if not groups:
        return ()
    n_groups = max(groups) + 1
    buckets: list[list[int]] = [[] for _ in range(n_groups)]
    for slot, g in enumerate(groups):
        if g < 0:
            raise ValueError(f"replica group_idx must be >= 0; got {g} at slot {slot}")
        buckets[g].append(slot)
    empty = [g for g, slots in enumerate(buckets) if not slots]
    if empty:
        raise ValueError(
            f"replica group indices must be contiguous from 0; groups {empty} are empty "
            f"(layout {groups})",
        )
    if list(groups) != sorted(groups):
        raise ValueError(
            f"replica slots must be laid out group-major; got group order {groups}",
        )
    return tuple(tuple(slots) for slots in buckets)


def _replica_pair_can_exchange(left: ReplicaState, right: ReplicaState) -> bool:
    """Allow isothermal Eq. 3 swaps only (equal ``kBT``)."""
    return math.isclose(float(left.config.kbt), float(right.config.kbt))


def pair_uses_terminal_reshoot(
    left: ReplicaState,
    right: ReplicaState,
    *,
    dgamma_min: float | None,
) -> bool:
    """True when ``|Δγ|`` is large enough to import terminals instead of paths.

    When true, callers swap full paths but compute an acceptance ratio that
    omits the forward/reverse path-generation weight terms that a true
    terminal-only reshoot would require, so accepted swaps do not sample the
    intended product-of-path ensemble. This is an approximate/legacy option;
    YAML campaigns must opt in via ``study.allow_biased_terminal_reshoot`` in
    :mod:`tps_cofolding.evaluation.tps.studies.oneopes`.
    """
    if dgamma_min is None:
        return False
    threshold = float(dgamma_min)
    if not math.isfinite(threshold) or threshold <= 0.0:
        return False
    gi, _ = left.config.tempering_params
    gj, _ = right.config.tempering_params
    return abs(float(gi) - float(gj)) >= threshold


def attempt_replica_swap(
    left: ReplicaState,
    right: ReplicaState,
    *,
    explore_bias: EnhancedSamplingBias | None,
    cv_fn: Callable[[torch.Tensor], CVValue],
    evaluate_fn: Callable[[EnhancedSamplingBias, CVValue], float] | None = None,
    rng: random.Random | None = None,
    leading_ndim: int | None = None,
    aux_cv_names: tuple[str, ...] = (),
    path_density_fn: Callable[..., float] | None = None,
    terminal_reshoot_dgamma: float | None = None,
) -> tuple[bool, float]:
    """Metropolis swap under isothermal OneOPES Eq. 3 (+ score / conditioning RN)."""
    rng = rng or random.Random()
    kbt_left = float(left.config.kbt)
    kbt_right = float(right.config.kbt)
    if not math.isclose(kbt_left, kbt_right):
        raise ValueError(
            "Replica exchange requires equal kBT (isothermal); "
            f"got kbt={kbt_left} and {kbt_right}",
        )
    if kbt_left <= 0.0:
        raise ValueError(f"replica kBT must be positive; got {kbt_left}")

    x_left = _exchange_terminal(left.path)
    x_right = _exchange_terminal(right.path)
    beta = 1.0 / kbt_left
    u_left_at_left = replica_total_bias(
        left, x_left, cv_fn=cv_fn, evaluate_fn=evaluate_fn,
        shared_explore_bias=explore_bias,
        leading_ndim=leading_ndim,
        aux_cv_names=aux_cv_names,
        path=left.path,
    )
    u_left_at_right = replica_total_bias(
        left, x_right, cv_fn=cv_fn, evaluate_fn=evaluate_fn,
        shared_explore_bias=explore_bias,
        leading_ndim=leading_ndim,
        aux_cv_names=aux_cv_names,
        path=right.path,
    )
    u_right_at_left = replica_total_bias(
        right, x_left, cv_fn=cv_fn, evaluate_fn=evaluate_fn,
        shared_explore_bias=explore_bias,
        leading_ndim=leading_ndim,
        aux_cv_names=aux_cv_names,
        path=left.path,
    )
    u_right_at_right = replica_total_bias(
        right, x_right, cv_fn=cv_fn, evaluate_fn=evaluate_fn,
        shared_explore_bias=explore_bias,
        leading_ndim=leading_ndim,
        aux_cv_names=aux_cv_names,
        path=right.path,
    )
    log_accept = beta * (
        -u_left_at_right + u_left_at_left - u_right_at_left + u_right_at_right
    )
    if not pair_uses_terminal_reshoot(
        left, right, dgamma_min=terminal_reshoot_dgamma,
    ):
        log_accept += _tempering_swap_log_path(left, right)
        log_accept += _conditioning_swap_log_path(
            left, right, path_density_fn=path_density_fn
        )

    if log_accept >= 0.0:
        accepted = True
    else:
        accepted = math.log(rng.random()) < log_accept

    if accepted:
        left.path, right.path = right.path, left.path
        left.cv_committed, right.cv_committed = right.cv_committed, left.cv_committed
        _notify_explore_walker_discontinuity(left.explore_bias, left.walker_idx)
        _notify_explore_walker_discontinuity(right.explore_bias, right.walker_idx)

    return accepted, log_accept


def _replica_path_device(replicas: Sequence[ReplicaState]) -> torch.device:
    if not replicas:
        return torch.device("cpu")
    return replicas[0].path.trajectory.device


def _path_stat_sum_vectors_from_paths(
    paths: Sequence[TPSPath],
    *,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stack path ``(E, L, Q, D)`` sums as ``(N,)`` tensors on device."""
    if not paths:
        dev = device if device is not None else torch.device("cpu")
        empty = torch.zeros(0, dtype=torch.float64, device=dev)
        return empty, empty, empty, empty
    if device is not None:
        dev = device
    else:
        traj = getattr(paths[0], "trajectory", None)
        dev = traj.device if isinstance(traj, torch.Tensor) else torch.device("cpu")
    zero4 = torch.zeros(4, dtype=torch.float64, device=dev)
    rows: list[torch.Tensor] = []
    for path in paths:
        stat_fn = getattr(path, "stat_sum_tensors", None)
        if callable(stat_fn):
            sums = stat_fn()
            if sums is None:
                rows.append(zero4)
            else:
                rows.append(torch.stack(list(sums)).to(device=dev, dtype=torch.float64))
        else:
            s = _path_stat_sums(path)
            rows.append(
                torch.tensor(
                    [s.eps_quadratic, s.linear, s.quadratic, s.noise_dof],
                    dtype=torch.float64,
                    device=dev,
                ),
            )
    stacked = torch.stack(rows, dim=0)
    return stacked[:, 0], stacked[:, 1], stacked[:, 2], stacked[:, 3]


def _path_stat_sum_vectors(
    replicas: Sequence[ReplicaState],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stack path ``(E, L, Q, D)`` sums as ``(R,)`` tensors on the path device."""
    return _path_stat_sum_vectors_from_paths(
        [rep.path for rep in replicas],
        device=_replica_path_device(replicas),
    )


def _tempering_swap_log_accepts(
    replicas: Sequence[ReplicaState],
    pairs: Sequence[tuple[int, int]],
) -> torch.Tensor:
    """``Δlog W`` for each proposed pair from stacked ``(E, L, Q, D)``."""
    device = _replica_path_device(replicas)
    if not pairs:
        return torch.zeros(0, dtype=torch.float64, device=device)
    for a, b in pairs:
        _assert_tempering_swap_stats(replicas[a], replicas[b])
    eps, linear, quadratic, dof = _path_stat_sum_vectors(replicas)
    gamma = torch.tensor(
        [float(rep.config.tempering_params[0]) for rep in replicas],
        dtype=torch.float64,
        device=device,
    )
    noise = torch.tensor(
        [float(rep.config.tempering_params[1]) for rep in replicas],
        dtype=torch.float64,
        device=device,
    )
    left = torch.tensor([int(a) for a, _ in pairs], dtype=torch.long, device=device)
    right = torch.tensor([int(b) for _, b in pairs], dtype=torch.long, device=device)

    def _w(
        stat_idx: torch.Tensor,
        rung_idx: torch.Tensor,
    ) -> torch.Tensor:
        return joint_tempering_log_weight_from_sum_tensors(
            eps[stat_idx],
            linear[stat_idx],
            quadratic[stat_idx],
            dof[stat_idx],
            score_scale=gamma[rung_idx],
            noise_scale=noise[rung_idx],
        )

    return (
        _w(left, left)
        + _w(right, right)
        - _w(right, left)
        - _w(left, right)
    )


def _eq3_bias_vanishes(
    replicas: Sequence[ReplicaState],
    explore_bias: EnhancedSamplingBias | None,
) -> bool:
    """True when every replica sees the same V, so Eq. 3 is identically 0."""
    if any(rep.auxiliary_biases for rep in replicas):
        return False
    scales: list[float] = []
    inners: list[Any] = []
    for replica in replicas:
        bias = explore_bias if explore_bias is not None else replica.explore_bias
        if bias is None:
            scales.append(1.0)
            inners.append(None)
            continue
        if isinstance(bias, ScaledExploreBias):
            scales.append(float(bias.bias_scale))
            inners.append(bias.inner)
        else:
            scales.append(1.0)
            inners.append(bias)
    if all(inner is None for inner in inners):
        return True
    if any(inner is None for inner in inners):
        return False
    first = inners[0]
    if not all(inner is first for inner in inners):
        return False
    return all(math.isclose(scale, scales[0], rel_tol=0.0, abs_tol=1e-15) for scale in scales)


def _as_bias_value_tensor(value: object, *, device: torch.device) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.reshape(()).to(dtype=torch.float64)
    return torch.as_tensor(value, dtype=torch.float64, device=device)


def _explore_scale(bias: EnhancedSamplingBias | None) -> float:
    if isinstance(bias, ScaledExploreBias):
        return float(bias.bias_scale)
    return 1.0


def _unwrap_explore(bias: EnhancedSamplingBias | None) -> EnhancedSamplingBias | None:
    if isinstance(bias, ScaledExploreBias):
        return bias.inner
    return bias


def _notify_explore_walker_discontinuity(
    bias: EnhancedSamplingBias | None,
    walker_idx: int,
) -> None:
    """Recenter adaptive σ after an accepted path swap (do not add the jump to M2)."""
    inner = _unwrap_explore(bias)
    if inner is None:
        return
    fn = getattr(inner, "notify_walker_discontinuity", None)
    if callable(fn):
        fn(int(walker_idx))
        return
    for attr in ("kernel", "main", "inner"):
        nested = getattr(inner, attr, None)
        nested_fn = getattr(nested, "notify_walker_discontinuity", None)
        if callable(nested_fn):
            nested_fn(int(walker_idx))
            return


def _bias_value_tensor(
    bias: EnhancedSamplingBias | None,
    cv: torch.Tensor,
    *,
    evaluate_fn: Callable[[EnhancedSamplingBias, CVValue], float] | None,
    leading_ndim: int | None,
) -> torch.Tensor:
    """Scalar or batched ``V(cv)`` as a tensor on ``cv.device``."""
    device = cv.device
    if bias is None:
        if cv.ndim >= 2:
            return torch.zeros(cv.shape[0], dtype=torch.float64, device=device)
        return torch.zeros((), dtype=torch.float64, device=device)
    bias_cv = cv if _bias_uses_full_cv(bias) else _leading_cv_for_bias(cv, leading_ndim=leading_ndim)
    if evaluate_fn is not None:
        if isinstance(bias_cv, torch.Tensor) and bias_cv.ndim >= 2 and bias_cv.shape[0] > 1:
            rows = [
                _as_bias_value_tensor(evaluate_fn(bias, bias_cv[i]), device=device)
                for i in range(int(bias_cv.shape[0]))
            ]
            return torch.stack(rows)
        return _as_bias_value_tensor(evaluate_fn(bias, bias_cv), device=device)
    ev_batch = getattr(bias, "evaluate_batch", None)
    if callable(ev_batch) and isinstance(bias_cv, torch.Tensor) and bias_cv.ndim >= 2:
        return ev_batch(bias_cv).to(dtype=torch.float64).reshape(-1)
    ev = getattr(bias, "evaluate", None)
    if ev is None:
        return torch.zeros((), dtype=torch.float64, device=device)
    if isinstance(bias_cv, torch.Tensor) and bias_cv.ndim >= 2 and bias_cv.shape[0] > 1:
        rows = [
            _as_bias_value_tensor(ev(bias_cv[i]), device=device)
            for i in range(int(bias_cv.shape[0]))
        ]
        return torch.stack(rows)
    return _as_bias_value_tensor(ev(bias_cv), device=device)


def _bias_swap_log_accepts(
    replicas: Sequence[ReplicaState],
    pairs: Sequence[tuple[int, int]],
    *,
    explore_bias: EnhancedSamplingBias | None,
    cv_fn: Callable[[torch.Tensor], CVValue],
    evaluate_fn: Callable[[EnhancedSamplingBias, CVValue], float] | None = None,
    leading_ndim: int | None = None,
    aux_cv_names: tuple[str, ...] = (),
) -> torch.Tensor:
    """OneOPES Eq. 3 bias term for each proposed pair from one CV batch."""
    device = _replica_path_device(replicas)
    if not pairs:
        return torch.zeros(0, dtype=torch.float64, device=device)
    if _eq3_bias_vanishes(replicas, explore_bias):
        return torch.zeros(len(pairs), dtype=torch.float64, device=device)
    terminals = torch.cat(
        [_exchange_terminal(rep.path) for rep in replicas],
        dim=0,
    )
    cvs_batch = _cv_batch(cv_fn, terminals)
    if any(
        as_composite_oneopes_bias(
            explore_bias if explore_bias is not None else rep.explore_bias,
        )
        is not None
        for rep in replicas
    ):
        has_aux = any(rep.auxiliary_biases for rep in replicas)
        if not has_aux and evaluate_fn is None:
            eps_v, lin_v, quad_v, dof_v = _path_stat_sum_vectors(replicas)
            # Collect every (bias, slot) evaluation needed across all pairs:
            # 4 slots per pair: (left_bias, a), (left_bias, b), (right_bias, a), (right_bias, b).
            n_pairs = len(pairs)
            u_ll = torch.zeros(n_pairs, dtype=torch.float64, device=cvs_batch.device)
            u_lr = torch.zeros(n_pairs, dtype=torch.float64, device=cvs_batch.device)
            u_rl = torch.zeros(n_pairs, dtype=torch.float64, device=cvs_batch.device)
            u_rr = torch.zeros(n_pairs, dtype=torch.float64, device=cvs_batch.device)
            targets = (u_ll, u_lr, u_rl, u_rr)
            # Group requests by id(bias): (bias_obj, list[(target_idx, pair_idx, slot_idx)])
            req_buckets: dict[int, tuple[Any, list[tuple[int, int, int]]]] = {}
            for p_idx, (a, b) in enumerate(pairs):
                lb = explore_bias if explore_bias is not None else replicas[a].explore_bias
                rb = explore_bias if explore_bias is not None else replicas[b].explore_bias
                if lb is not None:
                    req_buckets.setdefault(id(lb), (lb, []))[1].extend(
                        ((0, p_idx, int(a)), (1, p_idx, int(b))),
                    )
                if rb is not None:
                    req_buckets.setdefault(id(rb), (rb, []))[1].extend(
                        ((2, p_idx, int(a)), (3, p_idx, int(b))),
                    )
            for bias_obj, reqs in req_buckets.values():
                slot_idx = torch.tensor(
                    [s for _, _, s in reqs], dtype=torch.long, device=cvs_batch.device,
                )
                comp = as_composite_oneopes_bias(bias_obj)
                if comp is not None:
                    s_sum = slot_idx.to(device=eps_v.device)
                    vals = comp.evaluate_batch_from_sum_tensors(
                        cvs_batch.index_select(0, slot_idx),
                        eps_v.index_select(0, s_sum),
                        lin_v.index_select(0, s_sum),
                        quad_v.index_select(0, s_sum),
                        dof_v.index_select(0, s_sum),
                    ).to(device=cvs_batch.device, dtype=torch.float64)
                else:
                    vals = _bias_value_tensor(
                        bias_obj,
                        cvs_batch.index_select(0, slot_idx),
                        evaluate_fn=None,
                        leading_ndim=leading_ndim,
                    ).to(device=cvs_batch.device, dtype=torch.float64)
                for t_idx in range(4):
                    sel = [i for i, (ti, _, _) in enumerate(reqs) if ti == t_idx]
                    if not sel:
                        continue
                    dst = torch.tensor(
                        [reqs[i][1] for i in sel], dtype=torch.long, device=cvs_batch.device,
                    )
                    src = torch.tensor(sel, dtype=torch.long, device=cvs_batch.device)
                    targets[t_idx].index_copy_(0, dst, vals.index_select(0, src))
            kbt_c = torch.tensor(
                [float(replicas[int(a)].config.kbt) for a, _ in pairs],
                dtype=torch.float64,
                device=cvs_batch.device,
            )
            return (-u_lr + u_ll - u_rl + u_rr) / kbt_c

        all_sums = _path_stat_sums_batch([rep.path for rep in replicas])
        values: list[torch.Tensor] = []
        for a, b in pairs:
            left = replicas[a]
            right = replicas[b]
            sums_l = all_sums[a]
            sums_r = all_sums[b]
            u_ll = _as_bias_value_tensor(
                _replica_total_bias_from_cv(
                    left, cvs_batch[a], evaluate_fn=evaluate_fn,
                    shared_explore_bias=explore_bias, leading_ndim=leading_ndim,
                    aux_cv_names=aux_cv_names, sums=sums_l,
                ),
                device=cvs_batch.device,
            )
            u_lr = _as_bias_value_tensor(
                _replica_total_bias_from_cv(
                    left, cvs_batch[b], evaluate_fn=evaluate_fn,
                    shared_explore_bias=explore_bias, leading_ndim=leading_ndim,
                    aux_cv_names=aux_cv_names, sums=sums_r,
                ),
                device=cvs_batch.device,
            )
            u_rl = _as_bias_value_tensor(
                _replica_total_bias_from_cv(
                    right, cvs_batch[a], evaluate_fn=evaluate_fn,
                    shared_explore_bias=explore_bias, leading_ndim=leading_ndim,
                    aux_cv_names=aux_cv_names, sums=sums_l,
                ),
                device=cvs_batch.device,
            )
            u_rr = _as_bias_value_tensor(
                _replica_total_bias_from_cv(
                    right, cvs_batch[b], evaluate_fn=evaluate_fn,
                    shared_explore_bias=explore_bias, leading_ndim=leading_ndim,
                    aux_cv_names=aux_cv_names, sums=sums_r,
                ),
                device=cvs_batch.device,
            )
            values.append((-u_lr + u_ll - u_rl + u_rr) / float(left.config.kbt))
        return torch.stack(values)
    left_idx = torch.tensor(
        [int(a) for a, _ in pairs], dtype=torch.long, device=cvs_batch.device,
    )
    right_idx = torch.tensor(
        [int(b) for _, b in pairs], dtype=torch.long, device=cvs_batch.device,
    )
    kbt = torch.tensor(
        [float(replicas[int(a)].config.kbt) for a, _ in pairs],
        dtype=torch.float64,
        device=cvs_batch.device,
    )
    if bool((kbt <= 0).any()):
        raise ValueError(f"replica kBT must be positive; got {kbt.tolist()}")

    shared_inner = _unwrap_explore(explore_bias)
    if shared_inner is None:
        shared_inner = _shared_explore_inner(replicas)
    has_aux = any(rep.auxiliary_biases for rep in replicas)
    if (
        shared_inner is not None
        and not has_aux
        and evaluate_fn is None
        and hasattr(shared_inner, "evaluate_batch")
    ):
        v = _bias_value_tensor(
            shared_inner,
            cvs_batch,
            evaluate_fn=None,
            leading_ndim=leading_ndim,
        )
        scales = torch.tensor(
            [
                _explore_scale(
                    explore_bias if explore_bias is not None else replicas[i].explore_bias,
                )
                for i in range(len(replicas))
            ],
            dtype=torch.float64,
            device=v.device,
        )
        return (
            (scales[left_idx] - scales[right_idx])
            * (v[left_idx] - v[right_idx])
            / kbt
        )

    if not has_aux and evaluate_fn is None:
        n_pairs = len(pairs)
        u_ll = torch.zeros(n_pairs, dtype=torch.float64, device=cvs_batch.device)
        u_lr = torch.zeros(n_pairs, dtype=torch.float64, device=cvs_batch.device)
        u_rl = torch.zeros(n_pairs, dtype=torch.float64, device=cvs_batch.device)
        u_rr = torch.zeros(n_pairs, dtype=torch.float64, device=cvs_batch.device)
        targets = (u_ll, u_lr, u_rl, u_rr)
        req_buckets_plain: dict[int, tuple[Any, list[tuple[int, int, int, float]]]] = {}
        for p_idx, (a, b) in enumerate(pairs):
            lb = explore_bias if explore_bias is not None else replicas[a].explore_bias
            rb = explore_bias if explore_bias is not None else replicas[b].explore_bias
            l_in = _unwrap_explore(lb)
            r_in = _unwrap_explore(rb)
            if l_in is not None:
                ls = _explore_scale(lb)
                req_buckets_plain.setdefault(id(l_in), (l_in, []))[1].extend(
                    ((0, p_idx, int(a), ls), (1, p_idx, int(b), ls)),
                )
            if r_in is not None:
                rs = _explore_scale(rb)
                req_buckets_plain.setdefault(id(r_in), (r_in, []))[1].extend(
                    ((2, p_idx, int(a), rs), (3, p_idx, int(b), rs)),
                )
        for inner_obj, reqs in req_buckets_plain.values():
            slot_idx = torch.tensor(
                [s for _, _, s, _ in reqs], dtype=torch.long, device=cvs_batch.device,
            )
            scales_t = torch.tensor(
                [sc for _, _, _, sc in reqs], dtype=torch.float64, device=cvs_batch.device,
            )
            vals = (
                _bias_value_tensor(
                    inner_obj,
                    cvs_batch.index_select(0, slot_idx),
                    evaluate_fn=None,
                    leading_ndim=leading_ndim,
                ).to(device=cvs_batch.device, dtype=torch.float64)
                * scales_t
            )
            for t_idx in range(4):
                sel = [i for i, (ti, _, _, _) in enumerate(reqs) if ti == t_idx]
                if not sel:
                    continue
                dst = torch.tensor(
                    [reqs[i][1] for i in sel], dtype=torch.long, device=cvs_batch.device,
                )
                src = torch.tensor(sel, dtype=torch.long, device=cvs_batch.device)
                targets[t_idx].index_copy_(0, dst, vals.index_select(0, src))
        return (-u_lr + u_ll - u_rl + u_rr) / kbt

    values: list[torch.Tensor] = []
    for a, b in pairs:
        left = replicas[a]
        right = replicas[b]
        pair_cv = torch.stack([cvs_batch[a], cvs_batch[b]], dim=0)
        if left.auxiliary_biases or right.auxiliary_biases:
            u_ll = _as_bias_value_tensor(
                _replica_total_bias_from_cv(
                    left, pair_cv[0], evaluate_fn=evaluate_fn,
                    shared_explore_bias=explore_bias, leading_ndim=leading_ndim,
                    aux_cv_names=aux_cv_names,
                ),
                device=pair_cv.device,
            )
            u_lr = _as_bias_value_tensor(
                _replica_total_bias_from_cv(
                    left, pair_cv[1], evaluate_fn=evaluate_fn,
                    shared_explore_bias=explore_bias, leading_ndim=leading_ndim,
                    aux_cv_names=aux_cv_names,
                ),
                device=pair_cv.device,
            )
            u_rl = _as_bias_value_tensor(
                _replica_total_bias_from_cv(
                    right, pair_cv[0], evaluate_fn=evaluate_fn,
                    shared_explore_bias=explore_bias, leading_ndim=leading_ndim,
                    aux_cv_names=aux_cv_names,
                ),
                device=pair_cv.device,
            )
            u_rr = _as_bias_value_tensor(
                _replica_total_bias_from_cv(
                    right, pair_cv[1], evaluate_fn=evaluate_fn,
                    shared_explore_bias=explore_bias, leading_ndim=leading_ndim,
                    aux_cv_names=aux_cv_names,
                ),
                device=pair_cv.device,
            )
            values.append((-u_lr + u_ll - u_rl + u_rr) / float(left.config.kbt))
            continue
        left_bias = explore_bias if explore_bias is not None else left.explore_bias
        right_bias = explore_bias if explore_bias is not None else right.explore_bias
        u_left = _bias_value_tensor(
            left_bias, pair_cv, evaluate_fn=evaluate_fn, leading_ndim=leading_ndim,
        )
        u_right = _bias_value_tensor(
            right_bias, pair_cv, evaluate_fn=evaluate_fn, leading_ndim=leading_ndim,
        )
        values.append(
            (-u_left[1] + u_left[0] - u_right[0] + u_right[1])
            / float(left.config.kbt),
        )
    return torch.stack(values)


def replica_swap_log_accepts(
    replicas: Sequence[ReplicaState],
    *,
    exchange_round: int,
    explore_bias: EnhancedSamplingBias | None,
    cv_fn: Callable[[torch.Tensor], CVValue],
    evaluate_fn: Callable[[EnhancedSamplingBias, CVValue], float] | None = None,
    leading_ndim: int | None = None,
    aux_cv_names: tuple[str, ...] = (),
    path_density_fn: Callable[..., float] | None = None,
    terminal_reshoot_dgamma: float | None = None,
    rng: random.Random | None = None,
    pairs: Sequence[tuple[int, int]] | None = None,
) -> tuple[list[tuple[int, int]], torch.Tensor]:
    """Staggered neighbour-rung ``log_accept`` as one ``(P,)`` tensor.

    ``pairs`` pins the proposal, which a reproducibility test needs; otherwise
    it comes from :func:`exchange_pair_proposals`.
    """
    if pairs is None:
        proposed = exchange_pair_proposals(
            replicas, exchange_round=exchange_round, rng=rng,
        )
    else:
        proposed = [(int(a), int(b)) for a, b in pairs]
    _assert_pairs_are_disjoint_and_adjacent(replicas, proposed)
    kept = [
        (a, b)
        for a, b in proposed
        if _replica_pair_can_exchange(replicas[a], replicas[b])
    ]
    device = _replica_path_device(replicas)
    if not kept:
        return [], torch.zeros(0, dtype=torch.float64, device=device)
    log_accept = _bias_swap_log_accepts(
        replicas,
        kept,
        explore_bias=explore_bias,
        cv_fn=cv_fn,
        evaluate_fn=evaluate_fn,
        leading_ndim=leading_ndim,
        aux_cv_names=aux_cv_names,
    )
    # Terminal-reshoot pairs omit path-generation weights; see pair_uses_terminal_reshoot.
    path_mask = torch.tensor(
        [
            not pair_uses_terminal_reshoot(
                replicas[a],
                replicas[b],
                dgamma_min=terminal_reshoot_dgamma,
            )
            for a, b in kept
        ],
        dtype=torch.bool,
        device=log_accept.device,
    )
    path_terms = _tempering_swap_log_accepts(replicas, kept)
    log_accept = log_accept + torch.where(
        path_mask, path_terms, torch.zeros_like(path_terms),
    )
    if path_density_fn is not None:
        cond = [
            (
                0.0
                if pair_uses_terminal_reshoot(
                    replicas[a],
                    replicas[b],
                    dgamma_min=terminal_reshoot_dgamma,
                )
                else _conditioning_swap_log_path(
                    replicas[a],
                    replicas[b],
                    path_density_fn=path_density_fn,
                )
            )
            for a, b in kept
        ]
        log_accept = log_accept + torch.tensor(
            cond, dtype=torch.float64, device=log_accept.device,
        )
    return kept, log_accept


def attempt_replica_swaps_batched(
    replicas: Sequence[ReplicaState],
    *,
    exchange_round: int,
    explore_bias: EnhancedSamplingBias | None,
    cv_fn: Callable[[torch.Tensor], CVValue],
    evaluate_fn: Callable[[EnhancedSamplingBias, CVValue], float] | None = None,
    rng: random.Random | None = None,
    leading_ndim: int | None = None,
    aux_cv_names: tuple[str, ...] = (),
    path_density_fn: Callable[..., float] | None = None,
    terminal_reshoot_dgamma: float | None = None,
    uniforms: torch.Tensor | None = None,
    pairs: Sequence[tuple[int, int]] | None = None,
) -> list[tuple[tuple[int, int], bool, float]]:
    """Metropolis sweep; accepted disjoint pairs exchange path and CV."""
    rng = rng or random.Random()
    kept, log_accepts = replica_swap_log_accepts(
        replicas,
        exchange_round=exchange_round,
        explore_bias=explore_bias,
        cv_fn=cv_fn,
        evaluate_fn=evaluate_fn,
        leading_ndim=leading_ndim,
        aux_cv_names=aux_cv_names,
        path_density_fn=path_density_fn,
        terminal_reshoot_dgamma=terminal_reshoot_dgamma,
        rng=rng,
        pairs=pairs,
    )
    results: list[tuple[tuple[int, int], bool, float]] = []
    if not kept:
        return results
    if uniforms is None:
        uniforms = _device_uniforms(
            (len(kept),), log_accepts.device, log_accepts.dtype, rng,
        )
    else:
        uniforms = uniforms.to(device=log_accepts.device, dtype=log_accepts.dtype)
    accepted = (log_accepts >= 0) | (
        torch.log(uniforms.clamp(min=1e-300)) < log_accepts
    )
    # Two reads for every pair in the sweep, independent of pair count.
    record_host_read("exchange.accepts", 2)
    acc_host = accepted.tolist()
    log_host = log_accepts.detach().tolist()
    for pair, acc, log_accept in zip(kept, acc_host, log_host, strict=True):
        if acc:
            left = replicas[pair[0]]
            right = replicas[pair[1]]
            left.path, right.path = right.path, left.path
            left.cv_committed, right.cv_committed = (
                right.cv_committed,
                left.cv_committed,
            )
            _notify_explore_walker_discontinuity(left.explore_bias, left.walker_idx)
            _notify_explore_walker_discontinuity(right.explore_bias, right.walker_idx)
        results.append((pair, bool(acc), float(log_accept)))
    return results


def _exchange_pair_starts(n_replicas: int, *, exchange_round: int) -> range:
    """Staggered even/odd neighbor pairs (OneOPES replica-exchange sweeps)."""
    offset = 0 if exchange_round % 2 == 0 else 1
    return range(offset, n_replicas - 1, 2)


def exchange_pair_proposals(
    replicas: Sequence[ReplicaState],
    *,
    exchange_round: int,
    rng: random.Random | None = None,
) -> list[tuple[int, int]]:
    """Disjoint slot pairs to attempt this sweep, staggered over rung index.

    With one walker per rung this is the historical even/odd neighbour sweep. A
    multi-walker rung changes two things:

    * The stagger runs over the *rung* index, not the slot index. Laying 10 base
      walkers out first and pairing neighbouring slots would make nine of ten
      proposals intra-rung -- free, and therefore pointless -- while a single
      walker owned the whole base/hot interface.
    * Each rung's walkers are permuted uniformly, then the first
      ``min(n_i, n_j)`` are paired across the interface. Every walker is equally
      likely to be the one that hands off.

    The proposal distribution is a function of the layout and the round only,
    never of the configuration, so it is symmetric and a plain Metropolis
    acceptance is the correct test. Pairs within one sweep are disjoint, so the
    sweep is a product of commuting Metropolis updates on separate coordinate
    blocks and each one preserving the target is enough for the sweep to.

    ``rng=None`` keeps each rung's walkers in slot order, which is what the
    single-walker case reduces to and what a reproducibility test wants.
    """
    groups = group_slots(replicas)
    if len(groups) < 2:
        return []
    offset = 0 if int(exchange_round) % 2 == 0 else 1
    pairs: list[tuple[int, int]] = []
    for g in range(offset, len(groups) - 1, 2):
        left_slots = list(groups[g])
        right_slots = list(groups[g + 1])
        if rng is not None:
            rng.shuffle(left_slots)
            rng.shuffle(right_slots)
        for a, b in zip(left_slots, right_slots, strict=False):
            pairs.append((int(a), int(b)))
    return pairs


def _assert_pairs_are_disjoint_and_adjacent(
    replicas: Sequence[ReplicaState],
    pairs: Sequence[tuple[int, int]],
) -> None:
    """Guard the two properties the swap ratio's correctness rests on."""
    groups = slot_group_indices(replicas)
    seen: set[int] = set()
    for a, b in pairs:
        if a in seen or b in seen:
            raise ValueError(
                f"exchange pairs must be disjoint; slot reused in {(a, b)} (pairs={list(pairs)})",
            )
        seen.add(int(a))
        seen.add(int(b))
        if abs(int(groups[a]) - int(groups[b])) != 1:
            raise ValueError(
                f"exchange pairs must join adjacent rungs; slots {(a, b)} are on "
                f"rungs {(groups[a], groups[b])}",
            )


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
    _replica: ReplicaState,
    explore_bias: EnhancedSamplingBias | None,
) -> EnhancedSamplingBias | None:
    return explore_bias


def can_batch_cross_replica_shoots(
    state: OneOPESRunState,
    *,
    n_walkers_per_replica: int = 1,
    reshuffle_prob: float = 0.0,
    move_kind: str | None = None,
) -> bool:
    """True when one round can use a single batched ``generate_suffix``.

    Requires walker dim 1 and at least two replicas with matching path
    lengths and identical noise scales. Auxiliary MultiCV biases are
    CV-space only and do not block batching. Score-scale ladders are
    allowed: ``generate_suffix`` receives a per-row ``γ`` vector.

    ``reshuffle_prob`` is accepted for API compatibility but ignored here:
    callers decide per-round whether to reshuffle (which skips batching) vs
    shoot (which may still batch). A nonzero YAML reshuffle rate must not
    disable cross-replica batching on every shoot round.

    ``move_kind`` gates the score-PT expanded bias (``opes_expanded_score_pt``)
    specifically: its acceptance is available in a batched, vectorized form
    (:meth:`~tps_cofolding.physics.bias.opes_expanded_score_pt.TorchOPESExpandedScorePT.compute_acceptance_factor_from_path_sums_batch`)
    that :func:`_shoot_replicas_cross_batched` uses for ``move_kind in
    ("shoot", "reshuffle")``. The pCN path (``_pcn_replicas_cross_batched``)
    has not been extended to route acceptance through path sums, so any other
    ``move_kind`` (including the ``None`` default used by the DDP dist-shoot
    check) stays on the conservative per-replica ``tps_step`` fallback. A
    per-group (non-shared) expanded ladder -- each rung its own bias instance
    -- never batches: batching would need to average acceptance against the
    wrong rung's ``DeltaF``.
    """
    del reshuffle_prob  # eligibility is structural; reshuffle is per-round
    if int(n_walkers_per_replica) != 1:
        return False
    replicas = state.replicas
    if len(replicas) < 2:
        return False
    expanded_biases = [as_expanded_score_pt_bias(rep.explore_bias) for rep in replicas]
    if any(b is not None for b in expanded_biases):
        if move_kind not in ("shoot", "reshuffle"):
            return False
        first = expanded_biases[0]
        if first is None or not all(b is first for b in expanded_biases):
            return False
    noise_scales = {float(rep.config.noise_scale) for rep in replicas}
    if len(noise_scales) != 1:
        return False
    L0 = replicas[0].path.n_steps
    for replica in replicas:
        if replica.path.trajectory.shape[1] != 1:
            return False
        if replica.path.n_steps != L0:
            return False
    return True


def cross_replica_shoot_batch_cap() -> int:
    """Max replicas per ``generate_suffix`` call (default 8; env-overridable)."""
    raw = os.environ.get("TPS_CROSS_REPLICA_SHOOT_BATCH", "8").strip()
    try:
        cap = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"TPS_CROSS_REPLICA_SHOOT_BATCH must be an integer; got {raw!r}",
        ) from exc
    if cap < 1:
        raise ValueError(f"TPS_CROSS_REPLICA_SHOOT_BATCH must be >= 1; got {cap}")
    return cap


def _replica_accept_factors(
    shooting_biases: Sequence[EnhancedSamplingBias | None],
    cv_old: torch.Tensor,
    cv_new: torch.Tensor,
    *,
    leading_ndim: int | None,
) -> torch.Tensor:
    """Per-replica Metropolis factors ``(R,)`` from (possibly scaled) explore biases."""
    r = cv_old.shape[0]
    device = cv_old.device
    if shooting_biases and all(b is not None for b in shooting_biases):
        inners = [_unwrap_explore(b) for b in shooting_biases]
        first = inners[0]
        batch_fn = getattr(first, "compute_acceptance_factor_batch", None)
        if (
            first is not None
            and callable(batch_fn)
            and all(inner is first for inner in inners)
        ):
            scales = torch.tensor(
                [_explore_scale(b) for b in shooting_biases],
                dtype=torch.float64,
                device=device,
            )
            old_b = cv_old
            new_b = cv_new
            if not _bias_uses_full_cv(shooting_biases[0]) and leading_ndim is not None:
                old_b = cv_old[..., : int(leading_ndim)]
                new_b = cv_new[..., : int(leading_ndim)]
            from tps_cofolding.physics.bias.walls import CompositeBias

            if isinstance(first, CompositeBias):
                main_fn = getattr(first.main, "compute_acceptance_factor_batch", None)
                if callable(main_fn):
                    factor = main_fn(
                        old_b[..., : int(first.main_ndim)],
                        new_b[..., : int(first.main_ndim)],
                    ) ** scales
                    if first.walls:
                        wall_factors = []
                        for i in range(r):
                            wf = torch.ones((), dtype=torch.float64, device=device)
                            for wall in first.walls:
                                part = wall.compute_acceptance_factor(cv_old[i], cv_new[i])
                                if not isinstance(part, torch.Tensor):
                                    part = torch.as_tensor(
                                        part, dtype=torch.float64, device=device,
                                    )
                                wf = wf * part.reshape(())
                            wall_factors.append(wf)
                        factor = factor * torch.stack(wall_factors)
                    return factor.to(dtype=torch.float64)
            else:
                return (batch_fn(old_b, new_b) ** scales).to(dtype=torch.float64)

    # Multi-group / per_group fast path: group rows by unique bias instance so
    # each rung's walkers get one batched kernel evaluation instead of one call per walker.
    if r > 1:
        from tps_cofolding.physics.bias.walls import CompositeBias

        group_buckets: dict[int, tuple[Any, list[int]]] = {}
        can_bucket = True
        for i, bias in enumerate(shooting_biases):
            if bias is None:
                continue
            inner = _unwrap_explore(bias)
            bfn = getattr(inner, "compute_acceptance_factor_batch", None)
            if inner is None or not callable(bfn) or isinstance(inner, CompositeBias):
                can_bucket = False
                break
            group_buckets.setdefault(id(inner), (inner, []))[1].append(i)
        if can_bucket and group_buckets:
            out_factors = torch.ones(r, dtype=torch.float64, device=device)
            for inner, rows in group_buckets.values():
                idx = torch.as_tensor(rows, dtype=torch.long, device=device)
                old_g = cv_old.index_select(0, idx)
                new_g = cv_new.index_select(0, idx)
                if not _bias_uses_full_cv(shooting_biases[rows[0]]) and leading_ndim is not None:
                    old_g = old_g[..., : int(leading_ndim)]
                    new_g = new_g[..., : int(leading_ndim)]
                scales_g = torch.tensor(
                    [_explore_scale(shooting_biases[i]) for i in rows],
                    dtype=torch.float64,
                    device=device,
                )
                f_g = (
                    inner.compute_acceptance_factor_batch(old_g, new_g).to(
                        device=device, dtype=torch.float64,
                    )
                    ** scales_g
                )
                out_factors.index_copy_(0, idx, f_g)
            return out_factors

    factors: list[torch.Tensor] = []
    for i in range(r):
        bias = shooting_biases[i]
        if bias is None:
            factors.append(torch.ones((), dtype=torch.float64, device=device))
            continue
        old_i = _cv_for_shoot_bias(bias, cv_old[i], leading_ndim=leading_ndim)
        new_i = _cv_for_shoot_bias(bias, cv_new[i], leading_ndim=leading_ndim)
        factor = bias.compute_acceptance_factor(old_i, new_i)
        if not isinstance(factor, torch.Tensor):
            factor = torch.as_tensor(factor, dtype=torch.float64, device=device)
        factors.append(factor.reshape(()).to(dtype=torch.float64, device=device))
    return torch.stack(factors)


def _path_stat_sums_batch(paths: Sequence[TPSPath]) -> list[Any]:
    """Path-summed ``(E, L, Q, D)`` for all ``paths`` in one GPU-to-CPU transfer."""
    from tps_cofolding.physics.tilt import PathStatSums

    if not paths:
        return []
    if not any(callable(getattr(path, "stat_sum_tensors", None)) for path in paths):
        return [_path_stat_sums(path) for path in paths]
    eps, lin, quad, dof = _path_stat_sum_vectors_from_paths(paths)
    stacked = torch.stack((eps, lin, quad, dof), dim=1)
    record_host_read("shoot.path_stat_sums", 1)
    host_rows = stacked.detach().cpu().tolist()
    return [
        PathStatSums(
            eps_quadratic=float(row[0]),
            linear=float(row[1]),
            quadratic=float(row[2]),
            noise_dof=float(row[3]),
        )
        for row in host_rows
    ]


def _local_move_accept_factors(
    shooting_biases: Sequence[EnhancedSamplingBias | None],
    replicas: Sequence[ReplicaState],
    candidates: Sequence[TPSPath],
    cv_old: torch.Tensor,
    cv_new: torch.Tensor,
    *,
    leading_ndim: int | None,
) -> torch.Tensor:
    """Metropolis factors for a batched local move.

    Composite OPES and score-PT expanded biases need path Radon--Nikodym
    sums, not just terminal CVs. CV-only biases fall through to
    :func:`_replica_accept_factors`.
    """
    expanded_bias = as_expanded_score_pt_bias(shooting_biases[0]) if shooting_biases else None
    composite_bias = as_composite_kernel_expanded_bias(shooting_biases[0]) if shooting_biases else None
    if composite_bias is not None:
        n_rep = len(replicas)
        # Under ``per_group`` sharing every group owns its composite bank (and
        # multithermal term), so each row must be scored by its own group's
        # bias. Scoring all rows with row 0's bias made every hot rung sample
        # p_gamma * exp(-V_0/kT) while swaps assumed its own V_g + V_mt,g.
        buckets: dict[int, tuple[Any, list[int]]] = {}
        for row, bias in enumerate(shooting_biases):
            inner = as_composite_kernel_expanded_bias(bias)
            if inner is None:
                raise TypeError(
                    f"batched composite move: row {row} has non-composite bias {type(bias).__name__}"
                )
            buckets.setdefault(id(inner), (inner, []))[1].append(row)
        use_sum_tensors = all(
            callable(getattr(inner, "compute_acceptance_factor_from_sum_tensors", None))
            for inner, _ in buckets.values()
        )
        if use_sum_tensors:
            all_eps, all_lin, all_quad, all_dof = _path_stat_sum_vectors_from_paths(
                [rep.path for rep in replicas] + list(candidates),
            )
            eps_old, eps_new = all_eps[:n_rep], all_eps[n_rep:]
            lin_old, lin_new = all_lin[:n_rep], all_lin[n_rep:]
            quad_old, quad_new = all_quad[:n_rep], all_quad[n_rep:]
            dof_old, dof_new = all_dof[:n_rep], all_dof[n_rep:]
            if len(buckets) == 1:
                return composite_bias.compute_acceptance_factor_from_sum_tensors(
                    cv_old,
                    cv_new,
                    eps_old,
                    lin_old,
                    quad_old,
                    dof_old,
                    eps_new,
                    lin_new,
                    quad_new,
                    dof_new,
                )
            out: torch.Tensor | None = None
            for inner, rows in buckets.values():
                idx = torch.as_tensor(rows, dtype=torch.long, device=cv_old.device)
                idx_s = idx.to(device=eps_old.device)
                factors = inner.compute_acceptance_factor_from_sum_tensors(
                    cv_old.index_select(0, idx),
                    cv_new.index_select(0, idx.to(cv_new.device)),
                    eps_old.index_select(0, idx_s),
                    lin_old.index_select(0, idx_s),
                    quad_old.index_select(0, idx_s),
                    dof_old.index_select(0, idx_s),
                    eps_new.index_select(0, idx_s),
                    lin_new.index_select(0, idx_s),
                    quad_new.index_select(0, idx_s),
                    dof_new.index_select(0, idx_s),
                )
                if out is None:
                    out = torch.empty(len(shooting_biases), dtype=factors.dtype, device=factors.device)
                out[idx.to(out.device)] = factors
            assert out is not None
            return out
        all_sums = _path_stat_sums_batch([rep.path for rep in replicas] + list(candidates))
        sums_old = all_sums[:n_rep]
        sums_new = all_sums[n_rep:]
        if len(buckets) == 1:
            return composite_bias.compute_acceptance_factor_from_path_sums_batch(
                cv_old,
                cv_new,
                sums_old,
                sums_new,
            )
        out = None
        for inner, rows in buckets.values():
            idx = torch.as_tensor(rows, dtype=torch.long, device=cv_old.device)
            factors = inner.compute_acceptance_factor_from_path_sums_batch(
                cv_old.index_select(0, idx),
                cv_new.index_select(0, idx.to(cv_new.device)),
                [sums_old[i] for i in rows],
                [sums_new[i] for i in rows],
            )
            if out is None:
                out = torch.empty(len(shooting_biases), dtype=factors.dtype, device=factors.device)
            out[idx.to(out.device)] = factors
        assert out is not None
        return out
    if expanded_bias is not None:
        all_sums = _path_stat_sums_batch([rep.path for rep in replicas] + list(candidates))
        n_rep = len(replicas)
        return expanded_bias.compute_acceptance_factor_from_path_sums_batch(
            all_sums[:n_rep],
            all_sums[n_rep:],
        )
    return _replica_accept_factors(
        shooting_biases,
        cv_old,
        cv_new,
        leading_ndim=leading_ndim,
    )


_BATCHED_REPLICA_SHOOT_LOGGED = False
_SHARED_BATCH_DEPOSIT_LOGGED = False
_SHOOT_CHUNKING_WARNED = False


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
    """Shared explore bias for CV-tempering (scaled wrappers) or identical explore refs."""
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


def deposit_bias_buckets(
    replicas: Sequence[ReplicaState],
) -> tuple[tuple[int, ...], ...]:
    """Slot indices grouped by the bias instance they deposit kernels into.

    Buckets are keyed by the *unwrapped* explore bias, because a
    :class:`ScaledExploreBias` owns no kernels: several rungs reading one OPES
    instance through different scales must still deposit into it once. Slots
    without an explore bias are dropped. Order is first appearance, so a
    group-major layout yields buckets in ladder order.

    A bucket wider than one slot is a genuine multiple-walker deposit and gets a
    single ``update_batch`` call, i.e. one pace tick and one Zed refresh for the
    whole bucket. A bucket of one keeps the plain per-slot ``update`` it has
    always used.
    """
    buckets: list[list[int]] = []
    index_of: dict[int, int] = {}
    for slot, rep in enumerate(replicas):
        inner = _unwrap_explore(rep.explore_bias)
        if inner is None:
            continue
        key = id(inner)
        if key not in index_of:
            index_of[key] = len(buckets)
            buckets.append([])
        buckets[index_of[key]].append(slot)
    return tuple(tuple(bucket) for bucket in buckets)


def batched_deposit_slots(replicas: Sequence[ReplicaState]) -> frozenset[int]:
    """Slots whose deposit a batched multi-walker update already covers.

    The caller must not also call ``update`` on these, or every walker in the
    bucket would deposit twice.
    """
    return frozenset(
        slot
        for bucket in deposit_bias_buckets(replicas)
        if len(bucket) > 1
        for slot in bucket
    )


def _journal_replica_indices(
    kept: Sequence[ReplicaState],
    slots: Sequence[int] | None,
) -> tuple[int, ...]:
    out: list[int] = []
    for i, rep in enumerate(kept):
        slot = int(slots[i]) if slots is not None and i < len(slots) else i
        group = getattr(rep, "group_idx", None)
        out.append(int(group) if group is not None else slot)
    return tuple(out)


def _record_kernel_journal(
    journal: list[DepositRecord] | None,
    *,
    inner: Any,
    kept: Sequence[ReplicaState],
    slots: Sequence[int] | None,
    mc_step: int,
    height_scales: torch.Tensor | None,
    leading_ndim: int | None,
    deposit_weight_branch: str | None = None,
    after_update: bool,
) -> None:
    """Append one raw walker row before the bank update. Merge does not replace."""
    if journal is None or after_update:
        return
    append_deposit_records(
        journal,
        kept=kept,
        slots=slots,
        mc_step=mc_step,
        height_scales=height_scales,
        leading_ndim=leading_ndim,
        inner=inner,
        deposit_weight_branch=deposit_weight_branch,
    )


def _journal_and_update_single(
    journal: list[DepositRecord] | None,
    *,
    replica: ReplicaState,
    slot: int,
    bias: EnhancedSamplingBias,
    cv: CVValue,
    mc_step: int,
    leading_ndim: int | None,
    multithermal_journal: list[MultithermalObservationRecord] | None = None,
    deposit_weight_branch: str | None = None,
) -> None:
    """Record one single-slot deposit, then call ``bias.update`` unchanged."""
    kept = replica if replica.cv_committed is not None else replace(replica, cv_committed=cv)
    inner = _unwrap_explore(bias)
    composite = as_composite_oneopes_bias(inner)
    kernel = composite.kernel if composite is not None else (inner if inner is not None else bias)
    _record_kernel_journal(
        journal,
        inner=kernel,
        kept=(kept,),
        slots=(int(slot),),
        mc_step=mc_step,
        height_scales=None,
        leading_ndim=leading_ndim,
        deposit_weight_branch=deposit_weight_branch,
        after_update=False,
    )
    if composite is not None:
        append_multithermal_observation_records(
            multithermal_journal,
            kept=(kept,),
            slots=(int(slot),),
            mc_step=mc_step,
            leading_ndim=leading_ndim,
            bias=composite.multithermal,
            score_scale=float(composite.score_scale),
            noise_scale=float(composite.noise_scale),
        )
        composite.update(cv, mc_step, sums_committed=_path_stat_sums(replica.path))
        _record_kernel_journal(
            journal,
            inner=kernel,
            kept=(kept,),
            slots=(int(slot),),
            mc_step=mc_step,
            height_scales=None,
            leading_ndim=leading_ndim,
            deposit_weight_branch=deposit_weight_branch,
            after_update=True,
        )
        return
    bias.update(cv, mc_step)
    _record_kernel_journal(
        journal,
        inner=kernel,
        kept=(kept,),
        slots=(int(slot),),
        mc_step=mc_step,
        height_scales=None,
        leading_ndim=leading_ndim,
        deposit_weight_branch=deposit_weight_branch,
        after_update=True,
    )


def _deposit_one_bucket(
    replicas: Sequence[ReplicaState],
    bucket: Sequence[int],
    *,
    mc_step: int,
    leading_ndim: int | None,
    deposit_weight_mode: str = "vanilla",
    replica_ladder: Sequence[Mapping[str, Any]] | None = None,
    mbar_live_payload: dict[str, Any] | None = None,
    mbar_live_ess_min: float = 0.01,
    mbar_live_overlap_min: float = 0.0,
    deposit_journal: list[DepositRecord] | None = None,
    expanded_journal: list[ExpandedObservationRecord] | None = None,
    multithermal_journal: list[MultithermalObservationRecord] | None = None,
) -> str:
    """Deposit one bucket's committed CVs into its shared bias in one call."""
    members = [replicas[int(slot)] for slot in bucket]
    inner = _unwrap_explore(members[0].explore_bias)
    if inner is None:
        return "vanilla"

    composite = as_composite_kernel_expanded_bias(inner)
    if composite is not None:
        kept_slots = [
            int(slot) for slot in bucket if replicas[int(slot)].cv_committed is not None
        ]
        kept = [replicas[slot] for slot in kept_slots]
        if kept:
            cv_batch = torch.stack(
                [
                    _leading_cv_tensor(rep.cv_committed, leading_ndim=leading_ndim)
                    for rep in kept
                ],
                dim=0,
            )
            height_scales = None
            branch = "vanilla"
            mode = str(deposit_weight_mode or "vanilla").strip().lower()
            if mode != "vanilla":
                from tps_cofolding.evaluation.tps.mbar_live import (
                    compute_deposit_height_scales,
                    mbar_live_from_state_dict,
                )

                height_scales, branch = compute_deposit_height_scales(
                    kept,
                    deposit_weight_mode=mode,
                    ladder=replica_ladder or [],
                    mbar_live=mbar_live_from_state_dict(mbar_live_payload),
                    leading_ndim=leading_ndim,
                    ess_min=float(mbar_live_ess_min),
                    overlap_min=float(mbar_live_overlap_min),
                )
            _record_kernel_journal(
                deposit_journal,
                inner=composite.kernel,
                kept=kept,
                slots=kept_slots,
                mc_step=mc_step,
                height_scales=height_scales,
                leading_ndim=leading_ndim,
                deposit_weight_branch=branch,
                after_update=False,
            )
            append_multithermal_observation_records(
                multithermal_journal,
                kept=kept,
                slots=kept_slots,
                mc_step=mc_step,
                leading_ndim=leading_ndim,
                bias=composite.multithermal,
                score_scale=float(composite.score_scale),
                noise_scale=float(composite.noise_scale),
            )
            sums_batch = _path_stat_sums_batch([rep.path for rep in kept])
            composite.update_batch(
                cv_batch,
                mc_step,
                sums_batch=sums_batch,
                height_scales=height_scales,
                walker_ids=[int(rep.walker_idx) for rep in kept],
            )
            _record_kernel_journal(
                deposit_journal,
                inner=composite.kernel,
                kept=kept,
                slots=kept_slots,
                mc_step=mc_step,
                height_scales=height_scales,
                leading_ndim=leading_ndim,
                deposit_weight_branch=branch,
                after_update=True,
            )
        return branch

    expanded = as_expanded_score_pt_bias(inner)
    if expanded is not None and composite is None:
        # OPES-Expanded score-PT deposits from path statistics, not CV
        # kernels: every member's *committed* path (whichever the per-replica
        # tps_step accepted or held) contributes one observation to the
        # shared DeltaF update at this MC tick. Journal v(S) *before* DeltaF
        # moves, so a replay against the checkpointed (final) DeltaF can
        # recover log w_k = v(S_k)/kBT + log W_{r_k}(S_k).
        append_expanded_observation_records(
            expanded_journal,
            kept=members,
            slots=bucket,
            mc_step=mc_step,
            leading_ndim=leading_ndim,
            bias=expanded,
        )
        sums_batch = _path_stat_sums_batch([replicas[int(slot)].path for slot in bucket])
        expanded.update_batch_from_path_sums(sums_batch, mc_step)
        return "vanilla"

    kept_slots = [
        int(slot) for slot in bucket if replicas[int(slot)].cv_committed is not None
    ]
    kept = [replicas[slot] for slot in kept_slots]
    if not kept:
        return "vanilla"
    cv_batch = torch.stack(
        [
            _leading_cv_tensor(rep.cv_committed, leading_ndim=leading_ndim)
            for rep in kept
        ],
        dim=0,
    )

    height_scales = None
    branch = "vanilla"
    mode = str(deposit_weight_mode or "vanilla").strip().lower()
    if mode != "vanilla":
        from tps_cofolding.evaluation.tps.mbar_live import (
            compute_deposit_height_scales,
            mbar_live_from_state_dict,
        )

        # Scales are normalized within the bucket, which is the right scope: they
        # set relative kernel heights inside one bias, and buckets are separate
        # biases whose heights never compete.
        height_scales, branch = compute_deposit_height_scales(
            kept,
            deposit_weight_mode=mode,
            ladder=replica_ladder or [],
            mbar_live=mbar_live_from_state_dict(mbar_live_payload),
            leading_ndim=leading_ndim,
            ess_min=float(mbar_live_ess_min),
            overlap_min=float(mbar_live_overlap_min),
        )

    _record_kernel_journal(
        deposit_journal,
        inner=inner,
        kept=kept,
        slots=kept_slots,
        mc_step=mc_step,
        height_scales=height_scales,
        leading_ndim=leading_ndim,
        after_update=False,
    )

    update_batch = getattr(inner, "update_batch", None)
    if callable(update_batch):
        batch_kwargs: dict[str, Any] = {"height_scales": height_scales}
        try:
            if "walker_ids" in inspect.signature(update_batch).parameters:
                batch_kwargs["walker_ids"] = [int(rep.walker_idx) for rep in kept]
        except (TypeError, ValueError):
            pass
        update_batch(cv_batch, mc_step, **batch_kwargs)
    else:
        scales = [1.0] * int(cv_batch.shape[0])
        if height_scales is not None:
            record_host_read("deposit.height_scales", 1)
            scales = [float(v) for v in height_scales.detach().reshape(-1).cpu().tolist()]
        for i, row in enumerate(cv_batch):
            inner.update(row, mc_step, height_scale=scales[i])
    _record_kernel_journal(
        deposit_journal,
        inner=inner,
        kept=kept,
        slots=kept_slots,
        mc_step=mc_step,
        height_scales=height_scales,
        leading_ndim=leading_ndim,
        after_update=True,
    )
    return branch


def _deposit_by_bias_group(
    replicas: Sequence[ReplicaState],
    *,
    mc_step: int,
    leading_ndim: int | None,
    deposit_weight_mode: str = "vanilla",
    replica_ladder: Sequence[Mapping[str, Any]] | None = None,
    mbar_live_payload: dict[str, Any] | None = None,
    mbar_live_ess_min: float = 0.01,
    mbar_live_overlap_min: float = 0.0,
    deposit_journal: list[DepositRecord] | None = None,
    expanded_journal: list[ExpandedObservationRecord] | None = None,
    multithermal_journal: list[MultithermalObservationRecord] | None = None,
) -> str:
    """Deposit each multi-walker bias bucket once via ``update_batch``.

    Single-slot buckets are left to the caller's per-slot ``update``, which is
    what they have always used and what keeps this a no-op for every ladder
    where each rung owns its own bias.
    """
    global _SHARED_BATCH_DEPOSIT_LOGGED
    buckets = [b for b in deposit_bias_buckets(replicas) if len(b) > 1]
    if not buckets:
        return "vanilla"
    branch = "vanilla"
    for bucket in buckets:
        branch = _deposit_one_bucket(
            replicas,
            bucket,
            mc_step=mc_step,
            leading_ndim=leading_ndim,
            deposit_weight_mode=deposit_weight_mode,
            replica_ladder=replica_ladder,
            mbar_live_payload=mbar_live_payload,
            mbar_live_ess_min=mbar_live_ess_min,
            mbar_live_overlap_min=mbar_live_overlap_min,
            deposit_journal=deposit_journal,
            expanded_journal=expanded_journal,
            multithermal_journal=multithermal_journal,
        )
    if not _SHARED_BATCH_DEPOSIT_LOGGED:
        logger.info(
            "OneOPES batched explore deposit via update_batch "
            "(buckets=%s, one pace tick per bucket per MC round, branch=%s)",
            [len(b) for b in buckets],
            branch,
        )
        _SHARED_BATCH_DEPOSIT_LOGGED = True
    return branch


def _deposit_shared_from_state(
    state: OneOPESRunState,
    *,
    mc_step: int,
    leading_ndim: int | None,
) -> None:
    # ``deposit`` is nested inside ``shoot``; the round total counts it once.
    with get_round_timer().phase("deposit"):
        _deposit_by_bias_group(
            state.replicas,
            mc_step=mc_step,
            leading_ndim=leading_ndim,
            deposit_weight_mode=state.deposit_weight_mode,
            replica_ladder=state.replica_ladder,
            mbar_live_payload=state.mbar_live_payload,
            mbar_live_ess_min=state.mbar_live_ess_min,
            mbar_live_overlap_min=state.mbar_live_overlap_min,
            deposit_journal=state.deposit_journal,
            expanded_journal=state.expanded_journal,
            multithermal_journal=state.multithermal_journal,
        )


def shoot_chunk_count(n_replicas: int) -> int:
    """``generate_suffix`` calls one round of *n_replicas* rungs will issue."""
    cap = cross_replica_shoot_batch_cap()
    return max(1, -(-int(n_replicas) // cap))


def _warn_once_if_chunked(n_replicas: int, n_chunks: int) -> None:
    """Say so, once, when a ladder is being split across several launches.

    ``cross_replica_shoot_batch_cap`` defaults to 8, so a 58-rung ladder that
    does not set ``TPS_CROSS_REPLICA_SHOOT_BATCH`` runs eight sequential
    denoiser launches per round instead of one, at eight times the launch
    overhead and with no more parallelism on the device.
    """
    global _SHOOT_CHUNKING_WARNED
    if n_chunks <= 1 or _SHOOT_CHUNKING_WARNED:
        return
    _SHOOT_CHUNKING_WARNED = True
    logger.warning(
        "OneOPES: %d rungs are being shot in %d generate_suffix chunks "
        "(TPS_CROSS_REPLICA_SHOOT_BATCH=%d). Set it to %d to shoot the ladder "
        "in one launch.",
        n_replicas,
        n_chunks,
        cross_replica_shoot_batch_cap(),
        n_replicas,
    )


def _generate_path_local(
    kernel: TPSForwardKernel,
    *,
    batch_size: int,
    score_scale: torch.Tensor,
    noise_scale: torch.Tensor,
    mc_step: int | None = None,
    master_seed: int | None = None,
) -> TPSPath:
    """Chunked ``generate_path`` without distributed wrappers."""
    from tps_cofolding.evaluation.tps.row_rng import row_rng_chunk_context
    from tps_cofolding.evaluation.tps.stream_pool import (
        StreamPool,
        chunk_bounds,
        prepare_scale_chunk,
        stream_prefetch_enabled,
    )

    r = int(batch_size)
    cap = cross_replica_shoot_batch_cap()
    timer = get_round_timer()
    bounds = chunk_bounds(r, cap)
    if len(bounds) == 1:
        timer.count("path_chunks", 1)
        with row_rng_chunk_context(master_seed, mc_step, 0):
            return kernel.generate_path(
                batch_size=r,
                score_scale=score_scale,
                noise_scale=noise_scale,
            )
    pool = StreamPool() if stream_prefetch_enabled() else None
    chunks: list[TPSPath] = []
    pending = None
    if pool is not None and len(bounds) > 1:
        start0, end0 = bounds[0]
        pending = pool.prefetch(
            lambda s=start0, e=end0: prepare_scale_chunk(
                pool, score_scale, noise_scale, s, e,
            ),
        )
    for i, (start, end) in enumerate(bounds):
        if pool is not None and pending is not None:
            scales = pool.wait(pending)
            assert isinstance(scales, tuple)
            chunk_score, chunk_noise = scales
            if i + 1 < len(bounds):
                ns, ne = bounds[i + 1]
                pending = pool.prefetch(
                    lambda s=ns, e=ne: prepare_scale_chunk(
                        pool, score_scale, noise_scale, s, e,
                    ),
                )
            else:
                pending = None
        else:
            chunk_score = score_scale[start:end]
            chunk_noise = noise_scale[start:end]
        with row_rng_chunk_context(master_seed, mc_step, start):
            chunks.append(
                kernel.generate_path(
                    batch_size=end - start,
                    score_scale=chunk_score,
                    noise_scale=chunk_noise,
                ),
            )
    timer.count("path_chunks", len(chunks))
    _warn_once_if_chunked(r, len(chunks))
    return concat_paths_along_batch(chunks)


def _generate_path_chunked(
    kernel: TPSForwardKernel,
    *,
    batch_size: int,
    score_scale: torch.Tensor,
    noise_scale: torch.Tensor,
    mc_step: int | None = None,
    master_seed: int | None = None,
) -> TPSPath:
    """``generate_path`` in chunks of :func:`cross_replica_shoot_batch_cap`."""
    return _generate_path_local(
        kernel,
        batch_size=batch_size,
        score_scale=score_scale,
        noise_scale=noise_scale,
        mc_step=mc_step,
        master_seed=master_seed,
    )


def _generate_suffix_local(
    kernel: TPSForwardKernel,
    x_k: torch.Tensor,
    *,
    start_step: int,
    score_scale: torch.Tensor,
    noise_scale: torch.Tensor,
    mc_step: int | None = None,
    master_seed: int | None = None,
    step_eps_override: Sequence[torch.Tensor] | None = None,
    replay: dict[str, Any] | None = None,
) -> TPSPath:
    """Chunked ``generate_suffix`` without distributed wrappers.

    ``replay`` holds Algorithm 18 replay inputs (``step_aug_override``,
    ``prefix_velocity``) batched like ``x_k``; they are sliced per chunk.
    """
    from tps_cofolding.evaluation.tps.af3_replay import slice_replay
    from tps_cofolding.evaluation.tps.row_rng import row_rng_chunk_context
    from tps_cofolding.evaluation.tps.stream_pool import (
        StreamPool,
        chunk_bounds,
        prepare_scale_chunk,
        stream_prefetch_enabled,
    )

    r = int(x_k.shape[0])
    cap = cross_replica_shoot_batch_cap()
    timer = get_round_timer()
    bounds = chunk_bounds(r, cap)
    if len(bounds) == 1:
        timer.count("suffix_chunks", 1)
        suffix_kwargs: dict[str, Any] = {}
        if step_eps_override is not None:
            suffix_kwargs["step_eps_override"] = list(step_eps_override)
        if replay:
            suffix_kwargs.update(replay)
        with row_rng_chunk_context(master_seed, mc_step, 0):
            return kernel.generate_suffix(
                x_k,
                start_step=start_step,
                score_scale=score_scale,
                noise_scale=noise_scale,
                **suffix_kwargs,
            )
    pool = StreamPool() if stream_prefetch_enabled() else None
    chunks: list[TPSPath] = []
    pending = None
    if pool is not None and len(bounds) > 1:
        start0, end0 = bounds[0]
        pending = pool.prefetch(
            lambda s=start0, e=end0: (
                prepare_scale_chunk(pool, score_scale, noise_scale, s, e),
                pool.slice_contiguous(x_k, s, e),
            ),
        )
    for i, (start, end) in enumerate(bounds):
        if pool is not None and pending is not None:
            prepared = pool.wait(pending)
            assert isinstance(prepared, tuple)
            (chunk_score, chunk_noise), chunk_x = prepared
            if i + 1 < len(bounds):
                ns, ne = bounds[i + 1]
                pending = pool.prefetch(
                    lambda s=ns, e=ne: (
                        prepare_scale_chunk(pool, score_scale, noise_scale, s, e),
                        pool.slice_contiguous(x_k, s, e),
                    ),
                )
            else:
                pending = None
        else:
            chunk_score = score_scale[start:end]
            chunk_noise = noise_scale[start:end]
            chunk_x = x_k[start:end]
        chunk_kwargs: dict[str, Any] = {}
        if step_eps_override is not None:
            chunk_kwargs["step_eps_override"] = [
                eps[start:end] for eps in step_eps_override
            ]
        if replay:
            chunk_kwargs.update(slice_replay(replay, start, end))
        with row_rng_chunk_context(master_seed, mc_step, start):
            chunks.append(
                kernel.generate_suffix(
                    chunk_x,
                    start_step=start_step,
                    score_scale=chunk_score,
                    noise_scale=chunk_noise,
                    **chunk_kwargs,
                ),
            )
    timer.count("suffix_chunks", len(chunks))
    _warn_once_if_chunked(r, len(chunks))
    return concat_paths_along_batch(chunks)


def _generate_suffix_chunked(
    kernel: TPSForwardKernel,
    x_k: torch.Tensor,
    *,
    start_step: int,
    score_scale: torch.Tensor,
    noise_scale: torch.Tensor,
    mc_step: int | None = None,
    master_seed: int | None = None,
    step_eps_override: Sequence[torch.Tensor] | None = None,
    replay: dict[str, Any] | None = None,
) -> TPSPath:
    """``generate_suffix`` in chunks of :func:`cross_replica_shoot_batch_cap`."""
    from tps_cofolding.evaluation.tps.distributed_shoot import (
        generate_suffix_distributed,
        suffix_ddp_requested,
    )

    seed = int(master_seed) if master_seed is not None else 0
    step = int(mc_step) if mc_step is not None else 0
    if suffix_ddp_requested():
        return generate_suffix_distributed(
            _generate_suffix_local,
            kernel,
            x_k,
            start_step=int(start_step),
            score_scale=score_scale,
            noise_scale=noise_scale,
            mc_step=step,
            master_seed=seed,
            step_eps_override=step_eps_override,
            replay=replay,
        )

    return _generate_suffix_local(
        kernel,
        x_k,
        start_step=start_step,
        score_scale=score_scale,
        noise_scale=noise_scale,
        mc_step=mc_step,
        master_seed=master_seed,
        step_eps_override=step_eps_override,
        replay=replay,
    )


def _batched_pcn_step_eps_overrides(
    replicas: Sequence[ReplicaState],
    *,
    shoot_index: int,
    pcn_config: Any,
    rng: random.Random,
    step_rot_new: Sequence[torch.Tensor] | None = None,
) -> list[torch.Tensor]:
    """Per-suffix-step batched ``step_eps`` overrides for cross-replica pCN.

    Each replica's stored noise is first re-standardized against the rung that
    holds it now -- the rung the batched suffix is about to be drawn on -- so a
    path that arrived by a swap is refreshed in its holder's latents. When
    ``step_rot_new`` is provided (unified ``augmentation="pcn"``), each noisy
    step is co-rotated from its stored step frame into its new step frame before
    mixing with fresh noise.
    """
    from tps_cofolding.evaluation.tps.pcn import (
        PCNConfig,
        pcn_refresh_step,
        pcn_refresh_step_with_rotation,
        rung_base_draws,
    )

    cfg = pcn_config if pcn_config is not None else PCNConfig()
    L = replicas[0].path.n_steps
    if any(
        rep.path.step_eps is None or rep.path.step_noise_var is None
        for rep in replicas
    ):
        raise ValueError("batched pCN requires step_eps on every replica path")
    k = int(shoot_index)
    n_suff = L - k
    if n_suff <= 0:
        return []
    n_rep = len(replicas)
    ref_eps = replicas[0].path.step_eps
    assert ref_eps is not None
    device = ref_eps.device

    held = [
        rung_base_draws(
            rep.path,
            shift=drift_shift_scale(
                score_scale=rep.config.tempering_params[0],
                noise_scale=rep.config.tempering_params[1],
            ),
            noise_scale=rep.config.tempering_params[1],
            start_step=k,
        )
        for rep in replicas
    ]
    held_all = torch.cat(held, dim=1).contiguous()  # (n_suff, n_rep, N, 3)

    q_mat = torch.stack(
        [rep.path.step_noise_var[k:L].reshape(n_suff) for rep in replicas], dim=1,  # type: ignore[index]
    )
    record_host_read("pcn.q", 1)
    q_col0 = q_mat[:, 0].detach().cpu().tolist()
    uniform_q = bool((q_mat == q_mat[:, :1]).all().item())

    co_rotate = (
        step_rot_new is not None
        and all(rep.path.step_rot is not None and not rep.path.step_aug_identity for rep in replicas)
    )
    rot_old_all = (
        torch.cat([rep.path.step_rot[k:L] for rep in replicas], dim=1).contiguous()  # type: ignore[index]
        if co_rotate
        else None
    )
    gen = torch.Generator(device=device)
    gen.manual_seed(int(rng.getrandbits(63)))
    rho_f = float(cfg.rho)
    overrides: list[torch.Tensor] = []
    for offset in range(n_suff):
        q_step: float | torch.Tensor = float(q_col0[offset]) if uniform_q else q_mat[offset]
        if co_rotate:
            assert step_rot_new is not None and rot_old_all is not None
            overrides.append(
                pcn_refresh_step_with_rotation(
                    held_all[offset],
                    rho_f,
                    q_step,
                    rot_old=rot_old_all[offset],
                    rot_new=step_rot_new[offset],
                    generator=gen,
                ),
            )
        else:
            overrides.append(
                pcn_refresh_step(
                    held_all[offset],
                    rho_f,
                    q_step,
                    generator=gen,
                ),
            )
    return overrides


def _generate_suffixes_ragged(
    kernel: TPSForwardKernel,
    x_starts: Sequence[torch.Tensor],
    start_steps: Sequence[int],
    *,
    end_step: int,
    score_scale: torch.Tensor,
    noise_scale: torch.Tensor,
    mc_step: int | None = None,
    master_seed: int | None = None,
    eps_overrides: Sequence[Sequence[torch.Tensor] | None] | None = None,
    aug_overrides: Sequence[Sequence[Any] | None] | None = None,
    packed_overrides: Any | None = None,
    prefix_velocities: Sequence[torch.Tensor | None] | None = None,
) -> list[TPSPath]:
    """Generate per-walker suffixes with independent ``start_steps[r]``.

    On Algorithm 18 cores (without an atom-permutation wrapper), batches all
    active walkers ``start_steps[r] <= s`` at each step ``s`` into a single GPU
    denoiser call via :func:`af3_segment_ragged`. On other kernels, groups
    walkers sharing the same ``k_r`` and calls :func:`_generate_suffix_chunked`.
    """
    from tps_cofolding.backends.af3.segment import af3_segment_ragged
    from tps_cofolding.evaluation.tps.af3_replay import af3_core_of

    n = len(x_starts)
    if n == 0:
        return []
    core = af3_core_of(kernel)
    if core is not None and not hasattr(kernel, "permutation"):
        inner = getattr(kernel, "inner", kernel)
        ensure = getattr(inner, "_ensure_schedule", None)
        if callable(ensure):
            ensure()
        sched_power = float(getattr(inner, "_schedule_power", 0.0))
        return af3_segment_ragged(
            core,
            x_starts,
            start_steps,
            end_step,
            noise_scale=noise_scale,
            score_scale=score_scale,
            schedule_power=sched_power,
            eps_overrides=eps_overrides,
            aug_overrides=aug_overrides,
            packed_overrides=packed_overrides,
            prefix_velocities=prefix_velocities,
            batch_cap=cross_replica_shoot_batch_cap(),
        )

    # Generic fallback: group walkers by unique k_r and batch each group.
    sorted_pos: dict[int, int] | None = None
    if packed_overrides is not None:
        sorted_pos = {orig_r: j for j, orig_r in enumerate(packed_overrides.order)}
    groups: dict[int, list[int]] = {}
    for idx, k_r in enumerate(start_steps):
        groups.setdefault(int(k_r), []).append(idx)
    out: list[TPSPath | None] = [None] * n
    for k_r, member_ids in groups.items():
        idx_t = torch.tensor(member_ids, device=x_starts[0].device, dtype=torch.long)
        x_grp = torch.cat([x_starts[i] for i in member_ids], dim=0)
        g_grp = score_scale.index_select(0, idx_t)
        c_grp = noise_scale.index_select(0, idx_t)
        n_suff = int(end_step) - k_r
        eps_grp: list[torch.Tensor] | None = None
        if packed_overrides is not None and packed_overrides.eps is not None and sorted_pos is not None:
            pos_t = torch.tensor([sorted_pos[i] for i in member_ids], device=packed_overrides.eps.device, dtype=torch.long)
            off = k_r - packed_overrides.k_min
            eps_slice = packed_overrides.eps[off : off + n_suff].index_select(1, pos_t)
            eps_grp = [eps_slice[j] for j in range(n_suff)]
        elif eps_overrides is not None and all(eps_overrides[i] is not None for i in member_ids):
            eps_grp = [
                torch.cat([eps_overrides[i][j] for i in member_ids], dim=0)  # type: ignore[index]
                for j in range(n_suff)
            ]
        replay_grp: dict[str, Any] = {}
        if packed_overrides is not None and packed_overrides.rot is not None and sorted_pos is not None:
            pos_t = torch.tensor([sorted_pos[i] for i in member_ids], device=packed_overrides.rot.device, dtype=torch.long)
            off = k_r - packed_overrides.k_min
            rot_slice = packed_overrides.rot[off : off + n_suff].index_select(1, pos_t)
            trans_slice = packed_overrides.trans[off : off + n_suff].index_select(1, pos_t)
            if packed_overrides.quat is not None:
                quat_slice = packed_overrides.quat[off : off + n_suff].index_select(1, pos_t)
                replay_grp["step_aug_override"] = [
                    (rot_slice[j], trans_slice[j], quat_slice[j]) for j in range(n_suff)
                ]
            else:
                replay_grp["step_aug_override"] = [
                    (rot_slice[j], trans_slice[j]) for j in range(n_suff)
                ]
        elif aug_overrides is not None and all(aug_overrides[i] is not None for i in member_ids):
            replay_grp["step_aug_override"] = [
                tuple(
                    torch.cat([aug_overrides[i][j][slot] for i in member_ids], dim=0)  # type: ignore[index]
                    for slot in range(len(aug_overrides[member_ids[0]][j]))  # type: ignore[index]
                )
                for j in range(n_suff)
            ]
        if prefix_velocities is not None and all(prefix_velocities[i] is not None for i in member_ids):
            replay_grp["prefix_velocity"] = torch.cat(
                [prefix_velocities[i] for i in member_ids], dim=0,  # type: ignore[misc]
            )
        suff_grp = _generate_suffix_chunked(
            kernel,
            x_grp,
            start_step=k_r,
            score_scale=g_grp,
            noise_scale=c_grp,
            mc_step=mc_step,
            master_seed=master_seed,
            step_eps_override=eps_grp,
            replay=replay_grp or None,
        )
        for local_i, global_i in enumerate(member_ids):
            out[global_i] = batched_suffix_for_replica(suff_grp, local_i)
    return [p for p in out if p is not None]


def _ragged_pcn_overrides(
    replicas: Sequence[ReplicaState],
    *,
    start_steps: Sequence[int],
    pcn_config: Any,
    aug_mode: str,
    rng: random.Random,
) -> Any:
    """Contiguous L2-cache-friendly GPU pCN overrides for independent ``start_steps``.

    Sorts walkers once by ascending ``start_steps`` so active walkers at every
    step ``s`` occupy a zero-copy contiguous prefix ``[:n_active]``. Small SE(3)
    tensors ``(n_span, W, 3, 3)`` are refreshed in one batched GPU call; large
    ``(n_span, W, N, 3)`` noise tensors are refreshed step-by-step in-place on
    the contiguous ``[:n_active]`` prefix using a single shared ``torch.Generator``
    (keeping working sets inside GPU L2 cache with zero per-step host syncs).
    """
    from tps_cofolding.backends.af3.augmentation import sample_quat_gaussian_from_rotation
    from tps_cofolding.backends.af3.segment import PackedRaggedOverrides
    from tps_cofolding.evaluation.tps.pcn import (
        AUGMENTATION_KEEP,
        AUGMENTATION_PCN,
        PCNConfig,
        pcn_refresh_se3_step,
        pcn_refresh_step,
        pcn_refresh_step_with_rotation,
    )

    cfg = pcn_config if pcn_config is not None else PCNConfig()
    r = len(replicas)
    L = replicas[0].path.n_steps
    if any(rep.path.step_eps is None or rep.path.step_noise_var is None for rep in replicas):
        raise ValueError("ragged pCN requires step_eps on every replica path")

    starts = [int(k) for k in start_steps]
    order = tuple(sorted(range(r), key=starts.__getitem__))
    starts_sorted = [starts[idx] for idx in order]
    k_min = starts_sorted[0]
    n_span = L - k_min

    ref_eps = replicas[order[0]].path.step_eps
    assert ref_eps is not None
    device, dtype = ref_eps.device, ref_eps.dtype

    if n_span <= 0:
        return PackedRaggedOverrides(order=order, k_min=k_min)

    # One shared GPU generator avoids 600+ per-step Generator constructions.
    gen = torch.Generator(device=device)
    gen.manual_seed(int(rng.getrandbits(63)))

    # Read noise_var schedule once (single host read instead of 200 per round).
    q_mat = torch.stack(
        [replicas[idx].path.step_noise_var[k_min:L].reshape(n_span) for idx in order], dim=1,  # type: ignore[index]
    )
    record_host_read("pcn.q", 1)
    q_col0 = q_mat[:, 0].detach().cpu().tolist()
    uniform_q_across_walkers = bool((q_mat == q_mat[:, :1]).all().item())

    # Small SE(3) tensors (~1 MB total for L=200, W=148): refresh all steps in one GPU pass.
    has_stored_aug = all(
        rep.path.step_rot is not None and not rep.path.step_aug_identity for rep in replicas
    )
    rho_f = float(cfg.rho)
    rot_old_all: torch.Tensor | None = None
    rot_buf: torch.Tensor | None = None
    trans_buf: torch.Tensor | None = None
    quat_buf: torch.Tensor | None = None

    if has_stored_aug and aug_mode == AUGMENTATION_PCN:
        rot_old_all = torch.cat(
            [replicas[idx].path.step_rot[k_min:L] for idx in order], dim=1,  # type: ignore[index]
        ).contiguous()
        trans_all = torch.cat(
            [replicas[idx].path.step_trans[k_min:L] for idx in order], dim=1,  # type: ignore[index]
        ).contiguous()
        all_have_quat = all(replicas[idx].path.step_quat is not None for idx in order)
        any_have_quat = any(replicas[idx].path.step_quat is not None for idx in order)
        if all_have_quat:
            quat_all: torch.Tensor | None = torch.cat(
                [replicas[idx].path.step_quat[k_min:L] for idx in order], dim=1,  # type: ignore[index]
            ).contiguous()
        elif any_have_quat:
            quat_all = torch.cat(
                [
                    replicas[idx].path.step_quat[k_min:L]  # type: ignore[index]
                    if replicas[idx].path.step_quat is not None
                    else sample_quat_gaussian_from_rotation(replicas[idx].path.step_rot[k_min:L], generator=gen)  # type: ignore[index]
                    for idx in order
                ],
                dim=1,
            ).contiguous()
        else:
            quat_all = None
        rot_buf, trans_buf, quat_buf = pcn_refresh_se3_step(
            rot_old_all, trans_all, rho_f, quat=quat_all, generator=gen,
        )
    elif has_stored_aug and aug_mode == AUGMENTATION_KEEP:
        rot_buf = torch.cat(
            [replicas[idx].path.step_rot[k_min:L] for idx in order], dim=1,  # type: ignore[index]
        ).contiguous()
        trans_buf = torch.cat(
            [replicas[idx].path.step_trans[k_min:L] for idx in order], dim=1,  # type: ignore[index]
        ).contiguous()
        if all(replicas[idx].path.step_quat is not None for idx in order):
            quat_buf = torch.cat(
                [replicas[idx].path.step_quat[k_min:L] for idx in order], dim=1,  # type: ignore[index]
            ).contiguous()

    # Large (n_span, W, N, 3) noise buffer: step-by-step on contiguous [:n_active]
    # slices keeps working memory inside L2 cache (~3.6 MB/step vs ~2.5 GB flattened).
    eps_buf = torch.cat(
        [replicas[idx].path.step_eps[k_min:L] for idx in order], dim=1,  # type: ignore[index]
    ).contiguous()

    has_any_tilt = any(replicas[idx].path.step_tilt_dir is not None for idx in order)
    s_now: torch.Tensor | None = None
    c_now: torch.Tensor | None = None
    if has_any_tilt:
        s_now = torch.tensor(
            [
                drift_shift_scale(
                    score_scale=replicas[idx].config.tempering_params[0],
                    noise_scale=replicas[idx].config.tempering_params[1],
                )
                for idx in order
            ],
            device=device,
            dtype=torch.float64,
        ).view(r, 1, 1)
        c_now = torch.tensor(
            [float(replicas[idx].config.tempering_params[1]) for idx in order],
            device=device,
            dtype=torch.float64,
        ).view(r, 1, 1)

    n_active = 0
    for step_off, s in enumerate(range(k_min, L)):
        while n_active < r and starts_sorted[n_active] <= s:
            n_active += 1
        if n_active == 0:
            continue
        eps_s = eps_buf[step_off, :n_active]
        if has_any_tilt:
            assert s_now is not None and c_now is not None
            # Only re-standardize walkers that actually recorded tilt_dir on step s.
            active_order = order[:n_active]
            if any(replicas[idx].path.step_tilt_dir is not None for idx in active_order):
                dir_s = torch.cat(
                    [
                        replicas[idx].path.step_tilt_dir[s]  # type: ignore[index]
                        if replicas[idx].path.step_tilt_dir is not None
                        else torch.zeros_like(eps_s[j : j + 1])
                        for j, idx in enumerate(active_order)
                    ],
                    dim=0,
                ).to(device=device, dtype=torch.float64)
                nan_s = torch.tensor(float("nan"), device=device, dtype=torch.float64)
                s_b = torch.stack(
                    [
                        replicas[idx].path.step_tilt_shift[s].reshape(()).to(device=device, dtype=torch.float64)  # type: ignore[index]
                        if replicas[idx].path.step_tilt_dir is not None
                        else nan_s
                        for idx in active_order
                    ],
                ).view(n_active, 1, 1)
                c_b = torch.stack(
                    [
                        replicas[idx].path.step_noise_scale[s].reshape(()).to(device=device, dtype=torch.float64)  # type: ignore[index]
                        if replicas[idx].path.step_tilt_dir is not None
                        else nan_s
                        for idx in active_order
                    ],
                ).view(n_active, 1, 1)
                known = torch.isfinite(s_b) & torch.isfinite(c_b)
                conv = (
                    torch.nan_to_num(c_b) * eps_s.to(dtype=torch.float64)
                    + (torch.nan_to_num(s_b) - s_now[:n_active]) * dir_s
                ) / c_now[:n_active]
                eps_s = torch.where(known, conv, eps_s.to(dtype=torch.float64)).to(dtype=dtype)

        q_s: float | torch.Tensor = float(q_col0[step_off]) if uniform_q_across_walkers else q_mat[step_off, :n_active]
        if rot_old_all is not None and rot_buf is not None:
            eps_buf[step_off, :n_active] = pcn_refresh_step_with_rotation(
                eps_s,
                rho_f,
                q_s,
                rot_old=rot_old_all[step_off, :n_active],
                rot_new=rot_buf[step_off, :n_active],
                generator=gen,
            )
        else:
            eps_buf[step_off, :n_active] = pcn_refresh_step(
                eps_s,
                rho_f,
                q_s,
                generator=gen,
            )

    return PackedRaggedOverrides(
        order=order,
        k_min=k_min,
        eps=eps_buf,
        rot=rot_buf,
        trans=trans_buf,
        quat=quat_buf,
    )


def _ragged_prefix_velocities(
    kernel: TPSForwardKernel,
    replicas: Sequence[ReplicaState],
    start_steps: Sequence[int],
    *,
    score_scale: torch.Tensor,
    noise_scale: torch.Tensor,
) -> list[torch.Tensor | None] | None:
    """Batched extraction of ``u_{k_r - 1}`` for walkers with ``0 < k_r < L``."""
    from tps_cofolding.backends.af3.segment import af3_gate_value
    from tps_cofolding.evaluation.tps.af3_replay import (
        _velocity_needed,
        af3_core_of,
        af3_replay_for_path,
    )

    core = af3_core_of(kernel)
    if core is None or not replicas:
        return None
    if not _velocity_needed(core, score_scale, noise_scale):
        return None
    L = replicas[0].path.n_steps
    pos_ids = [idx for idx, k_i in enumerate(start_steps) if 0 < int(k_i) < L]
    if not pos_ids:
        return None

    inner = getattr(kernel, "inner", kernel)
    ensure = getattr(inner, "_ensure_schedule", None)
    if callable(ensure):
        ensure()
    sched_power = float(getattr(inner, "_schedule_power", 0.0))

    # Fast vectorized path when every needed replica recorded step_tilt_dir.
    if all(replicas[i].path.step_tilt_dir is not None for i in pos_ids):
        d_rows = torch.cat(
            [replicas[i].path.step_tilt_dir[int(start_steps[i])] for i in pos_ids], dim=0,  # type: ignore[index]
        )
        if bool(torch.isfinite(d_rows).all()):
            factors = torch.tensor(
                [
                    float(af3_gate_value(core, core.schedule[int(start_steps[i])].sigma_tm, schedule_power=sched_power))
                    * float(core.schedule[int(start_steps[i])].noise_var)
                    for i in pos_ids
                ],
                device=d_rows.device,
                dtype=d_rows.dtype,
            ).view(-1, 1, 1)
            safe_f = torch.where(factors > 0.0, factors, torch.ones_like(factors))
            u_rot = torch.where(factors > 0.0, d_rows / safe_f, torch.zeros_like(d_rows))
            if all(
                replicas[i].path.step_rot is not None and not replicas[i].path.step_aug_identity
                for i in pos_ids
            ):
                rots = torch.cat(
                    [replicas[i].path.step_rot[int(start_steps[i])] for i in pos_ids], dim=0,  # type: ignore[index]
                ).to(device=u_rot.device, dtype=u_rot.dtype)
                u_all = torch.bmm(u_rot, rots.transpose(-1, -2))
            else:
                u_all = u_rot
            out: list[torch.Tensor | None] = [None] * len(replicas)
            for local_i, global_i in enumerate(pos_ids):
                out[global_i] = u_all[local_i : local_i + 1]
            return out

    # Fallback: per-walker replay (recomputes velocity via denoiser if unrecorded).
    out_fb: list[torch.Tensor | None] = [None] * len(replicas)
    for idx in pos_ids:
        rep = replicas[idx]
        rep_replay = af3_replay_for_path(
            kernel,
            rep.path,
            int(start_steps[idx]),
            score_scale=float(rep.config.tempering_params[0]),
            noise_scale=float(rep.config.tempering_params[1]),
            keep_augmentation=False,
        )
        out_fb[idx] = rep_replay.get("prefix_velocity")
    return out_fb


def _pcn_replicas_cross_batched(
    state: OneOPESRunState,
    *,
    mc_step: int,
    kernel: TPSForwardKernel,
    cv_fn: Callable[[torch.Tensor], CVValue],
    rng: random.Random,
    leading_ndim: int | None,
    shoot_min_frac: float = 0.0,
    shoot_index_config: ShootIndexConfig | None = None,
    pcn_config: Any | None = None,
    deposit_bias: bool = True,
) -> None:
    """Shared shoot index and one batched pCN suffix for all replicas."""
    replicas = state.replicas
    r = len(replicas)
    batched_slots = batched_deposit_slots(replicas)
    device = replicas[0].path.trajectory.device
    score_scale, noise_scale = _rung_scale_tensors(
        [rep.config for rep in replicas], device=device,
    )
    from tps_cofolding.evaluation.tps.af3_replay import af3_replay_for_replicas
    from tps_cofolding.evaluation.tps.pcn import (
        AUGMENTATION_PCN,
        PCNConfig,
        pcn_refresh_initial,
        resolve_kernel_initial_sigma,
        try_resolve_kernel_initial_sigma,
    )

    L = replicas[0].path.n_steps
    cfg = pcn_config if pcn_config is not None else PCNConfig()
    independent_k = (
        shoot_index_config is not None
        and bool(getattr(shoot_index_config, "independent_shoot_index", False))
        and not bool(getattr(cfg, "full_seed", False))
    )
    _raw_seed = os.environ.get("TPS_MASTER_SEED", "").strip()
    _master_seed = int(_raw_seed) if _raw_seed else None
    shooting_biases = [
        _shooting_bias_for_replica(rep, rep.explore_bias) for rep in replicas
    ]
    aug_mode = str(getattr(cfg, "augmentation", "keep")).lower()

    if independent_k:
        sigmas_host = (
            replicas[0].path.sigmas.detach().cpu().tolist()
            if replicas[0].path.sigmas is not None
            else None
        )
        nv_host = (
            replicas[0].path.step_noise_var.detach().cpu().tolist()
            if replicas[0].path.step_noise_var is not None
            else None
        )
        k_list = [
            (
                _sample_shoot_index(
                    L,
                    rng,
                    shoot_min_frac=shoot_min_frac,
                    sigmas=sigmas_host,
                    config=shoot_index_config,
                    noise_var=nv_host,
                )
                if L > 1
                else max(L, 0)
            )
            for _ in replicas
        ]
        zero_ids = [idx for idx, k_i in enumerate(k_list) if k_i == 0]
        sigma_init = (
            try_resolve_kernel_initial_sigma(kernel)
            if bool(getattr(cfg, "should_refresh_initial_at_zero", False)) and zero_ids
            else None
        )
        x_starts: list[torch.Tensor] = [
            rep.path.trajectory[k_i] for rep, k_i in zip(replicas, k_list, strict=True)
        ]
        if zero_ids and sigma_init is not None:
            x0_batch = torch.cat([replicas[i].path.trajectory[0] for i in zero_ids], dim=0)
            x0_refreshed = pcn_refresh_initial(x0_batch, float(cfg.rho), sigma_init, rng=rng)
            for local_i, global_i in enumerate(zero_ids):
                x_starts[global_i] = x0_refreshed[local_i : local_i + 1]
        score_scale = score_scale.to(device=x_starts[0].device)
        noise_scale = noise_scale.to(device=x_starts[0].device)
        packed_overrides = _ragged_pcn_overrides(
            replicas,
            start_steps=k_list,
            pcn_config=cfg,
            aug_mode=aug_mode,
            rng=rng,
        )
        prefix_vels = _ragged_prefix_velocities(
            kernel,
            replicas,
            k_list,
            score_scale=score_scale,
            noise_scale=noise_scale,
        )
        cv_old_list: list[torch.Tensor] = []
        for rep, bias in zip(replicas, shooting_biases, strict=True):
            if bias is None:
                cv_old_list.append(torch.zeros(1, device=x_starts[0].device, dtype=torch.float64))
                continue
            needs_full = _bias_uses_full_cv(bias)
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
                cv_t = torch.as_tensor(cv_t, dtype=torch.float64, device=x_starts[0].device)
            cv_old_list.append(cv_t.reshape(-1).to(device=x_starts[0].device, dtype=torch.float64))
        cv_old = torch.stack(cv_old_list, dim=0)
        suffixes = _generate_suffixes_ragged(
            kernel,
            x_starts,
            k_list,
            end_step=L,
            score_scale=score_scale,
            noise_scale=noise_scale,
            mc_step=mc_step,
            master_seed=_master_seed,
            packed_overrides=packed_overrides,
            prefix_velocities=prefix_vels,
        )
        candidates = [
            _splice_path(rep.path, suffixes[r_idx], k_list[r_idx])
            for r_idx, rep in enumerate(replicas)
        ]
    else:
        if bool(getattr(cfg, "full_seed", False)):
            k = 0
            sigma_init = resolve_kernel_initial_sigma(kernel)
            x_k = pcn_refresh_initial(
                torch.cat([rep.path.trajectory[0] for rep in replicas], dim=0),
                float(cfg.rho),
                sigma_init,
                rng=rng,
            )
        else:
            k = (
                _sample_shoot_index(
                    L,
                    rng,
                    shoot_min_frac=shoot_min_frac,
                    sigmas=replicas[0].path.sigmas,
                    config=shoot_index_config,
                    noise_var=replicas[0].path.step_noise_var,
                )
                if L > 1
                else max(L, 0)
            )
            if k == 0 and bool(getattr(cfg, "should_refresh_initial_at_zero", False)):
                sigma_init = try_resolve_kernel_initial_sigma(kernel)
                if sigma_init is not None:
                    x_k = pcn_refresh_initial(
                        torch.cat([rep.path.trajectory[0] for rep in replicas], dim=0),
                        float(cfg.rho),
                        sigma_init,
                        rng=rng,
                    )
                else:
                    x_k = torch.cat([rep.path.trajectory[k] for rep in replicas], dim=0)
            else:
                x_k = torch.cat([rep.path.trajectory[k] for rep in replicas], dim=0)
        score_scale = score_scale.to(device=x_k.device)
        noise_scale = noise_scale.to(device=x_k.device)
        replay = af3_replay_for_replicas(
            kernel,
            [rep.path for rep in replicas],
            k,
            score_scale=score_scale,
            noise_scale=noise_scale,
            augmentation=aug_mode,
            rho=float(cfg.rho),
            rng=rng,
        )
        step_rot_new = (
            [entry[0] for entry in replay["step_aug_override"]]
            if aug_mode == AUGMENTATION_PCN and "step_aug_override" in replay
            else None
        )
        step_eps_override = _batched_pcn_step_eps_overrides(
            replicas,
            shoot_index=k,
            pcn_config=pcn_config,
            rng=rng,
            step_rot_new=step_rot_new,
        )
        cv_old_list = []
        for rep, bias in zip(replicas, shooting_biases, strict=True):
            if bias is None:
                cv_old_list.append(torch.zeros(1, device=x_k.device, dtype=torch.float64))
                continue
            needs_full = _bias_uses_full_cv(bias)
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
        suffix = _generate_suffix_chunked(
            kernel,
            x_k,
            start_step=k,
            score_scale=score_scale,
            noise_scale=noise_scale,
            mc_step=mc_step,
            master_seed=_master_seed,
            step_eps_override=step_eps_override,
            replay=replay,
        )
        suffix_sigmas = _sigmas_list(suffix)
        prefix_sigmas = _sigmas_list(replicas[0].path)
        candidate_sigmas = _splice_sigmas_list(prefix_sigmas, suffix_sigmas, k)
        if suffix.trajectory.shape[1] != r:
            raise RuntimeError(
                f"batched pCN generate_suffix returned walker dim "
                f"{suffix.trajectory.shape[1]} != n_replicas {r}",
            )

        candidates = []
        for r_idx, rep in enumerate(replicas):
            suffix_i = batched_suffix_for_replica(suffix, r_idx)
            candidates.append(_splice_path(rep.path, suffix_i, k))

    cand_terminals = torch.cat([c.terminal for c in candidates], dim=0)
    any_bias = any(b is not None for b in shooting_biases)
    accepted_mask = [True] * r
    log_ratios = [0.0] * r
    cv_new: torch.Tensor | None = None
    if any_bias:
        cv_new = _cv_batch(cv_fn, cand_terminals)
        factors = _local_move_accept_factors(
            shooting_biases,
            replicas,
            candidates,
            cv_old,
            cv_new,
            leading_ndim=leading_ndim,
        )
        metro, log_ratio_t = _metropolis_mask(factors, rng)
        accepted_t = metro
        record_host_read("shoot.metropolis", 2)
        accepted_mask = accepted_t.tolist()
        log_ratios = log_ratio_t.detach().tolist()

    for r_idx, rep in enumerate(replicas):
        accepted = bool(accepted_mask[r_idx])
        bias = shooting_biases[r_idx]
        if accepted:
            rep.path = candidates[r_idx]
            if bias is not None and cv_new is not None:
                rep.cv_committed = cv_new[r_idx]
        if deposit_bias and bias is not None and r_idx not in batched_slots:
            committed = rep.cv_committed
            if committed is None:
                committed = cv_old[r_idx]
            cv_dep = (
                _leading_cv_for_bias(committed, leading_ndim=leading_ndim)
                if isinstance(committed, torch.Tensor)
                else committed
            )
            _journal_and_update_single(
                state.deposit_journal,
                replica=rep,
                slot=r_idx,
                bias=bias,
                cv=cv_dep,
                mc_step=mc_step,
                leading_ndim=leading_ndim,
                multithermal_journal=state.multithermal_journal,
            )
        _record_shoot_event(
            state,
            mc_step=mc_step,
            replica_idx=r_idx,
            accepted=accepted,
            log_ratio=float(log_ratios[r_idx]),
            move="pcn",
        )
    if deposit_bias and batched_slots:
        _deposit_shared_from_state(
            state,
            mc_step=mc_step,
            leading_ndim=leading_ndim,
        )


def _deposit_after_csmc_cohorts(
    state: OneOPESRunState,
    *,
    shooting_biases: Sequence[EnhancedSamplingBias | None],
    batched_slots: Any,
    mc_step: int,
    leading_ndim: int | None,
    cv_fn: Callable[[torch.Tensor], CVValue],
) -> None:
    """One explore deposit after every cSMC cohort has committed its path."""
    for r_idx, (rep, bias) in enumerate(zip(state.replicas, shooting_biases, strict=True)):
        if bias is None or r_idx in batched_slots:
            continue
        committed = rep.cv_committed
        if committed is None:
            committed = cv_fn(rep.path.terminal)
            if not isinstance(committed, torch.Tensor):
                committed = torch.as_tensor(committed, dtype=torch.float64)
            rep.cv_committed = committed
        cv_dep = (
            _leading_cv_for_bias(committed, leading_ndim=leading_ndim)
            if isinstance(committed, torch.Tensor)
            else committed
        )
        _journal_and_update_single(
            state.deposit_journal,
            replica=rep,
            slot=r_idx,
            bias=bias,
            cv=cv_dep,
            mc_step=mc_step,
            leading_ndim=leading_ndim,
            multithermal_journal=state.multithermal_journal,
        )
    if batched_slots:
        _deposit_shared_from_state(
            state,
            mc_step=mc_step,
            leading_ndim=leading_ndim,
        )
    for rep in state.replicas:
        if not rep.auxiliary_biases:
            continue
        committed_full = rep.cv_committed
        if committed_full is None:
            committed_full = cv_fn(rep.path.terminal)
            if not isinstance(committed_full, torch.Tensor):
                committed_full = torch.as_tensor(committed_full, dtype=torch.float64)
            rep.cv_committed = committed_full
        for aux in rep.auxiliary_biases:
            aux.update(committed_full, mc_step)


def _csmc_replicas_cross_batched(
    state: OneOPESRunState,
    *,
    mc_step: int,
    kernel: TPSForwardKernel,
    cv_fn: Callable[[torch.Tensor], CVValue],
    rng: random.Random,
    leading_ndim: int | None,
    shoot_index: int,
    deposit_bias: bool,
    particle_gibbs_n: int,
    particle_gibbs_resample: str,
    shooting_biases: Sequence[EnhancedSamplingBias | None],
    score_scale: torch.Tensor,
    noise_scale: torch.Tensor,
    batched_slots: Any,
    move: str,
    slot_indices: Sequence[int] | None = None,
) -> None:
    """Particle-Gibbs cSMC shoot: one legal draw per replica, no extra MH."""
    replicas = state.replicas
    slots = tuple(range(len(replicas)) if slot_indices is None else slot_indices)
    n_r = len(slots)
    n_p = int(particle_gibbs_n)
    cohort = [replicas[i] for i in slots]
    if any(rep.path.step_eps is None for rep in cohort):
        raise ValueError(
            "particle_gibbs_n >= 2 requires path.step_eps "
            "(stochastic_heun residual replay)",
        )
    device = replicas[0].path.trajectory.device
    k = int(shoot_index)
    cap = cross_replica_shoot_batch_cap()
    chunk_r = csmc_replica_chunk_size(n_p, cap)
    if int(mc_step) <= 1:
        logger.info(
            "OneOPES: Particle Gibbs cSMC (n_replicas=%s n_particles=%s "
            "batch_cap=%s replica_chunk=%s particle_rows=%s)",
            n_r,
            n_p,
            cap,
            chunk_r,
            min(chunk_r, n_r) * n_p,
        )

    cv_old_by_slot: dict[int, torch.Tensor] = {}
    for r_idx in slots:
        rep = replicas[r_idx]
        bias = shooting_biases[r_idx]
        if bias is None:
            cv_old_by_slot[r_idx] = torch.zeros(1, device=device, dtype=torch.float64)
            continue
        if rep.cv_committed is None:
            rep.cv_committed = cv_fn(rep.path.terminal)
        cv_t = rep.cv_committed
        if not isinstance(cv_t, torch.Tensor):
            cv_t = torch.as_tensor(cv_t, dtype=torch.float64, device=device)
        cv_old_by_slot[r_idx] = cv_t.reshape(-1).to(device=device, dtype=torch.float64)

    drawn_by_slot: dict[int, TPSPath | None] = {}
    for start in range(0, n_r, chunk_r):
        end = min(start + chunk_r, n_r)
        chunk_slots = slots[start:end]
        chunk_reps = [replicas[i] for i in chunk_slots]
        chunk_biases = [shooting_biases[i] for i in chunk_slots]
        idx = torch.tensor(chunk_slots, device=score_scale.device, dtype=torch.long)
        chunk_drawn = csmc_suffix_update_batch(
            kernel,
            [rep.path for rep in chunk_reps],
            shoot_index=k,
            n_particles=n_p,
            resample=str(particle_gibbs_resample),
            opes_biases=chunk_biases,
            cv_fn=cv_fn,
            noise_scales=noise_scale[idx],
            score_scales=score_scale[idx],
            rng=rng,
            auxiliary_biases=[list(rep.auxiliary_biases) for rep in chunk_reps],
        )
        for slot, drawn in zip(chunk_slots, chunk_drawn, strict=True):
            drawn_by_slot[slot] = drawn

    for r_idx in slots:
        rep = replicas[r_idx]
        bias = shooting_biases[r_idx]
        drawn = drawn_by_slot[r_idx]
        accepted = drawn is not None
        if accepted:
            assert drawn is not None
            rep.path = drawn
            if bias is not None:
                cv_new = cv_fn(drawn.terminal)
                if isinstance(cv_new, torch.Tensor):
                    rep.cv_committed = cv_new
                else:
                    rep.cv_committed = torch.as_tensor(
                        cv_new, dtype=torch.float64, device=device,
                    )
        if deposit_bias and bias is not None and r_idx not in batched_slots:
            committed = rep.cv_committed
            if committed is None:
                committed = cv_old_by_slot[r_idx]
            cv_dep = (
                _leading_cv_for_bias(committed, leading_ndim=leading_ndim)
                if isinstance(committed, torch.Tensor)
                else committed
            )
            _journal_and_update_single(
                state.deposit_journal,
                replica=rep,
                slot=r_idx,
                bias=bias,
                cv=cv_dep,
                mc_step=mc_step,
                leading_ndim=leading_ndim,
                multithermal_journal=state.multithermal_journal,
            )
        _record_shoot_event(
            state,
            mc_step=mc_step,
            replica_idx=r_idx,
            accepted=accepted,
            log_ratio=0.0 if accepted else float("-inf"),
            move=move,
        )
    if deposit_bias and batched_slots:
        _deposit_shared_from_state(
            state,
            mc_step=mc_step,
            leading_ndim=leading_ndim,
        )


def _shoot_replicas_cross_batched(
    state: OneOPESRunState,
    *,
    mc_step: int,
    kernel: TPSForwardKernel,
    cv_fn: Callable[[torch.Tensor], CVValue],
    rng: random.Random,
    leading_ndim: int | None,
    shoot_min_frac: float = 0.0,
    shoot_index_config: ShootIndexConfig | None = None,
    reshuffle: bool = False,
    deposit_bias: bool = True,
    particle_gibbs_n: int = 0,
    particle_gibbs_n_r0: int | None = None,
    particle_gibbs_n_hot: int | None = None,
    particle_gibbs_resample: str = "systematic",
    pcn_config: Any | None = None,
) -> None:
    """One shared shoot index ``k``; one batched suffix (or full path) for all replicas."""
    global _BATCHED_REPLICA_SHOOT_LOGGED
    replicas = state.replicas
    r = len(replicas)
    batched_slots = batched_deposit_slots(replicas)
    move = "reshuffle" if reshuffle else "shoot"
    if not _BATCHED_REPLICA_SHOOT_LOGGED:
        logger.info(
            "OneOPES: batching cross-replica %s (n_replicas=%d%s)",
            "generate_path" if reshuffle else "generate_suffix",
            r,
            "" if reshuffle else ", shared shoot index",
        )
        _BATCHED_REPLICA_SHOOT_LOGGED = True
    device = replicas[0].path.trajectory.device
    score_scale, noise_scale = _rung_scale_tensors(
        [rep.config for rep in replicas], device=device,
    )
    _raw_seed = os.environ.get("TPS_MASTER_SEED", "").strip()
    _master_seed = int(_raw_seed) if _raw_seed else None
    shooting_biases = [
        _shooting_bias_for_replica(rep, rep.explore_bias) for rep in replicas
    ]
    if reshuffle:
        k = 0
        suffix = _generate_path_chunked(
            kernel,
            batch_size=r,
            score_scale=score_scale,
            noise_scale=noise_scale,
            mc_step=mc_step,
            master_seed=_master_seed,
        )
        candidate_sigmas = _sigmas_list(suffix)
        x_k = replicas[0].path.terminal
    else:
        L = replicas[0].path.n_steps
        k = (
            _sample_shoot_index(
                L,
                rng,
                shoot_min_frac=shoot_min_frac,
                sigmas=replicas[0].path.sigmas,
                config=shoot_index_config,
                noise_var=replicas[0].path.step_noise_var,
            )
            if L > 1
            else max(L, 0)
        )
        cohorts = partition_csmc_cohorts(
            replicas,
            n=int(particle_gibbs_n),
            n_r0=particle_gibbs_n_r0,
            n_hot=particle_gibbs_n_hot,
        )
        if cohorts:
            require_csmc_split_wired(
                replicas,
                n=int(particle_gibbs_n),
                n_r0=particle_gibbs_n_r0,
                n_hot=particle_gibbs_n_hot,
            )
            if int(mc_step) <= 1:
                logger.info(
                    "Particle Gibbs cSMC cohorts: %s",
                    format_csmc_cohort_log(replicas, cohorts),
                )
            for n_p, slots in cohorts:
                _csmc_replicas_cross_batched(
                    state,
                    mc_step=mc_step,
                    kernel=kernel,
                    cv_fn=cv_fn,
                    rng=rng,
                    leading_ndim=leading_ndim,
                    shoot_index=k,
                    deposit_bias=False,
                    particle_gibbs_n=int(n_p),
                    particle_gibbs_resample=str(particle_gibbs_resample),
                    shooting_biases=shooting_biases,
                    score_scale=score_scale,
                    noise_scale=noise_scale,
                    batched_slots=batched_slots,
                    move=move,
                    slot_indices=slots,
                )
            if deposit_bias:
                _deposit_after_csmc_cohorts(
                    state,
                    shooting_biases=shooting_biases,
                    batched_slots=batched_slots,
                    mc_step=mc_step,
                    leading_ndim=leading_ndim,
                    cv_fn=cv_fn,
                )
            return

        if k == 0 and pcn_config is not None and bool(getattr(pcn_config, "should_refresh_initial_at_zero", False)):
            from tps_cofolding.evaluation.tps.pcn import (
                pcn_refresh_initial,
                try_resolve_kernel_initial_sigma,
            )

            sigma_init = try_resolve_kernel_initial_sigma(kernel)
            if sigma_init is not None:
                x_k = torch.cat(
                    [
                        pcn_refresh_initial(rep.path.trajectory[0], 0.0, sigma_init, rng=rng)
                        for rep in replicas
                    ],
                    dim=0,
                )
            else:
                x_k = torch.cat([rep.path.trajectory[k] for rep in replicas], dim=0)
        else:
            x_k = torch.cat([rep.path.trajectory[k] for rep in replicas], dim=0)  # (R, N, 3)
        score_scale = score_scale.to(device=x_k.device)
        noise_scale = noise_scale.to(device=x_k.device)
        from tps_cofolding.evaluation.tps.af3_replay import af3_replay_for_replicas

        suffix = _generate_suffix_chunked(
            kernel,
            x_k,
            start_step=k,
            score_scale=score_scale,
            noise_scale=noise_scale,
            mc_step=mc_step,
            master_seed=_master_seed,
            replay=af3_replay_for_replicas(
                kernel, [rep.path for rep in replicas], k,
                score_scale=score_scale, noise_scale=noise_scale,
                keep_augmentation=(pcn_config is None or getattr(pcn_config, "augmentation", "keep") == "keep"),
            ),
        )
        suffix_sigmas = _sigmas_list(suffix)
        prefix_sigmas = _sigmas_list(replicas[0].path)
        candidate_sigmas = _splice_sigmas_list(prefix_sigmas, suffix_sigmas, k)
    if suffix.trajectory.shape[1] != r:
        raise RuntimeError(
            f"batched generate_{'path' if reshuffle else 'suffix'} returned walker dim "
            f"{suffix.trajectory.shape[1]} != n_replicas {r}",
        )

    cv_old_list: list[torch.Tensor] = []
    for rep, bias in zip(replicas, shooting_biases, strict=True):
        if bias is None:
            cv_old_list.append(torch.zeros(1, device=x_k.device, dtype=torch.float64))
            continue
        needs_full = _bias_uses_full_cv(bias)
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

    candidates: list[TPSPath] = []
    for r_idx, rep in enumerate(replicas):
        suffix_i = batched_suffix_for_replica(suffix, r_idx)
        if reshuffle:
            candidates.append(suffix_i)
        else:
            candidates.append(_splice_path(rep.path, suffix_i, k))

    cand_terminals = torch.cat([c.terminal for c in candidates], dim=0)  # (R, N, 3)
    any_bias = any(b is not None for b in shooting_biases)
    accepted_mask = [True] * r
    log_ratios = [0.0] * r
    cv_new: torch.Tensor | None = None
    if any_bias:
        cv_new = _cv_batch(cv_fn, cand_terminals)
        factors = _local_move_accept_factors(
            shooting_biases,
            replicas,
            candidates,
            cv_old,
            cv_new,
            leading_ndim=leading_ndim,
        )
        metro, log_ratio_t = _metropolis_mask(factors, rng)
        accepted_t = metro
        # Two reads for the whole ladder, independent of replica count.
        record_host_read("shoot.metropolis", 2)
        accepted_mask = accepted_t.tolist()
        log_ratios = log_ratio_t.detach().tolist()

    for r_idx, rep in enumerate(replicas):
        accepted = bool(accepted_mask[r_idx])
        bias = shooting_biases[r_idx]
        if accepted:
            rep.path = candidates[r_idx]
            if bias is not None and cv_new is not None:
                rep.cv_committed = cv_new[r_idx]
        if deposit_bias and bias is not None and r_idx not in batched_slots:
            committed = rep.cv_committed
            if committed is None:
                committed = cv_old[r_idx]
            cv_dep = (
                _leading_cv_for_bias(committed, leading_ndim=leading_ndim)
                if isinstance(committed, torch.Tensor)
                else committed
            )
            _journal_and_update_single(
                state.deposit_journal,
                replica=rep,
                slot=r_idx,
                bias=bias,
                cv=cv_dep,
                mc_step=mc_step,
                leading_ndim=leading_ndim,
                multithermal_journal=state.multithermal_journal,
            )
        _record_shoot_event(
            state,
            mc_step=mc_step,
            replica_idx=r_idx,
            accepted=accepted,
            log_ratio=float(log_ratios[r_idx]),
            move=move,
        )
    if deposit_bias and batched_slots:
        _deposit_shared_from_state(
            state,
            mc_step=mc_step,
            leading_ndim=leading_ndim,
        )



def _adapt_pcn_rho(
    state: OneOPESRunState,
    *,
    move: str,
    accepted: bool,
    log_ratio: float | None,
) -> None:
    """Robbins–Monro update after a pCN Metropolis outcome, once OPES is frozen."""
    from tps_cofolding.evaluation.tps.fes_box_occupancy import current_update_until
    from tps_cofolding.evaluation.tps.pcn import is_pcn_move

    controller = getattr(state, "pcn_rho_controller", None)
    if controller is None or not is_pcn_move(move):
        return
    frozen = current_update_until([rep.explore_bias for rep in state.replicas]) is not None
    delta_v = None if log_ratio is None else -float(log_ratio)
    controller.observe(accepted, frozen=frozen, delta_v=delta_v)


def _live_pcn_config(state: OneOPESRunState, pcn_config: Any) -> Any:
    """Copy the controller's current ``rho`` onto the frozen config."""
    from dataclasses import replace as _dc_replace

    from tps_cofolding.evaluation.tps.pcn import PCNConfig

    cfg = pcn_config if pcn_config is not None else PCNConfig()
    controller = getattr(state, "pcn_rho_controller", None)
    if controller is None:
        return cfg
    if isinstance(cfg, PCNConfig):
        return _dc_replace(cfg, rho=float(controller.rho))
    return PCNConfig(
        rho=float(controller.rho),
        full_seed=bool(getattr(cfg, "full_seed", False)),
        noise_frame=str(getattr(cfg, "noise_frame", "holder")),
        augmentation=str(getattr(cfg, "augmentation", "keep")),
        refresh_initial_at_zero=getattr(cfg, "refresh_initial_at_zero", None),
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
    _adapt_pcn_rho(state, move=str(move), accepted=accepted, log_ratio=log_ratio)


def _record_exchange_event(
    state: OneOPESRunState,
    *,
    mc_step: int,
    pair_start: int,
    accepted: bool,
    log_accept: float,
    move: str = "exchange",
    replica_pair: tuple[int, int] | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    progress = state.progress
    progress.n_exchange += 1
    if accepted:
        progress.n_exchange_accepted += 1
    if state.event_stats is not None:
        event: dict[str, Any] = {
            "step": mc_step,
            "replica_pair": replica_pair if replica_pair is not None else (pair_start, pair_start + 1),
            "accepted": accepted,
            "move": move,
            "log_ratio": log_accept,
        }
        if extra:
            event.update(extra)
        state.event_stats.append(event)


def _stack_replica_terminals(replicas: Sequence[ReplicaState]) -> torch.Tensor:
    """Stack every replica terminal as ``(R, N, 3)`` without a host sync."""
    if not replicas:
        raise ValueError("replicas must be non-empty")
    return torch.stack(
        [_exchange_terminal_n3(rep.path) for rep in replicas],
        dim=0,
    )


def _prefetch_collect_payload(
    state: OneOPESRunState,
    cv_fn: Callable[[torch.Tensor], CVValue],
    *,
    mc_step: int,
    collect_replica0_interval: int,
):
    """Start CV + host-terminal copies on a side stream when collect is due.

    Deposit (CPU OPES) can run while this handle is in flight. Callers that
    skip collect this round get ``(None, None)``.
    """
    from tps_cofolding.evaluation.tps.stream_pool import StreamPool, stream_prefetch_enabled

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
    state: OneOPESRunState,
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
    # Every walker on the base rung samples the base law, so all of them belong
    # in the replica-0 stream. Confidence rescoring stays on one walker: the
    # collector counts its own calls, so scoring all of them would silently
    # multiply the model evaluations per round.
    base_slots = [slot for slot, g in enumerate(groups) if g == 0]
    n_slots = len(state.replicas)
    if n_slots > 0 and (cvs_batch is None or terminals_host is None):
        terminals = _stack_replica_terminals(state.replicas)
        if cvs_batch is None:
            with collecting_samples():
                cvs_batch = _cv_batch(cv_fn, terminals)
        if terminals_host is None:
            record_host_read("collect.terminals", 1)
            terminals_host = terminals.detach().cpu()
    elif terminals_host is not None:
        record_host_read("collect.terminals", 1)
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
            from tps_cofolding.evaluation.tps.loop import _terminal_clash_count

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
    state: OneOPESRunState,
    *,
    mc_step: int,
    structure_dump: StructureDumpRuntime | None,
    score_tempering: bool = False,
) -> None:
    """Write every flat-slot terminal when ``mc_step`` hits the dump cadence.

    This is independent of ``collect_replica0_interval`` (base-rung samples
    only) and of checkpoint generation cadence. Coordinates of hot-rung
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
        deposit_journal=list(state.deposit_journal),
        multithermal_journal=list(state.multithermal_journal),
    )


def init_oneopes_state(
    kernel: TPSForwardKernel,
    cv_fn: Callable[[torch.Tensor], CVValue],
    replica_configs: Sequence[ReplicaConfig],
    *,
    explore_bias: EnhancedSamplingBias | None = None,
    explore_biases: Sequence[EnhancedSamplingBias | None] | None = None,
    auxiliary_biases_list: Sequence[Sequence[EnhancedSamplingBias]] | None = None,
    init_paths: Sequence[TPSPath] | None = None,
    shared_explore: bool = False,
    n_walkers_per_replica: int = 1,
    score_tempering: bool = False,
    noise_tempering: bool = False,
    slot_groups: Sequence[int] | None = None,
    move_schedule: str = "composed",
    exchange_prob: float = 0.5,
    deposit_timing: str = "inline",
) -> OneOPESRunState:
    """Initialize walker paths and return a fresh OneOPES checkpoint state.

    ``replica_configs`` is one entry per *walker*. Under ``replicas.mode: mw``
    that means a rung's config is repeated once per walker and ``slot_groups``
    says which rung each entry came from; leaving ``slot_groups`` unset makes
    every walker its own rung, which is what every other mode wants.
    """
    configs = tuple(replica_configs)
    if not configs:
        raise ValueError("replica_configs must be non-empty")
    # Configs built by hand (rather than parsed from a replicas: block) carry no
    # mode, so fall back to the caller's flags. Stamping here means every later
    # consumer -- weights, swaps, checkpoints -- resolves the same (gamma, c).
    fallback_mode = (
        "score_tempering"
        if score_tempering
        else "noise_tempering_edm"
        if noise_tempering
        else None
    )
    if fallback_mode is not None:
        configs = tuple(
            cfg if cfg.tempering_mode is not None
            else replace(cfg, tempering_mode=fallback_mode)
            for cfg in configs
        )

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
    aux_list = _resolve_auxiliary_biases_list(configs, auxiliary_biases_list)

    if init_paths is None:
        batch_ok = _can_batch_initial_seeding(configs, n_walkers_per_replica=W)
        logger.info(
            "OneOPES: seeding %d initial paths (%s)",
            n_replicas,
            "batched cross-replica" if batch_ok else "serial per-slot",
        )
        seed_t0 = time.perf_counter()
        init_paths = _seed_initial_paths(
            kernel,
            configs,
            n_walkers_per_replica=W,
        )
        logger.info(
            "OneOPES: initial path seeding done in %.1fs",
            time.perf_counter() - seed_t0,
        )
    elif len(init_paths) != n_replicas:
        raise ValueError(
            f"init_paths length {len(init_paths)} != n_replicas {n_replicas}",
        )

    if slot_groups is None:
        groups = tuple(range(n_replicas))
    else:
        groups = tuple(int(g) for g in slot_groups)
        if len(groups) != n_replicas:
            raise ValueError(
                f"slot_groups length {len(groups)} != n_replicas {n_replicas}",
            )
    walker_of_slot: list[int] = []
    seen_per_group: dict[int, int] = {}
    for g in groups:
        walker_of_slot.append(seen_per_group.get(g, 0))
        seen_per_group[g] = seen_per_group.get(g, 0) + 1

    replicas: list[ReplicaState] = []
    for cfg, path, exp_bias, aux_biases, group_idx, walker_idx in zip(
        configs, init_paths, explore_list, aux_list, groups, walker_of_slot, strict=True,
    ):
        cv0 = cv_fn(path.terminal) if exp_bias is not None else None
        replicas.append(
            ReplicaState(
                config=cfg,
                path=path,
                cv_committed=cv0,
                explore_bias=exp_bias,
                auxiliary_biases=aux_biases,
                group_idx=int(group_idx),
                walker_idx=int(walker_idx),
            ),
        )
    # Raises on a scrambled or gapped layout before any sampling happens.
    group_slots(replicas)

    return OneOPESRunState(
        replicas=replicas,
        completed_round=0,
        exchange_round=0,
        replica0_terminals=[],
        replica0_samples=[],
        all_replica_samples=[],
        progress=_empty_oneopes_progress(n_replicas),
        event_stats=[],
        move_schedule=str(move_schedule),
        exchange_prob=float(exchange_prob),
        deposit_timing=str(deposit_timing),
    )


def _draw_round_move(
    rng: random.Random,
    *,
    reshuffle_prob: float,
    pcn_prob: float = 0.0,
    cv_be_prob: float = 0.0,
    move_schedule: str = "composed",
    exchange_prob: float = 0.5,
    has_regrow: bool = False,
) -> str:
    """Choose this round's move: 'reshuffle', 'pcn', 'shoot', 'exchange', or 'regrow'.

    'composed' returns only 'reshuffle'/'shoot' (the legacy per-round local-move
    coin); the caller still gates the exchange and regrow sweeps by their own
    mc_step % interval checks, so more than one stage can run in the same round.

    'mixture' draws exactly one move for the whole round from a categorical
    over {reshuffle, shoot, exchange[, regrow]}, matching the mixture-round
    definition R^mix_sigma = p_rs L_rs + p_sh L_sh + p_ex S_sigma in the
    theory appendix (Task 7/8/9 will write that appendix; you do not need to
    read it, just keep this docstring's formula as the contract).
    """
    if move_schedule not in ("composed", "mixture"):
        raise ValueError(
            f"move_schedule must be 'composed' or 'mixture', got {move_schedule!r}",
        )
    if move_schedule == "composed":
        rp = float(reshuffle_prob)
        tp = float(pcn_prob)
        bp = float(cv_be_prob)
        if rp + tp + bp > 1.0 + 1e-12:
            raise ValueError(
                f"reshuffle_prob + pcn_prob + cv_be_prob must be <= 1; "
                f"got {rp} + {tp} + {bp}",
            )
        u = rng.random()
        if rp > 0.0 and u < rp:
            return "reshuffle"
        if tp > 0.0 and u < rp + tp:
            return "pcn"
        if bp > 0.0 and u < rp + tp + bp:
            return "cv_be"
        return "shoot"

    p_ex = float(exchange_prob)
    if not (0.0 < p_ex < 1.0):
        raise ValueError(
            f"exchange_prob must be in (0, 1) for move_schedule='mixture', got {p_ex}",
        )
    rp = float(reshuffle_prob)
    tp = float(pcn_prob)
    bp = float(cv_be_prob)
    if rp + tp + bp > 1.0 + 1e-12:
        raise ValueError(
            f"reshuffle_prob + pcn_prob + cv_be_prob must be <= 1 for "
            f"move_schedule='mixture'; got {rp} + {tp} + {bp}",
        )
    if has_regrow:
        p_exchange = p_ex / 2.0
        p_regrow = p_ex / 2.0
    else:
        p_exchange = p_ex
        p_regrow = 0.0
    p_reshuffle = (1.0 - p_ex) * rp
    p_pcn = (1.0 - p_ex) * tp
    p_cv_be = (1.0 - p_ex) * bp
    p_shoot = (1.0 - p_ex) * (1.0 - rp - tp - bp)

    categories: list[tuple[str, float]] = [
        ("reshuffle", p_reshuffle),
        ("pcn", p_pcn),
        ("cv_be", p_cv_be),
        ("shoot", p_shoot),
        ("exchange", p_exchange),
    ]
    if has_regrow:
        categories.append(("regrow", p_regrow))

    u = rng.random()
    cdf = 0.0
    selected = categories[-1][0]
    for name, w in categories:
        cdf += w
        if u <= cdf:
            selected = name
            break
    return selected


def advance_oneopes_round(
    state: OneOPESRunState,
    mc_step: int,
    kernel: TPSForwardKernel,
    cv_fn: Callable[[torch.Tensor], CVValue],
    exchange_interval: int,
    *,
    explore_bias: EnhancedSamplingBias | None = None,
    evaluate_fn: Callable[[EnhancedSamplingBias, CVValue], float] | None = None,
    reshuffle_prob: float = 0.0,
    pcn_prob: float = 0.0,
    cv_be_prob: float = 0.0,
    cv_be_dt: float = 0.01,
    pcn_config: Any | None = None,
    particle_gibbs_n: int = 0,
    particle_gibbs_n_r0: int | None = None,
    particle_gibbs_n_hot: int | None = None,
    particle_gibbs_resample: str = "systematic",
    rng: random.Random,
    collect_replica0_interval: int = 1,
    shared_explore: bool = False,
    leading_ndim: int | None = None,
    aux_cv_names: tuple[str, ...] = (),
    n_walkers_per_replica: int = 1,
    shoot_min_frac: float = 0.0,
    shoot_index_config: ShootIndexConfig | None = None,
    path_mh_log_ratio_fn: Callable[[Any, Any, int], float] | None = None,
    score_tempering: bool = False,
    tempering_mode: str | None = None,
    record_terminal_clash_count: bool = True,
    sparse_confidence_collector: Any | None = None,
    terminal_reshoot_dgamma: float | None = None,
    regrow_exchange: RegrowExchangeConfig | None = None,
    move_schedule: str = "composed",
    exchange_prob: float = 0.5,
    deposit_timing: str = "inline",
    structure_dump: StructureDumpRuntime | None = None,
) -> None:
    """Advance OneOPES by exactly one MC round at absolute ``mc_step``."""
    if exchange_interval < 0:
        raise ValueError("exchange_interval must be >= 0")
    expected = state.completed_round + 1
    if mc_step != expected:
        raise ValueError(
            f"mc_step {mc_step} must equal completed_round + 1 ({expected})",
        )
    if deposit_timing not in ("inline", "end_of_round"):
        raise ValueError(
            f"deposit_timing must be 'inline' or 'end_of_round'; got {deposit_timing!r}",
        )
    if deposit_timing == "end_of_round":
        if int(n_walkers_per_replica) != 1:
            raise ValueError(
                "deposit_timing='end_of_round' requires n_walkers_per_replica == 1; "
                f"got {n_walkers_per_replica}",
            )
        if any(rep.auxiliary_biases for rep in state.replicas):
            raise ValueError(
                "deposit_timing='end_of_round' requires no replica to have "
                "auxiliary_biases (batched shoot paths cannot suppress "
                "per-replica composite deposits)",
            )

    W = int(n_walkers_per_replica)
    shared_for_exchange = explore_bias if shared_explore else None
    move_kind = _draw_round_move(
        rng,
        reshuffle_prob=reshuffle_prob,
        pcn_prob=pcn_prob,
        cv_be_prob=cv_be_prob,
        move_schedule=move_schedule,
        exchange_prob=exchange_prob,
        has_regrow=regrow_exchange is not None,
    )
    do_reshuffle = move_kind == "reshuffle"
    do_pcn = move_kind == "pcn"
    do_cv_be = move_kind == "cv_be"
    do_local_move = move_schedule != "mixture" or move_kind in (
        "reshuffle",
        "pcn",
        "shoot",
        "cv_be",
    )
    do_exchange_sweep = (
        move_kind == "exchange"
        if move_schedule == "mixture"
        else (exchange_interval > 0 and mc_step % exchange_interval == 0)
    )
    do_regrow_sweep = (
        move_kind == "regrow"
        if move_schedule == "mixture"
        else (
            regrow_exchange is not None
            and int(regrow_exchange.interval) > 0
            and mc_step % int(regrow_exchange.interval) == 0
        )
    )
    batched_slots = batched_deposit_slots(state.replicas)
    timer = get_round_timer()

    device = state.replicas[0].path.trajectory.device
    from tps_cofolding.evaluation.tps.distributed_shoot import (
        broadcast_shoot_active,
        ddp_shoot_enabled,
        is_distributed,
        suffix_ddp_active,
    )

    dist_shoot = (
        ddp_shoot_enabled()
        and is_distributed()
        and not do_reshuffle
        and not do_pcn
        and not do_cv_be
        and path_mh_log_ratio_fn is None
        and can_batch_cross_replica_shoots(state, n_walkers_per_replica=W)
    )
    dist_shoot = broadcast_shoot_active(dist_shoot, device=device)

    if do_local_move:
        state.progress.n_local_rounds += 1
        with timer.phase("shoot"), suffix_ddp_active(dist_shoot):
            move = _advance_shoot_stage(
                state,
                mc_step=mc_step,
                kernel=kernel,
                cv_fn=cv_fn,
                rng=rng,
                leading_ndim=leading_ndim,
                aux_cv_names=aux_cv_names,
                shoot_min_frac=shoot_min_frac,
                shoot_index_config=shoot_index_config,
                path_mh_log_ratio_fn=path_mh_log_ratio_fn,
                reshuffle_prob=reshuffle_prob,
                do_reshuffle=do_reshuffle,
                do_pcn=do_pcn,
                do_cv_be=do_cv_be,
                cv_be_dt=float(cv_be_dt),
                pcn_config=pcn_config,
                particle_gibbs_n=particle_gibbs_n,
                particle_gibbs_n_r0=particle_gibbs_n_r0,
                particle_gibbs_n_hot=particle_gibbs_n_hot,
                particle_gibbs_resample=particle_gibbs_resample,
                batched_slots=batched_slots,
                n_walkers_per_replica=W,
                deposit_bias=(deposit_timing == "inline"),
            )
    else:
        move = move_kind
    timer.note(move=move)

    if do_exchange_sweep or (regrow_exchange is not None and do_regrow_sweep):
        state.progress.n_exchange_rounds += 1

    sweep_round = state.exchange_round
    if do_exchange_sweep:
        with timer.phase("exchange"):
            groups = slot_group_indices(state.replicas)
            for pair, swapped, log_accept in attempt_replica_swaps_batched(
                state.replicas,
                exchange_round=sweep_round,
                explore_bias=shared_for_exchange,
                cv_fn=cv_fn,
                evaluate_fn=evaluate_fn,
                rng=rng,
                leading_ndim=leading_ndim,
                aux_cv_names=aux_cv_names,
                terminal_reshoot_dgamma=terminal_reshoot_dgamma,
            ):
                _record_exchange_event(
                    state,
                    mc_step=mc_step,
                    pair_start=pair[0],
                    accepted=swapped,
                    log_accept=log_accept,
                    replica_pair=pair,
                    extra=(
                        {"rung_pair": (int(groups[pair[0]]), int(groups[pair[1]]))}
                        if groups[pair[0]] != pair[0] or groups[pair[1]] != pair[1]
                        else None
                    ),
                )

    if regrow_exchange is not None and do_regrow_sweep:
        with timer.phase("regrow"):
            from tps_cofolding.evaluation.tps.regrow_exchange import run_regrow_exchange_pairs

            for diag in run_regrow_exchange_pairs(
                state.replicas,
                kernel=kernel,
                cfg=regrow_exchange,
                cv_fn=cv_fn,
                rng=rng,
                exchange_round=sweep_round,
                explore_bias=shared_for_exchange,
                evaluate_fn=evaluate_fn,
                leading_ndim=leading_ndim,
                aux_cv_names=aux_cv_names,
            ):
                _record_exchange_event(
                    state,
                    mc_step=mc_step,
                    pair_start=diag.pair[0],
                    accepted=diag.accepted,
                    log_accept=diag.log_accept,
                    move=f"regrow_{diag.mode}",
                    replica_pair=diag.pair,
                    extra={
                        "log_bias": diag.log_bias,
                        "log_path": diag.log_path,
                        "import_hit": diag.import_hit,
                    },
                )

    if do_exchange_sweep or (regrow_exchange is not None and do_regrow_sweep):
        state.exchange_round += 1

    collect_pool, collect_handle = _prefetch_collect_payload(
        state,
        cv_fn,
        mc_step=mc_step,
        collect_replica0_interval=collect_replica0_interval,
    )

    if deposit_timing == "end_of_round" and do_local_move:
        with timer.phase("deposit"):
            for r_idx, rep in enumerate(state.replicas):
                if r_idx in batched_slots:
                    continue
                bias = _shooting_bias_for_replica(rep, rep.explore_bias)
                if bias is None or rep.cv_committed is None:
                    continue
                committed = rep.cv_committed
                cv_dep = (
                    _leading_cv_for_bias(committed, leading_ndim=leading_ndim)
                    if isinstance(committed, torch.Tensor)
                    else committed
                )
                _journal_and_update_single(
                    state.deposit_journal,
                    replica=rep,
                    slot=r_idx,
                    bias=bias,
                    cv=cv_dep,
                    mc_step=mc_step,
                    leading_ndim=leading_ndim,
                    multithermal_journal=state.multithermal_journal,
                )
            _deposit_by_bias_group(
                state.replicas,
                mc_step=mc_step,
                leading_ndim=leading_ndim,
                deposit_weight_mode=state.deposit_weight_mode,
                replica_ladder=state.replica_ladder,
                mbar_live_payload=state.mbar_live_payload,
                mbar_live_ess_min=state.mbar_live_ess_min,
                mbar_live_overlap_min=state.mbar_live_overlap_min,
                deposit_journal=state.deposit_journal,
                expanded_journal=state.expanded_journal,
                multithermal_journal=state.multithermal_journal,
            )

    with timer.phase("collect"):
        prefetched_cvs = None
        prefetched_host = None
        if collect_pool is not None and collect_handle is not None:
            payload = collect_pool.wait(collect_handle)
            if isinstance(payload, tuple) and len(payload) == 2:
                prefetched_cvs, prefetched_host = payload
        _maybe_collect_replica0(
            state,
            cv_fn,
            mc_step=mc_step,
            collect_replica0_interval=collect_replica0_interval,
            leading_ndim=leading_ndim,
            score_tempering=score_tempering,
            tempering_mode=tempering_mode,
            record_terminal_clash_count=record_terminal_clash_count,
            sparse_confidence_collector=sparse_confidence_collector,
            cvs_batch=prefetched_cvs,
            terminals_host=prefetched_host,
        )
        _maybe_dump_all_walker_structures(
            state,
            mc_step=mc_step,
            structure_dump=structure_dump,
            score_tempering=score_tempering,
        )
    state.completed_round = mc_step


def _advance_shoot_stage(
    state: OneOPESRunState,
    *,
    mc_step: int,
    kernel: TPSForwardKernel,
    cv_fn: Callable[[torch.Tensor], CVValue],
    rng: random.Random,
    leading_ndim: int | None,
    aux_cv_names: tuple[str, ...],
    shoot_min_frac: float,
    shoot_index_config: ShootIndexConfig | None,
    path_mh_log_ratio_fn: Callable[[Any, Any, int], float] | None,
    reshuffle_prob: float,
    do_reshuffle: bool,
    do_pcn: bool = False,
    do_cv_be: bool = False,
    cv_be_dt: float = 0.01,
    pcn_config: Any | None = None,
    particle_gibbs_n: int = 0,
    particle_gibbs_n_r0: int | None = None,
    particle_gibbs_n_hot: int | None = None,
    particle_gibbs_resample: str = "systematic",
    batched_slots: Any,
    n_walkers_per_replica: int,
    deposit_bias: bool = True,
) -> str:
    """The shoot stage of one round: batched or per-replica."""
    if do_pcn:
        pcn_config = _live_pcn_config(state, pcn_config)
    W = int(n_walkers_per_replica)
    pcn_batch_ok = (
        do_pcn
        and not do_reshuffle
        and path_mh_log_ratio_fn is None
        and can_batch_cross_replica_shoots(state, n_walkers_per_replica=W, move_kind="pcn")
        and all(
            rep.path.step_eps is not None and rep.path.step_noise_var is not None
            for rep in state.replicas
        )
    )
    if pcn_batch_ok:
        _pcn_replicas_cross_batched(
            state,
            mc_step=mc_step,
            kernel=kernel,
            cv_fn=cv_fn,
            rng=rng,
            leading_ndim=leading_ndim,
            shoot_min_frac=shoot_min_frac,
            shoot_index_config=shoot_index_config,
            pcn_config=pcn_config,
            deposit_bias=deposit_bias,
        )
        return "pcn"
    if (
        do_reshuffle
        and path_mh_log_ratio_fn is None
        and can_batch_cross_replica_shoots(
            state, n_walkers_per_replica=W, move_kind="reshuffle",
        )
    ):
        _shoot_replicas_cross_batched(
            state,
            mc_step=mc_step,
            kernel=kernel,
            cv_fn=cv_fn,
            rng=rng,
            leading_ndim=leading_ndim,
            shoot_min_frac=shoot_min_frac,
            shoot_index_config=shoot_index_config,
            reshuffle=True,
            deposit_bias=deposit_bias,
            pcn_config=pcn_config,
        )
        return "reshuffle"
    if (
        not do_reshuffle
        and not do_pcn
        and not do_cv_be
        and path_mh_log_ratio_fn is None
        and can_batch_cross_replica_shoots(
            state,
            n_walkers_per_replica=W,
            move_kind="shoot",
        )
    ):
        _shoot_replicas_cross_batched(
            state,
            mc_step=mc_step,
            kernel=kernel,
            cv_fn=cv_fn,
            rng=rng,
            leading_ndim=leading_ndim,
            shoot_min_frac=shoot_min_frac,
            shoot_index_config=shoot_index_config,
            deposit_bias=deposit_bias,
            particle_gibbs_n=particle_gibbs_n,
            particle_gibbs_n_r0=particle_gibbs_n_r0,
            particle_gibbs_n_hot=particle_gibbs_n_hot,
            particle_gibbs_resample=particle_gibbs_resample,
            pcn_config=pcn_config,
        )
        return "shoot"
    else:
        if do_reshuffle:
            move_name = "reshuffle"
        elif do_pcn:
            move_name = "pcn"
        elif do_cv_be:
            move_name = "cv_be"
        else:
            move_name = "shoot"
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
                    mc_step=mc_step,
                    cv_committed=replica.cv_committed,
                    rng=rng,
                    auxiliary_biases=replica.auxiliary_biases,
                    leading_ndim=leading_ndim,
                    aux_cv_names=aux_cv_names,
                    reshuffle=do_reshuffle,
                    pcn=do_pcn,
                    cv_be=do_cv_be,
                    cv_be_dt=float(cv_be_dt),
                    pcn_config=pcn_config,
                    particle_gibbs_n=resolve_replica_particle_n(
                        replica,
                        n=int(particle_gibbs_n),
                        n_r0=particle_gibbs_n_r0,
                        n_hot=particle_gibbs_n_hot,
                    ),
                    particle_gibbs_resample=particle_gibbs_resample,
                    shoot_min_frac=shoot_min_frac,
                    shoot_index_config=shoot_index_config,
                    deposit_bias=deposit_bias and (r_idx not in batched_slots),
                    path_mh_log_ratio_fn=path_mh_log_ratio_fn,
                    **_shoot_tempering_kwargs(replica.config),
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
                    reshuffle_prob=(1.0 if do_reshuffle else 0.0),
                    pcn_prob=(1.0 if do_pcn else 0.0),
                    cv_be_prob=(1.0 if do_cv_be else 0.0),
                    cv_be_dt=float(cv_be_dt),
                    pcn_config=pcn_config,
                    mc_step_start=mc_step - 1,
                    rng=rng,
                    shoot_min_frac=shoot_min_frac,
                    shoot_index_config=shoot_index_config,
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
        if deposit_bias and batched_slots and W == 1:
            _deposit_shared_from_state(
                state,
                mc_step=mc_step,
                leading_ndim=leading_ndim,
            )
        return move_name


def _cv_floats(cv: CVValue | None, *, n: int = 2) -> list[float] | None:
    """Leading ``n`` scalars from a committed CV, or ``None`` if missing."""
    if cv is None:
        return None
    if isinstance(cv, torch.Tensor):
        flat = cv.detach().reshape(-1).cpu()
    else:
        flat = torch.as_tensor(cv).reshape(-1)
    if int(flat.numel()) == 0:
        return None
    return [float(flat[i]) for i in range(min(n, int(flat.numel())))]


def _recent_swap_frac(state: OneOPESRunState, *, n_rounds: int) -> float | None:
    """Accepted-exchange fraction over the last ``n_rounds`` of event stats."""
    events = state.event_stats or []
    if not events or n_rounds <= 0:
        return None
    last_step = max(int(event.get("step", 0)) for event in events)
    cutoff = last_step - n_rounds + 1
    swaps = [
        event
        for event in events
        if event.get("move") == "exchange" and int(event.get("step", 0)) >= cutoff
    ]
    if not swaps:
        return None
    n_accepted = sum(1 for event in swaps if event.get("accepted"))
    return n_accepted / len(swaps)


def format_mc_round_progress(
    progress: OneOPESProgress,
    *,
    mc_step: int,
    elapsed_s: float,
    n_replica0_samples: int,
    n_all_replica_samples: int | None = None,
    recent_swap: float | None = None,
) -> str:
    """One-line MC progress including cumulative and recent swap rates."""
    swap_frac = (
        progress.n_exchange_accepted / progress.n_exchange
        if progress.n_exchange
        else 0.0
    )
    parts = [
        f"OneOPES MC round {mc_step} done in {elapsed_s:.1f}s",
        f"(n_shoot={progress.n_shoot} accepted={progress.n_shoot_accepted}",
        f"n_exchange={progress.n_exchange}",
        f"n_exchange_accepted={progress.n_exchange_accepted}",
        f"swap={swap_frac:.2f}",
        f"local_rounds={progress.n_local_rounds}",
        f"exchange_rounds={progress.n_exchange_rounds}",
    ]
    if recent_swap is not None:
        parts.append(f"swap_recent={recent_swap:.2f}")
    parts.append(f"replica0_samples={n_replica0_samples}")
    if n_all_replica_samples is not None:
        parts.append(f"all_replica_samples={n_all_replica_samples})")
    else:
        parts[-1] = f"{parts[-1]})"
    return " ".join(parts)


def format_live_cv_snapshot(
    replicas: Sequence[ReplicaState],
    *,
    n_cv: int = 2,
) -> str:
    """Per-replica committed CVs plus coordinate-wise min/max span."""
    if not replicas:
        return ""
    rows: list[str] = []
    values: list[list[float]] = []
    for idx, replica in enumerate(replicas):
        gamma = float(replica.config.score_scale)
        cvs = _cv_floats(replica.cv_committed, n=n_cv)
        if cvs is None:
            rows.append(f"r{idx}[γ={gamma:.2f}]=na")
            continue
        values.append(cvs)
        joined = ",".join(f"{val:.2f}" for val in cvs)
        rows.append(f"r{idx}[γ={gamma:.2f}]=[{joined}]")
    span = ""
    if values:
        n_dim = min(len(row) for row in values)
        spans = [
            f"{min(row[dim] for row in values):.2f}-{max(row[dim] for row in values):.2f}"
            for dim in range(n_dim)
        ]
        span = f" span=[{','.join(spans)}]"
    return "live_cv " + " ".join(rows) + span


def _run_oneopes_rounds(
    state: OneOPESRunState,
    kernel: TPSForwardKernel,
    cv_fn: Callable[[torch.Tensor], CVValue],
    n_rounds: int,
    exchange_interval: int,
    *,
    explore_bias: EnhancedSamplingBias | None = None,
    evaluate_fn: Callable[[EnhancedSamplingBias, CVValue], float] | None = None,
    reshuffle_prob: float = 0.0,
    pcn_prob: float = 0.0,
    cv_be_prob: float = 0.0,
    cv_be_dt: float = 0.01,
    pcn_config: Any | None = None,
    particle_gibbs_n: int = 0,
    particle_gibbs_n_r0: int | None = None,
    particle_gibbs_n_hot: int | None = None,
    particle_gibbs_resample: str = "systematic",
    rng: random.Random,
    collect_replica0_interval: int = 1,
    shared_explore: bool = False,
    leading_ndim: int | None = None,
    aux_cv_names: tuple[str, ...] = (),
    n_walkers_per_replica: int = 1,
    shoot_min_frac: float = 0.0,
    shoot_index_config: ShootIndexConfig | None = None,
    hooks: RoundHooks | None = None,
    path_mh_log_ratio_fn: Callable[[Any, Any, int], float] | None = None,
    score_tempering: bool = False,
    tempering_mode: str | None = None,
    record_terminal_clash_count: bool = True,
    sparse_confidence_collector: Any | None = None,
    terminal_reshoot_dgamma: float | None = None,
    regrow_exchange: RegrowExchangeConfig | None = None,
    move_schedule: str = "composed",
    exchange_prob: float = 0.5,
    deposit_timing: str = "inline",
    structure_dump: StructureDumpRuntime | None = None,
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
            evaluate_fn=evaluate_fn,
            reshuffle_prob=reshuffle_prob,
            pcn_prob=pcn_prob,
            cv_be_prob=cv_be_prob,
            cv_be_dt=cv_be_dt,
            pcn_config=pcn_config,
            particle_gibbs_n=particle_gibbs_n,
            particle_gibbs_n_r0=particle_gibbs_n_r0,
            particle_gibbs_n_hot=particle_gibbs_n_hot,
            particle_gibbs_resample=particle_gibbs_resample,
            rng=rng,
            collect_replica0_interval=collect_replica0_interval,
            shared_explore=shared_explore,
            leading_ndim=leading_ndim,
            aux_cv_names=aux_cv_names,
            n_walkers_per_replica=n_walkers_per_replica,
            shoot_min_frac=shoot_min_frac,
            shoot_index_config=shoot_index_config,
            path_mh_log_ratio_fn=path_mh_log_ratio_fn,
            score_tempering=score_tempering,
            tempering_mode=tempering_mode,
            record_terminal_clash_count=record_terminal_clash_count,
            sparse_confidence_collector=sparse_confidence_collector,
            terminal_reshoot_dgamma=terminal_reshoot_dgamma,
            regrow_exchange=regrow_exchange,
            move_schedule=move_schedule,
            exchange_prob=exchange_prob,
            deposit_timing=deposit_timing,
            structure_dump=structure_dump,
        )
        if hooks is not None:
            with get_round_timer().phase("checkpoint"):
                hooks.after_round(state, rng)
        elapsed_s = time.perf_counter() - round_t0
        get_round_timer().finish_round(mc_step, wall_s=round(elapsed_s, 6))
        notify_round_complete(mc_step)
        if mc_step <= 3 or mc_step % 10 == 0 or mc_step % 100 == 0:
            logger.info(
                format_mc_round_progress(
                    state.progress,
                    mc_step=mc_step,
                    elapsed_s=elapsed_s,
                    n_replica0_samples=len(state.replica0_samples),
                    n_all_replica_samples=(
                        len(state.all_replica_samples)
                        if len(state.replicas) > 1
                        else None
                    ),
                    recent_swap=_recent_swap_frac(state, n_rounds=10),
                )
            )
            live_cv = format_live_cv_snapshot(state.replicas)
            if live_cv:
                logger.info(live_cv)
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
    auxiliary_biases_list: Sequence[Sequence[EnhancedSamplingBias]] | None = None,
    init_paths: Sequence[TPSPath] | None = None,
    evaluate_fn: Callable[[EnhancedSamplingBias, CVValue], float] | None = None,
    reshuffle_prob: float = 0.0,
    pcn_prob: float = 0.0,
    cv_be_prob: float = 0.0,
    cv_be_dt: float = 0.01,
    pcn_config: Any | None = None,
    particle_gibbs_n: int = 0,
    particle_gibbs_n_r0: int | None = None,
    particle_gibbs_n_hot: int | None = None,
    particle_gibbs_resample: str = "systematic",
    seed: int | None = None,
    rng: random.Random | None = None,
    collect_replica0_interval: int = 1,
    shared_explore: bool = False,
    leading_ndim: int | None = None,
    aux_cv_names: tuple[str, ...] = (),
    shoot_min_frac: float = 0.0,
    shoot_index_config: ShootIndexConfig | None = None,
    initial_state: OneOPESRunState | None = None,
    hooks: RoundHooks | None = None,
    path_mh_log_ratio_fn: Callable[[Any, Any, int], float] | None = None,
    score_tempering: bool = False,
    noise_tempering: bool = False,
    tempering_mode: str | None = None,
    record_terminal_clash_count: bool = True,
    sparse_confidence_collector: Any | None = None,
    terminal_reshoot_dgamma: float | None = None,
    regrow_exchange: RegrowExchangeConfig | None = None,
    slot_groups: Sequence[int] | None = None,
    move_schedule: str = "composed",
    exchange_prob: float = 0.5,
    deposit_timing: str = "inline",
    structure_dump: StructureDumpRuntime | None = None,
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
            auxiliary_biases_list=auxiliary_biases_list,
            init_paths=init_paths,
            shared_explore=shared_explore,
            score_tempering=score_tempering,
            noise_tempering=noise_tempering,
            slot_groups=slot_groups,
            move_schedule=move_schedule,
            exchange_prob=exchange_prob,
            deposit_timing=deposit_timing,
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
        evaluate_fn=evaluate_fn,
        reshuffle_prob=reshuffle_prob,
        pcn_prob=pcn_prob,
        cv_be_prob=cv_be_prob,
        cv_be_dt=cv_be_dt,
        pcn_config=pcn_config,
        particle_gibbs_n=particle_gibbs_n,
        particle_gibbs_n_r0=particle_gibbs_n_r0,
        particle_gibbs_n_hot=particle_gibbs_n_hot,
        particle_gibbs_resample=particle_gibbs_resample,
        rng=rng,
        collect_replica0_interval=collect_replica0_interval,
        shared_explore=shared_explore,
        leading_ndim=leading_ndim,
        aux_cv_names=aux_cv_names,
        shoot_min_frac=shoot_min_frac,
        shoot_index_config=shoot_index_config,
        hooks=hooks,
        path_mh_log_ratio_fn=path_mh_log_ratio_fn,
        score_tempering=score_tempering,
        tempering_mode=tempering_mode,
        record_terminal_clash_count=record_terminal_clash_count,
        sparse_confidence_collector=sparse_confidence_collector,
        terminal_reshoot_dgamma=terminal_reshoot_dgamma,
        regrow_exchange=regrow_exchange,
        move_schedule=move_schedule,
        exchange_prob=exchange_prob,
        deposit_timing=deposit_timing,
        structure_dump=structure_dump,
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
    auxiliary_biases_list: Sequence[Sequence[EnhancedSamplingBias]] | None = None,
    init_paths: Sequence[TPSPath] | None = None,
    evaluate_fn: Callable[[EnhancedSamplingBias, CVValue], float] | None = None,
    reshuffle_prob: float = 0.0,
    pcn_prob: float = 0.0,
    cv_be_prob: float = 0.0,
    cv_be_dt: float = 0.01,
    pcn_config: Any | None = None,
    particle_gibbs_n: int = 0,
    particle_gibbs_n_r0: int | None = None,
    particle_gibbs_n_hot: int | None = None,
    particle_gibbs_resample: str = "systematic",
    seed: int | None = None,
    rng: random.Random | None = None,
    collect_replica0_interval: int = 1,
    shared_explore: bool = False,
    leading_ndim: int | None = None,
    aux_cv_names: tuple[str, ...] = (),
    shoot_min_frac: float = 0.0,
    shoot_index_config: ShootIndexConfig | None = None,
    initial_state: OneOPESRunState | None = None,
    hooks: RoundHooks | None = None,
    record_terminal_clash_count: bool = True,
    sparse_confidence_collector: Any | None = None,
    terminal_reshoot_dgamma: float | None = None,
    regrow_exchange: RegrowExchangeConfig | None = None,
    move_schedule: str = "composed",
    exchange_prob: float = 0.5,
    deposit_timing: str = "inline",
    structure_dump: StructureDumpRuntime | None = None,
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
            auxiliary_biases_list=auxiliary_biases_list,
            init_paths=init_paths,
            evaluate_fn=evaluate_fn,
            reshuffle_prob=reshuffle_prob,
            pcn_prob=pcn_prob,
            cv_be_prob=cv_be_prob,
            cv_be_dt=cv_be_dt,
            pcn_config=pcn_config,
            particle_gibbs_n=particle_gibbs_n,
            particle_gibbs_n_r0=particle_gibbs_n_r0,
            particle_gibbs_n_hot=particle_gibbs_n_hot,
            particle_gibbs_resample=particle_gibbs_resample,
            seed=seed,
            rng=rng,
            collect_replica0_interval=collect_replica0_interval,
            shared_explore=shared_explore,
            leading_ndim=leading_ndim,
            aux_cv_names=aux_cv_names,
            shoot_min_frac=shoot_min_frac,
            shoot_index_config=shoot_index_config,
            initial_state=initial_state,
            hooks=hooks,
            record_terminal_clash_count=record_terminal_clash_count,
            sparse_confidence_collector=sparse_confidence_collector,
            terminal_reshoot_dgamma=terminal_reshoot_dgamma,
            regrow_exchange=regrow_exchange,
            move_schedule=move_schedule,
            exchange_prob=exchange_prob,
            deposit_timing=deposit_timing,
            structure_dump=structure_dump,
        )

    configs = tuple(replica_configs)
    if not configs:
        raise ValueError("replica_configs must be non-empty")
    rng = rng if rng is not None else random.Random(seed)

    aux_list = _resolve_auxiliary_biases_list(configs, auxiliary_biases_list)
    if any(aux_list) and W > 1:
        raise ValueError(
            "n_walkers>1 with auxiliary biases requires per-walker "
            "tps_step (not implemented in batched walkers); use n_walkers=1",
        )

    if initial_state is None:
        state = init_oneopes_state(
            kernel,
            cv_fn,
            configs,
            explore_bias=explore_bias,
            explore_biases=explore_biases,
            auxiliary_biases_list=auxiliary_biases_list,
            init_paths=init_paths,
            shared_explore=shared_explore,
            n_walkers_per_replica=W,
            move_schedule=move_schedule,
            exchange_prob=exchange_prob,
            deposit_timing=deposit_timing,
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
        evaluate_fn=evaluate_fn,
        reshuffle_prob=reshuffle_prob,
        pcn_prob=pcn_prob,
        cv_be_prob=cv_be_prob,
        cv_be_dt=cv_be_dt,
        pcn_config=pcn_config,
        particle_gibbs_n=particle_gibbs_n,
        particle_gibbs_n_r0=particle_gibbs_n_r0,
        particle_gibbs_n_hot=particle_gibbs_n_hot,
        particle_gibbs_resample=particle_gibbs_resample,
        rng=rng,
        collect_replica0_interval=collect_replica0_interval,
        shared_explore=shared_explore,
        leading_ndim=leading_ndim,
        aux_cv_names=aux_cv_names,
        n_walkers_per_replica=W,
        shoot_min_frac=shoot_min_frac,
        shoot_index_config=shoot_index_config,
        hooks=hooks,
        record_terminal_clash_count=record_terminal_clash_count,
        sparse_confidence_collector=sparse_confidence_collector,
        terminal_reshoot_dgamma=terminal_reshoot_dgamma,
        regrow_exchange=regrow_exchange,
        move_schedule=move_schedule,
        exchange_prob=exchange_prob,
        deposit_timing=deposit_timing,
        structure_dump=structure_dump,
    )
    return _oneopes_result_from_state(
        state,
        explore_bias=explore_bias,
        shared_explore=shared_explore,
    )


def run_oneopes_distributed_worker(
    kernel: TPSForwardKernel,
    *,
    n_rounds: int,
    initial_completed_round: int = 0,
    hooks: RoundHooks | None = None,
    device: torch.device | None = None,
) -> None:
    """Non-primary ranks: participate in distributed shoot collectives only."""
    from tps_cofolding.evaluation.tps.distributed_shoot import (
        broadcast_shoot_active,
        generate_suffix_distributed,
        is_distributed,
    )

    if not is_distributed():
        return
    if n_rounds <= 0:
        return
    start = int(initial_completed_round)
    end = start + int(n_rounds)
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for mc_step in range(start + 1, end + 1):
        is_final = mc_step == end
        if hooks is not None:
            hooks.before_round(mc_step, is_final)
        active = broadcast_shoot_active(False, device=dev)
        if active:
            generate_suffix_distributed(
                _generate_suffix_local,
                kernel,
                None,
                start_step=0,
                score_scale=None,
                noise_scale=None,
                mc_step=0,
                master_seed=0,
            )
        get_round_timer().finish_round(mc_step, wall_s=0.0)
        notify_round_complete(mc_step)
