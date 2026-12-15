"""Acceptance step: uniforms, masks, acceptance factors of local moves."""

from __future__ import annotations

import math
import random
import torch

from tps_cofolding.enhanced.base import EnhancedSamplingBias
from collections.abc import Sequence
from typing import Any
from tps_cofolding.tps.path import TPSPath
from tps_cofolding.tps.path import _path_stat_sums
from tps_cofolding.enhanced.unwrap import as_composite_kernel_expanded_bias, as_expanded_score_pt_bias
from tps_cofolding.enhanced.opes.scaled_explore import _explore_scale, _unwrap_explore
from tps_cofolding.enhanced.unwrap import _bias_uses_full_cv, _cv_for_shoot_bias
from tps_cofolding.tps.state import ReplicaState


def _device_uniforms(
    shape: tuple[int, ...] | int,
    device: torch.device,
    dtype: torch.dtype,
    rng: random.Random,
) -> torch.Tensor:
    """Draw ``U(0, 1)`` on ``device``, seeding the torch generator from ``rng``."""
    seed = int(rng.getrandbits(63))
    if device.type == "cpu":
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        return torch.rand(shape, generator=gen, dtype=dtype)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    return torch.rand(shape, generator=gen, device=device, dtype=dtype)


def _metropolis_accept_log_ratio(log_ratio: float, rng: random.Random) -> bool:
    """Metropolis accept from a host float log-ratio (no GPU sync)."""
    if math.isnan(log_ratio):
        return False
    if log_ratio >= 0.0:
        return True
    if log_ratio == float("-inf"):
        return False
    u = rng.random()
    return False if u <= 0.0 else (math.log(u) < log_ratio)


def _metropolis_accept_from_factor(
    opes_factor: torch.Tensor,
    rng: random.Random,
) -> tuple[bool, float]:
    """Single D2H sync: factor -> log_ratio float, then CPU Metropolis."""
    val = float(opes_factor.reshape(()).item())
    if not math.isfinite(val) and val != float("inf"):
        return False, float("-inf")
    if val <= 0.0:
        return False, float("-inf")
    log_ratio = float("inf") if val == float("inf") else math.log(val)
    return _metropolis_accept_log_ratio(log_ratio, rng), log_ratio


def _walker_accept_factors(
    opes_bias: EnhancedSamplingBias,
    cv_old: torch.Tensor,
    cv_new: torch.Tensor,
) -> torch.Tensor:
    """Per-walker OPES acceptance factors ``(R,)``.

    Uses the bias's batched evaluator when available (torch OPES) so all R
    walkers are scored in one KDE pass; otherwise falls back to R scalar calls.
    """
    batch_fn = getattr(opes_bias, "compute_acceptance_factor_batch", None)
    if batch_fn is not None:
        return batch_fn(cv_old, cv_new).reshape(-1)
    factors = [
        opes_bias.compute_acceptance_factor(cv_old[i], cv_new[i]).reshape(())
        for i in range(cv_old.shape[0])
    ]
    return torch.stack(factors)


def _metropolis_mask(
    factors: torch.Tensor,
    rng: random.Random,
    *,
    uniforms: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-walker Metropolis decisions from acceptance factors on ``factors.device``."""
    vals = factors.to(dtype=torch.float64)
    log_ratios = torch.where(
        vals > 0,
        vals.log(),
        vals.new_full(vals.shape, float("-inf")),
    )
    if uniforms is None:
        uniforms = _device_uniforms(tuple(vals.shape), vals.device, vals.dtype, rng)
    else:
        uniforms = uniforms.to(device=vals.device, dtype=vals.dtype).reshape(vals.shape)
    accepted = (log_ratios >= 0) | (
        torch.log(uniforms.clamp(min=1e-300)) < log_ratios
    )
    return accepted, log_ratios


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
            from tps_cofolding.enhanced.restraints import CompositeBias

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


def _apply_auxiliary_accept_factors(
    factors: torch.Tensor,
    replicas: Sequence[ReplicaState],
    cv_old: torch.Tensor,
    cv_new: torch.Tensor,
) -> torch.Tensor:
    """Multiply batched primary acceptance factors by per-replica ``auxiliary_biases``."""
    if not any(bool(rep.auxiliary_biases) for rep in replicas):
        return factors
    out = factors.clone()
    for row, rep in enumerate(replicas):
        if not rep.auxiliary_biases:
            continue
        f_aux = torch.ones((), dtype=out.dtype, device=out.device)
        for aux in rep.auxiliary_biases:
            val = aux.compute_acceptance_factor(cv_old[row], cv_new[row])
            if isinstance(val, torch.Tensor):
                f_aux = f_aux * val.reshape(()).to(device=out.device, dtype=out.dtype)
            else:
                f_aux = f_aux * float(val)
        out[row] = out[row] * f_aux
    return out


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
    :func:`_replica_accept_factors`. Per-replica ``auxiliary_biases`` are
    always multiplied in so local moves match replica-exchange swap energies.
    """
    from tps_cofolding.enhanced.opes.scaled_explore import ScaledExploreBias

    first_non_none = next((b for b in shooting_biases if b is not None), None)
    expanded_bias = as_expanded_score_pt_bias(first_non_none) if first_non_none is not None else None
    composite_bias = as_composite_kernel_expanded_bias(first_non_none) if first_non_none is not None else None
    if composite_bias is not None:
        sums_old = [_path_stat_sums(rep.path) for rep in replicas]
        sums_new = [_path_stat_sums(cand) for cand in candidates]
        # Under ``per_group`` sharing every group owns its composite bank (and
        # multithermal term), so each row must be scored by its own group's
        # bias. Scoring all rows with row 0's bias made every hot replica sample
        # p_gamma * exp(-V_0/kT) while swaps assumed its own V_g + V_mt,g.
        buckets: dict[int, tuple[Any, list[int]]] = {}
        unbiased_rows: list[int] = []
        scales: list[float] = []
        for row, bias in enumerate(shooting_biases):
            if bias is None:
                unbiased_rows.append(row)
                scales.append(1.0)
                continue
            inner = as_composite_kernel_expanded_bias(bias)
            if inner is None:
                raise TypeError(
                    f"batched composite move: row {row} has non-composite bias {type(bias).__name__}"
                )
            scales.append(float(bias.bias_scale) if isinstance(bias, ScaledExploreBias) else 1.0)
            buckets.setdefault(id(inner), (inner, []))[1].append(row)
        if len(buckets) == 1 and not unbiased_rows and all(s == 1.0 for s in scales):
            base = composite_bias.compute_acceptance_factor_from_path_sums_batch(
                cv_old,
                cv_new,
                sums_old,
                sums_new,
            )
            return _apply_auxiliary_accept_factors(base, replicas, cv_old, cv_new)
        out: torch.Tensor | None = None
        for inner, rows in buckets.values():
            idx = torch.as_tensor(rows, dtype=torch.long, device=cv_old.device)
            factors = inner.compute_acceptance_factor_from_path_sums_batch(
                cv_old.index_select(0, idx),
                cv_new.index_select(0, idx.to(cv_new.device)),
                [sums_old[i] for i in rows],
                [sums_new[i] for i in rows],
            )
            if out is None:
                out = torch.ones(len(shooting_biases), dtype=factors.dtype, device=factors.device)
            out[idx.to(out.device)] = factors
        assert out is not None
        if any(s != 1.0 for s in scales):
            scale_t = torch.tensor(scales, dtype=out.dtype, device=out.device)
            out = out.clamp(min=0.0).pow(scale_t)
        return _apply_auxiliary_accept_factors(out, replicas, cv_old, cv_new)
    if expanded_bias is not None:
        sums_old = [_path_stat_sums(rep.path) for rep in replicas]
        sums_new = [_path_stat_sums(cand) for cand in candidates]
        base = expanded_bias.compute_acceptance_factor_from_path_sums_batch(
            sums_old,
            sums_new,
        )
        return _apply_auxiliary_accept_factors(base, replicas, cv_old, cv_new)
    base = _replica_accept_factors(
        shooting_biases,
        cv_old,
        cv_new,
        leading_ndim=leading_ndim,
    )
    return _apply_auxiliary_accept_factors(base, replicas, cv_old, cv_new)
