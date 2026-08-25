"""Conditional SMC (Particle Gibbs) shooting for TPS-OPES.

Implements the plan's cSMC suffix sweep:

1. Pin particle 0 to the current suffix (immortal reference).
2. Propose particles 1..N-1 from the shoot point ``x_k``.
3. Weight by the Feynman--Kac potential (tilt RN + terminal ``exp(-beta V)``).
4. Conditional systematic resampling (ancestor of index 0 forced to 0).
5. Draw ``i* ∝ w`` and splice — **no Metropolis accept/reject**.

Reductions (regression-tested):

* ``N=1``: reference always selected; chain frozen.
* ``N=2``, no tilt, no intermediate resampling: Barker rule
  ``P(new) = e^{-βV_new} / (e^{-βV_new} + e^{-βV_old})``.
* Zero tilt: uniform weights → plain TPS shooting (modulo selection).
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import torch

from tps_cofolding._deprecation import warn_deprecated
from tps_cofolding.evaluation.tps.kernel import TPSForwardKernel, TPSPath

warn_deprecated(
    "tps_cofolding.evaluation.tps.particle_gibbs",
    replacement="the default single-suffix TPS shoot",
)


def systematic_resample(
    log_weights: torch.Tensor,
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Systematic resampling; returns (resampled_x, reset_log_weights, ancestor_indices)."""
    batch_size = x.shape[0]
    log_w = log_weights - log_weights.logsumexp(0)
    weights = log_w.exp()
    u0 = torch.rand((), device=x.device, dtype=weights.dtype) / batch_size
    positions = u0 + torch.arange(batch_size, device=x.device, dtype=weights.dtype) / batch_size
    cdf = torch.cumsum(weights, dim=0)
    indices = torch.searchsorted(cdf, positions, right=False).clamp(max=batch_size - 1)
    return x[indices].clone(), torch.zeros(batch_size, device=x.device, dtype=x.dtype), indices

__all__ = [
    "ParticleGibbsResult",
    "ShootMode",
    "conditional_systematic_resample",
    "particle_gibbs_shoot",
    "terminal_fk_log_weight",
]

ShootMode = Literal["single", "particle_gibbs"]


@dataclass(frozen=True)
class ParticleGibbsResult:
    """Outcome of one Particle-Gibbs shoot."""

    path: TPSPath
    selected_index: int
    log_weights: torch.Tensor
    ancestor_indices: torch.Tensor | None
    n_particles: int
    shoot_k: int


def terminal_fk_log_weight(
    bias_kbt: float | torch.Tensor,
    *,
    path_log_w: float = 0.0,
) -> float:
    """Terminal FK potential: ``log G_L = -β V + log W_tilt``.

    ``bias_kbt`` is ``V/kBT`` (same convention as ``TorchOPESBias.evaluate`` /
    ``kbt``). Path tilt weight ``path_log_w`` is the accumulated RN increment
    from Level-C tilts (0 when untilted).
    """
    v = float(bias_kbt) if not torch.is_tensor(bias_kbt) else float(bias_kbt.reshape(()).item())
    return float(path_log_w) - v


def conditional_systematic_resample(
    log_weights: torch.Tensor,
    particles: list[Any],
    *,
    reference_index: int = 0,
) -> tuple[list[Any], torch.Tensor, torch.Tensor]:
    """Systematic resampling with immortal reference particle.

    Ancestor of ``reference_index`` is forced to ``reference_index``. Other
    slots use ordinary systematic resampling from the weight vector.
    Returns ``(resampled_particles, zeroed_log_weights, ancestor_indices)``.

    Note: segment log-weights are reset after resampling (SMC convention).
    Callers that need lineage-total weights for PT must accumulate them
    *before* calling this function (see ``particle_gibbs_shoot``).
    """
    n = len(particles)
    if n == 0:
        raise ValueError("no particles to resample")
    if log_weights.shape[0] != n:
        raise ValueError(
            f"log_weights length {log_weights.shape[0]} != n_particles {n}"
        )
    ref = int(reference_index)
    if not (0 <= ref < n):
        raise ValueError(f"reference_index={ref} out of range for N={n}")

    # Build a dummy tensor batch for systematic_resample index generation.
    device = log_weights.device
    dummy = torch.zeros(n, 1, 1, device=device, dtype=log_weights.dtype)
    _rx, _rw, indices = systematic_resample(log_weights, dummy)
    indices = indices.clone()
    indices[ref] = ref

    resampled = [particles[int(indices[i].item())] for i in range(n)]
    reset = torch.zeros(n, device=device, dtype=log_weights.dtype)
    return resampled, reset, indices


def _evaluate_bias_kbt(
    opes_bias: Any,
    cv_fn: Callable[[torch.Tensor], torch.Tensor],
    terminal: torch.Tensor,
    *,
    leading_ndim: int | None = None,
) -> float:
    """Evaluate ``V(s(x_L))/kBT`` without depositing kernels."""
    from tps_cofolding.evaluation.tps.replica_exchange import _cv_for_shoot_bias

    cv = cv_fn(terminal)
    cv_bias = _cv_for_shoot_bias(opes_bias, cv, leading_ndim=leading_ndim)
    if hasattr(opes_bias, "evaluate"):
        v = opes_bias.evaluate(cv_bias)
        kbt = float(getattr(opes_bias, "kbt", 1.0))
        return float(v.reshape(()).item()) / kbt
    # Fallback: acceptance factor vs zero CV → V/kBT ≈ -log factor if V(0)=0
    raise TypeError("opes_bias must expose evaluate(cv) for Particle-Gibbs weights")


def particle_gibbs_shoot(
    kernel: TPSForwardKernel,
    current_path: TPSPath,
    *,
    shoot_k: int,
    n_particles: int,
    opes_bias: Any | None = None,
    cv_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    score_scale: float = 1.0,
    noise_scale: float = 1.0,
    ess_threshold: float = 0.5,
    intermediate_resample: bool = False,
    ancestor_sampling: bool = False,
    rng: random.Random | None = None,
    splice_fn: Callable[[TPSPath, TPSPath, int], TPSPath] | None = None,
    leading_ndim: int | None = None,
) -> ParticleGibbsResult:
    """Run one Particle-Gibbs suffix sweep from ``shoot_k``.

    Parameters
    ----------
    intermediate_resample :
        Reserved for step-wise cSMC (requires segment-level kernel access).
        Currently only terminal weighting is used; when False (default) this
        matches the Barker-rule reduction at ``N=2``.
    ancestor_sampling :
        If True, after the final draw, optionally re-sample the ancestral
        lineage (PG-AS). Currently records ancestors only; full PG-AS
        backtracking is a no-op when there are no intermediate resamples.
    """
    if n_particles < 1:
        raise ValueError(f"n_particles must be >= 1, got {n_particles}")
    rng = rng or random.Random()
    k = int(shoot_k)
    if k < 0 or k > current_path.n_steps:
        raise ValueError(f"shoot_k={k} out of range for L={current_path.n_steps}")

    if splice_fn is None:
        from tps_cofolding.evaluation.tps.loop import _splice_path

        splice_fn = _splice_path

    # Particle 0: immortal reference = current suffix (already spliced identity).
    ref_suffix_traj = current_path.trajectory[k:]
    ref_suffix = TPSPath(
        trajectory=ref_suffix_traj,
        sigmas=current_path.sigmas[k:],
        step_score_linear=(
            current_path.step_score_linear[k:]
            if current_path.step_score_linear is not None
            else None
        ),
        step_score_quadratic=(
            current_path.step_score_quadratic[k:]
            if current_path.step_score_quadratic is not None
            else None
        ),
        step_eps_quadratic=(
            current_path.step_eps_quadratic[k:]
            if current_path.step_eps_quadratic is not None
            else None
        ),
        step_noise_dof=(
            current_path.step_noise_dof[k:]
            if current_path.step_noise_dof is not None
            else None
        ),
        step_tilt_logw=(
            current_path.step_tilt_logw[k:]
            if current_path.step_tilt_logw is not None
            else None
        ),
        step_logw=(
            current_path.step_logw[k:] if current_path.step_logw is not None else None
        ),
    )
    suffixes: list[TPSPath] = [ref_suffix]

    x_k = current_path.trajectory[k]
    for _ in range(n_particles - 1):
        suffixes.append(
            kernel.generate_suffix(
                x_k,
                start_step=k,
                noise_scale=float(noise_scale),
                score_scale=float(score_scale),
            )
        )

    # Lineage-total tilt weights (preserved across any future intermediate resamples).
    lineage_log_w = torch.zeros(n_particles, dtype=torch.float64)
    for i, suf in enumerate(suffixes):
        if suf.step_tilt_logw is not None:
            lineage_log_w[i] = suf.step_tilt_logw.to(dtype=torch.float64).sum()
        elif suf.step_logw is not None:
            lineage_log_w[i] = suf.step_logw.to(dtype=torch.float64).sum()

    def _terminal_weights(sufs: list[TPSPath], lineage: torch.Tensor) -> torch.Tensor:
        out = lineage.clone()
        if opes_bias is not None and cv_fn is not None:
            for i, suf in enumerate(sufs):
                cand = splice_fn(current_path, suf, k)
                v_kbt = _evaluate_bias_kbt(
                    opes_bias, cv_fn, cand.terminal, leading_ndim=leading_ndim,
                )
                out[i] = terminal_fk_log_weight(v_kbt, path_log_w=float(lineage[i]))
        return out

    log_w = _terminal_weights(suffixes, lineage_log_w)
    ancestor_events: list[torch.Tensor] = []

    # Optional ESS-gated conditional resample *before* the final draw.
    # Disabled by default so N=2 untilted PG recovers the Barker rule exactly.
    if intermediate_resample and n_particles > 1:
        log_w_norm = log_w - log_w.logsumexp(0)
        w = log_w_norm.exp()
        ess = float((w.sum() ** 2 / (w * w).sum()).item())
        if ess < ess_threshold * n_particles:
            suffixes, _reset, anc = conditional_systematic_resample(
                log_w, suffixes, reference_index=0
            )
            ancestor_events.append(anc)
            lineage_log_w = torch.zeros(n_particles, dtype=torch.float64)
            for i, suf in enumerate(suffixes):
                if suf.step_tilt_logw is not None:
                    lineage_log_w[i] = suf.step_tilt_logw.to(dtype=torch.float64).sum()
            log_w = _terminal_weights(suffixes, lineage_log_w)

    # Final categorical draw (Barker at N=2 with no intermediate resample).
    log_w_norm = log_w - log_w.logsumexp(0)
    probs = log_w_norm.exp().detach().cpu().tolist()
    u = rng.random()
    cdf = 0.0
    selected = n_particles - 1
    for i, p in enumerate(probs):
        cdf += float(p)
        if u <= cdf:
            selected = i
            break

    if ancestor_sampling and ancestor_events:
        _ = selected  # lineage encoded in ancestor_events for audit / PG-AS

    chosen_suffix = suffixes[selected]
    path = splice_fn(current_path, chosen_suffix, k)
    anc_tensor = torch.stack(ancestor_events, dim=0) if ancestor_events else None
    if anc_tensor is not None:
        path = TPSPath(
            trajectory=path.trajectory,
            sigmas=path.sigmas,
            step_eps=path.step_eps,
            step_noise_var=path.step_noise_var,
            step_rot=path.step_rot,
            step_trans=path.step_trans,
            step_aug_identity=path.step_aug_identity,
            step_logw=path.step_logw,
            step_score_linear=path.step_score_linear,
            step_score_quadratic=path.step_score_quadratic,
            step_eps_quadratic=path.step_eps_quadratic,
            step_noise_dof=path.step_noise_dof,
            step_tilt_logw=path.step_tilt_logw,
            ancestor_indices=anc_tensor,
        )

    return ParticleGibbsResult(
        path=path,
        selected_index=selected,
        log_weights=log_w.detach(),
        ancestor_indices=anc_tensor,
        n_particles=n_particles,
        shoot_k=k,
    )


def barker_accept_probability(log_w_old: float, log_w_new: float) -> float:
    """``P(new) = e^{ℓ_new} / (e^{ℓ_new} + e^{ℓ_old})`` with ℓ = -βV (+ tilt)."""
    m = max(log_w_old, log_w_new)
    a = math.exp(log_w_new - m)
    b = math.exp(log_w_old - m)
    return a / (a + b)
