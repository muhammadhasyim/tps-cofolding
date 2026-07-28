"""Few-step ASBS rollout via Karras spacing in accumulated noise scale κ.

Integrates the controlled AM-SDE in ρ-time (κ_{t|0}) with stochastic Heun
(or Euler) steps.  Adjoint Matching loss is unchanged; this module only
affects trajectory integration.
"""

from __future__ import annotations

import contextlib
import dataclasses
import warnings
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from tps_cofolding.core.boltz_interface import network_condition_kwargs_for_rollout_eval
from tps_cofolding.core.bridge import AdjointNoiseSchedule, subtract_com
from tps_cofolding.core.controller import x0_for_recentring
from tps_cofolding.core.preconditioning import edm_sigma_ladder, t_from_sigma_edm
from tps_cofolding.core.rollout_support.compiled_loss import get_compiled_heun_drift_update
from tps_cofolding.core.rollout_support.boltz_sigma_bounds import (
    boltz_edm_sigma_limits,
    resolve_edm_sigma_bounds,
    uses_boltz_default_sigma_max,
)


def _require_rollout_finite(
    tensor: torch.Tensor,
    *,
    name: str,
    step_index: int,
    sigma: float,
) -> None:
    if not torch.isfinite(tensor).all():
        raise ValueError(
            f"Non-finite rollout tensor {name!r} at step {step_index} (sigma={sigma})"
        )


def _per_step_kabsch_rmsd(
    x_t: torch.Tensor,
    reference_x1: torch.Tensor,
    *,
    atom_mask: torch.Tensor | None,
) -> float:
    from tps_cofolding.core.bridge import kabsch_rmsd_aligned_torch

    return float(
        kabsch_rmsd_aligned_torch(x_t, reference_x1, atom_mask=atom_mask).mean().item()
    )


@dataclass(frozen=True)
class EdmBridgeRolloutConfig:
    """Hyperparameters for :func:`edm_bridge_rollout`."""

    sigma_grid_scheme: str = "edm_rho_ladder"
    time_grid_scheme: str = "karras_kappa"
    edm_rho: float = 7.0
    sigma_data: float = 16.0
    sigma_min: float | None = None
    sigma_max: float | None = None
    edm_sigma_min: float | None = None
    edm_sigma_max: float | None = None
    rollout_edm_sigma_min: float | None = None
    rollout_edm_sigma_max: float | None = None
    sigma_init: float | None = None
    integrator: str = "heun"
    stochastic: bool = True
    stochastic_scale: float = 1.0
    experimental_edm_churn: bool = False
    t_start: float = 0.0
    source_cfg: dict[str, Any] | None = None
    record_per_step_rmsd: bool = False
    check_finite: bool = False


def schedule_h1(schedule: AdjointNoiseSchedule, device: torch.device) -> float:
    """Terminal cumulative std ``h(1)`` for coordinate maps."""
    return float(schedule.h(torch.tensor([1.0], device=device)).item())


def remaining_std(
    t: torch.Tensor,
    schedule: AdjointNoiseSchedule,
) -> torch.Tensor:
    """Remaining bridge std ``alpha(t) = sqrt(kappa_{1|t})``."""
    return schedule.kappa_1_given_t(t).clamp(min=0.0).sqrt()


def sigma_edm_at_t(
    t: torch.Tensor,
    schedule: AdjointNoiseSchedule,
    h1: float,
) -> torch.Tensor:
    """EDM noise level ``sigma_edm(t)`` from bridge interpolation ``a_t``."""
    from tps_cofolding.core.preconditioning import sigma_edm_from_a

    a_t = schedule.bridge_interp_coeff(t)
    return sigma_edm_from_a(a_t, h1)


def kappa_between(
    t_from: torch.Tensor,
    t_to: torch.Tensor,
    schedule: AdjointNoiseSchedule,
) -> torch.Tensor:
    """``kappa_{t_to|t_from} = h(t_to)^2 - h(t_from)^2``."""
    return schedule.kappa(t_to, t_from).clamp(min=0.0)


def tweedie_endpoint_from_control(
    x_t: torch.Tensor,
    u: torch.Tensor,
    t: torch.Tensor,
    schedule: AdjointNoiseSchedule,
) -> torch.Tensor:
    """``X1_hat = X_t + (kappa_{1|t}/sigma_t) u`` (Tweedie dual)."""
    sigma_t = schedule.sigma_t(t).view(-1, 1, 1).to(x_t.dtype)
    kappa_1t = schedule.kappa_1_given_t(t).view(-1, 1, 1).to(x_t.dtype)
    return x_t + (kappa_1t / sigma_t.clamp(min=1e-12)) * u


def exact_frozen_endpoint_bridge_step(
    x_t: torch.Tensor,
    t_from: torch.Tensor,
    t_to: torch.Tensor,
    x1_hat: torch.Tensor,
    schedule: AdjointNoiseSchedule,
    *,
    stochastic: bool = True,
    noise: torch.Tensor | None = None,
    atom_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact Gaussian transition for a bridge pinned at ``x1_hat`` on ``[t_from, t_to]``.

    Retained for unit tests; the rollout path uses κ-Heun integration instead.
    """
    kappa_step = kappa_between(t_from, t_to, schedule)
    kappa_1_from = schedule.kappa_1_given_t(t_from).clamp(min=1e-12)
    kappa_1_to = schedule.kappa_1_given_t(t_to).clamp(min=0.0)

    coeff = (kappa_step / kappa_1_from).view(-1, 1, 1).to(x_t.dtype)
    mean = x_t + coeff * (x1_hat - x_t)

    if not stochastic:
        return mean

    var = (kappa_step * kappa_1_to / kappa_1_from).clamp(min=0.0)
    scale = var.sqrt().view(-1, 1, 1).to(x_t.dtype)
    if noise is None:
        noise = torch.randn_like(x_t)
        if atom_mask is not None:
            noise = noise * atom_mask.unsqueeze(-1).to(noise.dtype)
    return mean + scale * noise


def resolve_sigma_init(
    sigma_init: float | None,
    source_cfg: dict[str, Any] | None = None,
) -> float:
    """Resolve initial source std for the κ-Karras time grid."""
    if sigma_init is not None:
        return max(float(sigma_init), 0.0)
    if not source_cfg:
        return 0.0
    source_type = str(source_cfg.get("type", "dirac")).lower()
    if source_type == "dirac":
        return 0.0
    if source_type == "gaussian":
        if source_cfg.get("sigma") is not None:
            return max(float(source_cfg["sigma"]), 0.0)
        return max(
            float(source_cfg.get("sigma_max", 160.0))
            * float(source_cfg.get("sigma_data", 16.0)),
            0.0,
        )
    if source_type in ("noised_native", "boltz_prior"):
        if source_cfg.get("sigma") is not None:
            return max(float(source_cfg["sigma"]), 0.0)
        boltz_sigma_max = float(source_cfg.get("boltz_sigma_max", source_cfg.get("sigma_max", 160.0)))
        sigma_data = float(source_cfg.get("sigma_data", 16.0))
        return max(boltz_sigma_max * sigma_data, 0.0)
    return 0.0


def drift_coeff_rho(
    u: torch.Tensor,
    t: torch.Tensor,
    schedule: AdjointNoiseSchedule,
) -> torch.Tensor:
    """Drift in accumulated-variance time: ``a_rho = u / sigma_t``."""
    sigma_t = schedule.sigma_t(t).view(-1, 1, 1).clamp(min=1e-12).to(u.dtype)
    return u / sigma_t


def _sample_kappa_noise(
    x_t: torch.Tensor,
    delta_kappa: torch.Tensor,
    *,
    atom_mask: torch.Tensor | None,
    noise: torch.Tensor | None = None,
) -> torch.Tensor:
    scale = delta_kappa.clamp(min=0.0).sqrt().view(-1, 1, 1).to(x_t.dtype)
    if noise is None:
        noise = torch.randn_like(x_t)
        if atom_mask is not None:
            noise = noise * atom_mask.unsqueeze(-1).to(noise.dtype)
    return scale * noise


def stochastic_euler_kappa_step(
    x_t: torch.Tensor,
    t_from: torch.Tensor,
    t_to: torch.Tensor,
    u: torch.Tensor,
    schedule: AdjointNoiseSchedule,
    *,
    stochastic: bool = True,
    atom_mask: torch.Tensor | None = None,
    noise: torch.Tensor | None = None,
) -> torch.Tensor:
    """Euler-Maruyama step in κ-time: ``X += a_i Δκ + sqrt(Δκ) ξ``."""
    delta_kappa = kappa_between(t_from, t_to, schedule)
    dk_3d = delta_kappa.view(-1, 1, 1).to(x_t.dtype)
    a_i = drift_coeff_rho(u, t_from, schedule)
    d_b = (
        _sample_kappa_noise(x_t, delta_kappa, atom_mask=atom_mask, noise=noise)
        if stochastic
        else torch.zeros_like(x_t)
    )
    return x_t + a_i * dk_3d + d_b


def stochastic_heun_sigma_step(
    x_t: torch.Tensor,
    sigma_from: torch.Tensor,
    sigma_to: torch.Tensor,
    u: torch.Tensor,
    controller: "nn.Module",
    schedule: AdjointNoiseSchedule,
    h1: float,
    *,
    stochastic: bool = True,
    atom_mask: torch.Tensor | None = None,
    network_condition_kwargs: dict | None = None,
    noise: torch.Tensor | None = None,
    use_heun_corrector: bool = True,
    return_drift: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Lie-Trotter drift-then-noise split Heun step keyed by EDM ``sigma`` (κ-math).

    Implements the ASBS-convergent 2nd-order operator split:

    1. **Deterministic Heun predictor-corrector** (drift only, no noise injected):
       - Euler predictor: ``x_pred = x_t + a_i * Δκ``
       - Corrector:       ``x_drift = x_t + 0.5 * Δκ * (a_i + a_pred)``
    2. **Exact Brownian increment** appended after the drift:
       ``x_{t+1} = x_drift + √Δκ · ξ,  ξ ~ N(0, I)``

    This is the "drift then noise" Lie-Trotter splitting of the ASBS generator
    ``L f = (β²/κ_{1|τ})(X̂₁ − x)·∇f + ½β²Δf``, which converges weakly to the
    controlled ASBS SDE ``dX_τ = (β²_τ/κ_{1|τ})(X̂₁ − X_τ)dτ + β_τ dW_τ``.

    The noise variance is exactly ``Δκ = β_ρ²Δρ`` (the time-change factor
    ``β_ρ² = σ_t²|dt/dρ| = 1`` in the κ-coordinate, so no extra multiplier
    is needed).  EDM churn variance ``η̂² − η²`` is intentionally not used.
    """
    t_from = t_from_sigma_edm(sigma_from.reshape(-1), schedule, h1)
    t_to = t_from_sigma_edm(sigma_to.reshape(-1), schedule, h1)
    delta_kappa = kappa_between(t_from, t_to, schedule)
    dk_3d = delta_kappa.view(-1, 1, 1).to(x_t.dtype)

    a_i = drift_coeff_rho(u, t_from, schedule)

    # Deterministic predictor: no noise so that the noise sub-step is separate.
    x_pred = x_t + a_i * dk_3d
    sigma_to_batch = sigma_to.reshape(-1).expand(x_t.shape[0])
    # Per-sample corrector gating: only samples with sigma_to > 0 may run the
    # 2nd-order corrector (Boltz c_noise(0) = log(0)).  Samples at the terminal
    # sigma_to <= 0 fall back to Euler even when other batch members do not.
    corrector_mask = sigma_to_batch > 0
    run_corrector = use_heun_corrector and bool(corrector_mask.any())
    x_euler_drift = x_t + a_i * dk_3d
    if run_corrector:
        # Clamp non-positive sigma_to entries to a valid value so the controller
        # never sees sigma=0; those samples' corrector output is discarded below.
        safe_sigma_to = torch.where(
            corrector_mask, sigma_to_batch, torch.ones_like(sigma_to_batch)
        )
        u_pred = controller(
            x_pred,
            safe_sigma_to,
            atom_mask=atom_mask,
            network_condition_kwargs=network_condition_kwargs,
        )
        a_pred = drift_coeff_rho(u_pred, t_to, schedule)
        drift_fn = get_compiled_heun_drift_update()
        x_heun_drift = drift_fn(x_t, a_i, a_pred, dk_3d)
        m3 = corrector_mask.view(-1, 1, 1)
        x_drift = torch.where(m3, x_heun_drift, x_euler_drift)
        # Effective κ-drift actually applied (per-sample): Heun average or Euler.
        a_eff = torch.where(m3, 0.5 * (a_i + a_pred), a_i)
    else:
        x_drift = x_euler_drift
        a_eff = a_i

    # Noise sub-step: Var(ΔX | X) = Δκ · I = β²Δτ · I exactly.
    if stochastic:
        x_next = x_drift + _sample_kappa_noise(
            x_t, delta_kappa, atom_mask=atom_mask, noise=noise
        )
    else:
        x_next = x_drift
    if return_drift:
        return x_next, a_eff
    return x_next


def stochastic_heun_kappa_step(
    x_t: torch.Tensor,
    t_from: torch.Tensor,
    t_to: torch.Tensor,
    u: torch.Tensor,
    controller: "nn.Module",
    schedule: AdjointNoiseSchedule,
    *,
    h1: float | None = None,
    stochastic: bool = True,
    atom_mask: torch.Tensor | None = None,
    network_condition_kwargs: dict | None = None,
    noise: torch.Tensor | None = None,
    use_heun_corrector: bool = True,
) -> torch.Tensor:
    """Stochastic Heun step in κ-time with fixed Brownian increment."""
    delta_kappa = kappa_between(t_from, t_to, schedule)
    dk_3d = delta_kappa.view(-1, 1, 1).to(x_t.dtype)
    a_i = drift_coeff_rho(u, t_from, schedule)
    d_b = (
        _sample_kappa_noise(x_t, delta_kappa, atom_mask=atom_mask, noise=noise)
        if stochastic
        else torch.zeros_like(x_t)
    )
    x_pred = x_t + a_i * dk_3d + d_b
    if h1 is None:
        h1 = float(getattr(controller, "h1", schedule_h1(schedule, x_t.device)))
    sigma_to = sigma_edm_at_t(t_to, schedule, h1)
    sigma_to_batch = sigma_to.reshape(-1).expand(x_t.shape[0])
    t_to_flat = t_to.reshape(-1).expand(x_t.shape[0])
    at_terminal = t_to_flat >= (1.0 - 1e-5)
    corrector_mask = (sigma_to_batch > 0) & ~at_terminal
    run_corrector = use_heun_corrector and bool(corrector_mask.any())
    x_euler_drift = x_t + a_i * dk_3d + d_b
    if run_corrector:
        safe_sigma_to = torch.where(
            corrector_mask, sigma_to_batch, torch.ones_like(sigma_to_batch)
        )
        u_pred = controller(
            x_pred,
            safe_sigma_to,
            atom_mask=atom_mask,
            network_condition_kwargs=network_condition_kwargs,
        )
        a_pred = drift_coeff_rho(u_pred, t_to, schedule)
        drift_fn = get_compiled_heun_drift_update()
        x_heun_drift = drift_fn(x_t, a_i, a_pred, dk_3d) + d_b
        m3 = corrector_mask.view(-1, 1, 1)
        return torch.where(m3, x_heun_drift, x_euler_drift)
    return x_euler_drift


# ---------------------------------------------------------------------------
# Noise-level integration primitives
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NoiseLevelStepResult:
    """Output of a single noise-level integration step."""

    x_next: torch.Tensor
    """Updated positions, shape ``(B, N, 3)``."""
    noise_draw: torch.Tensor
    """Raw Brownian increment used (= ``sqrt(Δκ) · ξ``), shape ``(B, N, 3)``."""
    delta_kappa: torch.Tensor
    """Accumulated-variance step size ``Δκ = κ_{t_to|t_from}``, shape ``(B,)``."""
    girsanov_log_w: torch.Tensor
    """κ-space Girsanov log-weight increment, shape ``(B,)``."""


@dataclass(frozen=True)
class NoiseLevelPathResult:
    """Output of a full noise-level rollout with per-step path recording."""

    x_final: torch.Tensor
    """Final positions after all steps, shape ``(B, N, 3)``."""
    noise_draws: list[torch.Tensor]
    """Per-step Brownian increments, length ``n_steps``."""
    delta_kappas: list[torch.Tensor]
    """Per-step ``Δκ`` values, length ``n_steps``."""
    girsanov_log_ws: list[torch.Tensor]
    """Per-step Girsanov log-weight increments, length ``n_steps``."""
    sigmas: list[torch.Tensor]
    """Per-step ``sigma_from`` values, length ``n_steps``."""


def girsanov_log_increment_kappa(
    u_ctrl: torch.Tensor,
    u_reference: torch.Tensor,
    noise_draw: torch.Tensor,
    delta_kappa: torch.Tensor,
) -> torch.Tensor:
    """κ-space Girsanov log-weight increment for one SDE step.

    Computes ``log(dP_ctrl / dP_ref)`` for the single step via the
    Cameron-Martin / Girsanov theorem applied to the κ-time SDE
    ``dX = u_rho dκ + dW_κ``:

    .. math::
        \\log w_i = (u_{ctrl} - u_{ref}) \\cdot \\Delta W_\\kappa
                   - \\tfrac{1}{2}(\\|u_{ctrl}\\|^2 - \\|u_{ref}\\|^2)\\,\\Delta\\kappa

    where ``u_ctrl`` and ``u_reference`` are already divided by ``σ_t``
    (i.e. they live in κ-space drift units), and
    ``noise_draw = sqrt(Δκ) · ξ`` is the actual Brownian increment.

    Parameters
    ----------
    u_ctrl:
        Controlled drift in κ-space (``u / σ_t``), shape ``(B, N, 3)``.
    u_reference:
        Reference drift in κ-space (zero for unbiased), shape ``(B, N, 3)``.
    noise_draw:
        Brownian increment ``sqrt(Δκ) · ξ``, shape ``(B, N, 3)``.
    delta_kappa:
        Step size ``Δκ``, shape ``(B,)``.

    Returns
    -------
    torch.Tensor
        Log-weight increments summed over atoms and spatial dims, shape ``(B,)``.
    """
    u_diff = u_ctrl - u_reference
    dot = (u_diff * noise_draw).sum(dim=(-2, -1))
    sq_ctrl = (u_ctrl ** 2).sum(dim=(-2, -1))
    sq_ref = (u_reference ** 2).sum(dim=(-2, -1))
    return dot - 0.5 * (sq_ctrl - sq_ref) * delta_kappa


def _align_network_condition_kwargs_for_coords(
    network_condition_kwargs: dict[str, Any] | None,
    coords: torch.Tensor,
) -> dict[str, Any] | None:
    """Slice expanded trunk tensors and set ``multiplicity`` for ``coords`` batch."""
    return network_condition_kwargs_for_rollout_eval(network_condition_kwargs, coords)


def _make_ufn_controller(u_fn: Any) -> nn.Module:
    """Wrap a plain callable ``u_fn(x_t, sigma) -> u`` into an nn.Module."""

    class _UFnModule(nn.Module):
        def forward(
            self,
            x_t: torch.Tensor,
            sigma: torch.Tensor,
            *,
            atom_mask: torch.Tensor | None = None,
            network_condition_kwargs: dict | None = None,
        ) -> torch.Tensor:
            return u_fn(x_t, sigma)

    return _UFnModule()


def noise_level_step(
    x_t: torch.Tensor,
    sigma_from: torch.Tensor,
    sigma_to: torch.Tensor,
    u: torch.Tensor,
    controller: "nn.Module",
    schedule: "AdjointNoiseSchedule",
    h1: float,
    *,
    integrator: str = "heun",
    stochastic: bool = True,
    atom_mask: torch.Tensor | None = None,
    network_condition_kwargs: dict | None = None,
    noise: torch.Tensor | None = None,
    use_heun_corrector: bool = True,
) -> NoiseLevelStepResult:
    """One noise-level integration step, recording the noise draw and Girsanov weight.

    Dispatches to :func:`stochastic_heun_sigma_step` (Heun) or
    :func:`stochastic_euler_kappa_step` (Euler).  The noise is pre-generated
    here so the Brownian increment is available for the Girsanov computation.

    Parameters
    ----------
    x_t:
        Current positions, shape ``(B, N, 3)``.
    sigma_from:
        EDM noise level at current step, shape ``(B,)`` or scalar.
    sigma_to:
        EDM noise level at next step, shape ``(B,)`` or scalar.
    u:
        Controlled drift at ``sigma_from``, shape ``(B, N, 3)``.
    controller:
        Network called on the predictor position for the Heun corrector.
    schedule:
        Bridge noise schedule.
    h1:
        Terminal cumulative std ``h(1)``.
    integrator:
        ``'heun'`` (default) or ``'euler'``.
    stochastic:
        Whether to inject the Brownian noise increment.
    atom_mask:
        Boolean/float mask for valid atoms, shape ``(B, N)``.
    network_condition_kwargs:
        Passed through to controller calls.
    noise:
        Standardised noise ``ξ ~ N(0, I)`` to use instead of sampling fresh.

    Returns
    -------
    NoiseLevelStepResult
        Contains ``x_next``, ``noise_draw``, ``delta_kappa``, and ``girsanov_log_w``.
    """
    t_from = t_from_sigma_edm(sigma_from.reshape(-1), schedule, h1)
    t_to = t_from_sigma_edm(sigma_to.reshape(-1), schedule, h1)
    delta_kappa = kappa_between(t_from, t_to, schedule)

    # Standardised noise ξ ~ N(0, I); scale to get the Brownian increment.
    if noise is not None:
        xi = noise
    else:
        xi = torch.randn_like(x_t)
        if atom_mask is not None:
            xi = xi * atom_mask.unsqueeze(-1).to(xi.dtype)

    noise_draw = delta_kappa.clamp(min=0.0).sqrt().view(-1, 1, 1).to(x_t.dtype) * xi

    integrator_lc = integrator.strip().lower()
    if integrator_lc == "heun":
        x_next, u_rho_eff = stochastic_heun_sigma_step(
            x_t,
            sigma_from,
            sigma_to,
            u,
            controller,
            schedule,
            h1,
            stochastic=stochastic,
            atom_mask=atom_mask,
            network_condition_kwargs=network_condition_kwargs,
            noise=xi,
            use_heun_corrector=use_heun_corrector,
            return_drift=True,
        )
    elif integrator_lc == "euler":
        x_next = stochastic_euler_kappa_step(
            x_t,
            t_from,
            t_to,
            u,
            schedule,
            stochastic=stochastic,
            atom_mask=atom_mask,
            noise=xi,
        )
        u_rho_eff = drift_coeff_rho(u, t_from, schedule)
    else:
        raise ValueError(f"Unknown integrator {integrator!r}; use 'heun' or 'euler'")

    # Girsanov weight must use the effective drift actually applied to the state.
    # For Heun this is the corrector average 0.5*(a_i + a_pred), not the Euler
    # predictor drift a_i; using a_i would mismatch the sampled trajectory.
    log_w = girsanov_log_increment_kappa(
        u_rho_eff, torch.zeros_like(u_rho_eff), noise_draw, delta_kappa
    )

    return NoiseLevelStepResult(
        x_next=x_next,
        noise_draw=noise_draw,
        delta_kappa=delta_kappa,
        girsanov_log_w=log_w,
    )


def noise_level_rollout(
    x0: torch.Tensor,
    sigma_ladder: torch.Tensor,
    u_fn: "Any",
    schedule: "AdjointNoiseSchedule",
    h1: float,
    *,
    integrator: str = "heun",
    stochastic: bool = True,
    atom_mask: torch.Tensor | None = None,
    network_condition_kwargs: dict | None = None,
) -> torch.Tensor:
    """Roll out n_steps using :func:`noise_level_step`, returning only ``x_final``.

    Parameters
    ----------
    x0:
        Initial positions, shape ``(B, N, 3)``.
    sigma_ladder:
        Sigma values from :func:`~tps_cofolding.core.preconditioning.edm_sigma_ladder`,
        shape ``(n_steps + 1,)``.  Steps go from ``sigma_ladder[i]`` to
        ``sigma_ladder[i+1]``.
    u_fn:
        Callable ``(x_t, sigma_batch) -> u`` that computes the controlled drift.
    schedule:
        Bridge noise schedule.
    h1:
        Terminal cumulative std ``h(1)``.
    integrator, stochastic, atom_mask, network_condition_kwargs:
        Forwarded to :func:`noise_level_step`.

    Returns
    -------
    torch.Tensor
        Final positions, shape ``(B, N, 3)``.
    """
    ctrl = _make_ufn_controller(u_fn)
    x_t = x0.clone()
    nck = _align_network_condition_kwargs_for_coords(network_condition_kwargs, x_t)
    n_steps = len(sigma_ladder) - 1
    for i in range(n_steps):
        sigma_from = sigma_ladder[i].expand(x_t.shape[0])
        sigma_to = sigma_ladder[i + 1].expand(x_t.shape[0])
        u = u_fn(x_t, sigma_from)
        step = noise_level_step(
            x_t,
            sigma_from,
            sigma_to,
            u,
            ctrl,
            schedule,
            h1,
            integrator=integrator,
            stochastic=stochastic,
            atom_mask=atom_mask,
            network_condition_kwargs=nck,
        )
        x_t = step.x_next
    return x_t


def noise_level_rollout_with_path(
    x0: torch.Tensor,
    sigma_ladder: torch.Tensor,
    u_fn: "Any",
    schedule: "AdjointNoiseSchedule",
    h1: float,
    *,
    integrator: str = "heun",
    stochastic: bool = True,
    atom_mask: torch.Tensor | None = None,
    network_condition_kwargs: dict | None = None,
) -> NoiseLevelPathResult:
    """Roll out n_steps, recording per-step path data.

    Same as :func:`noise_level_rollout` but returns :class:`NoiseLevelPathResult`
    with per-step noise draws, Δκ values, sigma values, and Girsanov weights.

    Returns
    -------
    NoiseLevelPathResult
        Contains ``x_final`` plus per-step lists of length ``n_steps``.
    """
    ctrl = _make_ufn_controller(u_fn)
    x_t = x0.clone()
    nck = _align_network_condition_kwargs_for_coords(network_condition_kwargs, x_t)
    n_steps = len(sigma_ladder) - 1

    noise_draws: list[torch.Tensor] = []
    delta_kappas: list[torch.Tensor] = []
    girsanov_log_ws: list[torch.Tensor] = []
    sigmas: list[torch.Tensor] = []

    for i in range(n_steps):
        sigma_from = sigma_ladder[i].expand(x_t.shape[0])
        sigma_to = sigma_ladder[i + 1].expand(x_t.shape[0])
        u = u_fn(x_t, sigma_from)
        step = noise_level_step(
            x_t,
            sigma_from,
            sigma_to,
            u,
            ctrl,
            schedule,
            h1,
            integrator=integrator,
            stochastic=stochastic,
            atom_mask=atom_mask,
            network_condition_kwargs=nck,
        )
        x_t = step.x_next
        noise_draws.append(step.noise_draw)
        delta_kappas.append(step.delta_kappa)
        girsanov_log_ws.append(step.girsanov_log_w)
        sigmas.append(sigma_from)

    return NoiseLevelPathResult(
        x_final=x_t,
        noise_draws=noise_draws,
        delta_kappas=delta_kappas,
        girsanov_log_ws=girsanov_log_ws,
        sigmas=sigmas,
    )


def integrate_sigma_segment(
    x_t: torch.Tensor,
    sigma_from: float,
    sigma_to: float,
    u_fn: "Any",
    schedule: "AdjointNoiseSchedule",
    h1: float,
    n_steps: int,
    *,
    integrator: str = "heun",
    stochastic: bool = True,
    atom_mask: torch.Tensor | None = None,
    network_condition_kwargs: dict | None = None,
) -> "tuple[torch.Tensor, NoiseLevelPathResult]":
    """Integrate a sub-segment ``[sigma_from, sigma_to]`` in ``n_steps``.

    Builds an EDM sigma ladder for the specified range and calls
    :func:`noise_level_rollout_with_path`.

    Parameters
    ----------
    x_t:
        Starting positions, shape ``(B, N, 3)``.
    sigma_from, sigma_to:
        Endpoint sigma values for this segment.  ``sigma_from > sigma_to``.
    u_fn:
        Callable ``(x_t, sigma_batch) -> u``.
    schedule:
        Bridge noise schedule.
    h1:
        Terminal cumulative std ``h(1)``.
    n_steps:
        Number of integration steps over the segment.
    integrator, stochastic, atom_mask, network_condition_kwargs:
        Forwarded to each step.

    Returns
    -------
    tuple[torch.Tensor, NoiseLevelPathResult]
        ``(x_final, path)`` where ``path`` records the full per-step path.
    """
    sigma_ladder = edm_sigma_ladder(
        n_steps,
        sigma_min=min(sigma_from, sigma_to),
        sigma_max=max(sigma_from, sigma_to),
        rho=7.0,
        device=x_t.device,
    )
    nck = _align_network_condition_kwargs_for_coords(network_condition_kwargs, x_t)
    path = noise_level_rollout_with_path(
        x_t,
        sigma_ladder,
        u_fn,
        schedule,
        h1,
        integrator=integrator,
        stochastic=stochastic,
        atom_mask=atom_mask,
        network_condition_kwargs=nck,
    )
    return path.x_final, path


def _warn_deprecated_rollout_keys(rc: dict[str, Any]) -> None:
    deprecated = (
        "s_churn",
        "s_tmin",
        "s_tmax",
        "s_noise",
        "edm_sigma_min",
        "edm_sigma_max",
        "final_denoise",
    )
    for key in deprecated:
        if key in rc:
            warnings.warn(
                f"rollout.{key} is deprecated and ignored by the κ-Heun sampler.",
                DeprecationWarning,
                stacklevel=3,
            )


def _resolve_rollout_sigma_bounds(
    cfg: EdmBridgeRolloutConfig,
    schedule: AdjointNoiseSchedule,
    device: torch.device,
) -> tuple[float, float]:
    """Default ``(sigma_min, sigma_max)`` for the EDM rho ladder."""
    h1 = schedule_h1(schedule, device)
    sd = float(cfg.sigma_data)
    if cfg.sigma_min is not None and cfg.sigma_max is not None:
        sigma_min = float(cfg.sigma_min)
        sigma_max = float(cfg.sigma_max)
        if sigma_max < sigma_min:
            sigma_min, sigma_max = sigma_max, sigma_min
        return sigma_min, sigma_max

    default_min = float(
        sigma_edm_at_t(
            torch.tensor([1.0 - 1e-6], device=device), schedule, h1,
        ).item()
    )
    curriculum_lo = float(cfg.sigma_min) if cfg.sigma_min is not None else default_min

    if cfg.sigma_max is not None:
        curriculum_hi = float(cfg.sigma_max)
    else:
        sig_init = resolve_sigma_init(cfg.sigma_init, cfg.source_cfg)
        if sig_init > 0.0:
            curriculum_hi = max(sig_init, curriculum_lo * 1.01)
        else:
            curriculum_hi = float(
                sigma_edm_at_t(
                    torch.tensor([1e-6], device=device), schedule, h1,
                ).item()
            )
        _canon_lo, canon_hi = boltz_edm_sigma_limits(sd)
        if uses_boltz_default_sigma_max(cfg.source_cfg):
            curriculum_hi = max(curriculum_hi, canon_hi)

    return resolve_edm_sigma_bounds(
        sigma_data=sd,
        curriculum_lo=curriculum_lo,
        curriculum_hi=curriculum_hi,
        edm_sigma_min=(
            float(cfg.rollout_edm_sigma_min)
            if cfg.rollout_edm_sigma_min is not None
            else cfg.edm_sigma_min
        ),
        edm_sigma_max=(
            float(cfg.rollout_edm_sigma_max)
            if cfg.rollout_edm_sigma_max is not None
            else cfg.edm_sigma_max
        ),
        source_cfg=cfg.source_cfg,
        apply_source_max_cap=True,
    )


def edm_bridge_rollout(
    controller: "nn.Module",
    x0: torch.Tensor,
    schedule: AdjointNoiseSchedule,
    n_steps: int,
    *,
    atom_mask: torch.Tensor | None = None,
    network_condition_kwargs: dict | None = None,
    device: torch.device | None = None,
    rollout_cfg: EdmBridgeRolloutConfig | None = None,
    enable_grad: bool = False,
    controlled: bool = True,
    reference_x1: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, list[float]]]:
    """Integrate AM-SDE on an EDM sigma ladder with stochastic Heun (or Euler).

    Internally delegates to :func:`noise_level_step` so that the loop logic
    is shared.  When ``rollout_cfg.record_per_step_rmsd`` is True and
    ``reference_x1`` is provided, returns ``(x_final, path_diag)`` with
    per-step Kabsch RMSD traces.
    """
    cfg = rollout_cfg or EdmBridgeRolloutConfig()
    if device is None:
        device = x0.device

    raw_ctrl = getattr(controller, "module", controller)
    uses_bms_control = bool(
        getattr(raw_ctrl, "uses_bms_control_mode", lambda: False)(),
    )
    if uses_bms_control and bool(cfg.experimental_edm_churn):
        warnings.warn(
            "experimental_edm_churn is not SDE-consistent for karras_head_mode="
            "'bms_control'; using sqrt(delta_kappa)*xi Brownian noise only.",
            UserWarning,
            stacklevel=2,
        )

    grid_scheme = str(cfg.sigma_grid_scheme or cfg.time_grid_scheme or "edm_rho_ladder")
    if grid_scheme in ("edm", "karras_kappa", "uniform"):
        grid_scheme = "edm_rho_ladder"

    h1 = schedule_h1(schedule, device)
    sigma_min, sigma_max = _resolve_rollout_sigma_bounds(cfg, schedule, device)

    sigmas = edm_sigma_ladder(
        n_steps,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        rho=float(cfg.edm_rho),
        device=device,
    )
    if cfg.t_start > 0.0:
        warnings.warn(
            "rollout.t_start is deprecated; sigma ladder endpoints are used instead.",
            DeprecationWarning,
            stacklevel=2,
        )

    integrator = str(cfg.integrator or "heun").strip().lower()
    if integrator not in ("heun", "euler"):
        raise ValueError(f"Unknown integrator {cfg.integrator!r}; use 'heun' or 'euler'")

    record_path = bool(cfg.record_per_step_rmsd and reference_x1 is not None)
    if cfg.record_per_step_rmsd and reference_x1 is None:
        warnings.warn(
            "rollout_cfg.record_per_step_rmsd=True but reference_x1 is None; skipping trace.",
            stacklevel=2,
        )
    noise_scale = max(float(cfg.stochastic_scale), 0.0) ** 0.5

    mask_3d = None
    if atom_mask is not None:
        mask_3d = atom_mask.unsqueeze(-1).to(x0.dtype)

    grad_ctx: contextlib.AbstractContextManager[None] = (
        contextlib.nullcontext() if enable_grad else torch.no_grad()
    )

    with grad_ctx:
        raw_ctrl = getattr(controller, "module", controller)
        if hasattr(raw_ctrl, "reset_rollout_self_conditioning"):
            raw_ctrl.reset_rollout_self_conditioning()
        with x0_for_recentring(controller, x0):
            nck_step = _align_network_condition_kwargs_for_coords(
                network_condition_kwargs,
                x0,
            )

            x_t = x0.clone()
            per_step_rmsd: list[float] = []
            per_step_sigma: list[float] = []
            check_finite = bool(cfg.check_finite)
            if check_finite and not torch.isfinite(x_t).all():
                raise ValueError(
                    f"Non-finite rollout coordinates at step 0 (sigma={float(sigmas[0].item())})"
                )
            if record_path:
                per_step_rmsd.append(
                    _per_step_kabsch_rmsd(x_t, reference_x1, atom_mask=atom_mask)
                )
                per_step_sigma.append(float(sigmas[0].item()))

            for i in range(len(sigmas) - 1):
                sigma_batch = sigmas[i].expand(x_t.shape[0])
                sigma_next = sigmas[i + 1].expand(x_t.shape[0])
                sigma_i = float(sigmas[i].item())

                if controlled:
                    u = controller(
                        x_t,
                        sigma_batch,
                        atom_mask=atom_mask,
                        network_condition_kwargs=nck_step,
                    )
                else:
                    u = torch.zeros_like(x_t)
                if check_finite:
                    _require_rollout_finite(
                        u,
                        name="control_u",
                        step_index=i,
                        sigma=sigma_i,
                    )

                xi = torch.randn_like(x_t)
                if atom_mask is not None:
                    xi = xi * atom_mask.unsqueeze(-1).to(xi.dtype)
                if noise_scale != 1.0:
                    xi = xi * noise_scale

                step = noise_level_step(
                    x_t,
                    sigma_batch,
                    sigma_next,
                    u,
                    controller,
                    schedule,
                    h1,
                    integrator=integrator,
                    stochastic=cfg.stochastic,
                    atom_mask=atom_mask,
                    network_condition_kwargs=nck_step,
                    noise=xi,
                    use_heun_corrector=(i < len(sigmas) - 2),
                )
                x_t = step.x_next
                x_t = subtract_com(x_t, atom_mask)
                if mask_3d is not None:
                    x_t = x_t * mask_3d
                if check_finite:
                    _require_rollout_finite(
                        x_t,
                        name="x_next",
                        step_index=i + 1,
                        sigma=float(sigmas[i + 1].item()),
                    )
                if record_path:
                    per_step_rmsd.append(
                        _per_step_kabsch_rmsd(x_t, reference_x1, atom_mask=atom_mask)
                    )
                    per_step_sigma.append(float(sigmas[i + 1].item()))

    if record_path:
        return x_t, {"per_step_rmsd": per_step_rmsd, "per_step_sigma": per_step_sigma}
    return x_t


def run_controller_rollout(
    sampler: str,
    controller: "nn.Module",
    x0: torch.Tensor,
    schedule: AdjointNoiseSchedule,
    n_steps: int,
    **kwargs: Any,
) -> torch.Tensor:
    """Dispatch to the σ-only κ-Karras Heun (or Euler) rollout.

    The ``euler_maruyama`` sampler has been removed.  Use ``'edm_bridge'``
    with ``integrator='euler'`` for Euler steps.
    """
    name = str(sampler or "edm_bridge").strip().lower()
    rollout_cfg = kwargs.pop("rollout_cfg", None)
    stochastic = kwargs.pop("stochastic", None)
    if stochastic is not None:
        base = rollout_cfg or EdmBridgeRolloutConfig()
        rollout_cfg = dataclasses.replace(base, stochastic=bool(stochastic))
    kwargs.pop("time_grid_scheme", None)
    if name in ("edm_bridge", "edm", "edm_churn"):
        if name == "edm_churn":
            raw = getattr(controller, "module", controller)
            if getattr(raw, "uses_bms_control_mode", lambda: False)():
                warnings.warn(
                    "rollout sampler 'edm_churn' is ignored for bms_control; "
                    "integrator uses kappa-Brownian noise only.",
                    UserWarning,
                    stacklevel=2,
                )
            else:
                warnings.warn(
                    "rollout sampler 'edm_churn' is deprecated; use 'edm_bridge' "
                    "with stochastic=True (kappa-Brownian only).",
                    DeprecationWarning,
                    stacklevel=2,
                )
        kwargs.pop("symmetry", None)
        kwargs.pop("t_start", None)
        kwargs.pop("use_compiled", None)
        kwargs.pop("compile_mode", None)
        return edm_bridge_rollout(
            controller,
            x0,
            schedule,
            n_steps,
            rollout_cfg=rollout_cfg,
            **kwargs,
        )
    if name == "euler_maruyama":
        raise ValueError(
            "rollout sampler 'euler_maruyama' was removed; use 'edm_bridge' with"
            " integrator='euler' for Euler steps"
        )
    raise ValueError(
        f"Unknown rollout sampler {sampler!r}; supported: 'edm_bridge'."
    )


def edm_bridge_rollout_config_from_dict(
    rollout_cfg: dict[str, Any] | None,
    *,
    sde_cfg: dict[str, Any] | None = None,
    defaults: EdmBridgeRolloutConfig | None = None,
) -> EdmBridgeRolloutConfig:
    """Build :class:`EdmBridgeRolloutConfig` from YAML ``rollout`` / ``adjoint_sde`` blocks."""
    base = defaults or EdmBridgeRolloutConfig()
    rc = dict(rollout_cfg or {})
    sc = dict(sde_cfg or {})
    _warn_deprecated_rollout_keys(rc)

    def _get(key: str, fallback: Any) -> Any:
        if key in rc:
            return rc[key]
        return sc.get(key, fallback)

    sigma_data = float(_get("sigma_data", base.sigma_data))
    sigma_init_raw = rc.get("sigma_init", sc.get("sigma_init", base.sigma_init))
    source_cfg = sc.get("source")
    if isinstance(source_cfg, dict):
        source_cfg = dict(source_cfg)
    else:
        source_cfg = None

    def _float_or_none(block: dict[str, Any], key: str) -> float | None:
        return float(block[key]) if block.get(key) is not None else None

    rollout_sigma_min = _float_or_none(rc, "sigma_min")
    if rollout_sigma_min is None:
        rollout_sigma_min = _float_or_none(sc, "rollout_edm_sigma_min")
    explicit_sigma_min = rollout_sigma_min if rollout_sigma_min is not None else base.sigma_min

    rollout_sigma_max = _float_or_none(rc, "sigma_max")
    if rollout_sigma_max is None:
        rollout_sigma_max = _float_or_none(sc, "rollout_edm_sigma_max")
    explicit_sigma_max = rollout_sigma_max if rollout_sigma_max is not None else base.sigma_max

    return EdmBridgeRolloutConfig(
        sigma_grid_scheme=str(
            _get("sigma_grid_scheme", _get("time_grid_scheme", base.sigma_grid_scheme))
        ),
        time_grid_scheme=str(_get("time_grid_scheme", base.time_grid_scheme)),
        edm_rho=float(_get("edm_rho", base.edm_rho)),
        sigma_data=sigma_data,
        sigma_min=explicit_sigma_min,
        sigma_max=explicit_sigma_max,
        edm_sigma_min=_float_or_none(sc, "edm_sigma_min"),
        edm_sigma_max=_float_or_none(sc, "edm_sigma_max"),
        rollout_edm_sigma_min=rollout_sigma_min,
        rollout_edm_sigma_max=rollout_sigma_max,
        sigma_init=float(sigma_init_raw) if sigma_init_raw is not None else None,
        integrator=str(_get("integrator", base.integrator)),
        stochastic=bool(_get("stochastic", base.stochastic)),
        stochastic_scale=float(_get("stochastic_scale", base.stochastic_scale)),
        experimental_edm_churn=bool(_get("experimental_edm_churn", base.experimental_edm_churn)),
        t_start=float(_get("t_start", base.t_start)),
        source_cfg=source_cfg,
        record_per_step_rmsd=bool(
            _get("record_per_step_rmsd", base.record_per_step_rmsd)
        ),
        check_finite=bool(_get("check_finite", base.check_finite)),
    )


__all__ = [
    "EdmBridgeRolloutConfig",
    "NoiseLevelPathResult",
    "NoiseLevelStepResult",
    "drift_coeff_rho",
    "edm_bridge_rollout",
    "edm_bridge_rollout_config_from_dict",
    "exact_frozen_endpoint_bridge_step",
    "girsanov_log_increment_kappa",
    "integrate_sigma_segment",
    "kappa_between",
    "noise_level_rollout",
    "noise_level_rollout_with_path",
    "noise_level_step",
    "remaining_std",
    "resolve_sigma_init",
    "run_controller_rollout",
    "schedule_h1",
    "sigma_edm_at_t",
    "stochastic_euler_kappa_step",
    "stochastic_heun_kappa_step",
    "stochastic_heun_sigma_step",
    "tweedie_endpoint_from_control",
]
