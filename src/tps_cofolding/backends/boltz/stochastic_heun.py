"""Stochastic Heun / Euler–Maruyama for the VE reverse SDE.

For additive Gaussian corruption ``x_σ = x_0 + σ ε`` the EDM score is
``s = (D − x) / σ²`` and the probability-flow velocity is
``v_PF = (x − D) / σ``. In σ-time the canonical reverse SDE is not the
PF-ODE plus appended noise: the drift must change with the diffusion,

    v_λ = (1 + λ²) v_PF,    ΔW = λ √(σ_k² − σ_{k+1}²) z.

``λ = 0`` is the PF-ODE; ``λ = 1`` is the VE reverse SDE (``v = 2 v_PF``).
See Song et al. (2021) and Karras et al. (EDM).

Heun uses the **same** Brownian increment in the predictor and the
corrector, so the second denoiser evaluation sees the stochastic
trajectory. Score tempering ``γ`` is an affine Girsanov tilt along the
prefix-measurable predictor velocity ``v0``; it is not identified with
``λ`` and does not scale the ε-dependent corrector increment.

Where the tilt enters decides whether the stored weight is exact.
:func:`reverse_sde_heun_innovation_step` draws the whole rung innovation
``ε = s d + u + c √q z`` first and passes that one ``ε`` through predictor
and corrector, so the map ``ε ↦ x'`` is the same on every rung and the
weight is a ratio of Gaussians in ``ε``. The older predictor/corrector pair
adds ``s d`` after the predictor, which makes the map rung dependent; it is
kept only to reproduce runs made with it.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import NamedTuple

import torch

from tps_cofolding.backends.boltz.edm_sampler import boltz_denoised_velocity
from tps_cofolding.physics.tilt import as_scale_tensor, drift_shift_scale

Scale = float | torch.Tensor

__all__ = [
    "REVERSE_SDE_EULER_SOLVERS",
    "REVERSE_SDE_HEUN_SOLVERS",
    "REVERSE_SDE_SOLVERS",
    "STOCHASTIC_HEUN_SOLVERS",
    "TILT_DIRECTIONS",
    "TILT_DIRECTION_BANDPASS",
    "TILT_DIRECTION_DRIFT",
    "TILT_PLACEMENTS",
    "TILT_PLACEMENT_INNOVATION",
    "TILT_PLACEMENT_LEGACY",
    "HeunInnovationStep",
    "normalize_tilt_direction",
    "normalize_tilt_placement",
    "pf_velocity",
    "reverse_sde_brownian",
    "reverse_sde_euler_maruyama_step",
    "reverse_sde_heun_corrector",
    "reverse_sde_heun_innovation_step",
    "reverse_sde_heun_predictor",
    "reverse_sde_heun_step",
    "reverse_sde_sigma_increment",
    "reverse_sde_step_variance",
    "reverse_sde_velocity",
    "step_thermometer_stats",
]

#: Where the rung tilt ``s d`` enters a stochastic-Heun step. ``innovation``
#: passes it through the predictor (exact weights); ``legacy_corrector`` adds
#: it after the predictor and exists to reproduce runs made that way.
TILT_PLACEMENT_INNOVATION = "innovation"
TILT_PLACEMENT_LEGACY = "legacy_corrector"
TILT_PLACEMENTS = frozenset({TILT_PLACEMENT_INNOVATION, TILT_PLACEMENT_LEGACY})

#: What a rung tilts along. ``drift`` is the predictor drift ``h v0``: it heats
#: every mode at every noise level, the noise shell included. ``bandpass`` is
#: ``D(x, sigma_k) - D(x, sigma_{k+1})``, the change of the denoised structure
#: with the declared noise level at fixed input: it vanishes on modes that are
#: still noise, so only resolved modes are heated. Both depend on the state
#: before the step's noise is drawn, so both keep the path weights exact.
TILT_DIRECTION_DRIFT = "drift"
TILT_DIRECTION_BANDPASS = "bandpass"
TILT_DIRECTIONS = frozenset({TILT_DIRECTION_DRIFT, TILT_DIRECTION_BANDPASS})

REVERSE_SDE_HEUN_SOLVERS = frozenset({"stochastic_heun", "heun_sde"})
REVERSE_SDE_EULER_SOLVERS = frozenset({"euler_sde"})
REVERSE_SDE_SOLVERS = REVERSE_SDE_HEUN_SOLVERS | REVERSE_SDE_EULER_SOLVERS
STOCHASTIC_HEUN_SOLVERS = REVERSE_SDE_SOLVERS

DenoiseFn = Callable[[torch.Tensor, float], torch.Tensor]


def normalize_tilt_direction(value: str | None) -> str:
    """Validate a ``tempering_direction`` name; ``None`` is ``drift``."""
    if value is None:
        return TILT_DIRECTION_DRIFT
    name = str(value).strip().lower()
    if name not in TILT_DIRECTIONS:
        raise ValueError(
            f"unknown tempering_direction {value!r}; expected one of "
            f"{sorted(TILT_DIRECTIONS)}",
        )
    return name


def normalize_tilt_placement(value: str | None) -> str:
    """Validate a ``tilt_placement`` name; ``None`` is the exact placement."""
    if value is None:
        return TILT_PLACEMENT_INNOVATION
    name = str(value).strip().lower()
    if name not in TILT_PLACEMENTS:
        raise ValueError(
            f"unknown tilt_placement {value!r}; expected one of {sorted(TILT_PLACEMENTS)}",
        )
    return name


def pf_velocity(
    x: torch.Tensor,
    denoised: torch.Tensor,
    sigma: float,
) -> torch.Tensor:
    """EDM probability-flow velocity ``(x − D) / σ``."""
    return boltz_denoised_velocity(x, denoised, sigma)


def reverse_sde_velocity(
    x: torch.Tensor,
    denoised: torch.Tensor,
    sigma: float,
    *,
    diffusion_scale: float = 1.0,
) -> torch.Tensor:
    """Marginal-preserving family ``v_λ = (1 + λ²) v_PF``."""
    lam = float(diffusion_scale)
    return (1.0 + lam * lam) * pf_velocity(x, denoised, sigma)


def reverse_sde_step_variance(sigma_from: float, sigma_to: float) -> float:
    """VE reverse-SDE increment ``q = σ_from² − σ_to²``."""
    q = float(sigma_from) ** 2 - float(sigma_to) ** 2
    if q <= 0.0:
        raise ValueError(
            f"reverse-SDE step variance must be positive; got {q} "
            f"from sigma {sigma_from} -> {sigma_to}",
        )
    return q


def reverse_sde_sigma_increment(sigma_from: float, sigma_to: float) -> float:
    """Clock step ``h = σ_to − σ_from`` (negative while denoising)."""
    h = float(sigma_to) - float(sigma_from)
    if h >= 0.0:
        raise ValueError(
            f"reverse-SDE sigma increment must be negative; got {h} "
            f"from sigma {sigma_from} -> {sigma_to}",
        )
    return h


def reverse_sde_brownian(
    x: torch.Tensor,
    q: float,
    *,
    diffusion_scale: float = 1.0,
    noise_scale: Scale = 1.0,
    z: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``ΔW = c λ √q z``. Returns ``(dW, z, √q z)``."""
    q_f = float(q)
    if q_f <= 0.0:
        raise ValueError(f"q must be positive; got {q_f}")
    if z is None:
        from tps_cofolding.evaluation.tps.row_rng import fill_standard_normal

        z = torch.empty_like(x)
        fill_standard_normal(z)
    base_eps = math.sqrt(q_f) * z
    c = as_scale_tensor(noise_scale, batch=int(x.shape[0]), like=x)
    dW = c.view(-1, 1, 1) * float(diffusion_scale) * base_eps
    return dW, z, base_eps


def _apply_mask(tensor: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return tensor
    mask_3 = mask.unsqueeze(-1) if mask.dim() == tensor.dim() - 1 else mask
    return tensor * mask_3


def _lq_stats(
    residual: torch.Tensor,
    d_k: torch.Tensor,
    q: float,
    mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    residual = _apply_mask(residual, mask)
    d_k = _apply_mask(d_k, mask)
    q_safe = max(float(q), 1e-12)
    linear = (residual * d_k).sum(dim=(-2, -1)) / q_safe
    quadratic = (d_k * d_k).sum(dim=(-2, -1)) / q_safe
    return residual, d_k, linear, quadratic


def _affine_gamma_update(
    x: torch.Tensor,
    v: torch.Tensor,
    h: float,
    dW: torch.Tensor,
    q: float,
    *,
    score_scale: Scale,
    noise_scale: Scale,
    c_gate: float,
    mask: torch.Tensor | None,
    v_shift: torch.Tensor | None = None,
    extra_shift: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``x + h v + (c²γ − 1) c_gate h v_shift + extra_shift + ΔW``.

    ``v`` is the untempered map velocity. ``v_shift`` is the tempering
    direction and defaults to ``v``. Euler–Maruyama leaves them equal
    (exact EM weight). Stochastic Heun uses the trapezoid for ``v`` and
    the prefix-measurable predictor velocity for ``v_shift``.

    ``extra_shift`` is a prefix-measurable guide (Mode G). It is added to
    the position but stripped from the residual that feeds ``(L, Q)``, so
    stored tempering weights stay those of the unguided kernel.
    """
    v = _apply_mask(v, mask)
    v_dir = v if v_shift is None else _apply_mask(v_shift, mask)
    d_k = float(c_gate) * float(h) * v_dir
    mu_base = x + float(h) * v
    batch = int(x.shape[0])
    gamma = as_scale_tensor(score_scale, batch=batch, like=x)
    c = as_scale_tensor(noise_scale, batch=batch, like=x)
    shift = drift_shift_scale(score_scale=gamma, noise_scale=c).view(batch, 1, 1)
    guide = torch.zeros_like(x) if extra_shift is None else _apply_mask(extra_shift, mask)
    x_next = mu_base + shift * d_k + guide + dW
    _residual, d_k, linear, quadratic = _lq_stats(x_next - mu_base - guide, d_k, q, mask)
    return x_next, d_k, linear, quadratic


def reverse_sde_euler_maruyama_step(
    x: torch.Tensor,
    denoised: torch.Tensor,
    sigma: float,
    sigma_next: float,
    *,
    diffusion_scale: float = 1.0,
    score_scale: Scale = 1.0,
    noise_scale: Scale = 1.0,
    c_gate: float = 1.0,
    z: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    extra_shift: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Euler–Maruyama of the λ-family reverse SDE in σ-time.

    At ``λ = 1``, ``γ = 1`` this is

        x + 2(x − D)/σ (σ' − σ) + √(σ² − σ'²) z.
    """
    h = reverse_sde_sigma_increment(sigma, sigma_next)
    q = reverse_sde_step_variance(sigma, sigma_next)
    v0 = reverse_sde_velocity(
        x, denoised, sigma, diffusion_scale=float(diffusion_scale),
    )
    dW, _z, base_eps = reverse_sde_brownian(
        x,
        q,
        diffusion_scale=float(diffusion_scale),
        noise_scale=noise_scale,
        z=z,
    )
    dW = _apply_mask(dW, mask)
    x_next, d_k, linear, quadratic = _affine_gamma_update(
        x,
        v0,
        h,
        dW,
        q,
        score_scale=score_scale,
        noise_scale=noise_scale,
        c_gate=float(c_gate),
        mask=mask,
        extra_shift=extra_shift,
    )
    return x_next, base_eps, d_k, linear, quadratic


def reverse_sde_heun_predictor(
    x: torch.Tensor,
    denoised: torch.Tensor,
    sigma: float,
    sigma_next: float,
    *,
    diffusion_scale: float = 1.0,
    noise_scale: Scale = 1.0,
    z: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float, torch.Tensor]:
    """Stochastic predictor ``x + h v_λ(x, σ) + ΔW`` (untempered in γ)."""
    h = reverse_sde_sigma_increment(sigma, sigma_next)
    q = reverse_sde_step_variance(sigma, sigma_next)
    v0 = _apply_mask(
        reverse_sde_velocity(
            x, denoised, sigma, diffusion_scale=float(diffusion_scale),
        ),
        mask,
    )
    dW, z_out, _base = reverse_sde_brownian(
        x,
        q,
        diffusion_scale=float(diffusion_scale),
        noise_scale=noise_scale,
        z=z,
    )
    dW = _apply_mask(dW, mask)
    x_pred = x + float(h) * v0 + dW
    return x_pred, v0, dW, h, q, z_out


def reverse_sde_heun_corrector(
    x: torch.Tensor,
    v0: torch.Tensor,
    v1: torch.Tensor,
    h: float,
    dW: torch.Tensor,
    q: float,
    *,
    score_scale: Scale = 1.0,
    noise_scale: Scale = 1.0,
    c_gate: float = 1.0,
    mask: torch.Tensor | None = None,
    extra_shift: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Trapezoid corrector with the **same** ``ΔW`` as the predictor.

    The untempered map uses ``v_eff = (v0+v1)/2``. The γ tilt and
    ``(L, Q)`` use the prefix-measurable predictor velocity ``v0``.
    """
    v_eff = 0.5 * (v0 + v1)
    x_next, d_k, linear, quadratic = _affine_gamma_update(
        x,
        v_eff,
        float(h),
        dW,
        float(q),
        score_scale=score_scale,
        noise_scale=noise_scale,
        c_gate=float(c_gate),
        mask=mask,
        v_shift=v0,
        extra_shift=extra_shift,
    )
    base_eps = dW
    return x_next, base_eps, d_k, linear, quadratic


def reverse_sde_heun_step(
    x: torch.Tensor,
    denoised: torch.Tensor,
    sigma: float,
    sigma_next: float,
    *,
    denoise: DenoiseFn | None = None,
    diffusion_scale: float = 1.0,
    score_scale: Scale = 1.0,
    noise_scale: Scale = 1.0,
    c_gate: float = 1.0,
    z: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    extra_shift: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stochastic Heun of the reverse SDE; Euler if ``σ' = 0`` or no denoise fn."""
    x_pred, v0, dW, h, q, z_out = reverse_sde_heun_predictor(
        x,
        denoised,
        sigma,
        sigma_next,
        diffusion_scale=float(diffusion_scale),
        noise_scale=noise_scale,
        z=z,
        mask=mask,
    )
    if float(sigma_next) <= 0.0 or denoise is None:
        return reverse_sde_euler_maruyama_step(
            x,
            denoised,
            sigma,
            sigma_next,
            diffusion_scale=float(diffusion_scale),
            score_scale=score_scale,
            noise_scale=noise_scale,
            c_gate=float(c_gate),
            z=z_out,
            mask=mask,
            extra_shift=extra_shift,
        )
    denoised_1 = denoise(x_pred, float(sigma_next))
    v1 = reverse_sde_velocity(
        x_pred, denoised_1, float(sigma_next), diffusion_scale=float(diffusion_scale),
    )
    x_next, _eps, d_k, linear, quadratic = reverse_sde_heun_corrector(
        x,
        v0,
        v1,
        h,
        dW,
        q,
        score_scale=score_scale,
        noise_scale=noise_scale,
        c_gate=float(c_gate),
        mask=mask,
        extra_shift=extra_shift,
    )
    _dW, _z, base_eps = reverse_sde_brownian(
        x,
        q,
        diffusion_scale=float(diffusion_scale),
        noise_scale=noise_scale,
        z=z_out,
    )
    return x_next, base_eps, d_k, linear, quadratic


def step_thermometer_stats(
    x: torch.Tensor,
    denoised: torch.Tensor,
    sigma: float,
    sigma_next: float,
    *,
    diffusion_scale: float = 1.0,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(G_k, virial_k)`` of one step, each of shape ``(B,)``.

    ``G_k = |h v0|^2 / q_k`` is the tilt-direction quadratic with no gate.
    ``virial_k = -(x . s)`` with ``s = (D - x) / sigma^2``; ``x`` is expected
    centred, as the sampler keeps it. Neither needs a denoiser call beyond the
    one the step already made.
    """
    h = reverse_sde_sigma_increment(sigma, sigma_next)
    q = reverse_sde_step_variance(sigma, sigma_next)
    v0 = _apply_mask(
        reverse_sde_velocity(x, denoised, sigma, diffusion_scale=float(diffusion_scale)),
        mask,
    )
    shell = (float(h) * v0).pow(2).sum(dim=(-2, -1)) / max(float(q), 1e-12)
    residual = _apply_mask(x - denoised, mask)
    virial = (_apply_mask(x, mask) * residual).sum(dim=(-2, -1)) / max(
        float(sigma) ** 2, 1e-24,
    )
    return shell, virial


class HeunInnovationStep(NamedTuple):
    """One stochastic-Heun step driven by a rung innovation.

    ``base_eps`` is the unscaled base draw ``√q z`` that replay and pCN act
    on. ``linear``, ``quadratic`` and ``eps_quadratic`` are ``(L, Q, E)`` of
    the guide-free innovation ``ε − u``, each of shape ``(B,)``.
    """

    x_next: torch.Tensor
    base_eps: torch.Tensor
    d_k: torch.Tensor
    linear: torch.Tensor
    quadratic: torch.Tensor
    eps_quadratic: torch.Tensor
    denoised: torch.Tensor
    v_eff: torch.Tensor


def reverse_sde_heun_innovation_step(
    x: torch.Tensor,
    denoised: torch.Tensor,
    sigma: float,
    sigma_next: float,
    *,
    denoise: DenoiseFn | None = None,
    diffusion_scale: float = 1.0,
    score_scale: Scale = 1.0,
    noise_scale: Scale = 1.0,
    c_gate: float = 1.0,
    z: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    guide_mean: torch.Tensor | None = None,
    tilt_in_predictor: bool = True,
    tilt_direction: torch.Tensor | None = None,
) -> HeunInnovationStep:
    """Stochastic Heun with the rung tilt inside the Gaussian innovation.

    The rung draws ``ε = s d + u + c √q z`` with ``s = c²γ − 1``,
    ``d = c_gate h v0`` (or ``tilt_direction``, gate already applied, when one
    is given) and guide mean ``u``, then applies

        x_pred = x + h v0 + ε,    x' = x + (h/2)(v0 + v1(x_pred)) + ε.

    ``d`` and ``u`` depend on the prefix only, so every rung shares one map
    ``ε ↦ x'`` and ``(L, Q, E)`` of ``ε − u`` give the exact path weight.
    Euler–Maruyama is used when ``σ' = 0`` or no ``denoise`` is given.

    ``tilt_in_predictor=False`` keeps ``s d`` out of the predictor. That
    reproduces the legacy corrector placement, whose weights are not exact.
    """
    h = reverse_sde_sigma_increment(sigma, sigma_next)
    q = reverse_sde_step_variance(sigma, sigma_next)
    batch = int(x.shape[0])
    v0 = _apply_mask(
        reverse_sde_velocity(
            x, denoised, sigma, diffusion_scale=float(diffusion_scale),
        ),
        mask,
    )
    _dW, _z, base_eps = reverse_sde_brownian(
        x, q, diffusion_scale=float(diffusion_scale), noise_scale=1.0, z=z,
    )
    base_eps = _apply_mask(base_eps, mask)
    c = as_scale_tensor(noise_scale, batch=batch, like=x).view(batch, 1, 1)
    gamma = as_scale_tensor(score_scale, batch=batch, like=x)
    shift = drift_shift_scale(
        score_scale=gamma, noise_scale=c.view(batch),
    ).view(batch, 1, 1)
    if tilt_direction is None:
        d_k = float(c_gate) * float(h) * v0
    else:
        d_k = _apply_mask(tilt_direction.to(dtype=x.dtype, device=x.device), mask)
    tilt = shift * d_k
    centered = tilt + c * float(diffusion_scale) * base_eps
    guide = torch.zeros_like(x) if guide_mean is None else _apply_mask(guide_mean, mask)
    eps = centered + guide

    if float(sigma_next) <= 0.0 or denoise is None:
        v_eff = v0
        denoised_last = denoised
    else:
        x_pred = x + float(h) * v0 + (eps if tilt_in_predictor else eps - tilt)
        denoised_last = denoise(x_pred, float(sigma_next))
        v1 = _apply_mask(
            reverse_sde_velocity(
                x_pred,
                denoised_last,
                float(sigma_next),
                diffusion_scale=float(diffusion_scale),
            ),
            mask,
        )
        v_eff = 0.5 * (v0 + v1)
    x_next = x + float(h) * v_eff + eps

    q_safe = max(float(q), 1e-12)
    linear = (centered * d_k).sum(dim=(-2, -1)) / q_safe
    quadratic = (d_k * d_k).sum(dim=(-2, -1)) / q_safe
    eps_quadratic = (centered * centered).sum(dim=(-2, -1)) / q_safe
    return HeunInnovationStep(
        x_next=x_next,
        base_eps=base_eps,
        d_k=d_k,
        linear=linear,
        quadratic=quadratic,
        eps_quadratic=eps_quadratic,
        denoised=denoised_last,
        v_eff=v_eff,
    )
