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
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

from tps_cofolding.backends.boltz.edm_sampler import boltz_denoised_velocity
from tps_cofolding.physics.tilt import as_scale_tensor, drift_shift_scale

Scale = float | torch.Tensor

__all__ = [
    "REVERSE_SDE_EULER_SOLVERS",
    "REVERSE_SDE_HEUN_SOLVERS",
    "REVERSE_SDE_SOLVERS",
    "STOCHASTIC_HEUN_SOLVERS",
    "pf_velocity",
    "reverse_sde_brownian",
    "reverse_sde_euler_maruyama_step",
    "reverse_sde_heun_corrector",
    "reverse_sde_heun_predictor",
    "reverse_sde_heun_step",
    "reverse_sde_sigma_increment",
    "reverse_sde_step_variance",
    "reverse_sde_velocity",
]

REVERSE_SDE_HEUN_SOLVERS = frozenset({"stochastic_heun", "heun_sde"})
REVERSE_SDE_EULER_SOLVERS = frozenset({"euler_sde"})
REVERSE_SDE_SOLVERS = REVERSE_SDE_HEUN_SOLVERS | REVERSE_SDE_EULER_SOLVERS
STOCHASTIC_HEUN_SOLVERS = REVERSE_SDE_SOLVERS

DenoiseFn = Callable[[torch.Tensor, float], torch.Tensor]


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
