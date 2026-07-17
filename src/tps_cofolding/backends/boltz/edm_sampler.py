"""EDM-style Heun velocity blending for Boltz coordinate denoising steps."""

from __future__ import annotations

import math

import torch


def heun_velocity_blend(
    d_cur: torch.Tensor,
    d_prime: torch.Tensor,
    *,
    alpha: float = 1.0,
) -> torch.Tensor:
    """Trapezoidal blend of two velocity fields (EDM Heun, ``alpha=1``)."""
    if alpha <= 0.0:
        raise ValueError(f"alpha must be positive, got {alpha}")
    w_prime = 1.0 / (2.0 * alpha)
    w_cur = 1.0 - w_prime
    return w_cur * d_cur + w_prime * d_prime


def boltz_denoised_velocity(
    x_noisy: torch.Tensor,
    atom_coords_denoised: torch.Tensor,
    sigma: float | torch.Tensor,
) -> torch.Tensor:
    """Boltz probability-flow velocity ``(x - D) / sigma``."""
    sig = sigma
    if not isinstance(sig, torch.Tensor):
        sig = torch.tensor(float(sigma), device=x_noisy.device, dtype=x_noisy.dtype)
    else:
        sig = sig.to(device=x_noisy.device, dtype=x_noisy.dtype)
    if sig.numel() == 1:
        sig = sig.reshape(()).clamp(min=1e-12)
        return (x_noisy - atom_coords_denoised) / sig
    if sig.ndim == 0:
        sig = sig.clamp(min=1e-12)
        return (x_noisy - atom_coords_denoised) / sig
    sig_b = sig.reshape(-1).clamp(min=1e-12)
    if sig_b.shape[0] == 1:
        return (x_noisy - atom_coords_denoised) / sig_b.reshape(()).clamp(min=1e-12)
    if sig_b.shape[0] != x_noisy.shape[0]:
        raise ValueError(
            f"sigma batch {sig_b.shape[0]} != coordinate batch {x_noisy.shape[0]}"
        )
    return (x_noisy - atom_coords_denoised) / sig_b.view(-1, *([1] * (x_noisy.ndim - 1)))


def noise_tempering_log_increment(
    z_real: torch.Tensor,
    noise_scale: float,
    *,
    n_real: int | torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact log importance weight for variance-tempered churn noise on real atoms.

    Base draws ``Z ~ N(0, I)``; tempered replica uses ``eps = c sqrt(h) Z`` on
    masked atoms (map ``F_theta`` unchanged). With ``d = 3 n_real``,

    ``log W_k = d log(c) + 0.5 (c^{-2} - 1) |Z_k|^2`` where ``Z_k = c Z``.

    Equivalently ``log W_k = d log(c) + 0.5 (1 - c^2) sum_real Z^2``.

    See ``docs/score_tempering_reweighting.md``.
    """
    c = float(noise_scale)
    if c == 1.0:
        batch = z_real.shape[0]
        return torch.zeros(batch, device=z_real.device, dtype=z_real.dtype)
    z_sq = (z_real * z_real).reshape(z_real.shape[0], -1).sum(dim=-1)
    if n_real is None:
        d = float(z_real[0].numel())
    elif isinstance(n_real, torch.Tensor):
        d = 3.0 * n_real.to(dtype=z_sq.dtype, device=z_sq.device)
    else:
        d = 3.0 * float(n_real)
    return d * math.log(c) + 0.5 * (1.0 - c * c) * z_sq


__all__ = ["boltz_denoised_velocity", "heun_velocity_blend", "noise_tempering_log_increment"]
