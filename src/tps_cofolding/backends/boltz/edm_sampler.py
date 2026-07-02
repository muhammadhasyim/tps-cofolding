"""EDM-style Heun velocity blending for Boltz coordinate denoising steps."""

from __future__ import annotations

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


__all__ = ["boltz_denoised_velocity", "heun_velocity_blend"]
