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


def girsanov_log_increment_edm(
    noise_draw: torch.Tensor,
    delta_mu: torch.Tensor,
    sigma_k: float | torch.Tensor,
) -> torch.Tensor:
    """EDM ancestral Girsanov log-weight increment for one reverse step.

    With shared per-step noise ``noise_draw = sigma_k * z`` and mean shift
    ``Delta_mu = mu^gamma - mu`` (score scaling applied only to the denoise
    correction), the log importance weight is

    ``log W_k = -(z·Delta_mu)/sigma_k - ||Delta_mu||^2/(2 sigma_k^2)``.

    See ``docs/score_tempering_reweighting.md``.
    """
    if isinstance(sigma_k, torch.Tensor):
        sig = sigma_k.reshape(-1).clamp(min=1e-12)
        if sig.numel() == 1:
            sig_sq = sig * sig
            dot = (noise_draw * delta_mu).sum(dim=(-2, -1))
            sq = (delta_mu * delta_mu).sum(dim=(-2, -1))
            return -(dot / sig_sq + 0.5 * sq / sig_sq)
        raise ValueError("batched sigma_k not supported for girsanov_log_increment_edm")
    sig = max(float(sigma_k), 1e-12)
    sig_sq = sig * sig
    dot = (noise_draw * delta_mu).sum(dim=(-2, -1))
    sq = (delta_mu * delta_mu).sum(dim=(-2, -1))
    return -(dot / sig_sq + 0.5 * sq / sig_sq)


__all__ = ["boltz_denoised_velocity", "girsanov_log_increment_edm", "heun_velocity_blend"]
