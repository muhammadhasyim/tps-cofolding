"""Native ConforMix-style RMSD-target twist for reverse-SDE cores.

Computes ``grad_{x_t} log y = (J_{x_t} x0_hat)^T grad_{x0} log y`` via
autograd through :func:`score_from_denoiser` / the denoiser, then exposes
the result as an :class:`~tps_cofolding.physics.tilt.RMSDTwistTilt`.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from tps_cofolding.backends.score_provider import DenoiserScoreProvider, score_from_denoiser
from tps_cofolding.physics.tilt import CompositeTilt, DriftTilt, RMSDTwistTilt

__all__ = [
    "RMSDTwistConfig",
    "grad_log_rmsd_twist",
    "make_rmsd_twist_tilt",
    "x0_hat_from_score",
]


@dataclass(frozen=True)
class RMSDTwistConfig:
    """Twist toward an RMSD target ``lambda`` with strength ``alpha``."""

    reference: torch.Tensor  # (N, 3) or (1, N, 3)
    target_rmsd: float
    alpha: float = 1.0
    atom_mask: torch.Tensor | None = None


def x0_hat_from_score(x: torch.Tensor, sigma: float, score: torch.Tensor) -> torch.Tensor:
    """EDM/VE one-step denoised estimate: ``x0 = x + sigma^2 * score``."""
    return x + (float(sigma) ** 2) * score


def grad_log_rmsd_twist(
    provider: DenoiserScoreProvider,
    x_t: torch.Tensor,
    sigma: float,
    cfg: RMSDTwistConfig,
) -> torch.Tensor:
    """Return ``grad_{x_t} log y`` for ``y = exp(-alpha/2 (RMSD(x0_hat, ref) - λ)^2)``.

    Uses autograd through the denoiser call so the ``x0_hat`` Jacobian is
    included (ConforMix look-ahead).
    """
    x = x_t.detach().requires_grad_(True)
    score = score_from_denoiser(provider, x, float(sigma))
    x0 = x0_hat_from_score(x, float(sigma), score)

    ref = cfg.reference
    if ref.ndim == 2:
        ref = ref.unsqueeze(0)
    ref = ref.to(device=x.device, dtype=x.dtype)
    if ref.shape[0] == 1 and x0.shape[0] > 1:
        ref = ref.expand(x0.shape[0], -1, -1)

    diff = x0 - ref
    if cfg.atom_mask is not None:
        mask = cfg.atom_mask.to(device=x.device, dtype=x.dtype)
        if mask.ndim == 1:
            mask = mask.view(1, -1, 1)
        diff = diff * mask
        n_eff = mask.sum(dim=(-2, -1)).clamp(min=1.0)
    else:
        n_eff = torch.tensor(
            float(x0.shape[-2] * x0.shape[-1]), device=x.device, dtype=x.dtype
        )

    msd = (diff * diff).sum(dim=(-2, -1)) / n_eff
    rmsd = torch.sqrt(msd.clamp(min=1e-20))
    # log y = -alpha/2 (rmsd - λ)^2
    resid = rmsd - float(cfg.target_rmsd)
    log_y = -0.5 * float(cfg.alpha) * resid * resid
    grad = torch.autograd.grad(log_y.sum(), x, create_graph=False)[0]
    return grad.detach()


def make_rmsd_twist_tilt(
    provider: DenoiserScoreProvider,
    x_t: torch.Tensor,
    sigma: float,
    h: float,
    cfg: RMSDTwistConfig,
) -> RMSDTwistTilt:
    """Build an :class:`RMSDTwistTilt` for one reverse-SDE step."""
    del h  # scale applied inside RMSDTwistTilt.drift_shift
    g = grad_log_rmsd_twist(provider, x_t, sigma, cfg)
    return RMSDTwistTilt(grad_log_y=g)


def compose_with_score_tempering(
    twist: DriftTilt,
    *,
    score_scale: float,
    schedule_c: float,
) -> CompositeTilt:
    """Compose RMSD twist with score tempering (sum drifts before RN weight)."""
    from tps_cofolding.physics.tilt import ScoreTemperingTilt

    return CompositeTilt(
        components=(
            ScoreTemperingTilt(score_scale=score_scale, schedule_c=schedule_c),
            twist,
        )
    )
