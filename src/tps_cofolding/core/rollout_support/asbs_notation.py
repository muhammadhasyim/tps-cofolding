"""ASBS paper notation helpers shared by bridge and controller code."""

from __future__ import annotations

import torch

from tps_cofolding.core.bridge import AdjointNoiseSchedule


def sigma_over_kappa_1t(
    t: torch.Tensor,
    schedule: AdjointNoiseSchedule,
) -> torch.Tensor:
    """Bridge control gain σ_t / κ_{1|t} with broadcast shape ``(B, 1, 1)``."""
    sigma_t = schedule.sigma_t(t)
    kappa_1t = schedule.kappa_1_given_t(t).clamp(min=1e-12)
    gain = sigma_t / kappa_1t
    batch = int(t.reshape(-1).shape[0])
    if gain.dim() == 0:
        return gain.view(1, 1, 1).expand(batch, 1, 1)
    return gain.reshape(-1, 1, 1)
