"""Compiled / fast paths for bridge-matching head losses and Heun drift."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch


def get_compiled_heun_drift_update() -> Callable[..., torch.Tensor]:
    """Return Heun corrector drift update ``x + 0.5*(a_i + a_pred)*dk``."""

    def _heun_drift(
        x_t: torch.Tensor,
        a_i: torch.Tensor,
        a_pred: torch.Tensor,
        dk_3d: torch.Tensor,
    ) -> torch.Tensor:
        return x_t + 0.5 * (a_i + a_pred) * dk_3d

    return _heun_drift


def head_matching_loss_fast(
    x_hat: torch.Tensor,
    y_t: torch.Tensor,
    sigma: torch.Tensor,
    *,
    mode: str = "ram",
    karras_head_mode: str = "bm_denoise",
    h1: float | None = None,
    x1: torch.Tensor | None = None,
    x_t: torch.Tensor | None = None,
    kappa_1t: torch.Tensor | None = None,
    a1: torch.Tensor | None = None,
    atom_mask: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
    sigma_data: float = 16.0,
    **kwargs: Any,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Pure-Python RAM/BM head loss used when compiled kernels are unavailable."""
    del mode, karras_head_mode, h1, x1, sigma_data, kwargs
    if x_t is not None and kappa_1t is not None and a1 is not None:
        target = x_t - kappa_1t.reshape(-1, 1, 1).to(x_t.dtype) * a1
    else:
        target = y_t
    err = x_hat - target
    if atom_mask is not None:
        mask = atom_mask.unsqueeze(-1).to(err.dtype)
        err = err * mask
        n_atoms = atom_mask.float().sum(dim=1).clamp(min=1.0) * 3.0
        per_sample = (err.pow(2)).sum(dim=(1, 2)) / n_atoms
    else:
        per_sample = err.pow(2).mean(dim=(1, 2))
    if sample_weights is not None:
        w = sample_weights.reshape(-1).to(per_sample.dtype)
        w = w / w.sum().clamp(min=1e-12)
        loss = (per_sample * w).sum()
    else:
        loss = per_sample.mean()
    head_err_rms = err.pow(2).mean().sqrt()
    diag = {
        "head_err_rms": head_err_rms.detach(),
        "f_target_rms": target.pow(2).mean().sqrt().detach(),
        "f_theta_rms": x_hat.pow(2).mean().sqrt().detach(),
        "endpoint_err_rms": head_err_rms.detach(),
        "c_out_mean": torch.tensor(1.0, device=x_hat.device, dtype=x_hat.dtype),
        "sigma_mean": sigma.float().mean().detach(),
    }
    return loss, diag
