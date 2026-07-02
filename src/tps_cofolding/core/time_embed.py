"""Sinusoidal time embeddings for energy gates and adapters."""

from __future__ import annotations

import math

import torch


def _sinusoidal_time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Standard transformer-style sinusoidal embedding for scalar times ``t``."""
    if dim <= 0:
        raise ValueError(f"timestep_dim must be positive, got {dim}")
    t_flat = t.reshape(-1).to(dtype=torch.float32)
    half = dim // 2
    if half == 0:
        return t_flat.unsqueeze(-1)
    device = t_flat.device
    freqs = torch.exp(
        torch.arange(half, device=device, dtype=torch.float32)
        * (-math.log(10_000.0) / max(half - 1, 1))
    )
    args = t_flat.unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros(emb.shape[0], 1, device=device)], dim=-1)
    return emb.to(dtype=t.dtype if t.is_floating_point() else torch.float32)
