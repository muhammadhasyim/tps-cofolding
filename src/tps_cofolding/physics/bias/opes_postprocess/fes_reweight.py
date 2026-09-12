"""FES from reweighted COLVAR samples (PLUMED ``FES_from_Reweighting.py``)."""

from __future__ import annotations


import numpy as np
import torch


def _validate_reweight_ndim(
    grid_cv: torch.Tensor | np.ndarray,
    sigma: torch.Tensor | np.ndarray,
) -> int:
    """Return CV dimensionality; raise if ``sigma`` does not match grid width."""
    if isinstance(grid_cv, torch.Tensor):
        ndim = int(grid_cv.shape[-1]) if grid_cv.ndim > 1 else 1
    else:
        grid_arr = np.asarray(grid_cv, dtype=np.float64)
        ndim = int(grid_arr.shape[-1]) if grid_arr.ndim > 1 else 1
    if isinstance(sigma, torch.Tensor):
        sig_len = int(sigma.reshape(-1).numel())
    else:
        sig_len = int(np.asarray(sigma, dtype=np.float64).reshape(-1).size)
    if sig_len != ndim:
        raise ValueError(
            f"sigma length ({sig_len}) must match grid CV dimension ({ndim})",
        )
    return ndim


def _dist_sq_batch(
    grid_cv: torch.Tensor,
    samples: torch.Tensor,
    sigma: torch.Tensor,
    *,
    period: torch.Tensor | None = None,
) -> torch.Tensor:
    """Squared distance ``(P, S)`` with bandwidth ``sigma`` (per dim or scalar)."""
    if sigma.dim() == 0 or sigma.numel() == 1:
        sig = sigma.reshape(1, 1, -1) if sigma.numel() > 1 else sigma
    else:
        sig = sigma.reshape(1, 1, -1)
    delta = (grid_cv.unsqueeze(1) - samples.unsqueeze(0))
    if period is not None:
        period = period.to(device=grid_cv.device, dtype=grid_cv.dtype).reshape(1, 1, -1)
        ad = delta.abs()
        delta = torch.minimum(ad, period - ad)
    delta = delta / sig
    return (delta * delta).sum(dim=2)


def fes_reweight_grid(
    grid_cv: torch.Tensor,
    sample_cv: torch.Tensor,
    bias_kbt: torch.Tensor,
    sigma: torch.Tensor,
    kbt: float,
    *,
    period: torch.Tensor | None = None,
    mintozero: bool = True,
) -> torch.Tensor:
    """Reweighted FES at grid points, shape ``(P,)`` in energy units.

    PLUMED: ``F = -kBT * logsumexp(bias - 0.5 * dist^2)`` over samples,
    with dimensionless ``bias = V/kBT``.
    """
    if grid_cv.dim() == 1:
        grid_cv = grid_cv.unsqueeze(0)
    if sample_cv.dim() == 1:
        sample_cv = sample_cv.unsqueeze(0)
    _validate_reweight_ndim(grid_cv, sigma)
    bias_kbt = bias_kbt.reshape(-1).to(device=grid_cv.device, dtype=grid_cv.dtype)
    dist2 = _dist_sq_batch(grid_cv, sample_cv, sigma, period=period)
    arg = bias_kbt.unsqueeze(0) - 0.5 * dist2
    fes = -float(kbt) * torch.logsumexp(arg, dim=1)
    if mintozero:
        fes = fes - fes.min()
    return fes


def fes_reweight_grid_kbt(
    grid_cv: torch.Tensor,
    sample_cv: torch.Tensor,
    bias_kbt: torch.Tensor,
    sigma: torch.Tensor,
    *,
    period: torch.Tensor | None = None,
    mintozero: bool = True,
    grid_chunk_size: int | None = None,
) -> torch.Tensor:
    """Reweighted F/kBT (``kbt=1`` in logsumexp).

    When ``grid_chunk_size`` is omitted and ``n_grid * n_samples`` is large,
    grid points are processed in chunks so peak memory stays bounded (~1 GB per
    chunk for 300k samples) instead of materializing the full ``(P, S)`` tensor.
    """
    if grid_cv.dim() == 1:
        grid_cv = grid_cv.unsqueeze(0)
    if sample_cv.dim() == 1:
        sample_cv = sample_cv.unsqueeze(0)
    _validate_reweight_ndim(grid_cv, sigma)
    bias_kbt = bias_kbt.reshape(-1).to(device=grid_cv.device, dtype=grid_cv.dtype)
    n_grid = int(grid_cv.shape[0])
    n_samples = int(sample_cv.shape[0])
    chunk = grid_chunk_size
    if chunk is None and n_grid * n_samples > 50_000_000:
        chunk = max(1, 50_000_000 // max(n_samples, 1))
    if chunk is None or chunk >= n_grid:
        dist2 = _dist_sq_batch(grid_cv, sample_cv, sigma, period=period)
        arg = bias_kbt.unsqueeze(0) - 0.5 * dist2
        fes = -torch.logsumexp(arg, dim=1)
    else:
        parts: list[torch.Tensor] = []
        for start in range(0, n_grid, chunk):
            end = min(start + chunk, n_grid)
            dist2 = _dist_sq_batch(grid_cv[start:end], sample_cv, sigma, period=period)
            arg = bias_kbt.unsqueeze(0) - 0.5 * dist2
            parts.append(-torch.logsumexp(arg, dim=1))
        fes = torch.cat(parts, dim=0)
    if mintozero:
        fes = fes - fes.min()
    return fes


def fes_reweight_grid_cpu(
    grid_cv: np.ndarray,
    sample_cv: np.ndarray,
    bias_kbt: np.ndarray,
    sigma: np.ndarray,
    kbt: float,
    *,
    period: np.ndarray | None = None,
    mintozero: bool = True,
) -> np.ndarray:
    """CPU reference for golden tests."""
    grid_cv = np.asarray(grid_cv, dtype=np.float64)
    sample_cv = np.asarray(sample_cv, dtype=np.float64)
    bias_kbt = np.asarray(bias_kbt, dtype=np.float64).reshape(-1)
    sigma = np.asarray(sigma, dtype=np.float64)
    if grid_cv.ndim == 1:
        grid_cv = grid_cv.reshape(1, -1)
    if sample_cv.ndim == 1:
        sample_cv = sample_cv.reshape(1, -1)
    _validate_reweight_ndim(grid_cv, sigma)
    P, S = grid_cv.shape[0], sample_cv.shape[0]
    fes = np.zeros(P, dtype=np.float64)
    for p in range(P):
        delta = grid_cv[p, : sample_cv.shape[1]] - sample_cv[:, : sample_cv.shape[1]]
        if period is not None:
            ad = np.abs(delta)
            delta = np.minimum(ad, period.reshape(1, -1) - ad)
        dist_x = delta[:, 0] / sigma[0]
        if sample_cv.shape[1] > 1:
            dist_y = delta[:, 1] / sigma[1]
            arg = bias_kbt - 0.5 * (dist_x * dist_x + dist_y * dist_y)
        else:
            arg = bias_kbt - 0.5 * dist_x * dist_x
        fes[p] = -kbt * np.logaddexp.reduce(arg)
    if mintozero:
        fes -= fes.min()
    return fes


def effective_sample_size(weights: torch.Tensor) -> torch.Tensor:
    """ESS = (sum w)^2 / sum(w^2), 0-dim tensor."""
    w = weights.reshape(-1).to(dtype=torch.float64)
    w_sum = w.sum()
    if w_sum <= 0.0:
        return torch.tensor(float("nan"), dtype=torch.float64)
    return (w_sum ** 2) / (w * w).sum().clamp(min=1e-300)


def effective_sample_size_np(weights: np.ndarray) -> float:
    """NumPy ESS for reweighting diagnostics."""
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    w_sum = w.sum()
    if w_sum <= 0.0:
        return float("nan")
    return float(w_sum ** 2 / max((w * w).sum(), 1e-300))


def delta_f_between_basins_1d(
    grid_cv: np.ndarray,
    fes_kj_mol: np.ndarray,
    *,
    split_at: float,
    kbt: float,
) -> float:
    """ΔF(B−A) from 1D FES using log-sum-exp over left/right basins (PLUMED parity)."""
    grid = np.asarray(grid_cv, dtype=np.float64).reshape(-1)
    fes = np.asarray(fes_kj_mol, dtype=np.float64).reshape(-1)
    if grid.shape != fes.shape:
        raise ValueError("grid_cv and fes_kj_mol must have the same shape")
    left = grid < float(split_at)
    right = grid > float(split_at)
    if not left.any() or not right.any():
        return float("nan")
    fes_a = -float(kbt) * float(np.logaddexp.reduce(-fes[left] / float(kbt)))
    fes_b = -float(kbt) * float(np.logaddexp.reduce(-fes[right] / float(kbt)))
    return float(fes_b - fes_a)


def fes_reweight_block_average(
    grid_cv: torch.Tensor,
    sample_cv: torch.Tensor,
    bias_kbt: torch.Tensor,
    sigma: torch.Tensor,
    kbt: float,
    *,
    n_blocks: int = 5,
    period: torch.Tensor | None = None,
    mintozero: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Block-averaged reweighted FES with per-grid-point uncertainty (PLUMED parity).

    Returns ``(fes_kj_mol, fes_err, sample_size, effective_sample_size)``.
    """
    if n_blocks < 2:
        raise ValueError("n_blocks must be >= 2 for block averaging")
    n = int(sample_cv.shape[0])
    stride = max(1, n // int(n_blocks))
    blocks_num = max(1, n // stride)
    if blocks_num < 2:
        raise ValueError(f"too few samples ({n}) for {n_blocks} blocks")

    block_logweight = torch.zeros(
        blocks_num, dtype=torch.float64, device=sample_cv.device,
    )
    block_fes: list[torch.Tensor] = []
    start = n % stride
    it = 0
    for end in range(start + stride, n + 1, stride):
        s = start if it == 0 else (start + it * stride)
        chunk_bias = bias_kbt[s:end]
        chunk_cv = sample_cv[s:end]
        fes_blk = fes_reweight_grid(
            grid_cv,
            chunk_cv,
            chunk_bias,
            sigma,
            float(kbt),
            period=period,
            mintozero=False,
        )
        bias_norm_shift = float(torch.logsumexp(chunk_bias, dim=0).item())
        block_logweight[it] = bias_norm_shift
        block_fes.append(fes_blk + float(kbt) * bias_norm_shift)
        it += 1

    block_stack = torch.stack(block_fes, dim=0)
    safe_block_weight = torch.exp(block_logweight - block_logweight.max())
    w_sum = safe_block_weight.sum().clamp(min=1e-300)
    blocks_neff = float((safe_block_weight.sum() ** 2) / (safe_block_weight * safe_block_weight).sum().clamp(min=1e-300))
    weighted_prob = (
        safe_block_weight.reshape(-1, 1) * torch.exp(-block_stack / float(kbt))
    ).sum(dim=0) / w_sum
    fes = -float(kbt) * torch.log(weighted_prob.clamp(min=1e-300))
    fes_err = float(kbt) * torch.sqrt(
        (1.0 / max(blocks_neff - 1.0, 1.0))
        * (
            (safe_block_weight.reshape(-1, 1) * torch.expm1(-(block_stack - fes.unsqueeze(0)) / float(kbt)) ** 2).sum(dim=0)
            / w_sum
        ),
    )
    if mintozero:
        shift = fes.min()
        fes = fes - shift
    weights = torch.exp(bias_kbt[start:] - bias_kbt[start:].max())
    ess = effective_sample_size(weights)
    return fes, fes_err, int(n - start), float(ess.item())


def fes_reweight_running_stride(
    grid_cv: torch.Tensor,
    sample_cv: torch.Tensor,
    bias_kbt: torch.Tensor,
    sigma: torch.Tensor,
    kbt: float,
    *,
    stride: int,
    period: torch.Tensor | None = None,
    mintozero: bool = True,
) -> list[tuple[int, torch.Tensor, int, float]]:
    """Running reweighted FES estimates every ``stride`` samples after burn-in alignment."""
    n = int(sample_cv.shape[0])
    stride = max(1, int(stride))
    if stride >= n:
        stride = n
    start = n % stride
    if start > 1:
        start = start  # PLUMED discards initial samples to fit stride
    results: list[tuple[int, torch.Tensor, int, float]] = []
    it = 1
    for end in range(start + stride, n + 1, stride):
        s = start if it == 1 else (start + (it - 1) * stride)
        chunk_bias = bias_kbt[s:end]
        chunk_cv = sample_cv[s:end]
        fes = fes_reweight_grid(
            grid_cv,
            chunk_cv,
            chunk_bias,
            sigma,
            float(kbt),
            period=period,
            mintozero=mintozero,
        )
        weights = torch.exp(chunk_bias - chunk_bias.max())
        ess = effective_sample_size(weights)
        results.append((end, fes, int(end - s), float(ess.item())))
        it += 1
    return results
