# SPDX-License-Identifier: MIT
# An independent PyTorch implementation of OPES (Invernizzi & Parrinello, J. Phys. Chem. Lett. 11, 2731 (2020);
# Invernizzi, Piaggi & Parrinello, Phys. Rev. X 10, 041034 (2020); Invernizzi & Parrinello, J. Chem. Theory Comput.
# 18, 3988 (2022)), written to give the numbers of OPES_METAD in PLUMED 2 (src/opes/OPESmetad.cpp, by Michele
# Invernizzi) and to read and write its state files. PLUMED is credited in THIRD_PARTY.md.
"""Per-walker exponentially-decaying Welford variance and Silverman bandwidth shrinkage.

Paper: Eq. (12) [eq:main-opes-kde]; SI Alg. S3 [alg:opes-deposit].
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

__all__ = [
    "adaptive_welford_step",
    "apply_sigma_bounds",
    "coerce_walker_matrix",
    "compute_deposition_sigma",
    "legacy_welford_step",
    "resize_bool_list",
    "resize_int_list",
    "silverman_rescale",
]


def resize_int_list(values: Sequence[int], n: int, fill: int) -> list[int]:
    """Copy ``values`` into a length-``n`` int list, padding or truncating."""
    out = [int(v) for v in values[:n]]
    if len(out) < n:
        out.extend([int(fill)] * (n - len(out)))
    return out


def resize_bool_list(values: Sequence[bool], n: int, fill: bool) -> list[bool]:
    """Copy ``values`` into a length-``n`` bool list, padding or truncating."""
    out = [bool(v) for v in values[:n]]
    if len(out) < n:
        out.extend([bool(fill)] * (n - len(out)))
    return out


def coerce_walker_matrix(
    val: Any,
    *,
    n_walkers: int,
    ndim: int,
    device: torch.device | str,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Load a 1-D (walker 0) or 2-D ``[W, D]`` Welford matrix from a saved state."""
    out = torch.zeros(max(1, int(n_walkers)), int(ndim), device=device, dtype=dtype)
    if val is None:
        return out
    tensor = torch.as_tensor(val, dtype=dtype)
    if tensor.numel() == 0:
        return out
    if tensor.ndim == 0:
        out[0] = tensor
        return out
    if tensor.ndim == 1:
        width = min(int(ndim), int(tensor.numel()))
        out[0, :width] = tensor[:width]
        return out
    n_copy = min(int(out.shape[0]), int(tensor.shape[0]))
    width = min(int(ndim), int(tensor.shape[1]))
    out[:n_copy, :width] = tensor[:n_copy, :width]
    return out


def apply_sigma_bounds(
    sigma: torch.Tensor,
    *,
    sigma_min: torch.Tensor,
    sigma_max: torch.Tensor,
) -> torch.Tensor:
    """Clamp kernel bandwidth ``sigma`` (``[D]``) to ``[sigma_min, sigma_max]`` (``0`` = no cap)."""
    out = torch.clamp(sigma, min=1e-6)
    if bool((sigma_min > 0).any().item()):
        out = torch.maximum(out, sigma_min)
    if bool((sigma_max > 0).any().item()):
        out = torch.minimum(out, sigma_max)
    return out


def silverman_rescale(
    sigma: torch.Tensor,
    *,
    ndim: int,
    explore: bool,
    counter: int,
    sum_weights: torch.Tensor,
    sum_weights2: torch.Tensor,
    sigma_min: torch.Tensor,
    sigma_max: torch.Tensor,
) -> torch.Tensor:
    """Silverman effective-sample-size bandwidth shrinkage ``[N_eff (d + 2) / 4]^{-1/(d + 4)}``.

    Paper: SI Alg. S3 [alg:opes-deposit] (PLUMED ``OPESmetad.cpp:1081-1092``).
    """
    if explore:
        size = torch.tensor(
            float(counter) if counter > 0 else 1.0,
            device=sigma.device,
            dtype=sigma.dtype,
        )
    else:
        size = ((1.0 + sum_weights) ** 2) / (1.0 + sum_weights2).clamp(min=1e-300)
    d = torch.as_tensor(float(ndim), device=sigma.device, dtype=sigma.dtype)
    s_rescale = (size.clamp(min=1e-300) * (d + 2.0) / 4.0).pow(-1.0 / (4.0 + d))
    return apply_sigma_bounds(sigma * s_rescale, sigma_min=sigma_min, sigma_max=sigma_max)


def legacy_welford_step(
    cv: torch.Tensor,
    *,
    welford_n: int,
    welford_mean: torch.Tensor,
    welford_m2: torch.Tensor,
) -> int:
    """Update cumulative Welford accumulators in place and return ``welford_n + 1``."""
    next_n = welford_n + 1
    delta = cv - welford_mean
    welford_mean.add_(delta / next_n)
    delta2 = cv - welford_mean
    welford_m2.add_(delta * delta2)
    return next_n


def adaptive_welford_step(
    cv: torch.Tensor,
    *,
    walker_idx: int,
    ndim: int,
    av_cv: torch.Tensor,
    av_M2: torch.Tensor,
    adaptive_counter: list[int],
    skip_welford: list[bool],
    adaptive_sigma_stride: int,
    cv_period: torch.Tensor | None,
) -> None:
    """Update per-walker exponentially-decaying Welford variance in place.

    After an accepted replica-exchange path swap, ``skip_welford[walker_idx]``
    recenters ``av_cv[walker_idx]`` on the incoming CV without adding the swap
    jump into ``av_M2[walker_idx]``.
    """
    w = int(walker_idx)
    if skip_welford[w]:
        av_cv[w] = cv
        skip_welford[w] = False
        return
    adaptive_counter[w] += 1
    tau = min(adaptive_counter[w], adaptive_sigma_stride)
    tau_t = torch.tensor(float(tau), device=av_cv.device, dtype=av_cv.dtype)
    for i in range(ndim):
        diff_i = cv[i] - av_cv[w, i]
        if cv_period is not None:
            period_i = cv_period[i]
            diff_i = diff_i - period_i * torch.round(diff_i / period_i)
        av_cv[w, i] = av_cv[w, i] + diff_i / tau_t
        diff2_i = cv[i] - av_cv[w, i]
        if cv_period is not None:
            period_i = cv_period[i]
            diff2_i = diff2_i - period_i * torch.round(diff2_i / period_i)
        av_M2[w, i] = av_M2[w, i] + diff_i * diff2_i


def compute_deposition_sigma(
    *,
    fixed_sigma: torch.Tensor | None,
    fixed_sigma_no_shrink: bool,
    adaptive_sigma: bool,
    explore: bool,
    biasfactor: float,
    ndim: int,
    counter: int,
    sum_weights: torch.Tensor,
    sum_weights2: torch.Tensor,
    sigma_0: torch.Tensor,
    sigma_min: torch.Tensor,
    sigma_max: torch.Tensor,
    walker_idx: int,
    av_M2: torch.Tensor,
    adaptive_counter: list[int],
    av_m2_biasfactor_applied: list[bool],
    sigma_0_from_adaptive: bool,
    welford_n: int,
    welford_m2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Compute per-dimension deposition bandwidth ``sigma`` (``[D]``).

    Paper: SI Alg. S3 [alg:opes-deposit] (PLUMED ``OPESmetad.cpp:1044-1092``).

    Returns
    -------
    tuple
        ``(deposition_sigma, updated_sigma_0, updated_sigma_0_from_adaptive)``.
    """
    if fixed_sigma is not None:
        sigma = apply_sigma_bounds(sigma_0.clone(), sigma_min=sigma_min, sigma_max=sigma_max)
        if fixed_sigma_no_shrink:
            return sigma, sigma_0, sigma_0_from_adaptive
        rescaled = silverman_rescale(
            sigma,
            ndim=ndim,
            explore=explore,
            counter=counter,
            sum_weights=sum_weights,
            sum_weights2=sum_weights2,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
        )
        return rescaled, sigma_0, sigma_0_from_adaptive

    if adaptive_sigma:
        w = int(walker_idx)
        device = sigma_0.device
        dtype = sigma_0.dtype
        factor = 1.0 if explore else float(biasfactor)
        factor_t = torch.tensor(factor, device=device, dtype=dtype)
        bf_t = torch.tensor(float(biasfactor), device=device, dtype=dtype)
        denom = torch.tensor(
            float(max(adaptive_counter[w], 1)),
            device=device,
            dtype=dtype,
        )
        if counter > 1 and not av_m2_biasfactor_applied[w]:
            av_M2[w] = av_M2[w] * bf_t
            av_m2_biasfactor_applied[w] = True
            if not sigma_0_from_adaptive:
                variance0 = (av_M2[w] / denom / factor_t).clamp(min=1e-12)
                sigma_0 = apply_sigma_bounds(
                    torch.sqrt(variance0),
                    sigma_min=sigma_min,
                    sigma_max=sigma_max,
                )
                sigma_0_from_adaptive = True
        variance = (av_M2[w] / denom / factor_t).clamp(min=1e-12)
        sigma = apply_sigma_bounds(
            torch.sqrt(variance),
            sigma_min=sigma_min,
            sigma_max=sigma_max,
        )
        if fixed_sigma_no_shrink:
            return sigma, sigma_0, sigma_0_from_adaptive
        rescaled = silverman_rescale(
            sigma,
            ndim=ndim,
            explore=explore,
            counter=counter,
            sum_weights=sum_weights,
            sum_weights2=sum_weights2,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
        )
        return rescaled, sigma_0, sigma_0_from_adaptive

    if welford_n < 2:
        if fixed_sigma_no_shrink:
            return (
                apply_sigma_bounds(sigma_0.clone(), sigma_min=sigma_min, sigma_max=sigma_max),
                sigma_0,
                sigma_0_from_adaptive,
            )
        return (
            silverman_rescale(
                sigma_0.clone(),
                ndim=ndim,
                explore=explore,
                counter=counter,
                sum_weights=sum_weights,
                sum_weights2=sum_weights2,
                sigma_min=sigma_min,
                sigma_max=sigma_max,
            ),
            sigma_0,
            sigma_0_from_adaptive,
        )

    variance = (welford_m2 / welford_n).clamp(min=1e-12)
    sigma = torch.sqrt(variance)
    if fixed_sigma_no_shrink:
        return (
            apply_sigma_bounds(sigma, sigma_min=sigma_min, sigma_max=sigma_max),
            sigma_0,
            sigma_0_from_adaptive,
        )
    return (
        silverman_rescale(
            sigma,
            ndim=ndim,
            explore=explore,
            counter=counter,
            sum_weights=sum_weights,
            sum_weights2=sum_weights2,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
        ),
        sigma_0,
        sigma_0_from_adaptive,
    )
