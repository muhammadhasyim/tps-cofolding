"""Replica-0 reweighted FES helpers for OneOPES studies."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch

from tps_cofolding.physics.bias.opes_postprocess.fes_reweight import (
    delta_f_between_basins_1d,
    effective_sample_size_np,
    fes_reweight_block_average,
    fes_reweight_grid,
    fes_reweight_grid_kbt,
    fes_reweight_running_stride,
)

__all__ = [
    "Replica0Sample",
    "ReplicaCVSample",
    "compute_replica0_reweight_fes",
    "filter_replica_samples",
    "samples_to_arrays",
]


@dataclass(frozen=True)
class ReplicaCVSample:
    """One replica terminal-CV observation (any replica index)."""

    replica_idx: int
    mc_step: int
    cv: tuple[float, ...]
    explore_bias_kbt: float


@dataclass(frozen=True)
class Replica0Sample:
    """One replica-0 observation for paper-style reweighting."""

    mc_step: int
    cv: tuple[float, ...]
    explore_bias_kbt: float


def filter_replica_samples(
    samples: Sequence[ReplicaCVSample | Replica0Sample | dict[str, Any]],
    *,
    replica_idx: int | None = None,
) -> list[ReplicaCVSample]:
    """Return :class:`ReplicaCVSample` rows, optionally filtered by replica."""
    out: list[ReplicaCVSample] = []
    for item in samples:
        if isinstance(item, ReplicaCVSample):
            row = item
        elif isinstance(item, Replica0Sample):
            row = ReplicaCVSample(
                replica_idx=0,
                mc_step=item.mc_step,
                cv=item.cv,
                explore_bias_kbt=item.explore_bias_kbt,
            )
        elif isinstance(item, dict):
            row = ReplicaCVSample(
                replica_idx=int(item.get("replica_idx", 0)),
                mc_step=int(item["mc_step"]),
                cv=tuple(float(v) for v in item["cv"]),
                explore_bias_kbt=float(item["explore_bias_kbt"]),
            )
        else:
            continue
        if replica_idx is None or row.replica_idx == replica_idx:
            out.append(row)
    return out


def samples_to_arrays(
    samples: (
        tuple[Replica0Sample | ReplicaCVSample, ...]
        | list[Replica0Sample | ReplicaCVSample]
        | Sequence[ReplicaCVSample | Replica0Sample | dict[str, Any]]
    ),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(times, cv, bias_kbt)`` arrays from replica CV samples."""
    rows = filter_replica_samples(list(samples))
    if not rows:
        return (
            np.empty(0, dtype=np.float64),
            np.empty((0, 0), dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )
    times = np.asarray([s.mc_step for s in rows], dtype=np.float64)
    cv = np.asarray([s.cv for s in rows], dtype=np.float64)
    if cv.ndim == 1:
        cv = cv.reshape(-1, 1)
    bias = np.asarray([s.explore_bias_kbt for s in rows], dtype=np.float64)
    return times, cv, bias


def compute_replica0_reweight_fes(
    samples: tuple[Replica0Sample, ...] | list[Replica0Sample],
    *,
    cv_index: int,
    kbt: float,
    sigma: float | np.ndarray,
    grid_min: float,
    grid_max: float,
    n_bins: int = 100,
    burnin_fraction: float = 0.1,
    period: float | None = None,
    mintozero: bool = True,
    delta_f_at: float | None = None,
    n_blocks: int | None = None,
) -> dict[str, Any]:
    """Build 1D reweighted FES over ``cv_index`` (paper replica-0 analysis)."""
    _, cv, bias_kbt = samples_to_arrays(samples)
    n = cv.shape[0]
    if n == 0:
        raise ValueError("no replica-0 samples for reweighting")
    start = min(n, max(0, int(math.ceil(float(burnin_fraction) * n))))
    cv = cv[start:]
    bias_kbt = bias_kbt[start:]
    if cv.shape[0] == 0:
        raise ValueError(f"burn-in ({burnin_fraction:.0%}) discards all {n} samples")

    col = int(cv_index)
    sample_1d = cv[:, col : col + 1]
    grid = np.linspace(float(grid_min), float(grid_max), int(n_bins))
    grid_t = torch.as_tensor(grid.reshape(-1, 1), dtype=torch.float64)
    sample_t = torch.as_tensor(sample_1d, dtype=torch.float64)
    bias_t = torch.as_tensor(bias_kbt, dtype=torch.float64)
    sig = np.asarray(sigma, dtype=np.float64).reshape(-1)
    if sig.size == 1:
        sig_arr = sig
    else:
        sig_arr = sig[col : col + 1] if col < sig.size else sig[:1]
    sigma_t = torch.as_tensor(sig_arr, dtype=torch.float64)
    period_t = None
    if period is not None:
        period_t = torch.as_tensor([float(period)], dtype=torch.float64)

    fes = fes_reweight_grid(
        grid_t,
        sample_t,
        bias_t,
        sigma_t,
        float(kbt),
        period=period_t,
        mintozero=mintozero,
    )
    fes_kbt = fes_reweight_grid_kbt(
        grid_t,
        sample_t,
        bias_t,
        sigma_t,
        period=period_t,
        mintozero=mintozero,
    )
    w = np.exp(np.clip(bias_kbt, -700.0, 700.0))
    ess = effective_sample_size_np(w)

    out: dict[str, Any] = {
        "grid_cv": grid,
        "fes_kj_mol": fes.detach().cpu().numpy(),
        "fes_kbt": fes_kbt.detach().cpu().numpy(),
        "n_samples": int(cv.shape[0]),
        "n_total": n,
        "burnin_fraction": float(burnin_fraction),
        "effective_sample_size": ess,
        "cv_index": col,
    }
    if delta_f_at is not None:
        out["delta_f_kj_mol"] = delta_f_between_basins_1d(
            grid,
            out["fes_kj_mol"],
            split_at=float(delta_f_at),
            kbt=float(kbt),
        )
    if n_blocks is not None and int(n_blocks) >= 2:
        fes_blk, fes_err, blk_n, blk_ess = fes_reweight_block_average(
            grid_t,
            sample_t,
            bias_t,
            sigma_t,
            float(kbt),
            n_blocks=int(n_blocks),
            period=period_t,
            mintozero=mintozero,
        )
        out["fes_block_avg_kj_mol"] = fes_blk.detach().cpu().numpy()
        out["fes_block_err_kj_mol"] = fes_err.detach().cpu().numpy()
        out["block_n_samples"] = blk_n
        out["block_effective_sample_size"] = blk_ess
        out["n_blocks"] = int(n_blocks)
    return out
