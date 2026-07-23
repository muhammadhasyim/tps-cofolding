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
from tps_cofolding.physics.bias.opes_postprocess.fes_state import meshgrid_2d

__all__ = [
    "Replica0Sample",
    "ReplicaCVSample",
    "compute_replica0_reweight_fes",
    "compute_samples_reweight_fes_2d",
    "filter_replica_samples",
    "has_noise_tempering_metadata",
    "has_score_tempering_metadata",
    "has_thermal_tempering_metadata",
    "reweight_log_weights_for_samples",
    "samples_to_arrays",
    "thermal_tempering_log_weights",
    "thermal_tempering_weights",
]


@dataclass(frozen=True)
class ReplicaCVSample:
    """One replica terminal-CV observation (any replica index)."""

    replica_idx: int
    mc_step: int
    cv: tuple[float, ...]
    explore_bias_kbt: float
    physical_energy: float | None = None
    replica_kbt: float | None = None
    log_path_weight: float | None = None
    replica_score_scale: float | None = None
    tempering_mode: str | None = None


@dataclass(frozen=True)
class Replica0Sample:
    """One replica-0 observation for paper-style reweighting."""

    mc_step: int
    cv: tuple[float, ...]
    explore_bias_kbt: float
    physical_energy: float | None = None
    replica_kbt: float | None = None
    log_path_weight: float | None = None
    replica_score_scale: float | None = None
    tempering_mode: str | None = None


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
                physical_energy=item.physical_energy,
                replica_kbt=item.replica_kbt,
                log_path_weight=item.log_path_weight,
                replica_score_scale=item.replica_score_scale,
                tempering_mode=item.tempering_mode,
            )
        elif isinstance(item, dict):
            pe = item.get("physical_energy")
            rk = item.get("replica_kbt")
            lpw = item.get("log_path_weight")
            rss = item.get("replica_score_scale")
            tm = item.get("tempering_mode")
            row = ReplicaCVSample(
                replica_idx=int(item.get("replica_idx", 0)),
                mc_step=int(item["mc_step"]),
                cv=tuple(float(v) for v in item["cv"]),
                explore_bias_kbt=float(item["explore_bias_kbt"]),
                physical_energy=float(pe) if pe is not None else None,
                replica_kbt=float(rk) if rk is not None else None,
                log_path_weight=float(lpw) if lpw is not None else None,
                replica_score_scale=float(rss) if rss is not None else None,
                tempering_mode=str(tm) if tm is not None else None,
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


def thermal_tempering_log_weights(
    explore_bias_kbt: np.ndarray | Sequence[float],
    physical_energy: np.ndarray | Sequence[float],
    replica_kbt: np.ndarray | Sequence[float],
    *,
    kbt0: float,
) -> np.ndarray:
    """Log-weights to ``π_U ∝ e^{-β_0 U}`` from thermal-ladder samples.

    Samples from ``π_i ∝ exp(-β_i (U+V))`` with ``β_i = 1/k_B T_i`` and
    ``explore_bias_kbt = V / k_B T_0`` (shared OPES at base ``kbt0``):

    ``log w = β_i V + (β_i - β_0) U``.
    """
    if float(kbt0) <= 0.0:
        raise ValueError(f"kbt0 must be positive; got {kbt0}")
    v_over_kbt0 = np.asarray(explore_bias_kbt, dtype=np.float64).ravel()
    u = np.asarray(physical_energy, dtype=np.float64).ravel()
    kbt_i = np.asarray(replica_kbt, dtype=np.float64).ravel()
    if not (v_over_kbt0.shape == u.shape == kbt_i.shape):
        raise ValueError(
            "explore_bias_kbt, physical_energy, and replica_kbt must share shape; "
            f"got {v_over_kbt0.shape}, {u.shape}, {kbt_i.shape}",
        )
    if np.any(kbt_i <= 0.0):
        raise ValueError("replica_kbt must be positive for all samples")
    v = v_over_kbt0 * float(kbt0)
    beta_i = 1.0 / kbt_i
    beta_0 = 1.0 / float(kbt0)
    return beta_i * v + (beta_i - beta_0) * u


def thermal_tempering_weights(
    explore_bias_kbt: np.ndarray | Sequence[float],
    physical_energy: np.ndarray | Sequence[float],
    replica_kbt: np.ndarray | Sequence[float],
    *,
    kbt0: float,
) -> np.ndarray:
    """Boltzmann reweight factors; see :func:`thermal_tempering_log_weights`."""
    log_w = thermal_tempering_log_weights(
        explore_bias_kbt,
        physical_energy,
        replica_kbt,
        kbt0=kbt0,
    )
    return np.exp(np.clip(log_w, -700.0, 700.0))


def has_thermal_tempering_metadata(
    samples: Sequence[ReplicaCVSample | Replica0Sample | dict[str, Any]],
) -> bool:
    """True when every sample is tagged as thermal tempering."""
    rows = filter_replica_samples(samples)
    return bool(rows) and all(row.tempering_mode == "thermal_tempering" for row in rows)


def has_score_tempering_metadata(
    samples: Sequence[ReplicaCVSample | Replica0Sample | dict[str, Any]],
) -> bool:
    """True when every sample is tagged as score tempering with path weights."""
    rows = filter_replica_samples(samples)
    if not rows:
        return False
    return all(
        row.tempering_mode == "score_tempering"
        and row.log_path_weight is not None
        and row.replica_score_scale is not None
        for row in rows
    )


def has_noise_tempering_metadata(
    samples: Sequence[ReplicaCVSample | Replica0Sample | dict[str, Any]],
) -> bool:
    """True when every sample is tagged as noise tempering with path weights."""
    rows = filter_replica_samples(samples)
    if not rows:
        return False
    return all(
        row.tempering_mode == "noise_tempering_edm"
        and row.log_path_weight is not None
        for row in rows
    )


def _resolve_tempering_mode(
    rows: Sequence[ReplicaCVSample],
) -> str | None:
    modes = {row.tempering_mode for row in rows if row.tempering_mode}
    if len(modes) > 1:
        raise ValueError(f"mixed tempering modes in samples: {sorted(modes)}")
    return next(iter(modes)) if modes else None


def reweight_log_weights_for_samples(
    samples: Sequence[ReplicaCVSample | Replica0Sample | dict[str, Any]],
    *,
    kbt0: float,
    tempering_mode: str | None = None,
) -> np.ndarray:
    """Log-weights for unbiased ``π_U ∝ e^{-β_0 U}`` at base temperature ``kbt0``."""
    rows = filter_replica_samples(samples)
    if not rows:
        return np.empty(0, dtype=np.float64)
    mode = tempering_mode or _resolve_tempering_mode(rows)
    if mode == "thermal_tempering":
        if not has_thermal_tempering_metadata(rows):
            raise ValueError("thermal_tempering samples missing required metadata")
        return thermal_tempering_log_weights(
            [float(row.explore_bias_kbt) for row in rows],
            [float(row.physical_energy) for row in rows],  # type: ignore[arg-type]
            [float(row.replica_kbt) for row in rows],  # type: ignore[arg-type]
            kbt0=float(kbt0),
        )
    if mode in {"score_tempering", "noise_tempering_edm"}:
        weights: list[float] = []
        for row in rows:
            if row.log_path_weight is None:
                if mode == "score_tempering":
                    scale = row.replica_score_scale
                    if scale is not None and abs(float(scale) - 1.0) > 1e-12:
                        raise ValueError(
                            "score_tempering sample missing log_path_weight for "
                            f"non-base replica (score_scale={scale})",
                        )
                elif mode == "noise_tempering_edm":
                    raise ValueError(
                        "noise_tempering_edm sample missing log_path_weight",
                    )
            path_w = 0.0 if row.log_path_weight is None else float(row.log_path_weight)
            weights.append(float(row.explore_bias_kbt) + path_w)
        return np.asarray(weights, dtype=np.float64)
    return np.asarray(
        [float(row.explore_bias_kbt) for row in rows],
        dtype=np.float64,
    )


def compute_samples_reweight_fes_2d(
    samples: Sequence[ReplicaCVSample | Replica0Sample | dict[str, Any]],
    *,
    kbt0: float,
    n_bins: int = 100,
    sigma: float | Sequence[float] = 0.2,
    burnin_fraction: float = 0.1,
    mintozero: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Build a 2D reweighted FES over the first two CV dimensions."""
    rows = filter_replica_samples(samples)
    n_total = len(rows)
    if n_total == 0:
        raise ValueError("no samples for 2D reweighting")
    start = min(n_total, max(0, int(math.ceil(float(burnin_fraction) * n_total))))
    rows = rows[start:]
    if not rows:
        raise ValueError(f"burn-in ({burnin_fraction:.0%}) discards all {n_total} samples")

    _, cv, _ = samples_to_arrays(rows)
    if cv.shape[1] < 2:
        raise ValueError("need φ and ψ (or two CVs) for 2D reweighting")

    log_w = reweight_log_weights_for_samples(rows, kbt0=float(kbt0))
    axis = np.linspace(-math.pi, math.pi, int(n_bins))
    flat, shape = meshgrid_2d(axis, axis)
    grid_t = torch.as_tensor(flat, dtype=torch.float64)
    sample_t = torch.as_tensor(cv[:, :2], dtype=torch.float64)
    bias_t = torch.as_tensor(log_w, dtype=torch.float64)
    sig = np.asarray(sigma, dtype=np.float64).reshape(-1)
    if sig.size == 1:
        sig_arr = np.repeat(sig, 2)
    else:
        sig_arr = sig[:2] if sig.size >= 2 else np.repeat(sig[:1], 2)
    sigma_t = torch.as_tensor(sig_arr, dtype=torch.float64)
    period_t = torch.tensor([2.0 * math.pi, 2.0 * math.pi], dtype=torch.float64)
    fes_flat = fes_reweight_grid_kbt(
        grid_t,
        sample_t,
        bias_t,
        sigma_t,
        period=period_t,
        mintozero=mintozero,
    )
    fes = fes_flat.detach().cpu().numpy().reshape(shape)
    w = np.exp(np.clip(log_w, -700.0, 700.0))
    ess = effective_sample_size_np(w)
    return axis, axis, fes, {
        "n_used": int(cv.shape[0]),
        "n_total": n_total,
        "ess": ess,
        "reweight_mode": (
            "thermal"
            if has_thermal_tempering_metadata(rows)
            else "score_tempering"
            if has_score_tempering_metadata(rows)
            else "noise_tempering_edm"
            if has_noise_tempering_metadata(rows)
            else "cv_tempering"
        ),
        "kbt0": float(kbt0),
    }


def compute_replica0_reweight_fes(
    samples: tuple[Replica0Sample, ...] | list[Replica0Sample] | Sequence[ReplicaCVSample],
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
    log_weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """Build 1D reweighted FES over ``cv_index`` (paper replica-0 analysis).

    When ``log_weights`` is provided (e.g. thermal-tempering all-replica weights),
    it replaces ``explore_bias_kbt`` as the reweighting log-factor.
    """
    _, cv, bias_kbt = samples_to_arrays(samples)
    n = cv.shape[0]
    if n == 0:
        raise ValueError("no replica-0 samples for reweighting")
    start = min(n, max(0, int(math.ceil(float(burnin_fraction) * n))))
    cv = cv[start:]
    bias_kbt = bias_kbt[start:]
    if log_weights is not None:
        lw = np.asarray(log_weights, dtype=np.float64).ravel()
        if lw.shape[0] != n:
            raise ValueError(
                f"log_weights length {lw.shape[0]} != n_samples {n}",
            )
        bias_kbt = lw[start:]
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
