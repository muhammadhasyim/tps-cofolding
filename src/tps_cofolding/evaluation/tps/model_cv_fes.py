"""Model-law FES diagnostics on named OneOPES dump CVs.

Reweights collected samples to ``P_model`` (score/noise tempering or plain
explore bias) and estimates 1-D / 2-D free-energy profiles along any CV
columns stored on the samples — including Nature Protocol–style physical
descriptors (ligand–pocket distance, orientation, contacts) that are not the
OPES bias axes.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import yaml

from tps_cofolding.evaluation.tps.oneopes_cv_dump import (
    parse_dump_cvs,
    stored_replica0_cv_names,
)
from tps_cofolding.evaluation.tps.oneopes_fes import (
    ReplicaCVSample,
    filter_replica_samples,
    reweight_log_weights_for_samples,
    samples_to_arrays,
)
from tps_cofolding.physics.bias.factory import (
    composite_cv_names_for_bias,
    resolve_bias_config_from_campaign,
)
from tps_cofolding.physics.bias.opes_postprocess.fes_reweight import (
    effective_sample_size_np,
    fes_reweight_grid,
    fes_reweight_grid_kbt,
)
from tps_cofolding.physics.bias.opes_postprocess.fes_state import meshgrid_2d

__all__ = [
    "compute_model_fes_1d",
    "compute_model_fes_2d",
    "load_campaign_dict",
    "resolve_cv_column",
    "resolve_effective_grid_and_sigma",
    "stored_cv_names_from_campaign",
]

_DEFAULT_WIDTH_RATIO = 3.0
_DEFAULT_DENSITY_FLOOR_KBT = 20.0


def resolve_effective_grid_and_sigma(
    sample_cv: np.ndarray,
    *,
    grid_min: Sequence[float],
    grid_max: Sequence[float],
    n_bins: Sequence[int] | int,
    sigma: Sequence[float] | float,
    width_ratio_threshold: float = _DEFAULT_WIDTH_RATIO,
) -> dict[str, Any]:
    """Choose effective grid/sigma, recording configured vs used values.

    When the configured box is more than ``width_ratio_threshold`` times wider
    than the observed sample range along a dimension, fall back to
    ``observed +/- 2*sigma``. When a configured sigma is smaller than one
    quarter of the (effective) bin width, fall back to Silverman's rule
    ``1.06 * std * n^(-1/(d+4))`` with ``d`` the CV dimensionality.
    """
    arr = np.asarray(sample_cv, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.shape[0] == 0:
        raise ValueError("no samples for grid/sigma resolution")
    ndim = int(arr.shape[1])
    if isinstance(n_bins, int):
        bins = [int(n_bins)] * ndim
    else:
        bins = [int(n_bins[min(i, len(n_bins) - 1)]) for i in range(ndim)]
    if isinstance(sigma, (list, tuple)):
        cfg_sigma = [float(sigma[min(i, len(sigma) - 1)]) for i in range(ndim)]
    else:
        cfg_sigma = [float(sigma)] * ndim
    cfg_min = [float(grid_min[min(i, len(grid_min) - 1)]) for i in range(ndim)]
    cfg_max = [float(grid_max[min(i, len(grid_max) - 1)]) for i in range(ndim)]

    obs_min = arr.min(axis=0)
    obs_max = arr.max(axis=0)
    obs_span = np.maximum(obs_max - obs_min, 1e-12)
    cfg_span = np.asarray(
        [max(cfg_max[i] - cfg_min[i], 1e-12) for i in range(ndim)],
        dtype=np.float64,
    )
    grid_was_auto = bool(np.any(cfg_span > float(width_ratio_threshold) * obs_span))

    # Provisional sigma for padding when the grid shrinks.
    n = float(arr.shape[0])
    silverman = [
        float(1.06 * max(float(arr[:, i].std(ddof=0)), 1e-12) * (n ** (-1.0 / (ndim + 4))))
        for i in range(ndim)
    ]
    eff_min = list(cfg_min)
    eff_max = list(cfg_max)
    if grid_was_auto:
        for i in range(ndim):
            pad = 2.0 * max(cfg_sigma[i], silverman[i])
            eff_min[i] = float(obs_min[i] - pad)
            eff_max[i] = float(obs_max[i] + pad)

    eff_sigma = list(cfg_sigma)
    sigma_was_auto = False
    for i in range(ndim):
        bin_w = (eff_max[i] - eff_min[i]) / max(bins[i], 1)
        cfg_bin_w = cfg_span[i] / max(bins[i], 1)
        # Too small vs either the effective or configured bin width, or vs
        # Silverman (SE-scale bandwidths are a common misconfiguration).
        if (
            cfg_sigma[i] < 0.25 * bin_w
            or cfg_sigma[i] < 0.25 * cfg_bin_w
            or cfg_sigma[i] < 0.5 * silverman[i]
        ):
            eff_sigma[i] = silverman[i]
            sigma_was_auto = True
        # Keep a sane floor relative to observed span.
        eff_sigma[i] = max(eff_sigma[i], 1e-6)

    return {
        "grid_min": eff_min,
        "grid_max": eff_max,
        "sigma": eff_sigma,
        "n_bins": bins,
        "configured_grid_min": cfg_min,
        "configured_grid_max": cfg_max,
        "configured_sigma": cfg_sigma,
        "grid_was_auto_scaled": grid_was_auto,
        "sigma_was_auto_scaled": sigma_was_auto,
        "observed_cv_min": [float(x) for x in obs_min],
        "observed_cv_max": [float(x) for x in obs_max],
    }


def _mask_fes_by_density_floor(
    fes_kbt: np.ndarray,
    *,
    density_floor_kbt: float,
) -> np.ndarray:
    """Set FES cells more than ``density_floor_kbt`` above the minimum to NaN.

    Assumes ``fes_kbt`` was min-to-zero normalized (F=0 at the densest cell).
    """
    masked = np.asarray(fes_kbt, dtype=np.float64).copy()
    if not np.isfinite(masked).any():
        return masked
    floor = float(density_floor_kbt)
    masked[masked > floor] = np.nan
    return masked


def load_campaign_dict(path: str | Any) -> dict[str, Any]:
    """Load a study campaign YAML into a plain dict."""
    from pathlib import Path

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"campaign YAML must be a mapping: {path}")
    return raw


def stored_cv_names_from_campaign(campaign: Mapping[str, Any]) -> list[str]:
    """CV column order matching OneOPES sample vectors for ``campaign``."""
    bias_cfg = resolve_bias_config_from_campaign(dict(campaign))
    study = campaign.get("study") or {}
    fes = study.get("fes") if isinstance(study, Mapping) else {}
    dump = parse_dump_cvs(fes if isinstance(fes, dict) else {})
    explore_aux = (campaign.get("bias") or {}).get("aux_cvs") or ()
    aux_cvs = tuple(str(c) for c in explore_aux)
    return stored_replica0_cv_names(
        composite_cv_names_for_bias(bias_cfg),
        aux_cvs,
        dump_cvs=dump,
    )


def resolve_cv_column(
    cv_name: str,
    stored_cv_names: Sequence[str],
    *,
    sample_cv_len: int,
) -> int:
    """Map a CV name to a column index; fail if missing or out of range."""
    names = [str(n) for n in stored_cv_names]
    if cv_name not in names:
        raise KeyError(
            f"CV {cv_name!r} not in stored sample columns {names}",
        )
    idx = int(names.index(cv_name))
    if idx < 0 or idx >= int(sample_cv_len):
        raise IndexError(
            f"CV {cv_name!r} -> column {idx} but samples only have "
            f"{sample_cv_len} column(s) {names}",
        )
    return idx


def _burnin_slice(
    rows: list[ReplicaCVSample],
    *,
    burnin_fraction: float,
) -> tuple[list[ReplicaCVSample], int]:
    n_total = len(rows)
    if n_total == 0:
        raise ValueError("no samples for model FES")
    start = min(n_total, max(0, int(math.ceil(float(burnin_fraction) * n_total))))
    kept = rows[start:]
    if not kept:
        raise ValueError(f"burn-in ({burnin_fraction:.0%}) discards all {n_total} samples")
    return kept, n_total


def compute_model_fes_1d(
    samples: Sequence[ReplicaCVSample | dict[str, Any]],
    *,
    cv_name: str,
    stored_cv_names: Sequence[str],
    kbt: float,
    grid_min: float,
    grid_max: float,
    n_bins: int = 100,
    sigma: float = 0.05,
    burnin_fraction: float = 0.1,
    period: float | None = None,
    mintozero: bool = True,
    tempering_mode: str | None = "score_tempering",
    auto_scale_grid: bool = True,
    density_floor_kbt: float = _DEFAULT_DENSITY_FLOOR_KBT,
    normalize_per_replica: bool = True,
) -> dict[str, Any]:
    """1-D model-law FES along ``cv_name`` (diagnostic, not Boltzmann)."""
    rows_all = filter_replica_samples(samples)
    rows, n_total = _burnin_slice(rows_all, burnin_fraction=burnin_fraction)
    _, cv, _ = samples_to_arrays(rows)
    col = resolve_cv_column(cv_name, stored_cv_names, sample_cv_len=int(cv.shape[1]))
    log_w = reweight_log_weights_for_samples(
        rows,
        kbt0=float(kbt),
        tempering_mode=tempering_mode,
        normalize_per_replica=bool(normalize_per_replica),
    )
    sample_1d = cv[:, col : col + 1]
    resolved = (
        resolve_effective_grid_and_sigma(
            sample_1d,
            grid_min=[float(grid_min)],
            grid_max=[float(grid_max)],
            n_bins=[int(n_bins)],
            sigma=[float(sigma)],
        )
        if auto_scale_grid
        else {
            "grid_min": [float(grid_min)],
            "grid_max": [float(grid_max)],
            "sigma": [float(sigma)],
            "n_bins": [int(n_bins)],
            "configured_grid_min": [float(grid_min)],
            "configured_grid_max": [float(grid_max)],
            "configured_sigma": [float(sigma)],
            "grid_was_auto_scaled": False,
            "sigma_was_auto_scaled": False,
        }
    )
    g_min = float(resolved["grid_min"][0])
    g_max = float(resolved["grid_max"][0])
    n_eff = int(resolved["n_bins"][0])
    sig = float(resolved["sigma"][0])
    grid = np.linspace(g_min, g_max, n_eff)
    grid_t = torch.as_tensor(grid.reshape(-1, 1), dtype=torch.float64)
    sample_t = torch.as_tensor(sample_1d, dtype=torch.float64)
    bias_t = torch.as_tensor(log_w, dtype=torch.float64)
    sigma_t = torch.as_tensor([sig], dtype=torch.float64)
    period_t = None
    if period is not None:
        period_t = torch.as_tensor([float(period)], dtype=torch.float64)
    fes = fes_reweight_grid(
        grid_t,
        sample_t,
        bias_t,
        sigma_t,
        period=period_t,
        mintozero=mintozero,
        kbt=float(kbt),
    )
    fes_kbt = (fes / float(kbt)).detach().cpu().numpy().reshape(-1)
    if density_floor_kbt is not None and mintozero:
        fes_kbt = _mask_fes_by_density_floor(
            fes_kbt,
            density_floor_kbt=float(density_floor_kbt),
        )
    w = np.exp(np.clip(log_w - float(np.max(log_w)), -700.0, 0.0))
    return {
        "diagnostic_only": True,
        "model_law": "P_model via tempering reweight (V_explore/kBT + path weight)",
        "cv_name": str(cv_name),
        "cv_index": int(col),
        "grid": grid.astype(np.float64),
        "fes_kbt": fes_kbt.astype(np.float64),
        "fes_kj_mol": (fes_kbt * float(kbt)).astype(np.float64),
        "n_samples": int(cv.shape[0]),
        "n_total": int(n_total),
        "burnin_fraction": float(burnin_fraction),
        "effective_sample_size": float(effective_sample_size_np(w)),
        "kbt": float(kbt),
        "sigma": sig,
        "effective_sigma": sig,
        "configured_sigma": float(resolved["configured_sigma"][0]),
        "configured_grid_min": float(resolved["configured_grid_min"][0]),
        "configured_grid_max": float(resolved["configured_grid_max"][0]),
        "grid_was_auto_scaled": bool(resolved["grid_was_auto_scaled"]),
        "sigma_was_auto_scaled": bool(resolved["sigma_was_auto_scaled"]),
        "density_floor_kbt": float(density_floor_kbt) if density_floor_kbt is not None else None,
        "period": None if period is None else float(period),
        "tempering_mode": tempering_mode,
        "normalize_per_replica": bool(normalize_per_replica),
    }


def compute_model_fes_2d(
    samples: Sequence[ReplicaCVSample | dict[str, Any]],
    *,
    cv_x: str,
    cv_y: str,
    stored_cv_names: Sequence[str],
    kbt: float,
    grid_min: Sequence[float],
    grid_max: Sequence[float],
    n_bins: Sequence[int] | int = (72, 72),
    sigma: Sequence[float] | float = (0.05, 0.2),
    period: Sequence[float | None] | None = None,
    burnin_fraction: float = 0.1,
    mintozero: bool = True,
    tempering_mode: str | None = "score_tempering",
    auto_scale_grid: bool = True,
    density_floor_kbt: float = _DEFAULT_DENSITY_FLOOR_KBT,
    normalize_per_replica: bool = True,
) -> dict[str, Any]:
    """2-D model-law FES on ``(cv_x, cv_y)`` (e.g. distance × orientation)."""
    rows_all = filter_replica_samples(samples)
    rows, n_total = _burnin_slice(rows_all, burnin_fraction=burnin_fraction)
    _, cv, _ = samples_to_arrays(rows)
    ix = resolve_cv_column(cv_x, stored_cv_names, sample_cv_len=int(cv.shape[1]))
    iy = resolve_cv_column(cv_y, stored_cv_names, sample_cv_len=int(cv.shape[1]))
    log_w = reweight_log_weights_for_samples(
        rows,
        kbt0=float(kbt),
        tempering_mode=tempering_mode,
        normalize_per_replica=bool(normalize_per_replica),
    )
    sample_2d = cv[:, [ix, iy]]
    resolved = (
        resolve_effective_grid_and_sigma(
            sample_2d,
            grid_min=grid_min,
            grid_max=grid_max,
            n_bins=n_bins,
            sigma=sigma,
        )
        if auto_scale_grid
        else {
            "grid_min": [float(grid_min[0]), float(grid_min[1])],
            "grid_max": [float(grid_max[0]), float(grid_max[1])],
            "sigma": (
                [float(sigma[0]), float(sigma[1])]
                if isinstance(sigma, (list, tuple))
                else [float(sigma), float(sigma)]
            ),
            "n_bins": (
                [int(n_bins), int(n_bins)]
                if isinstance(n_bins, int)
                else [int(n_bins[0]), int(n_bins[1])]
            ),
            "configured_grid_min": [float(grid_min[0]), float(grid_min[1])],
            "configured_grid_max": [float(grid_max[0]), float(grid_max[1])],
            "configured_sigma": (
                [float(sigma[0]), float(sigma[1])]
                if isinstance(sigma, (list, tuple))
                else [float(sigma), float(sigma)]
            ),
            "grid_was_auto_scaled": False,
            "sigma_was_auto_scaled": False,
        }
    )
    n0, n1 = int(resolved["n_bins"][0]), int(resolved["n_bins"][1])
    g0 = np.linspace(float(resolved["grid_min"][0]), float(resolved["grid_max"][0]), n0)
    g1 = np.linspace(float(resolved["grid_min"][1]), float(resolved["grid_max"][1]), n1)
    flat, shape = meshgrid_2d(g0, g1)
    grid_t = torch.as_tensor(flat, dtype=torch.float64)
    sample_t = torch.as_tensor(sample_2d, dtype=torch.float64)
    bias_t = torch.as_tensor(log_w, dtype=torch.float64)
    sig_arr = np.asarray(
        [float(resolved["sigma"][0]), float(resolved["sigma"][1])],
        dtype=np.float64,
    )
    sigma_t = torch.as_tensor(sig_arr, dtype=torch.float64)

    period_t = None
    period_out: list[float | None] | None = None
    if period is not None:
        period_out = [period[0], period[1]]
        if period[0] is not None or period[1] is not None:
            # Non-periodic axes use a huge sentinel so min(|d|, P-|d|) = |d|.
            _huge = 1.0e9
            p0 = float(period[0]) if period[0] is not None else _huge
            p1 = float(period[1]) if period[1] is not None else _huge
            period_t = torch.as_tensor([p0, p1], dtype=torch.float64)

    fes_flat = fes_reweight_grid_kbt(
        grid_t,
        sample_t,
        bias_t,
        sigma_t,
        period=period_t,
        mintozero=mintozero,
    )
    fes_2d = fes_flat.detach().cpu().numpy().reshape(shape)
    if density_floor_kbt is not None and mintozero:
        fes_2d = _mask_fes_by_density_floor(
            fes_2d,
            density_floor_kbt=float(density_floor_kbt),
        )
    w = np.exp(np.clip(log_w - float(np.max(log_w)), -700.0, 0.0))
    return {
        "diagnostic_only": True,
        "model_law": "P_model via tempering reweight (V_explore/kBT + path weight)",
        "cv_x": str(cv_x),
        "cv_y": str(cv_y),
        "cv_index_x": int(ix),
        "cv_index_y": int(iy),
        "grid_x": g0.astype(np.float64),
        "grid_y": g1.astype(np.float64),
        "fes_kbt": fes_2d.astype(np.float64),
        "n_samples": int(cv.shape[0]),
        "n_total": int(n_total),
        "burnin_fraction": float(burnin_fraction),
        "effective_sample_size": float(effective_sample_size_np(w)),
        "kbt": float(kbt),
        "sigma": sig_arr.tolist(),
        "configured_sigma": list(resolved["configured_sigma"]),
        "configured_grid_min": list(resolved["configured_grid_min"]),
        "configured_grid_max": list(resolved["configured_grid_max"]),
        "grid_was_auto_scaled": bool(resolved["grid_was_auto_scaled"]),
        "sigma_was_auto_scaled": bool(resolved["sigma_was_auto_scaled"]),
        "density_floor_kbt": float(density_floor_kbt) if density_floor_kbt is not None else None,
        "period": period_out,
        "tempering_mode": tempering_mode,
        "normalize_per_replica": bool(normalize_per_replica),
    }
