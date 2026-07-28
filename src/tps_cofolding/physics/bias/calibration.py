"""Literature-grounded OPES parameter derivation from unbiased i.i.d. CV samples.

OneOPES / PLUMED recipe (see plan notes):
- YAML ``sigma`` = raw unbiased basin std at score_scale=1.0
- ``TorchOPESBias`` applies internal ``sqrt(biasfactor)`` in explore mode
- ``dump_grid_*`` from tempered (broad) sample percentiles
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

__all__ = [
    "apply_calibration_to_campaign",
    "build_iid_cv_summary",
    "check_broken_rmsd_to_state_references",
    "derive_opes_calibration",
    "dump_sigma_from_grid",
    "grid_from_percentiles",
    "hottest_score_scale_from_campaign",
    "recommended_opes_production_params",
    "sigma_from_std",
]

_PERCENTILE_LEVELS = (1, 5, 50, 95, 99)


def recommended_opes_production_params() -> dict[str, Any]:
    """YAML ``bias.params`` toggles for fixed-sigma explore production runs.

    Enables PLUMED-shaped kernel neighbor list on the single-point ``evaluate``
    path (performance; default reach matches full-sum within parity tolerance).
    """
    return {
        "nlist": True,
        "nlist_parameters": [3.0, 0.5],
    }


def build_iid_cv_summary(
    arr: np.ndarray,
    *,
    cv_names: Sequence[str],
    yaml: str,
    elapsed_s: float,
    seed: int,
    device: str,
    n_target: int | None,
    score_scale: float = 1.0,
    note: str | None = None,
) -> dict[str, Any]:
    """Build ``iid_cv_summary.json`` payload with per-CV percentiles."""
    data = np.asarray(arr, dtype=np.float64)
    if data.ndim != 2:
        raise ValueError(f"arr must be 2-D; got shape {data.shape}")
    n_cv = int(data.shape[1])
    if len(cv_names) != n_cv:
        raise ValueError(
            f"cv_names length {len(cv_names)} != array width {n_cv}",
        )

    percentiles: dict[str, list[float]] = {}
    for level in _PERCENTILE_LEVELS:
        percentiles[f"p{level}"] = np.percentile(
            data, level, axis=0,
        ).tolist()

    default_note = (
        "Unbiased Boltz i.i.d. on study CVs (no TPS/OPES). "
        "Compare to OneOPES model-law FES on the same axes."
    )
    return {
        "n_samples": int(data.shape[0]),
        "cv_names": list(cv_names),
        "cv_min": data.min(axis=0).tolist(),
        "cv_max": data.max(axis=0).tolist(),
        "cv_std": data.std(axis=0).tolist(),
        "cv_mean": data.mean(axis=0).tolist(),
        "cv_percentiles": percentiles,
        "yaml": str(yaml),
        "elapsed_s": float(elapsed_s),
        "seed": int(seed),
        "device": str(device),
        "n_target": n_target,
        "score_scale": float(score_scale),
        "note": note or default_note,
    }


def sigma_from_std(
    cv_std: Sequence[float],
    *,
    sigma_min_frac: float = 0.3,
    min_sigma: float = 1e-4,
    min_sigma_min: float = 1e-5,
) -> tuple[list[float], list[float]]:
    """Map raw T=1 basin std to YAML ``sigma`` and ``sigma_min``.

    Returns unbiased basin std values for YAML input. Do **not** multiply by
    ``sqrt(biasfactor)``; :class:`TorchOPESBias` applies that internally in
    explore mode.
    """
    sigma = [max(float(s), min_sigma) for s in cv_std]
    sigma_min = [max(s * float(sigma_min_frac), min_sigma_min) for s in sigma]
    return sigma, sigma_min


def grid_from_percentiles(
    p_low: Sequence[float],
    p_high: Sequence[float],
    *,
    pad: float = 0.2,
) -> tuple[list[float], list[float]]:
    """Grid bounds from low/high percentiles with symmetric padding."""
    grid_min = [float(lo) - float(pad) for lo in p_low]
    grid_max = [float(hi) + float(pad) for hi in p_high]
    return grid_min, grid_max


def dump_sigma_from_grid(
    grid_min: Sequence[float],
    grid_max: Sequence[float],
    n_bins: Sequence[int],
    *,
    min_sigma: float = 1e-4,
) -> list[float]:
    """FES dump smoothing width ~ one bin width per dimension."""
    out: list[float] = []
    for lo, hi, nb in zip(grid_min, grid_max, n_bins, strict=True):
        span = max(float(hi) - float(lo), min_sigma)
        nb_i = max(int(nb), 1)
        out.append(max(span / float(nb_i), min_sigma))
    return out


def check_broken_rmsd_to_state_references(
    cv_names: Sequence[str],
    p50: Sequence[float],
    *,
    threshold_frac: float = 0.8,
    assumed_grid_max: float = 4.0,
) -> str | None:
    """Return an error message if rmsd_to_state refs look broken, else None."""
    rmsd_indices = [
        i for i, name in enumerate(cv_names)
        if str(name).startswith("rmsd_to_state")
    ]
    if len(rmsd_indices) < 2:
        return None
    threshold = float(threshold_frac) * float(assumed_grid_max)
    p50_vals = [float(p50[i]) for i in rmsd_indices]
    if all(v > threshold for v in p50_vals):
        names = [cv_names[i] for i in rmsd_indices]
        return (
            "reference likely broken: all rmsd_to_state CV medians exceed "
            f"{threshold:.3f} nm ({names} p50={p50_vals}). "
            "Check native_x1 atom_mask and mapped-atom coverage."
        )
    return None


def hottest_score_scale_from_campaign(campaign: Mapping[str, Any]) -> float:
    """Minimum ``score_scale`` in the score-tempering replica ladder."""
    replicas = campaign.get("replicas") or {}
    configs = replicas.get("configs") or []
    scales = [
        float(cfg["score_scale"])
        for cfg in configs
        if isinstance(cfg, Mapping) and "score_scale" in cfg
    ]
    if not scales:
        return 1.0
    return min(scales)


def derive_opes_calibration(
    *,
    cv_names: Sequence[str],
    narrow_std: Sequence[float],
    broad_percentiles: Mapping[str, Sequence[float]],
    biasfactor: float,
    pad: float = 0.2,
    dump_n_bins: Sequence[int] = (80, 80),
    sigma_min_frac: float = 0.3,
    broken_ref_threshold_frac: float = 0.8,
    assumed_grid_max: float = 4.0,
) -> dict[str, Any]:
    """Derive YAML-ready OPES parameters from narrow/broad i.i.d. summaries."""
    p1 = list(broad_percentiles["p1"])
    p99 = list(broad_percentiles["p99"])
    p50 = list(broad_percentiles["p50"])

    broken = check_broken_rmsd_to_state_references(
        cv_names,
        p50,
        threshold_frac=broken_ref_threshold_frac,
        assumed_grid_max=assumed_grid_max,
    )
    if broken is not None:
        raise ValueError(broken)

    sigma, sigma_min = sigma_from_std(
        narrow_std,
        sigma_min_frac=sigma_min_frac,
    )
    dump_grid_min, dump_grid_max = grid_from_percentiles(p1, p99, pad=pad)
    dump_sigma = dump_sigma_from_grid(
        dump_grid_min,
        dump_grid_max,
        dump_n_bins,
    )
    gamma = float(biasfactor)
    effective_sigma = [s * (gamma ** 0.5) for s in sigma]

    return {
        "cv_names": list(cv_names),
        "bias": {
            "sigma": sigma,
            "sigma_min": sigma_min,
        },
        "fes": {
            "dump_grid_min": dump_grid_min,
            "dump_grid_max": dump_grid_max,
            "dump_sigma": dump_sigma,
            "dump_n_bins": list(dump_n_bins),
        },
        "diagnostics": {
            "narrow_std": list(narrow_std),
            "broad_p1": p1,
            "broad_p50": p50,
            "broad_p99": p99,
            "biasfactor": gamma,
            "effective_sigma_sqrt_gamma": effective_sigma,
        },
    }


def apply_calibration_to_campaign(
    campaign: Mapping[str, Any],
    calib: Mapping[str, Any],
) -> dict[str, Any]:
    """Inject calibration-derived OPES/FES fields into a campaign dict."""
    out = dict(campaign)
    bias = dict(out.get("bias") or {})
    params = dict(bias.get("params") or {})
    params["sigma"] = list(calib["bias"]["sigma"])
    params["sigma_min"] = list(calib["bias"]["sigma_min"])
    params.update(recommended_opes_production_params())
    bias["params"] = params
    out["bias"] = bias

    study = dict(out.get("study") or {})
    fes = dict(study.get("fes") or {})
    fes["dump_grid_min"] = list(calib["fes"]["dump_grid_min"])
    fes["dump_grid_max"] = list(calib["fes"]["dump_grid_max"])
    fes["dump_sigma"] = list(calib["fes"]["dump_sigma"])
    if "dump_n_bins" in calib["fes"]:
        fes["dump_n_bins"] = list(calib["fes"]["dump_n_bins"])

    cv_names = list(calib.get("cv_names") or fes.get("dump_cvs") or [])
    model_fes = dict(fes.get("model_fes") or {})
    profiles_1d: list[dict[str, Any]] = []
    for idx, cv in enumerate(cv_names):
        profiles_1d.append(
            {
                "cv": cv,
                "grid_min": float(calib["fes"]["dump_grid_min"][idx]),
                "grid_max": float(calib["fes"]["dump_grid_max"][idx]),
                "n_bins": int(calib["fes"]["dump_n_bins"][idx]),
                "sigma": float(calib["fes"]["dump_sigma"][idx]),
            },
        )
    if len(cv_names) >= 2:
        model_fes["profiles_2d"] = [
            {
                "cvs": cv_names[:2],
                "grid_min": list(calib["fes"]["dump_grid_min"][:2]),
                "grid_max": list(calib["fes"]["dump_grid_max"][:2]),
                "n_bins": list(calib["fes"]["dump_n_bins"][:2]),
                "sigma": list(calib["fes"]["dump_sigma"][:2]),
                "label": "calibrated_plane",
            },
        ]
    model_fes["profiles_1d"] = profiles_1d
    fes["model_fes"] = model_fes
    study["fes"] = fes
    out["study"] = study
    return out
