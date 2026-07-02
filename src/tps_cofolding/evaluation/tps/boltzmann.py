"""Boltzmann-sampling helpers: effective sample size and energy diagnostics."""

from __future__ import annotations

import numpy as np

__all__ = ["effective_sample_size", "summarize_reweight_diagnostics"]


def effective_sample_size(weights: np.ndarray) -> float:
    """Return ``N_eff = (sum w)^2 / sum(w^2)`` for importance weights."""
    w = np.asarray(weights, dtype=np.float64).ravel()
    if w.size == 0:
        return 0.0
    w = np.maximum(w, 0.0)
    num = float(w.sum()) ** 2
    den = float((w * w).sum())
    if den <= 0.0:
        return 0.0
    return num / den


def summarize_reweight_diagnostics(
    weights: np.ndarray,
    *,
    energies_kj_mol: np.ndarray | None = None,
    amaro_uncalibrated: bool = False,
) -> dict[str, float | str | bool]:
    """Build run-summary diagnostics for bias-undo / Boltzmann reweighting."""
    w = np.asarray(weights, dtype=np.float64).ravel()
    out: dict[str, float | str | bool] = {
        "n_samples": float(w.size),
        "n_eff": effective_sample_size(w),
        "amaro_uncalibrated_absolute": bool(amaro_uncalibrated),
    }
    if energies_kj_mol is not None:
        e = np.asarray(energies_kj_mol, dtype=np.float64).ravel()
        if e.size == w.size and e.size > 0:
            out["U_mean_kJ_mol"] = float(np.average(e, weights=w))
            out["U_std_kJ_mol"] = float(np.sqrt(np.average((e - out["U_mean_kJ_mol"]) ** 2, weights=w)))
    return out
