"""Engine-agnostic unbiased importance weights for enhanced-sampling runs."""

from __future__ import annotations

import logging
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tps_cofolding.physics.bias import EnhancedSamplingBias

logger = logging.getLogger(__name__)

__all__ = [
    "ReweightResult",
    "compute_unbiased_weights",
    "evaluate_bias_kbt",
    "is_uniform_weights",
    "resolve_bias_method_engine",
]

_OPES_METHODS = frozenset({"opes_metad", "opes_explore", "opes_multithermal"})


@dataclass(frozen=True)
class ReweightResult:
    """Unbiased importance weights and provenance metadata."""

    weights: np.ndarray
    reweight_method: str
    bias_method: str | None = None
    bias_engine: str | None = None
    biasfactor: float | None = None
    n_colvar_rows: int = 0


def resolve_bias_method_engine(
    bias: EnhancedSamplingBias | None,
) -> tuple[str | None, str | None, dict[str, Any]]:
    """Return ``(method, engine, params)`` for a bias object."""
    if bias is None:
        return None, None, {}
    from tps_cofolding.physics.bias.plumed_bias import PlumedBias
    from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
    from tps_cofolding.physics.bias.umbrella import HarmonicUmbrellaBias
    from tps_cofolding.physics.bias.walls import CompositeBias

    inner = bias.main if isinstance(bias, CompositeBias) else bias
    if isinstance(inner, PlumedBias):
        return inner.method, "plumed", dict(inner.params)
    if isinstance(inner, TorchOPESBias):
        method = "opes_explore" if inner.explore else "opes_metad"
        return method, "torch", {"biasfactor": inner.biasfactor}
    if isinstance(inner, HarmonicUmbrellaBias):
        return "restraint", "torch", {"center": inner.center, "kappa": inner.kappa}
    method = getattr(inner, "method", None)
    engine = getattr(inner, "engine", None)
    return (str(method) if method is not None else None, str(engine) if engine else None, {})


def _unwrap_main_bias(bias: EnhancedSamplingBias) -> EnhancedSamplingBias:
    from tps_cofolding.physics.bias.walls import CompositeBias

    if isinstance(bias, CompositeBias):
        return bias.main
    return bias


def evaluate_bias_kbt(
    bias: EnhancedSamplingBias | None,
    cv: torch.Tensor | float,
    *,
    mc_step: int = 0,
) -> float:
    """Return dimensionless bias ``V(s)/kBT`` at ``cv`` (side-effect free)."""
    if bias is None:
        return 0.0
    from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
    from tps_cofolding.physics.bias.plumed_bias import PlumedBias
    from tps_cofolding.physics.bias.umbrella import HarmonicUmbrellaBias
    from tps_cofolding.physics.bias.walls import CompositeBias

    if isinstance(bias, CompositeBias):
        if not hasattr(bias.main, "evaluate"):
            return 0.0
        v = bias.main.evaluate(cv)  # type: ignore[attr-defined]
        kbt = float(getattr(bias.main, "kbt", 1.0))
        return float(v.reshape(()).item()) / kbt if isinstance(v, torch.Tensor) else float(v) / kbt

    inner = bias
    if isinstance(inner, TorchOPESBias):
        v = inner.evaluate(cv).reshape(()).item()
        return float(v) / float(inner.kbt)
    if isinstance(inner, PlumedBias):
        return inner.evaluate(cv, step=mc_step) / inner.kbt
    if isinstance(inner, HarmonicUmbrellaBias):
        phi = inner._scalar_cv(cv)  # noqa: SLF001
        return inner.bias_potential(phi) / inner.kbt
    if hasattr(inner, "evaluate"):
        v = inner.evaluate(cv)  # type: ignore[attr-defined]
        kbt = float(getattr(inner, "kbt", 1.0))
        return float(v.reshape(()).item()) / kbt if isinstance(v, torch.Tensor) else float(v) / kbt
    return 0.0


def is_uniform_weights(weights: np.ndarray, *, rtol: float = 1e-6) -> bool:
    w = np.asarray(weights, dtype=np.float64).ravel()
    if w.size == 0:
        return True
    return bool(np.allclose(w, w[0], rtol=rtol, atol=rtol))


def _colvar_from_dict(colvar: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cv = np.asarray(colvar["cv"], dtype=np.float64)
    if cv.ndim == 1:
        cv = cv.reshape(-1, 1)
    bias_kbt = np.asarray(colvar.get("bias_kbt", colvar.get("bias", 0.0)), dtype=np.float64).ravel()
    time = np.asarray(colvar.get("time", np.arange(cv.shape[0])), dtype=np.float64).ravel()
    return cv, bias_kbt, time


def _opes_on_the_fly_weights(bias_kbt: np.ndarray) -> np.ndarray:
    w = np.exp(np.clip(bias_kbt, -700.0, 700.0))
    return w


def _restraint_weights(
    cv: np.ndarray,
    *,
    center: float,
    kappa: float,
    kbt: float,
) -> np.ndarray:
    delta = cv[:, 0] - float(center)
    v = 0.5 * float(kappa) * delta * delta
    return np.exp(np.clip(v / float(kbt), -700.0, 700.0))


def _metad_tiwary_parrinello_weights(
    cv: np.ndarray,
    times: np.ndarray,
    hills_path: Path,
    kbt: float,
    biasfactor: float,
) -> np.ndarray:
    from tps_cofolding.physics.bias.plumed_hills import (
        metad_bias_at_points,
        read_plumed_hills,
        tiwary_parrinello_c_t,
    )

    hills = read_plumed_hills(hills_path)
    bf = float(biasfactor) if biasfactor is not None else hills.biasfactor
    if bf is None or not math.isfinite(bf) or bf <= 1.0:
        raise ValueError("well-tempered MetaD reweighting requires finite biasfactor > 1")

    # Build a 1D/2D grid spanning sample CVs for c(t) estimation.
    pad = 0.05 * (np.max(cv, axis=0) - np.min(cv, axis=0) + 1e-6)
    lo = np.min(cv, axis=0) - pad
    hi = np.max(cv, axis=0) + pad
    if cv.shape[1] == 1:
        grid = np.linspace(lo[0], hi[0], 80).reshape(-1, 1)
    else:
        xs = np.linspace(lo[0], hi[0], 40)
        ys = np.linspace(lo[1], hi[1], 40)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        grid = np.column_stack([gx.ravel(), gy.ravel()])

    unique_times = np.unique(hills.times)
    c_by_time: dict[float, float] = {}
    for t_hill in unique_times:
        c_by_time[float(t_hill)] = tiwary_parrinello_c_t(hills, grid, kbt, bf, float(t_hill))

    def _interp_c(t: float) -> float:
        if not c_by_time:
            return 0.0
        keys = sorted(c_by_time)
        if t <= keys[0]:
            return c_by_time[keys[0]]
        if t >= keys[-1]:
            return c_by_time[keys[-1]]
        for lo_t, hi_t in zip(keys[:-1], keys[1:]):
            if lo_t <= t <= hi_t:
                alpha = (t - lo_t) / max(hi_t - lo_t, 1e-12)
                return (1.0 - alpha) * c_by_time[lo_t] + alpha * c_by_time[hi_t]
        return c_by_time[keys[-1]]

    weights = np.empty(cv.shape[0], dtype=np.float64)
    for i in range(cv.shape[0]):
        v_i = float(metad_bias_at_points(hills, cv[i : i + 1], t_max=float(times[i]))[0])
        c_i = _interp_c(float(times[i]))
        weights[i] = math.exp(max(-700.0, min(700.0, (v_i - c_i) / float(kbt))))
    return weights


def _metad_final_bias_approx_weights(
    cv: np.ndarray,
    times: np.ndarray,
    hills_path: Path,
    kbt: float,
) -> np.ndarray:
    from tps_cofolding.physics.bias.plumed_hills import metad_bias_at_points, read_plumed_hills

    hills = read_plumed_hills(hills_path)
    weights = np.empty(cv.shape[0], dtype=np.float64)
    for i in range(cv.shape[0]):
        v_i = float(metad_bias_at_points(hills, cv[i : i + 1], t_max=float(times[i]))[0])
        weights[i] = math.exp(max(-700.0, min(700.0, v_i / float(kbt))))
    return weights


def compute_unbiased_weights(
    *,
    method: str | None,
    kbt: float,
    colvar: dict[str, Any] | None = None,
    hills_path: Path | str | None = None,
    biasfactor: float | None = None,
    params: dict[str, Any] | None = None,
    engine: str | None = None,
) -> ReweightResult:
    """Compute per-sample unbiased importance weights for one bias method."""
    params = dict(params or {})
    if colvar is None:
        n = 0
        return ReweightResult(
            weights=np.ones(n, dtype=np.float64),
            reweight_method="uniform_fallback",
            bias_method=method,
            bias_engine=engine,
            biasfactor=biasfactor,
            n_colvar_rows=0,
        )

    cv, bias_kbt, times = _colvar_from_dict(colvar)
    n = cv.shape[0]
    if n == 0:
        return ReweightResult(
            weights=np.ones(0, dtype=np.float64),
            reweight_method="uniform_fallback",
            bias_method=method,
            bias_engine=engine,
            biasfactor=biasfactor,
            n_colvar_rows=0,
        )

    method_norm = (method or "").strip().lower()
    bf = biasfactor
    if bf is None and params.get("biasfactor") is not None:
        bf = float(params["biasfactor"])

    if method_norm in _OPES_METHODS:
        return ReweightResult(
            weights=_opes_on_the_fly_weights(bias_kbt),
            reweight_method="opes_on_the_fly",
            bias_method=method_norm,
            bias_engine=engine,
            biasfactor=bf,
            n_colvar_rows=n,
        )

    if method_norm == "restraint":
        center = float(params.get("at", params.get("center", 0.0)))
        kappa = float(params.get("kappa", 500.0))
        return ReweightResult(
            weights=_restraint_weights(cv, center=center, kappa=kappa, kbt=kbt),
            reweight_method="restraint_static",
            bias_method=method_norm,
            bias_engine=engine,
            biasfactor=bf,
            n_colvar_rows=n,
        )

    if method_norm == "metad":
        if hills_path is None:
            warnings.warn(
                "MetaD reweighting requested but no HILLS file provided; using uniform weights",
                stacklevel=2,
            )
            return ReweightResult(
                weights=np.ones(n, dtype=np.float64),
                reweight_method="uniform_fallback",
                bias_method=method_norm,
                bias_engine=engine,
                biasfactor=bf,
                n_colvar_rows=n,
            )
        hills_p = Path(hills_path)
        try:
            if bf is not None and math.isfinite(bf) and bf > 1.0:
                weights = _metad_tiwary_parrinello_weights(
                    cv, times, hills_p, kbt, bf,
                )
                tag = "metad_tiwary_parrinello"
            else:
                warnings.warn(
                    "Non-well-tempered MetaD: using final-bias approximation (not rigorous)",
                    stacklevel=2,
                )
                weights = _metad_final_bias_approx_weights(cv, times, hills_p, kbt)
                tag = "metad_final_bias_approx"
        except (ValueError, OSError) as exc:
            logger.warning("MetaD reweighting failed (%s); uniform fallback", exc)
            weights = np.ones(n, dtype=np.float64)
            tag = "uniform_fallback"
        return ReweightResult(
            weights=weights,
            reweight_method=tag,
            bias_method=method_norm,
            bias_engine=engine,
            biasfactor=bf,
            n_colvar_rows=n,
        )

    # Unknown method: use recorded on-the-fly bias if present.
    if np.any(bias_kbt != 0.0):
        return ReweightResult(
            weights=_opes_on_the_fly_weights(bias_kbt),
            reweight_method="recorded_bias_kbt",
            bias_method=method_norm or None,
            bias_engine=engine,
            biasfactor=bf,
            n_colvar_rows=n,
        )

    return ReweightResult(
        weights=np.ones(n, dtype=np.float64),
        reweight_method="uniform_fallback",
        bias_method=method_norm or None,
        bias_engine=engine,
        biasfactor=bf,
        n_colvar_rows=n,
    )


def compute_unbiased_weights_from_bias(
    bias: EnhancedSamplingBias | None,
    terminal_cvs: np.ndarray,
    terminal_times: np.ndarray,
    terminal_bias_kbt: np.ndarray,
    *,
    hills_path: Path | str | None = None,
) -> ReweightResult:
    """Convenience wrapper using bias introspection + terminal COLVAR rows."""
    method, engine, params = resolve_bias_method_engine(bias)
    kbt = float(getattr(_unwrap_main_bias(bias), "kbt", 2.4943398)) if bias is not None else 2.4943398
    if hills_path is None and bias is not None:
        from tps_cofolding.physics.bias.plumed_bias import PlumedBias

        inner = _unwrap_main_bias(bias)
        if isinstance(inner, PlumedBias) and inner.method == "metad":
            hills_path = inner.hills_file

    colvar = {
        "cv": np.asarray(terminal_cvs, dtype=np.float64),
        "bias_kbt": np.asarray(terminal_bias_kbt, dtype=np.float64),
        "time": np.asarray(terminal_times, dtype=np.float64),
    }
    bf = params.get("biasfactor")
    return compute_unbiased_weights(
        method=method,
        kbt=kbt,
        colvar=colvar,
        hills_path=hills_path,
        biasfactor=float(bf) if bf is not None else None,
        params=params,
        engine=engine,
    )
