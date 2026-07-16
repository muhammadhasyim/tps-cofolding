"""Replica-0 multi-CV diagnostic dump (sample density + OPES-reweighted 2D FES).

This is a **model diagnostic**, not a Boltzmann free-energy surface. OPES
reweighting uses stored ``explore_bias_kbt`` weights (bias may be 1D even when
the dump axes are 2D).
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from tps_cofolding.evaluation.tps.oneopes_fes import (
    Replica0Sample,
    ReplicaCVSample,
    filter_replica_samples,
    samples_to_arrays,
)
from tps_cofolding.evaluation.tps_runner import atomic_write_json
from tps_cofolding.physics.bias.opes_postprocess.fes_reweight import (
    effective_sample_size_np,
    fes_reweight_grid_kbt,
)
from tps_cofolding.physics.bias.opes_postprocess.fes_state import meshgrid_2d

logger = logging.getLogger(__name__)

__all__ = [
    "compute_replica0_cv_dump",
    "compute_all_replicas_cv_dump",
    "parse_dump_cvs",
    "resolve_dump_cv_indices",
    "stored_replica0_cv_names",
    "try_write_replica0_cv_dump",
    "try_write_all_replicas_cv_dump",
    "validate_dump_cvs_known",
    "write_replica0_cv_dump_json",
    "write_all_replicas_cv_dump_json",
    "write_replica0_cv_dump_png",
]


def stored_replica0_cv_names(
    bias_cvs: Sequence[str],
    aux_names: Sequence[str],
    dump_cvs: Sequence[str] = (),
) -> list[str]:
    """CV names in replica-0 samples: leading, then dump extras, then aux."""
    names = [str(c) for c in bias_cvs]
    for name in dump_cvs:
        if str(name) not in names:
            names.append(str(name))
    for name in aux_names:
        if str(name) not in names:
            names.append(str(name))
    return names


def parse_dump_cvs(fes_cfg: dict[str, Any]) -> tuple[str, ...]:
    """Return ``dump_cvs`` when enabled (≥2 names); otherwise empty."""
    raw = fes_cfg.get("dump_cvs")
    if raw is None:
        return ()
    names = tuple(str(c) for c in raw)
    if len(names) < 2:
        raise ValueError(
            f"study.fes.dump_cvs must list at least 2 CV names; got {list(names)}",
        )
    return names


def validate_dump_cvs_known(
    dump_cvs: Sequence[str],
    *,
    bias_cvs: Sequence[str],
    aux_names: Sequence[str],
    benchmark: str,
) -> None:
    """Fail fast if a dump CV cannot be produced for this study."""
    known = {str(c) for c in bias_cvs} | {str(c) for c in aux_names}
    if str(benchmark).lower() in {"alanine", "ala2", "alanine_dipeptide"}:
        from tps_cofolding.evaluation.alanine_dipeptide_cvs import (
            ALANINE_CV_NAMES,
            CV_D1,
            CV_D2,
            CV_D3,
        )

        known.update(ALANINE_CV_NAMES)
        known.update((CV_D1, CV_D2, CV_D3))
    unknown = [c for c in dump_cvs if str(c) not in known]
    if unknown:
        raise ValueError(
            f"study.fes.dump_cvs has unknown CV name(s) {unknown}; "
            f"known for this study: {sorted(known)}",
        )


def resolve_dump_cv_indices(
    dump_cvs: Sequence[str],
    stored_cv_names: Sequence[str],
) -> list[int]:
    """Map dump CV names to columns in the stored replica-0 sample vector."""
    if len(dump_cvs) < 2:
        raise ValueError(f"dump_cvs requires ≥2 names; got {list(dump_cvs)}")
    indices: list[int] = []
    for name in dump_cvs:
        if name not in stored_cv_names:
            raise ValueError(
                f"dump CV {name!r} not in stored replica-0 CVs {list(stored_cv_names)}",
            )
        indices.append(int(stored_cv_names.index(name)))
    return indices


def _as_pair_float(value: Any, *, default: float) -> tuple[float, float]:
    if value is None:
        return (float(default), float(default))
    if isinstance(value, (list, tuple)):
        if len(value) < 2:
            raise ValueError(f"expected length-2 sequence, got {value!r}")
        return (float(value[0]), float(value[1]))
    return (float(value), float(value))


def _as_pair_int(value: Any, *, default: int) -> tuple[int, int]:
    if value is None:
        return (int(default), int(default))
    if isinstance(value, (list, tuple)):
        if len(value) < 2:
            raise ValueError(f"expected length-2 sequence, got {value!r}")
        return (int(value[0]), int(value[1]))
    return (int(value), int(value))


def compute_replica0_cv_dump(
    samples: (
        tuple[Replica0Sample, ...]
        | list[Replica0Sample]
        | Sequence[ReplicaCVSample | Replica0Sample]
    ),
    *,
    dump_cvs: Sequence[str],
    stored_cv_names: Sequence[str],
    sigma: Sequence[float] | float,
    grid_min: Sequence[float] | float = (-3.14, -3.14),
    grid_max: Sequence[float] | float = (3.14, 3.14),
    n_bins: Sequence[int] | int = (72, 72),
    burnin_fraction: float = 0.1,
    period: Sequence[float] | float | None = None,
    mintozero: bool = True,
    log_weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """Build 2D sample density + OPES-reweighted F/kBT diagnostic dump."""
    dump_names = [str(c) for c in dump_cvs]
    stored_names = [str(c) for c in stored_cv_names]
    indices = resolve_dump_cv_indices(dump_names, stored_names)

    _, cv, bias_kbt = samples_to_arrays(samples)
    n = int(cv.shape[0])
    if n == 0:
        raise ValueError("no replica-0 samples for CV dump")
    start = min(n, max(0, int(math.ceil(float(burnin_fraction) * n))))
    cv = cv[start:]
    bias_kbt = bias_kbt[start:]
    if log_weights is not None:
        lw = np.asarray(log_weights, dtype=np.float64).ravel()
        if int(lw.shape[0]) != n:
            raise ValueError(f"log_weights length {lw.shape[0]} != n_samples {n}")
        bias_kbt = lw[start:]
    if cv.shape[0] == 0:
        raise ValueError(f"burn-in ({burnin_fraction:.0%}) discards all {n} samples")

    sample_2d = cv[:, indices]
    g0_min, g1_min = _as_pair_float(grid_min, default=-3.14)
    g0_max, g1_max = _as_pair_float(grid_max, default=3.14)
    n0, n1 = _as_pair_int(n_bins, default=72)
    edges0 = np.linspace(g0_min, g0_max, n0 + 1)
    edges1 = np.linspace(g1_min, g1_max, n1 + 1)
    axis0 = 0.5 * (edges0[:-1] + edges0[1:])
    axis1 = 0.5 * (edges1[:-1] + edges1[1:])

    density, xedges, yedges = np.histogram2d(
        sample_2d[:, 0],
        sample_2d[:, 1],
        bins=[edges0, edges1],
        density=True,
    )
    # histogram2d -> (n0, n1); imshow/meshgrid use (n1, n0).
    density_plot = density.T

    flat, shape = meshgrid_2d(axis0, axis1)
    grid_t = torch.as_tensor(flat, dtype=torch.float64)
    sample_t = torch.as_tensor(sample_2d, dtype=torch.float64)
    bias_t = torch.as_tensor(bias_kbt, dtype=torch.float64)

    if isinstance(sigma, (list, tuple)):
        if len(sigma) < 2:
            raise ValueError(f"dump sigma requires 2 values; got {sigma!r}")
        sig_arr = np.asarray([float(sigma[0]), float(sigma[1])], dtype=np.float64)
    else:
        sig_arr = np.asarray([float(sigma), float(sigma)], dtype=np.float64)
    sigma_t = torch.as_tensor(sig_arr, dtype=torch.float64)

    period_t = None
    period_out: list[float] | None = None
    if period is not None:
        if isinstance(period, (list, tuple)):
            period_out = [float(period[0]), float(period[1])]
        else:
            period_out = [float(period), float(period)]
        period_t = torch.as_tensor(period_out, dtype=torch.float64)

    fes_kbt = fes_reweight_grid_kbt(
        grid_t,
        sample_t,
        bias_t,
        sigma_t,
        period=period_t,
        mintozero=mintozero,
    )
    fes_2d = fes_kbt.detach().cpu().numpy().reshape(shape)

    w = np.exp(np.clip(bias_kbt, -700.0, 700.0))
    ess = effective_sample_size_np(w)

    return {
        "dump_cvs": dump_names,
        "stored_cv_names": stored_names,
        "grid0": axis0,
        "grid1": axis1,
        "density": density_plot,
        "fes_kbt": fes_2d,
        "n_samples": int(cv.shape[0]),
        "n_total": n,
        "burnin_fraction": float(burnin_fraction),
        "effective_sample_size": float(ess),
        "sigma": sig_arr.tolist(),
        "period": period_out,
        "diagnostic_only": True,
        "xedges": xedges,
        "yedges": yedges,
    }


def write_replica0_cv_dump_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write dump payload with ndarray → list conversion."""
    serializable = {
        k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in payload.items()
    }
    atomic_write_json(path, serializable)


def write_replica0_cv_dump_png(path: Path, payload: dict[str, Any]) -> None:
    """Write a 2-panel diagnostic PNG: sample density | reweighted F/kBT."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dump_cvs = payload["dump_cvs"]
    grid0 = np.asarray(payload["grid0"], dtype=np.float64)
    grid1 = np.asarray(payload["grid1"], dtype=np.float64)
    density = np.asarray(payload["density"], dtype=np.float64)
    fes_kbt = np.asarray(payload["fes_kbt"], dtype=np.float64)

    extent = [float(grid0[0]), float(grid0[-1]), float(grid1[0]), float(grid1[-1])]
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.6), constrained_layout=True)
    im0 = axes[0].imshow(
        density,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap="magma",
    )
    axes[0].set_title("Sample density (not FES)")
    axes[0].set_xlabel(str(dump_cvs[0]))
    axes[0].set_ylabel(str(dump_cvs[1]))
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(
        fes_kbt,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap="viridis",
    )
    axes[1].set_title(r"OPES-reweighted $F/k_{\mathrm{B}}T$ (diagnostic)")
    axes[1].set_xlabel(str(dump_cvs[0]))
    axes[1].set_ylabel(str(dump_cvs[1]))
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    fig.suptitle(
        f"Replica-0 CV dump  n={payload.get('n_samples')}  "
        f"ESS={float(payload.get('effective_sample_size', 0.0)):.1f}  "
        "(diagnostic only)",
        fontsize=11,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


def try_write_replica0_cv_dump(
    samples: (
        tuple[Replica0Sample, ...]
        | list[Replica0Sample]
        | Sequence[ReplicaCVSample | Replica0Sample]
    ),
    *,
    out_json: Path,
    out_png: Path | None,
    dump_cvs: Sequence[str],
    stored_cv_names: Sequence[str],
    fes_cfg: dict[str, Any],
    bias_sigma: Any = 0.2,
    log_weights: np.ndarray | None = None,
) -> dict[str, Any] | None:
    """Compute and write dump; log warnings on failure. Returns payload or None."""
    if len(dump_cvs) < 2:
        return None
    if not samples:
        logger.warning("Skipping replica-0 CV dump: no samples")
        return None
    try:
        sigma = fes_cfg.get("dump_sigma", bias_sigma)
        payload = compute_replica0_cv_dump(
            samples,
            dump_cvs=dump_cvs,
            stored_cv_names=stored_cv_names,
            sigma=sigma,
            grid_min=fes_cfg.get("dump_grid_min", (-3.14, -3.14)),
            grid_max=fes_cfg.get("dump_grid_max", (3.14, 3.14)),
            n_bins=fes_cfg.get("dump_n_bins", (72, 72)),
            burnin_fraction=float(fes_cfg.get("burnin_fraction", 0.1)),
            period=fes_cfg.get("dump_period", fes_cfg.get("period")),
            log_weights=log_weights,
        )
        write_replica0_cv_dump_json(out_json, payload)
        logger.info(
            "Replica-0 CV dump JSON: %s n=%s ess=%.2f dump_cvs=%s",
            out_json,
            payload.get("n_samples"),
            payload.get("effective_sample_size", 0.0),
            list(dump_cvs),
        )
        if out_png is not None:
            write_replica0_cv_dump_png(out_png, payload)
            logger.info("Replica-0 CV dump PNG: %s", out_png)
        return payload
    except Exception as exc:
        logger.warning("Replica-0 CV dump failed: %s", exc)
        return None


def compute_all_replicas_cv_dump(
    samples: Sequence[ReplicaCVSample | Replica0Sample | dict[str, Any]],
    *,
    dump_cvs: Sequence[str],
    stored_cv_names: Sequence[str],
    sigma: Sequence[float] | float,
    grid_min: Sequence[float] | float = (-3.14, -3.14),
    grid_max: Sequence[float] | float = (3.14, 3.14),
    n_bins: Sequence[int] | int = (72, 72),
    burnin_fraction: float = 0.1,
    period: Sequence[float] | float | None = None,
    mintozero: bool = True,
) -> dict[str, Any]:
    """Pooled + per-replica 2D sample density for multi-replica OneOPES runs."""
    rows = filter_replica_samples(samples)
    if not rows:
        raise ValueError("no all-replica samples for CV dump")

    replica_indices = sorted({row.replica_idx for row in rows})
    n_replicas = len(replica_indices)
    by_replica: dict[int, list[ReplicaCVSample]] = {idx: [] for idx in replica_indices}
    for row in rows:
        by_replica[row.replica_idx].append(row)

    pooled_payload = compute_replica0_cv_dump(
        rows,
        dump_cvs=dump_cvs,
        stored_cv_names=stored_cv_names,
        sigma=sigma,
        grid_min=grid_min,
        grid_max=grid_max,
        n_bins=n_bins,
        burnin_fraction=burnin_fraction,
        period=period,
        mintozero=mintozero,
    )

    per_replica_density: dict[str, list[list[float]]] = {}
    per_replica_counts: dict[str, int] = {}
    dump_names = [str(c) for c in dump_cvs]
    indices = resolve_dump_cv_indices(dump_names, [str(c) for c in stored_cv_names])
    g0_min, g1_min = _as_pair_float(grid_min, default=-3.14)
    g0_max, g1_max = _as_pair_float(grid_max, default=3.14)
    n0, n1 = _as_pair_int(n_bins, default=72)
    edges0 = np.linspace(g0_min, g0_max, n0 + 1)
    edges1 = np.linspace(g1_min, g1_max, n1 + 1)

    for idx, rep_rows in by_replica.items():
        n_total = len(rep_rows)
        start = min(n_total, max(0, int(math.ceil(float(burnin_fraction) * n_total))))
        kept = rep_rows[start:]
        per_replica_counts[str(idx)] = len(kept)
        if not kept:
            per_replica_density[str(idx)] = np.zeros((n1, n0), dtype=np.float64).tolist()
            continue
        cv = np.asarray([s.cv for s in kept], dtype=np.float64)
        sample_2d = cv[:, indices]
        hist, _, _ = np.histogram2d(
            sample_2d[:, 0],
            sample_2d[:, 1],
            bins=[edges0, edges1],
            density=True,
        )
        per_replica_density[str(idx)] = hist.T.tolist()

    return {
        **pooled_payload,
        "scope": "all_replicas",
        "n_replicas": n_replicas,
        "replica_indices": replica_indices,
        "n_samples_total": int(pooled_payload.get("n_total", 0)),
        "n_samples_pooled": int(pooled_payload.get("n_samples", 0)),
        "per_replica_n_samples": per_replica_counts,
        "per_replica_density": per_replica_density,
        "samples": [
            {
                "replica_idx": int(row.replica_idx),
                "mc_step": int(row.mc_step),
                "cv": list(row.cv),
                "explore_bias_kbt": float(row.explore_bias_kbt),
            }
            for row in rows
        ],
    }


def write_all_replicas_cv_dump_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write all-replica dump payload."""
    serializable = {
        k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in payload.items()
    }
    atomic_write_json(path, serializable)


def try_write_all_replicas_cv_dump(
    samples: Sequence[ReplicaCVSample | Replica0Sample | dict[str, Any]],
    *,
    out_json: Path,
    dump_cvs: Sequence[str],
    stored_cv_names: Sequence[str],
    fes_cfg: dict[str, Any],
    bias_sigma: Any = 0.2,
    n_replicas: int,
) -> dict[str, Any] | None:
    """Write pooled all-replica CV dump when ``n_replicas > 1``."""
    if int(n_replicas) <= 1:
        return None
    if len(dump_cvs) < 2:
        return None
    if not samples:
        logger.warning("Skipping all-replica CV dump: no samples")
        return None
    try:
        sigma = fes_cfg.get("dump_sigma", bias_sigma)
        payload = compute_all_replicas_cv_dump(
            samples,
            dump_cvs=dump_cvs,
            stored_cv_names=stored_cv_names,
            sigma=sigma,
            grid_min=fes_cfg.get("dump_grid_min", (-3.14, -3.14)),
            grid_max=fes_cfg.get("dump_grid_max", (3.14, 3.14)),
            n_bins=fes_cfg.get("dump_n_bins", (72, 72)),
            burnin_fraction=float(fes_cfg.get("burnin_fraction", 0.1)),
            period=fes_cfg.get("dump_period", fes_cfg.get("period")),
        )
        write_all_replicas_cv_dump_json(out_json, payload)
        logger.info(
            "All-replica CV dump JSON: %s n_replicas=%s n_pooled=%s dump_cvs=%s",
            out_json,
            payload.get("n_replicas"),
            payload.get("n_samples_pooled"),
            list(dump_cvs),
        )
        return payload
    except Exception as exc:
        logger.warning("All-replica CV dump failed: %s", exc)
        return None
