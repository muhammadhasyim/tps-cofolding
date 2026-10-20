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
    PATH_STAT_FIELDS,
    Replica0Sample,
    ReplicaCVSample,
    filter_replica_samples,
    reweight_ess_summary,
    reweight_log_weights_for_samples,
    samples_to_arrays,
    should_normalize_per_replica,
)
from tps_cofolding.utils.atomic_json import atomic_write_json
from tps_cofolding.physics.bias.opes_postprocess.fes_reweight import (
    effective_sample_size_np,
    fes_reweight_grid_kbt,
)
from tps_cofolding.physics.bias.opes_postprocess.fes_state import meshgrid_2d

logger = logging.getLogger(__name__)

__all__ = [
    "compute_replica0_cv_dump",
    "compute_all_replicas_cv_dump",
    "endpoint_reach_diagnostics",
    "ess_diagnostics_from_log_weights",
    "grid_coverage_fraction",
    "parse_dump_cvs",
    "resolve_dump_cv_indices",
    "stable_weights_from_logw",
    "stored_replica0_cv_names",
    "try_write_replica0_cv_dump",
    "try_write_all_replicas_cv_dump",
    "validate_dump_cvs_known",
    "warn_if_grid_coverage_low",
    "write_replica0_cv_dump_json",
    "write_all_replicas_cv_dump_json",
    "write_replica0_cv_dump_png",
    "write_all_replicas_cv_dump_png",
]


def stable_weights_from_logw(log_weights: np.ndarray | Sequence[float]) -> np.ndarray:
    """Return ``exp(log_w - max)`` clipped for numerical stability."""
    logw = np.asarray(log_weights, dtype=np.float64).reshape(-1)
    if logw.size == 0:
        return logw
    shifted = logw - float(np.max(logw))
    return np.exp(np.clip(shifted, -700.0, 0.0))


def ess_diagnostics_from_log_weights(
    log_weights: np.ndarray | Sequence[float],
    *,
    n_tail_blocks: int = 4,
) -> dict[str, float]:
    """ESS, ESS/N, ``std(βV)``, max weight ratio, and post-transient ESS."""
    logw = np.asarray(log_weights, dtype=np.float64).reshape(-1)
    n = int(logw.size)
    if n == 0:
        return {
            "n": 0.0,
            "ess": float("nan"),
            "ess_over_n": float("nan"),
            "std_bias_kbt": float("nan"),
            "max_weight_ratio": float("nan"),
            "post_transient_ess": float("nan"),
            "post_transient_ess_over_n": float("nan"),
            "post_transient_n": 0.0,
        }
    w = stable_weights_from_logw(logw)
    ess = float(effective_sample_size_np(w))
    std_b = float(np.std(logw))
    max_ratio = float(np.exp(float(np.max(logw) - np.min(logw))))
    n_blocks = max(1, int(n_tail_blocks))
    block = max(1, n // n_blocks)
    tail = logw[-block:]
    w_tail = stable_weights_from_logw(tail)
    ess_tail = float(effective_sample_size_np(w_tail))
    return {
        "n": float(n),
        "ess": ess,
        "ess_over_n": float(ess / float(n)),
        "std_bias_kbt": std_b,
        "max_weight_ratio": max_ratio,
        "post_transient_ess": ess_tail,
        "post_transient_ess_over_n": float(ess_tail / float(tail.size)),
        "post_transient_n": float(tail.size),
    }


def grid_coverage_fraction(
    cv_2d: np.ndarray,
    *,
    grid_min: Sequence[float],
    grid_max: Sequence[float],
) -> float:
    """Fraction of samples whose first two CVs lie inside the dump box."""
    arr = np.asarray(cv_2d, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
        return 0.0
    lo0, lo1 = float(grid_min[0]), float(grid_min[1])
    hi0, hi1 = float(grid_max[0]), float(grid_max[1])
    inside = (
        (arr[:, 0] >= lo0)
        & (arr[:, 0] <= hi0)
        & (arr[:, 1] >= lo1)
        & (arr[:, 1] <= hi1)
    )
    return float(np.mean(inside))


def warn_if_grid_coverage_low(
    coverage: float,
    *,
    observed_min: Sequence[float],
    observed_max: Sequence[float],
    grid_min: Sequence[float],
    grid_max: Sequence[float],
    threshold: float = 0.9,
) -> str | None:
    """Return a warning when dump-grid coverage is below ``threshold``."""
    if float(coverage) >= float(threshold):
        return None
    return (
        f"dump grid coverage={100.0 * float(coverage):.1f}% "
        f"< {100.0 * float(threshold):.0f}% of samples; "
        f"observed CV min={tuple(float(x) for x in observed_min)} "
        f"max={tuple(float(x) for x in observed_max)}; "
        f"grid=[{tuple(float(x) for x in grid_min)}, "
        f"{tuple(float(x) for x in grid_max)}]"
    )


def _default_endpoints_from_cv_names(
    cv_names: Sequence[str] | None,
    sample_2d: np.ndarray,
) -> list[list[float]] | None:
    """Infer two reference endpoints for common dual-RMSD / ligand planes."""
    if cv_names is None or len(cv_names) < 2:
        return None
    n0 = str(cv_names[0]).lower()
    n1 = str(cv_names[1]).lower()
    arr = np.asarray(sample_2d, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return None
    # Dual RMSD-to-state CVs: endpoints near (0, sep) and (sep, 0).
    rmsd_pair = (
        ("rmsd" in n0 and "rmsd" in n1)
        or n0.startswith("rmsd_to_")
        or n1.startswith("rmsd_to_")
    )
    if rmsd_pair:
        sep = float(max(np.ptp(arr[:, 0]), np.ptp(arr[:, 1]), arr.max(), 1.0))
        return [[0.0, sep], [sep, 0.0]]
    # Ligand RMSD × contacts: bound (low rmsd, high contacts) vs unbound.
    if "ligand_rmsd" in n0 and "contact" in n1:
        c_hi = float(np.percentile(arr[:, 1], 90))
        c_lo = float(np.percentile(arr[:, 1], 10))
        r_hi = float(max(np.percentile(arr[:, 0], 90), 1.5))
        return [[0.0, c_hi], [r_hi, c_lo]]
    return None


def endpoint_reach_diagnostics(
    sample_2d: np.ndarray,
    *,
    endpoints: Sequence[Sequence[float]] | None = None,
    cv_names: Sequence[str] | None = None,
    reach_tolerance: float = 0.3,
) -> dict[str, Any]:
    """Coverage relative to reference endpoints, not an arbitrary dump box.

    Returns min distance to each endpoint, whether both were reached within
    ``reach_tolerance``, observed-span fraction relative to the endpoint
    separation, and a count of endpoint-to-endpoint crossings.
    """
    arr = np.asarray(sample_2d, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
        return {
            "endpoints": [],
            "min_distance_to_endpoints": [],
            "endpoints_reached": [],
            "both_endpoints_reached": False,
            "observed_span_fraction": 0.0,
            "crossing_count": 0,
            "reach_tolerance": float(reach_tolerance),
        }
    pts = (
        [list(map(float, e)) for e in endpoints]
        if endpoints is not None
        else _default_endpoints_from_cv_names(cv_names, arr)
    )
    if not pts or len(pts) < 2:
        # Fall back to observed corners on each axis.
        pts = [
            [float(arr[:, 0].min()), float(arr[:, 1].max())],
            [float(arr[:, 0].max()), float(arr[:, 1].min())],
        ]
    ends = np.asarray(pts[:2], dtype=np.float64)
    dists = []
    reached = []
    nearest = np.zeros(arr.shape[0], dtype=np.int64)
    for i, end in enumerate(ends):
        d = np.linalg.norm(arr[:, :2] - end.reshape(1, 2), axis=1)
        dists.append(float(np.min(d)))
        reached.append(bool(dists[-1] <= float(reach_tolerance)))
        if i == 0:
            nearest = np.zeros(arr.shape[0], dtype=np.int64)
            best = d
        else:
            better = d < best
            nearest = np.where(better, i, nearest)
            best = np.where(better, d, best)
    sep = float(np.linalg.norm(ends[0] - ends[1]))
    obs_span = float(np.linalg.norm(arr.max(axis=0)[:2] - arr.min(axis=0)[:2]))
    span_frac = float(obs_span / sep) if sep > 1e-12 else 0.0
    crossings = int(np.count_nonzero(np.diff(nearest) != 0)) if arr.shape[0] > 1 else 0
    return {
        "endpoints": ends.tolist(),
        "min_distance_to_endpoints": dists,
        "endpoints_reached": reached,
        "both_endpoints_reached": bool(all(reached)),
        "observed_span_fraction": span_frac,
        "crossing_count": crossings,
        "reach_tolerance": float(reach_tolerance),
        "reference_separation": sep,
    }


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
    """Fail fast if a dump CV cannot be produced for this study.

    Dump CVs may include bias/aux names plus any pose / structural CV the
    study builder can evaluate (diagnostic only; not used for OPES bias).
    """
    from tps_cofolding.backends.boltz.cv_factory import SINGLE_CV_NAMES
    from tps_cofolding.physics.bias.cv_registry import is_domain_cv_name, is_rmsd_to_state_cv_name
    from tps_cofolding.physics.cv.xtal_pose import coded_xtal_code

    known = {str(c) for c in bias_cvs} | {str(c) for c in aux_names}
    known.update(str(c) for c in SINGLE_CV_NAMES)
    bench = str(benchmark).lower()
    if bench in {"alanine", "ala2", "alanine_dipeptide"}:
        raise ValueError(
            "alanine dipeptide benchmark support was removed from main; "
            "use chignolin or MDD campaigns instead.",
        )
    if bench in {"chignolin", "torchmd_chignolin"}:
        from tps_cofolding.evaluation.chignolin_hill_cvs import HILL_CV_NAMES

        known.update(HILL_CV_NAMES)
    unknown = [
        c
        for c in dump_cvs
        if str(c) not in known
        and not is_rmsd_to_state_cv_name(str(c))
        and not is_domain_cv_name(str(c))
        and coded_xtal_code(str(c)) is None
    ]
    if unknown:
        raise ValueError(
            f"study.fes.dump_cvs has unknown CV name(s) {unknown}; "
            f"known for this study: {sorted(known)} (plus rmsd_to_* and domain_* )",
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
    """Build 2D sample density + OPES-reweighted F/kBT diagnostic dump.

    ``dump_cvs`` may list more than two names (all are stored on samples for
    offline reweighting). Only the first two axes are used for the 2D density
    / reweighted-FES diagnostic panels.
    """
    dump_names = [str(c) for c in dump_cvs]
    stored_names = [str(c) for c in stored_cv_names]
    plot_names = dump_names[:2]
    indices = resolve_dump_cv_indices(plot_names, stored_names)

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

    diag = ess_diagnostics_from_log_weights(bias_kbt)
    coverage = grid_coverage_fraction(
        sample_2d,
        grid_min=(g0_min, g1_min),
        grid_max=(g0_max, g1_max),
    )
    obs_min = (
        float(np.min(sample_2d[:, 0])),
        float(np.min(sample_2d[:, 1])),
    )
    obs_max = (
        float(np.max(sample_2d[:, 0])),
        float(np.max(sample_2d[:, 1])),
    )
    coverage_warning = warn_if_grid_coverage_low(
        coverage,
        observed_min=obs_min,
        observed_max=obs_max,
        grid_min=(g0_min, g1_min),
        grid_max=(g0_max, g1_max),
    )
    if coverage_warning is not None:
        logger.warning("%s", coverage_warning)

    reach = endpoint_reach_diagnostics(
        sample_2d,
        cv_names=plot_names,
        reach_tolerance=0.3,
    )
    if not reach["both_endpoints_reached"]:
        logger.warning(
            "endpoint reach incomplete: min_dist=%s both_reached=%s "
            "span_frac=%.3f crossings=%s (grid_coverage=%.3f still reports box occupancy)",
            reach["min_distance_to_endpoints"],
            reach["both_endpoints_reached"],
            float(reach["observed_span_fraction"]),
            reach["crossing_count"],
            float(coverage),
        )

    return {
        "dump_cvs": dump_names,
        "plot_cvs": plot_names,
        "stored_cv_names": stored_names,
        "grid0": axis0,
        "grid1": axis1,
        "density": density_plot,
        "fes_kbt": fes_2d,
        "n_samples": int(cv.shape[0]),
        "n_total": n,
        "burnin_fraction": float(burnin_fraction),
        "effective_sample_size": float(diag["ess"]),
        "ess_over_n": float(diag["ess_over_n"]),
        "std_bias_kbt": float(diag["std_bias_kbt"]),
        "max_weight_ratio": float(diag["max_weight_ratio"]),
        "post_transient_ess": float(diag["post_transient_ess"]),
        "post_transient_ess_over_n": float(diag["post_transient_ess_over_n"]),
        "grid_coverage_fraction": float(coverage),
        "observed_cv_min": list(obs_min),
        "observed_cv_max": list(obs_max),
        "grid_coverage_warning": coverage_warning,
        "endpoint_reach": reach,
        "both_endpoints_reached": bool(reach["both_endpoints_reached"]),
        "min_distance_to_endpoints": list(reach["min_distance_to_endpoints"]),
        "observed_span_fraction": float(reach["observed_span_fraction"]),
        "crossing_count": int(reach["crossing_count"]),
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

    plot_cvs = payload.get("plot_cvs") or payload["dump_cvs"]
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
    axes[0].set_xlabel(str(plot_cvs[0]))
    axes[0].set_ylabel(str(plot_cvs[1]))
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(
        fes_kbt,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap="viridis",
    )
    axes[1].set_title(r"OPES-reweighted $F/k_{\mathrm{B}}T$ (diagnostic)")
    axes[1].set_xlabel(str(plot_cvs[0]))
    axes[1].set_ylabel(str(plot_cvs[1]))
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    fig.suptitle(
        f"Replica-0 CV dump  n={payload.get('n_samples')}  "
        f"ESS={float(payload.get('effective_sample_size', 0.0)):.1f}  "
        "(diagnostic only)",
        fontsize=11,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_all_replicas_cv_dump_png(path: Path, payload: dict[str, Any]) -> None:
    """Write pooled 8-replica diagnostic PNG (density + reweighted F/kBT)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_cvs = payload.get("plot_cvs") or payload["dump_cvs"]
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
    axes[0].set_title("Pooled sample density (not FES)")
    axes[0].set_xlabel(str(plot_cvs[0]))
    axes[0].set_ylabel(str(plot_cvs[1]))
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(
        fes_kbt,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap="viridis",
    )
    axes[1].set_title(r"Pooled OPES-reweighted $F/k_{\mathrm{B}}T$ (diagnostic)")
    axes[1].set_xlabel(str(plot_cvs[0]))
    axes[1].set_ylabel(str(plot_cvs[1]))
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    n_rep = payload.get("n_replicas", "?")
    ess_n = float(payload.get("ess_over_n_pooled", payload.get("ess_over_n", float("nan"))))
    fig.suptitle(
        f"All-replica CV dump (n={n_rep})  n_pooled={payload.get('n_samples_pooled')}  "
        f"ESS={float(payload.get('effective_sample_size', 0.0)):.1f}  "
        f"ESS/n={ess_n:.4f}  (per-replica-normalized; raw n~8x, ESS<8x)",
        fontsize=10,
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
    tempering_mode: str | None = None,
    kbt0: float = 1.0,
    replica_ladder: Sequence[dict[str, Any]] | None = None,
    bias_sharing: str | None = None,
) -> dict[str, Any]:
    """Pooled + per-replica 2D sample density for multi-replica OneOPES runs.

    ``replica_ladder`` records the resolved ``(gamma, c, bias_scale)`` per rung
    (see :func:`~tps_cofolding.evaluation.tps.replica_config.resolved_replica_ladder`)
    so a later multi-state estimator can rescore samples across rungs without
    re-reading the campaign YAML.

    ``bias_sharing`` is recorded for the same reason.
    :func:`~tps_cofolding.evaluation.tps.oneopes_fes.resolve_pooling_policy`
    needs it alongside ``tempering_mode`` to name the valid SNIS estimator, and
    it used to be absent from the payload -- so a consumer reading only this
    file fell through to the ``global`` default and pooled a ``per_group``
    ladder as if every rung carried equal mass. ``None`` is written when the
    caller does not know, which is deliberately distinguishable from a run that
    really was global.
    """
    rows = filter_replica_samples(samples)
    if not rows:
        raise ValueError("no all-replica samples for CV dump")

    replica_indices = sorted({row.replica_idx for row in rows})
    n_replicas = len(replica_indices)
    by_replica: dict[int, list[ReplicaCVSample]] = {idx: [] for idx in replica_indices}
    for row in rows:
        by_replica[row.replica_idx].append(row)

    mode = tempering_mode
    if mode is None:
        modes = {row.tempering_mode for row in rows if row.tempering_mode}
        if len(modes) == 1:
            mode = next(iter(modes))
    # This is the legacy equal-rung-prior diagnostic (see
    # ``resolve_pooling_policy`` in ``oneopes_fes`` for the statistically
    # valid alternative used by offline analysis). ``normalize`` must drive
    # both the weights and the ESS summary, and the stamped metadata below,
    # consistently -- it used to hardcode ``True`` for the ESS/metadata even
    # on bias-only modes where the primary weights were not normalized.
    normalize = should_normalize_per_replica(mode)
    log_weights = reweight_log_weights_for_samples(
        rows,
        kbt0=float(kbt0),
        tempering_mode=mode,
        normalize_per_replica=normalize,
    )
    ess_meta = reweight_ess_summary(
        rows,
        kbt0=float(kbt0),
        tempering_mode=mode,
        normalize_per_replica=normalize,
    )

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
        log_weights=log_weights,
    )

    per_replica_density: dict[str, list[list[float]]] = {}
    per_replica_counts: dict[str, int] = {}
    per_replica_ess: dict[str, float] = {}
    per_replica_ess_over_n: dict[str, float] = {}
    dump_names = [str(c) for c in dump_cvs]
    indices = resolve_dump_cv_indices(dump_names[:2], [str(c) for c in stored_cv_names])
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
            per_replica_ess[str(idx)] = float("nan")
            per_replica_ess_over_n[str(idx)] = float("nan")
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
        rep_logw = reweight_log_weights_for_samples(
            kept,
            kbt0=float(kbt0),
            tempering_mode=mode,
        )
        rep_diag = ess_diagnostics_from_log_weights(rep_logw)
        per_replica_ess[str(idx)] = float(rep_diag["ess"])
        per_replica_ess_over_n[str(idx)] = float(rep_diag["ess_over_n"])

    return {
        **pooled_payload,
        "scope": "all_replicas",
        "n_replicas": n_replicas,
        "replica_indices": replica_indices,
        "n_samples_total": int(pooled_payload.get("n_total", 0)),
        "n_samples_pooled": int(pooled_payload.get("n_samples", 0)),
        "per_replica_n_samples": per_replica_counts,
        "per_replica_density": per_replica_density,
        "per_replica_ess": per_replica_ess,
        "per_replica_ess_over_n": per_replica_ess_over_n,
        "ess_over_n_pooled": float(ess_meta["ess_over_n_pooled"]),
        "ess_over_n_pooled_raw": float(ess_meta["ess_over_n_pooled_raw"]),
        "ess_over_n_replica0": float(ess_meta["ess_over_n_replica0"]),
        "normalize_per_replica": normalize,
        "tempering_mode": mode,
        "samples": [
            {
                "replica_idx": int(row.replica_idx),
                "walker_idx": int(row.walker_idx),
                "mc_step": int(row.mc_step),
                "cv": list(row.cv),
                "explore_bias_kbt": float(row.explore_bias_kbt),
                "log_path_weight": (
                    None
                    if row.log_path_weight is None
                    else float(row.log_path_weight)
                ),
                "replica_score_scale": (
                    None
                    if row.replica_score_scale is None
                    else float(row.replica_score_scale)
                ),
                "tempering_mode": row.tempering_mode,
                "frozen_bias_kbt": (
                    None
                    if row.frozen_bias_kbt is None
                    else float(row.frozen_bias_kbt)
                ),
                **{
                    name: (
                        None
                        if getattr(row, name) is None
                        else float(getattr(row, name))
                    )
                    for name in PATH_STAT_FIELDS
                },
            }
            for row in rows
        ],
        "replica_ladder": list(replica_ladder) if replica_ladder else None,
        "bias_sharing": None if bias_sharing is None else str(bias_sharing),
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
    out_png: Path | None = None,
    dump_cvs: Sequence[str],
    stored_cv_names: Sequence[str],
    fes_cfg: dict[str, Any],
    bias_sigma: Any = 0.2,
    tempering_mode: str | None = None,
    kbt0: float = 1.0,
    replica_ladder: Sequence[dict[str, Any]] | None = None,
    bias_sharing: str | None = None,
) -> dict[str, Any] | None:
    """Write the pooled all-replica CV dump, given samples and two dump CVs.

    Writes whenever there is anything to write. This used to be gated on a
    caller-supplied ``n_replicas > 1``, which the two callers in
    ``studies.oneopes`` answered differently -- the checkpoint hook passed the
    flat walker count while the end-of-run call passed the rung-group count, so
    a single-rung run got the dump in every generation directory but never at
    the run root. The count could not settle the question either way, because
    :func:`compute_all_replicas_cv_dump` derives its own rung count from the
    rows and the parameter never reached the payload.

    Rung count is the wrong test regardless. What this file uniquely carries is
    the raw per-sample rows, including the path statistics that post-hoc
    reweighting needs; ``replica0_cv_dump.json`` holds densities only, and an
    unbiased run has no deposit journal to fall back on. Pooling a single rung
    is the identity, so a one-rung dump is well defined and reports
    ``n_replicas == 1``.
    """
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
            tempering_mode=tempering_mode,
            kbt0=float(kbt0),
            replica_ladder=replica_ladder,
            bias_sharing=bias_sharing,
        )
        write_all_replicas_cv_dump_json(out_json, payload)
        logger.info(
            "All-replica CV dump JSON: %s n_replicas=%s n_pooled=%s ess=%.2f "
            "ess/n=%.4f dump_cvs=%s",
            out_json,
            payload.get("n_replicas"),
            payload.get("n_samples_pooled"),
            float(payload.get("effective_sample_size", 0.0)),
            float(payload.get("ess_over_n_pooled", payload.get("ess_over_n", float("nan")))),
            list(dump_cvs),
        )
        if out_png is not None:
            write_all_replicas_cv_dump_png(out_png, payload)
            logger.info("All-replica CV dump PNG: %s", out_png)
        return payload
    except Exception as exc:
        logger.warning("All-replica CV dump failed: %s", exc)
        return None
