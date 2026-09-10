#!/usr/bin/env python3
"""Four OneOPES FES estimators from a live MW shoot-EDM run.

Methods (see ``docs/opes_postprocessing.md``):

* ``per_replica`` — all-rung normalized (equal-rung prior)
* ``opes`` — SNIS (``opes_global``: all rungs, Girsanov + ``bias_scale``)
* ``state`` — live OPES bank via ``FES_from_State`` (``TorchOPESBias``
  centers, widths, and heights). Histogram panels still follow
  ``--replica-idx-max``.
* ``mbar`` — multi-state mixture on the recorded ladder

Example::

    pixi run python scripts/plot_shoot_edm_four_fes.py \\
        outputs/tube_mw_mek1_alpha_scan/a05_pace1_geom_pergroup_shoot_edm
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from scipy.interpolate import UnivariateSpline
from scipy.ndimage import label as ndimage_label

from tps_cofolding.evaluation.fes_histogram import compute_fes_1d, compute_fes_2d
from tps_cofolding.evaluation.fes_smoothing import compute_fes_1d_kde, compute_fes_2d_kde
from tps_cofolding.evaluation.tps.deposit_journal import (
    journal_height_scales,
    journal_kernel_fes_2d,
    load_deposit_journal_jsonl,
    records_from_payload,
    records_from_samples,
)
from tps_cofolding.evaluation.tps.oneopes_checkpoint import (
    load_bias_graph_from_checkpoint_payload,
)
from tps_cofolding.evaluation.tps.oneopes_fes import (
    compute_replica0_reweight_fes,
    filter_replica_samples,
    mbar_analysis_log_weights,
    reweight_log_weights_pooled,
    write_pooled_reweight_fes,
)
from tps_cofolding.evaluation.tps.opes_fes_estimate import estimate_opes_kernel_fes
from tps_cofolding.physics.bias.checkpoint import (
    group_of_replica_from_bias_graph,
    restore_bias_graph_checkpoint,
)
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.bias.opes_postprocess.fes_reweight import fes_reweight_grid_kbt
from tps_cofolding.physics.bias.opes_postprocess.fes_state import meshgrid_2d

SAMPLE_DENSITIES = ("plumed", "histogram", "scott")
FIT_AXES_CHOICES = ("significant", "all", "balanced")
BALANCED_WINDOW = (0.0, 2.0)
BALANCED_FES_VMAX_KBT = 100.0
HIST_N_BINS_MIN = 8
HIST_N_BINS_MAX = 24
SCOTT_HIST_FACTOR = 3.5
N_BLOCKS_DEFAULT = 5

logger = logging.getLogger(__name__)

KBT = 2.4943398
SNIS_POLICY = "opes_global"
SNIS_LABEL = "SNIS (opes_global)"
STATE_SNIS_LABEL = "STATE (SNIS)"
STATE_LIVE_LABEL = "STATE (live kernels)"
STATE_HEIGHT_RULES = (
    "live",
    "snis",
    "mbar",
    "equal_rung",
    "path_weight",
    "vanilla",
    "snis_samples",
)
STATE_KERNEL_LABELS = {
    "live": STATE_LIVE_LABEL,
    "snis": "STATE (SNIS kernels)",
    "mbar": "STATE (MBAR kernels)",
    "equal_rung": "STATE (equal-rung kernels)",
    "path_weight": "STATE (path-weight kernels)",
    "vanilla": "STATE (vanilla kernels)",
    "snis_samples": STATE_SNIS_LABEL,
}
JOURNAL_HEIGHT_RULES = frozenset({"snis", "mbar", "equal_rung", "path_weight", "vanilla"})
N_BINS_1D = 100
N_BINS_2D = 80
N_BINS_KERNEL_2D = 160
FES_VMAX_KBT = 1000.0
FES_CONTOUR_STEP = 5.0
MAX_SCATTER = 2500
OVERLAY_STATE_KERNELS = True
KERNEL_OVERLAY_SIZE = 6.0
KERNEL_OVERLAY_ALPHA = 0.1
_STEP_RE = re.compile(r"step_0*(\d+)")


@dataclass(frozen=True)
class FourFesSpec:
    """Plot axes for the first two dumped CVs."""

    cv_x: str
    cv_y: str
    ix: int
    iy: int
    grid_x: tuple[float, float]
    grid_y: tuple[float, float]
    sigma_1d: float
    sigma_2d: tuple[float, float]
    burnin: float
    n_bins_1d: int = N_BINS_1D
    n_bins_2d: int = N_BINS_2D
    n_bins_kernel_2d: int = N_BINS_KERNEL_2D

    @property
    def xlabel(self) -> str:
        return self.cv_x.replace("_", " ")

    @property
    def ylabel(self) -> str:
        return self.cv_y.replace("_", " ")


# Blog basins are quoted in Å. OneOPES dumps store ligand_rmsd in nm.
BLOG_B0_RMSD_A = 0.2
BLOG_B12_RMSD_LO_A = 0.3
BLOG_B12_RMSD_HI_A = 0.8
NM_TO_ANGSTROM = 10.0


def rmsd_basin_occupancy(rmsd_nm: Any) -> dict[str, Any]:
    """Blog-scale RMSD occupancy from OneOPES dump values (nm).

    B0 is RMSD < 0.2 Å; B1/B2 occupy 0.3–0.8 Å. Returns Å-unit extrema so the
    gate can be compared directly to the published basins.
    """
    values_nm = np.asarray(rmsd_nm, dtype=np.float64).ravel()
    finite = values_nm[np.isfinite(values_nm)]
    empty: dict[str, Any] = {
        "n": 0,
        "frac_b0": 0.0,
        "frac_b12": 0.0,
        "occupied_b0": False,
        "occupied_b12": False,
        "gate_passed": False,
        "min_rmsd_a": None,
        "median_rmsd_a": None,
    }
    if finite.size == 0:
        return empty
    rmsd_a = finite * NM_TO_ANGSTROM
    n = int(rmsd_a.size)
    frac_b0 = float(np.mean(rmsd_a < BLOG_B0_RMSD_A))
    frac_b12 = float(
        np.mean((rmsd_a >= BLOG_B12_RMSD_LO_A) & (rmsd_a <= BLOG_B12_RMSD_HI_A))
    )
    occupied_b0 = frac_b0 > 0.0
    occupied_b12 = frac_b12 > 0.0
    return {
        "n": n,
        "frac_b0": frac_b0,
        "frac_b12": frac_b12,
        "occupied_b0": occupied_b0,
        "occupied_b12": occupied_b12,
        "gate_passed": bool(occupied_b0 and occupied_b12),
        "min_rmsd_a": float(np.min(rmsd_a)),
        "median_rmsd_a": float(np.median(rmsd_a)),
    }


def sample_density_warnings(spec: FourFesSpec, n_bins: int) -> list[str]:
    """Warn when dump_sigma is narrower than one grid bin (needle FES)."""
    warnings: list[str] = []
    n = max(1, int(n_bins))
    bin_x = (float(spec.grid_x[1]) - float(spec.grid_x[0])) / float(n)
    bin_y = (float(spec.grid_y[1]) - float(spec.grid_y[0])) / float(n)
    sig_x, sig_y = float(spec.sigma_2d[0]), float(spec.sigma_2d[1])
    if sig_x < bin_x or sig_y < bin_y:
        warnings.append(
            f"dump_sigma ({sig_x:.4g}, {sig_y:.4g}) nm is narrower than one "
            f"grid bin ({bin_x:.4g}, {bin_y:.4g}) nm; PLUMED KDE will needle. "
            "Use --sample-density histogram or scott."
        )
    return warnings


def block_average_summary_from_fes(
    fes: dict[str, Any],
    *,
    kbt: float = KBT,
) -> dict[str, Any]:
    """Collapse ``fes_reweight_block_average`` arrays to summary scalars."""
    err = fes.get("fes_block_err_kj_mol")
    if err is None:
        return {}
    err_arr = np.asarray(err, dtype=np.float64).ravel()
    if err_arr.size == 0 or not np.isfinite(err_arr).any():
        return {}
    finite = err_arr[np.isfinite(err_arr)]
    return {
        "n_blocks": fes.get("n_blocks"),
        "block_ess": fes.get("block_effective_sample_size"),
        "block_err_median_kbt": float(np.median(finite) / float(kbt)),
        "block_err_max_kbt": float(np.max(finite) / float(kbt)),
    }


def shared_axis_from_spans(
    spans: list[tuple[float, float]] | tuple[tuple[float, float], ...],
    *,
    pad_frac: float = 0.20,
) -> tuple[float, float]:
    """Union of ``(lo, hi)`` intervals, then pad each side by ``pad_frac`` of the span."""
    if not spans:
        raise ValueError("shared_axis_from_spans needs at least one span")
    lo = min(float(span[0]) for span in spans)
    hi = max(float(span[1]) for span in spans)
    span = max(hi - lo, 1.0e-12)
    pad = float(pad_frac) * span
    return lo - pad, hi + pad


def fes_surface_span(
    x: Any,
    y: Any,
    fes: Any,
    *,
    vmax: float,
    keep: str = "all",
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Axis span of cells with finite ``F <= vmax`` on a ``(ny, nx)`` surface.

    ``keep="primary"`` keeps only the connected component that contains the
    global minimum, so far-rung islands do not stretch the display mesh.
    """
    axis_x = np.asarray(x, dtype=np.float64).ravel()
    axis_y = np.asarray(y, dtype=np.float64).ravel()
    surface = np.asarray(fes, dtype=np.float64)
    if surface.ndim != 2:
        raise ValueError(f"fes must be 2-D; got {surface.shape}")
    mask = np.isfinite(surface) & (surface <= float(vmax))
    if not np.any(mask):
        raise ValueError(f"no finite FES cells at or below vmax={vmax}")
    name = str(keep).strip().lower()
    if name == "primary":
        labeled, n_comp = ndimage_label(mask)
        if n_comp < 1:
            raise ValueError(f"no finite FES cells at or below vmax={vmax}")
        iy0, ix0 = np.unravel_index(
            int(np.nanargmin(np.where(mask, surface, np.inf))),
            surface.shape,
        )
        mask = labeled == labeled[int(iy0), int(ix0)]
    elif name != "all":
        raise ValueError(f"keep must be 'all' or 'primary', got {keep!r}")
    iy, ix = np.where(mask)
    return (
        (float(np.min(axis_x[ix])), float(np.max(axis_x[ix]))),
        (float(np.min(axis_y[iy])), float(np.max(axis_y[iy]))),
    )


def shared_fes_surface_span(
    panels: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    *,
    vmax: float,
    pad_frac: float = 0.20,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Padded union of ``F <= vmax`` spans across STATE panels."""
    spans_x: list[tuple[float, float]] = []
    spans_y: list[tuple[float, float]] = []
    for _label, x, y, fes, _xy in panels:
        grid_x, grid_y = fes_surface_span(x, y, fes, vmax=vmax, keep="primary")
        spans_x.append(grid_x)
        spans_y.append(grid_y)
    return (
        shared_axis_from_spans(spans_x, pad_frac=pad_frac),
        shared_axis_from_spans(spans_y, pad_frac=pad_frac),
    )


def _ensure_min_span(
    bounds: tuple[float, float],
    min_span: float,
) -> tuple[float, float]:
    """Widen ``(lo, hi)`` about its midpoint until the width is ``min_span``."""
    lo, hi = float(bounds[0]), float(bounds[1])
    span = max(hi - lo, 0.0)
    need = max(float(min_span), 0.0)
    if span >= need:
        return lo, hi
    mid = 0.5 * (lo + hi)
    half = 0.5 * need
    return mid - half, mid + half


def cutoff_span_from_kernels(
    centers: Any,
    heights: Any,
    sigmas: Any,
    *,
    vmax: float,
    pad_frac: float = 0.20,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """CV box around the dominant well at ``F <= vmax``, ignoring far islands.

    A kernel centre at height ``h`` sits at ``F/kBT = -log(h/hmax)``. The
    well radius is the dominant Gaussian's ``σ √(2 vmax)``, plus nearby
    kernels that are themselves below the cutoff.
    """
    xy = np.asarray(centers, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[0] == 0 or xy.shape[1] < 2:
        raise ValueError(f"centers must be (n, >=2); got {xy.shape}")
    xy = xy[:, :2]
    h = np.asarray(heights, dtype=np.float64).ravel()
    sig = np.asarray(sigmas, dtype=np.float64)
    if sig.ndim == 1:
        sig = np.repeat(sig.reshape(-1, 1), 2, axis=1)
    sig = np.clip(sig[:, :2], 1.0e-12, None)
    if h.size != xy.shape[0] or sig.shape[0] != xy.shape[0]:
        raise ValueError("centers, heights, and sigmas must share the same length")
    hmax = float(np.max(h))
    if hmax <= 0.0:
        raise ValueError("cutoff_span_from_kernels needs a positive height")
    fes_c = -np.log(np.clip(h / hmax, 1.0e-300, 1.0))
    i0 = int(np.argmin(fes_c))
    half = sig[i0] * np.sqrt(2.0 * max(float(vmax), 0.0))
    near = np.all(np.abs(xy - xy[i0]) <= (half + 4.0 * sig[i0]), axis=1)
    near &= fes_c <= float(vmax)
    if not np.any(near):
        near[i0] = True
    lo = np.min(xy[near] - 2.0 * sig[near], axis=0)
    hi = np.max(xy[near] + 2.0 * sig[near], axis=0)
    return (
        shared_axis_from_spans([(float(lo[0]), float(hi[0]))], pad_frac=pad_frac),
        shared_axis_from_spans([(float(lo[1]), float(hi[1]))], pad_frac=pad_frac),
    )


def cutoff_mesh_from_fes(
    x: Any,
    y: Any,
    fes: Any,
    *,
    vmax: float,
    n_grid: int,
    pad_frac: float = 0.20,
    min_span_x: float = 0.0,
    min_span_y: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float], tuple[float, float]]:
    """Fine linspace on the padded ``F <= vmax`` box of a scout surface."""
    grid_x, grid_y = fes_surface_span(x, y, fes, vmax=vmax, keep="primary")
    grid_x = _ensure_min_span(grid_x, min_span_x)
    grid_y = _ensure_min_span(grid_y, min_span_y)
    grid_x = shared_axis_from_spans([grid_x], pad_frac=pad_frac)
    grid_y = shared_axis_from_spans([grid_y], pad_frac=pad_frac)
    n = max(int(n_grid), 2)
    axis_x = np.linspace(grid_x[0], grid_x[1], n)
    axis_y = np.linspace(grid_y[0], grid_y[1], n)
    return axis_x, axis_y, grid_x, grid_y


def refine_spec_to_cutoff_mesh(
    spec: FourFesSpec,
    x: Any,
    y: Any,
    fes: Any,
    *,
    vmax: float,
    n_grid: int | None = None,
    pad_frac: float = 0.20,
) -> FourFesSpec:
    """Crop ``spec`` to ``F <= vmax`` and keep the kernel bin count on that box."""
    n = int(spec.n_bins_kernel_2d if n_grid is None else n_grid)
    min_x = 4.0 * float(spec.sigma_2d[0])
    min_y = 4.0 * float(spec.sigma_2d[1])
    _axis_x, _axis_y, grid_x, grid_y = cutoff_mesh_from_fes(
        x,
        y,
        fes,
        vmax=vmax,
        n_grid=n,
        pad_frac=pad_frac,
        min_span_x=min_x,
        min_span_y=min_y,
    )
    return replace(
        spec,
        grid_x=grid_x,
        grid_y=grid_y,
        n_bins_kernel_2d=n,
        n_bins_2d=n,
    )


def axis_bounds_from_values(
    values: Any,
    *,
    pad_frac: float = 0.08,
    min_pad: float = 0.0,
    fallback: tuple[float, float] | None = None,
) -> tuple[float, float]:
    """Inclusive axis from finite values, padded by ``pad_frac`` of the span."""
    finite = np.asarray(values, dtype=np.float64).ravel()
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        if fallback is None:
            raise ValueError("no finite values for axis bounds")
        return float(fallback[0]), float(fallback[1])
    lo = float(np.min(finite))
    hi = float(np.max(finite))
    span = max(hi - lo, float(min_pad), 1e-12)
    pad = max(float(pad_frac) * span, float(min_pad))
    return lo - pad, hi + pad


def fit_spec_to_points(
    spec: FourFesSpec,
    points: Any,
    *,
    pad_frac: float = 0.08,
) -> FourFesSpec:
    """Replace dump grids with the span of ``points`` plus padding and σ/2."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 2:
        raise ValueError(f"points must be (n, >=2); got {pts.shape}")
    grid_x = axis_bounds_from_values(
        pts[:, 0],
        pad_frac=pad_frac,
        min_pad=0.5 * float(spec.sigma_2d[0]),
        fallback=spec.grid_x,
    )
    grid_y = axis_bounds_from_values(
        pts[:, 1],
        pad_frac=pad_frac,
        min_pad=0.5 * float(spec.sigma_2d[1]),
        fallback=spec.grid_y,
    )
    return replace(spec, grid_x=grid_x, grid_y=grid_y)


def clip_spec_to_balanced_window(spec: FourFesSpec) -> FourFesSpec:
    """Cap evaluation axes to the literature ligand-binding box ``[0, 2]`` nm."""
    box = (float(BALANCED_WINDOW[0]), float(BALANCED_WINDOW[1]))
    return replace(spec, grid_x=box, grid_y=box)


def balanced_plot_limits(
    panels: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    *,
    vmax: float = BALANCED_FES_VMAX_KBT,
    window: tuple[float, float] = BALANCED_WINDOW,
    pad_frac: float = 0.08,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Shared axis limits for balanced mode: max extent with ``F <= vmax``.

    The span is the padded union of every panel's ``F <= vmax`` primary basin,
    then clipped to ``window`` (typically ``[0, 2]`` nm). Panels with no cells
    at or below ``vmax`` are skipped.
    """
    lo, hi = float(window[0]), float(window[1])
    spans_x: list[tuple[float, float]] = []
    spans_y: list[tuple[float, float]] = []
    for _label, x, y, fes, _xy in panels:
        try:
            grid_x, grid_y = fes_surface_span(
                x, y, fes, vmax=float(vmax), keep="primary",
            )
        except ValueError:
            continue
        spans_x.append(grid_x)
        spans_y.append(grid_y)
    if not spans_x:
        return (lo, hi), (lo, hi)
    grid_x = shared_axis_from_spans(spans_x, pad_frac=float(pad_frac))
    grid_y = shared_axis_from_spans(spans_y, pad_frac=float(pad_frac))
    return (
        (max(lo, float(grid_x[0])), min(hi, float(grid_x[1]))),
        (max(lo, float(grid_y[0])), min(hi, float(grid_y[1]))),
    )


def state_bank_groups(*, replica_idx_max: int | None = None) -> list[int]:
    """Shared Explore STATE is always the group-0 bank."""
    del replica_idx_max
    return [0]


def state_kernel_label(rule: str) -> str:
    """Panel title for a STATE height rule."""
    name = str(rule).strip().lower()
    if name not in STATE_KERNEL_LABELS:
        raise ValueError(f"unknown STATE height rule {rule!r}")
    return STATE_KERNEL_LABELS[name]


def resolve_state_height_rule(
    requested: str | None,
    *,
    has_journal: bool,
) -> tuple[str, bool]:
    """Pick a STATE rule. The default is the live OPES bank."""
    name = None if requested is None else str(requested).strip().lower()
    if name in (None, "", "auto", "live"):
        return "live", False
    if name not in STATE_HEIGHT_RULES:
        raise ValueError(
            f"state_height_rule must be one of {STATE_HEIGHT_RULES}, got {requested!r}",
        )
    if name in JOURNAL_HEIGHT_RULES and not has_journal:
        raise ValueError(
            f"STATE height rule {name!r} needs a deposit journal",
        )
    return name, False


def load_run_deposit_journal(
    *,
    state_pt: Path,
    payload: dict[str, Any],
) -> list[Any]:
    """Load ``deposit_journal.jsonl`` beside ``state.pt``, else the payload list."""
    sidecar = Path(state_pt).parent / "deposit_journal.jsonl"
    if sidecar.is_file():
        return load_deposit_journal_jsonl(sidecar)
    return records_from_payload(payload.get("deposit_journal") or [])


def burnin_deposit_records(
    records: list[Any],
    *,
    burnin_fraction: float,
) -> list[Any]:
    """Drop the first ``burnin_fraction`` of each rung's deposits by ``mc_step``.

    Matches sample-estimator burn-in (``_post_burnin_indices``): each
    ``replica_idx`` is ordered by ``mc_step``, then the leading fraction is
    discarded. Walker multiplicity at a shared step is kept together.
    """
    recs = list(records)
    if not recs:
        return recs
    frac = float(burnin_fraction)
    if frac <= 0.0:
        return recs
    by_replica: dict[int, list[int]] = {}
    for i, rec in enumerate(recs):
        by_replica.setdefault(int(rec.replica_idx), []).append(i)
    kept: list[int] = []
    for indices in by_replica.values():
        ordered = sorted(indices, key=lambda i: int(recs[i].mc_step))
        n = len(ordered)
        start = min(n, max(0, int(math.ceil(frac * n))))
        kept.extend(ordered[start:])
    kept.sort()
    return [recs[i] for i in kept]


def _journal_mixture_fes_1d(
    records: list[Any],
    heights: np.ndarray,
    axis: np.ndarray,
) -> np.ndarray:
    """1-D unmerged mixture along the first journaled CV."""
    centers = np.asarray([float(rec.cv[0]) for rec in records], dtype=np.float64)
    sigmas = np.asarray(
        [float(rec.sigma[0]) if rec.sigma else 1.0 for rec in records],
        dtype=np.float64,
    )
    sigmas = np.clip(sigmas, 1.0e-300, None)
    delta = (axis.reshape(-1, 1) - centers.reshape(1, -1)) / sigmas.reshape(1, -1)
    raw = np.exp(-0.5 * delta * delta) @ np.asarray(heights, dtype=np.float64)
    raw = np.maximum(raw, np.finfo(np.float64).tiny)
    return -np.log(raw / float(np.max(raw)))


def journal_state_payload(
    records: list[Any],
    spec: FourFesSpec,
    *,
    rule: str,
    vmax_kbt: float | None = None,
    heights: np.ndarray | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    """2-D + 1-D journal-mixture FES in the STATE payload shape.

    When ``vmax_kbt`` is set, a scout surface on ``spec`` is cropped to
    ``F <= vmax`` and the mixture is re-evaluated on that fine mesh.
    """
    n_grid = int(spec.n_bins_kernel_2d)
    axis_x = np.linspace(spec.grid_x[0], spec.grid_x[1], n_grid)
    axis_y = np.linspace(spec.grid_y[0], spec.grid_y[1], n_grid)
    fes_2d, centers, heights = journal_kernel_fes_2d(
        records, rule, axis_x, axis_y, kbt=KBT, heights=heights,
    )
    if vmax_kbt is not None:
        spec = refine_spec_to_cutoff_mesh(
            spec, axis_x, axis_y, fes_2d, vmax=float(vmax_kbt),
        )
        n_grid = int(spec.n_bins_kernel_2d)
        axis_x = np.linspace(spec.grid_x[0], spec.grid_x[1], n_grid)
        axis_y = np.linspace(spec.grid_y[0], spec.grid_y[1], n_grid)
        fes_2d, centers, heights = journal_kernel_fes_2d(
            records, rule, axis_x, axis_y, kbt=KBT, heights=heights,
        )
    axis_1d = np.linspace(spec.grid_x[0], spec.grid_x[1], int(spec.n_bins_1d))
    fes_1d = _journal_mixture_fes_1d(records, heights, axis_1d)
    return {
        "grid_cv": axis_1d.tolist(),
        "fes_kbt": fes_1d.tolist(),
        "fes_kj_mol": (fes_1d * KBT).tolist(),
        "estimator": "journal_state",
        "n_kernels": int(centers.shape[0]),
        "n_deposits": len(records),
        "kbt": KBT,
        "method": "journal_state",
        "height_rule": str(rule),
        "fes_2d_kbt": fes_2d,
        "x_centres": axis_x,
        "y_centres": axis_y,
    }, centers


def dump_sigma_tuple(dump: dict[str, Any]) -> tuple[float, ...]:
    """Dump SIGMA as a 2-vector for approximate sample-to-journal backfill."""
    raw = dump.get("sigma") or [0.05, 0.05]
    vals = [float(v) for v in raw]
    if len(vals) < 2:
        vals = vals + [vals[0] if vals else 0.05]
    return (vals[0], vals[1])


def ladder_scale_by_replica(dump: dict[str, Any], key: str) -> dict[int, float]:
    """Rung map for ``gamma`` / ``c`` / ``score_scale`` / ``noise_scale``."""
    aliases = {
        "score_scale": ("score_scale", "gamma"),
        "noise_scale": ("noise_scale", "c"),
        "bias_scale": ("bias_scale",),
    }
    names = aliases.get(key, (key,))
    out: dict[int, float] = {}
    for rung in dump.get("replica_ladder") or []:
        if "replica_idx" not in rung:
            continue
        for name in names:
            if name in rung:
                out[int(rung["replica_idx"])] = float(rung[name])
                break
    return out


STATE_KERNEL_HEIGHT_RELMIN = 1.0e-8


def state_axis_xy(
    centers: Any,
    heights: Any,
    *,
    fit_from: str = "significant",
    rel_min: float = STATE_KERNEL_HEIGHT_RELMIN,
) -> np.ndarray:
    """Centers used to set the STATE box: significant SNIS mass, or every rung."""
    name = str(fit_from).strip().lower()
    if name == "all":
        xy = np.asarray(centers, dtype=np.float64)
        if xy.ndim != 2 or xy.shape[0] == 0:
            return np.zeros((0, 2), dtype=np.float64)
        return xy[:, :2]
    if name != "significant":
        raise ValueError(f"fit_from must be 'significant' or 'all', got {fit_from!r}")
    return significant_kernel_xy(centers, heights, rel_min=rel_min)


def significant_kernel_xy(
    centers: Any,
    heights: Any,
    *,
    rel_min: float = STATE_KERNEL_HEIGHT_RELMIN,
) -> np.ndarray:
    """Keep kernel centers whose height is at least ``rel_min`` of the max.

    Path-weight deposits on hot rungs often land at 1e-11 of the well height.
    Those centers stretch the STATE axes but do not appear on ``FES_from_State``.
    """
    xy = np.asarray(centers, dtype=np.float64)
    h = np.asarray(heights, dtype=np.float64).ravel()
    if xy.ndim != 2 or xy.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float64)
    if h.size != xy.shape[0]:
        raise ValueError(f"heights length {h.size} != n_kernels {xy.shape[0]}")
    peak = float(np.max(h)) if h.size else 0.0
    if peak <= 0.0:
        return xy[:, :2]
    keep = h >= float(rel_min) * peak
    if not np.any(keep):
        return xy[:, :2]
    return xy[keep, :2]


def split_plot_specs(
    spec: FourFesSpec,
    sample_xy: Any,
    kernel_xy: Any,
) -> tuple[FourFesSpec, FourFesSpec]:
    """Histogram axes from samples; STATE axes from shared-bank kernel centers."""
    samples = np.asarray(sample_xy, dtype=np.float64)
    kernels = np.asarray(kernel_xy, dtype=np.float64)
    spec_hist = spec if samples.size == 0 else fit_spec_to_points(spec, samples)
    if kernels.size == 0:
        return spec_hist, spec_hist
    return spec_hist, fit_spec_to_points(spec, kernels)


def grid_bounds_from_centers(centers: Any) -> tuple[float, float]:
    """Convert evenly spaced bin centres to inclusive axis edges."""
    values = np.asarray(centers, dtype=np.float64).ravel()
    if values.size < 2:
        raise ValueError(f"need at least two bin centres; got {values.size}")
    width = float(values[1] - values[0])
    if width <= 0.0:
        raise ValueError(f"bin centres must increase; first step={width}")
    return float(values[0] - 0.5 * width), float(values[-1] + 0.5 * width)


def resolve_four_fes_spec(dump: dict[str, Any]) -> FourFesSpec:
    """Read 2-D plot axes from a pooled CV dump (first two ``dump_cvs``)."""
    names = [str(name) for name in (dump.get("dump_cvs") or [])]
    if len(names) < 2:
        raise ValueError("dump_cvs must list at least two collective variables")
    grid0 = dump.get("grid0")
    grid1 = dump.get("grid1")
    if grid0 is None or grid1 is None:
        raise ValueError("dump is missing grid0/grid1")
    sigma = [float(v) for v in (dump.get("sigma") or (0.15, 0.15))]
    if len(sigma) < 2:
        sigma = [sigma[0], sigma[0]]
    burnin = float(dump.get("burnin_fraction", 0.4))
    return FourFesSpec(
        cv_x=names[0],
        cv_y=names[1],
        ix=0,
        iy=1,
        grid_x=grid_bounds_from_centers(grid0),
        grid_y=grid_bounds_from_centers(grid1),
        sigma_1d=float(sigma[0]),
        sigma_2d=(float(sigma[0]), float(sigma[1])),
        burnin=burnin,
    )


def cell_title(run_dir: Path) -> str:
    """``system/config`` for class-ladder cells, otherwise the run directory name."""
    path = Path(run_dir)
    if path.parent.name and path.parent.name != path.anchor:
        return f"{path.parent.name}/{path.name}"
    return path.name


def bias_scale_by_replica(dump: dict[str, Any]) -> dict[int, float]:
    """Rung ``bias_scale`` map from a CV dump's ``replica_ladder``."""
    ladder = dump.get("replica_ladder") or []
    return {
        int(rung["replica_idx"]): float(rung.get("bias_scale", 1.0))
        for rung in ladder
        if "replica_idx" in rung
    }


def fes_scale_max(values: Any) -> float | None:
    """Largest finite FES value, or ``None`` when the array is empty."""
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return None
    return float(np.max(finite))


def panel_vmax(values: Any, *, cap: float = FES_VMAX_KBT) -> float:
    """Color-scale ceiling for one panel: that surface's peak, capped."""
    peak = fes_scale_max(values)
    if peak is None or peak <= 0.0:
        return float(cap)
    return float(min(float(cap), peak))


def _positive_weights(log_w: Any) -> np.ndarray:
    """Finite ``exp(log w)`` after subtracting the max (overflow-safe)."""
    log_arr = np.asarray(log_w, dtype=np.float64).ravel()
    weights = np.zeros(log_arr.shape[0], dtype=np.float64)
    finite = np.isfinite(log_arr)
    if not np.any(finite):
        raise ValueError("no finite log-weights")
    shifted = log_arr[finite] - float(np.max(log_arr[finite]))
    weights[finite] = np.exp(shifted)
    return weights


def weighted_fes_histogram_1d(
    cv: Any,
    log_w: Any,
    *,
    grid_min: float,
    grid_max: float,
    n_bins: int,
) -> tuple[np.ndarray, np.ndarray]:
    """MBAR/SNIS weights → 1-D histogram FES in ``k_B T`` (pymbar default)."""
    return compute_fes_1d(
        np.asarray(cv, dtype=np.float64).ravel(),
        _positive_weights(log_w),
        n_bins=int(n_bins),
        kbt=1.0,
        value_min=float(grid_min),
        value_max=float(grid_max),
    )


def weighted_fes_kde_1d(
    cv: Any,
    log_w: Any,
    *,
    grid_min: float,
    grid_max: float,
    n_bins: int,
) -> tuple[np.ndarray, np.ndarray]:
    """MBAR/SNIS weights → 1-D Scott-rule Gaussian KDE FES in ``k_B T``."""
    return compute_fes_1d_kde(
        np.asarray(cv, dtype=np.float64).ravel(),
        _positive_weights(log_w),
        n_bins=int(n_bins),
        kbt=1.0,
        bw_method="scott",
        value_min=float(grid_min),
        value_max=float(grid_max),
    )


def weighted_fes_plumed_kde_1d(
    cv: Any,
    log_w: Any,
    *,
    grid_min: float,
    grid_max: float,
    n_bins: int,
    sigma: float,
) -> tuple[np.ndarray, np.ndarray]:
    """PLUMED ``FES_from_Reweighting`` kernel with a fixed bandwidth."""
    grid = np.linspace(float(grid_min), float(grid_max), int(n_bins))
    fes = fes_reweight_grid_kbt(
        torch.as_tensor(grid.reshape(-1, 1), dtype=torch.float64),
        torch.as_tensor(np.asarray(cv, dtype=np.float64).reshape(-1, 1), dtype=torch.float64),
        torch.as_tensor(np.asarray(log_w, dtype=np.float64).ravel(), dtype=torch.float64),
        torch.as_tensor([float(sigma)], dtype=torch.float64),
        mintozero=True,
    )
    return grid, fes.detach().cpu().numpy()


def weighted_fes_spline_1d(
    cv: Any,
    log_w: Any,
    *,
    grid_min: float,
    grid_max: float,
    n_bins: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Cubic smoothing spline of the 1-D histogram FES (pymbar spline is 1-D)."""
    x, fes_h = weighted_fes_histogram_1d(
        cv, log_w, grid_min=grid_min, grid_max=grid_max, n_bins=n_bins,
    )
    ok = np.isfinite(fes_h)
    if int(np.count_nonzero(ok)) < 4:
        return x, fes_h
    spline = UnivariateSpline(x[ok], fes_h[ok], k=3, s=float(np.count_nonzero(ok)))
    fes = np.asarray(spline(x), dtype=np.float64)
    fes = np.where((x >= x[ok][0]) & (x <= x[ok][-1]), fes, np.nan)
    finite = np.isfinite(fes)
    if np.any(finite):
        fes = fes - float(np.min(fes[finite]))
    return x, fes


def weighted_fes_histogram_2d(
    cv: Any,
    log_w: Any,
    spec: FourFesSpec,
    *,
    n_bins_x: int | None = None,
    n_bins_y: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Weighted 2-D histogram FES and the cell edges used to draw the mesh."""
    pts = np.asarray(cv, dtype=np.float64)
    weights = _positive_weights(log_w)
    if n_bins_x is None:
        n_bins_x = adaptive_histogram_n_bins(
            pts[:, 0], weights, lo=float(spec.grid_x[0]), hi=float(spec.grid_x[1]),
        )
    if n_bins_y is None:
        n_bins_y = adaptive_histogram_n_bins(
            pts[:, 1], weights, lo=float(spec.grid_y[0]), hi=float(spec.grid_y[1]),
        )
    x, y, fes = compute_fes_2d(
        pts[:, 0],
        pts[:, 1],
        weights,
        n_bins_x=int(n_bins_x),
        n_bins_y=int(n_bins_y),
        kbt=1.0,
        x_min=float(spec.grid_x[0]),
        x_max=float(spec.grid_x[1]),
        y_min=float(spec.grid_y[0]),
        y_max=float(spec.grid_y[1]),
    )
    x_edges = histogram_bin_edges(spec.grid_x[0], spec.grid_x[1], int(n_bins_x))
    y_edges = histogram_bin_edges(spec.grid_y[0], spec.grid_y[1], int(n_bins_y))
    return x, y, fes, x_edges, y_edges


def shared_adaptive_histogram_mesh(
    cv: Any,
    spec: FourFesSpec,
) -> tuple[int, int, np.ndarray, np.ndarray]:
    """Scott bin counts from the unweighted sample cloud so panels share one mesh."""
    pts = np.asarray(cv, dtype=np.float64)
    weights = np.ones(pts.shape[0], dtype=np.float64)
    n_bins_x = adaptive_histogram_n_bins(
        pts[:, 0], weights, lo=float(spec.grid_x[0]), hi=float(spec.grid_x[1]),
    )
    n_bins_y = adaptive_histogram_n_bins(
        pts[:, 1], weights, lo=float(spec.grid_y[0]), hi=float(spec.grid_y[1]),
    )
    x_edges = histogram_bin_edges(spec.grid_x[0], spec.grid_x[1], n_bins_x)
    y_edges = histogram_bin_edges(spec.grid_y[0], spec.grid_y[1], n_bins_y)
    return n_bins_x, n_bins_y, x_edges, y_edges


def weighted_fes_kde_2d(
    cv: Any,
    log_w: Any,
    spec: FourFesSpec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """MBAR/SNIS weights → 2-D Scott-rule Gaussian KDE FES in ``k_B T``."""
    pts = np.asarray(cv, dtype=np.float64)
    return compute_fes_2d_kde(
        pts[:, 0],
        pts[:, 1],
        _positive_weights(log_w),
        n_bins_x=int(spec.n_bins_2d),
        n_bins_y=int(spec.n_bins_2d),
        kbt=1.0,
        bw_method="scott",
        x_min=float(spec.grid_x[0]),
        x_max=float(spec.grid_x[1]),
        y_min=float(spec.grid_y[0]),
        y_max=float(spec.grid_y[1]),
    )


def adaptive_histogram_n_bins(
    values: Any,
    weights: Any,
    *,
    lo: float,
    hi: float,
    min_bins: int = HIST_N_BINS_MIN,
    max_bins: int = HIST_N_BINS_MAX,
) -> int:
    """Scott histogram bin count from weighted ESS, clamped to a coarse range."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    finite = np.isfinite(arr) & np.isfinite(w) & (w > 0.0)
    arr = arr[finite]
    w = w[finite]
    span = float(hi) - float(lo)
    if span <= 0.0 or arr.size == 0:
        return int(min_bins)
    w_sum = float(np.sum(w))
    n_eff = (w_sum * w_sum) / max(float(np.sum(w * w)), 1e-300)
    mean = float(np.average(arr, weights=w))
    var = float(np.average((arr - mean) ** 2, weights=w))
    sigma = float(np.sqrt(max(var, 0.0)))
    if sigma <= 0.0 or n_eff <= 1.0:
        return int(min_bins)
    width = float(SCOTT_HIST_FACTOR) * sigma * (n_eff ** (-1.0 / 3.0))
    if width <= 0.0:
        return int(max_bins)
    n_bins = int(np.rint(span / width))
    return int(np.clip(n_bins, min_bins, max_bins))


def histogram_bin_edges(lo: float, hi: float, n_bins: int) -> np.ndarray:
    """Inclusive edges for ``n_bins`` equal-width cells."""
    return np.linspace(float(lo), float(hi), int(n_bins) + 1)


def fes_contour_levels(
    vmax: float = FES_VMAX_KBT,
    step: float = FES_CONTOUR_STEP,
) -> np.ndarray:
    """Inclusive contour levels from 0 to ``vmax``.

    Near-flat surfaces (``vmax`` smaller than ``step``) still return two levels
    so ``contourf`` can draw; matplotlib requires at least two filled levels.
    """
    if float(step) <= 0.0:
        raise ValueError(f"contour step must be positive; got {step}")
    vmax_f = float(vmax)
    step_f = float(step)
    if vmax_f <= 0.0:
        return np.asarray([0.0, step_f], dtype=np.float64)
    levels = np.arange(0.0, vmax_f + 0.5 * step_f, step_f)
    if levels.size < 2:
        return np.asarray([0.0, max(vmax_f, step_f)], dtype=np.float64)
    return levels


def latest_state_pt(run_dir: Path) -> Path:
    """Newest ``rank_000/state.pt`` under ``run_dir/checkpoints``."""
    ckpt_root = run_dir / "checkpoints"
    latest = ckpt_root / "LATEST"
    if latest.is_file():
        name = latest.read_text(encoding="utf-8").strip()
        candidate = ckpt_root / name / "rank_000" / "state.pt"
        if candidate.is_file():
            return candidate
    matches = sorted(ckpt_root.glob("step_*/rank_000/state.pt"))
    if not matches:
        raise FileNotFoundError(f"no state.pt under {ckpt_root}")
    return matches[-1]


def keep_replicas_upto(rows: list[Any], *, max_idx: int) -> list[Any]:
    """Keep ladder rungs ``replica_idx <= max_idx`` (r0..r{max_idx})."""
    cutoff = int(max_idx)
    return [row for row in rows if int(row.replica_idx) <= cutoff]


def filter_replica_ladder(ladder: list[Any], max_idx: int) -> list[Any]:
    """Drop tempered rungs above ``max_idx`` from a dump ``replica_ladder``."""
    cutoff = int(max_idx)
    return [row for row in ladder if int(row["replica_idx"]) <= cutoff]


def combine_state_fes_kbt(surfaces: list[Any]) -> np.ndarray:
    """Union of independent STATE FESs via ``-logsumexp(-F)``, then min-to-zero."""
    if not surfaces:
        raise ValueError("combine_state_fes_kbt needs at least one surface")
    stacked = np.stack(
        [-np.asarray(surface, dtype=np.float64) for surface in surfaces],
        axis=0,
    )
    fes = -np.logaddexp.reduce(stacked, axis=0)
    finite = np.isfinite(fes)
    if np.any(finite):
        fes = fes - float(np.min(fes[finite]))
    return fes


def fes_subdir(
    *,
    replica_idx_max: int | None = None,
    fit_axes_from: str = "significant",
) -> str:
    """Output folder: full ladder or ``fes_four_r0r{max}``; ``_full`` / ``_balanced`` suffixes."""
    base = "fes_four" if replica_idx_max is None else f"fes_four_r0r{int(replica_idx_max)}"
    name = str(fit_axes_from).strip().lower()
    if name == "all":
        return f"{base}_full"
    if name == "balanced":
        return f"{base}_balanced"
    return base


def newest_cv_dump(run_dir: Path) -> tuple[int, Path]:
    """Locate the most advanced generation's pooled CV dump."""
    checkpoint_root = Path(run_dir) / "checkpoints"
    candidates: list[tuple[int, Path]] = []
    if checkpoint_root.is_dir():
        for child in checkpoint_root.iterdir():
            match = _STEP_RE.search(child.name)
            dump = child / "all_replicas_cv_dump.json"
            if match and child.is_dir() and dump.is_file():
                candidates.append((int(match.group(1)), dump))
    if not candidates:
        raise FileNotFoundError(
            f"no all_replicas_cv_dump.json under {checkpoint_root}",
        )
    return max(candidates, key=lambda item: item[0])


def _opes_for_group(graph: Any, group: int, *, device: str = "cpu") -> TorchOPESBias:
    """Return the OPES leaf shared by one bias-sharing group."""
    built = restore_bias_graph_checkpoint(graph, device=device)
    sharing = group_of_replica_from_bias_graph(graph)
    slot0 = next(slot for slot, gid in sharing.items() if gid == int(group))
    node_id = graph.replica_slots[slot0].get("explore")
    if node_id is None:
        raise RuntimeError(f"group-{group} slot has no explore node")
    current = str(node_id)
    seen: set[str] = set()
    while current not in seen:
        seen.add(current)
        obj = built[current]
        if isinstance(obj, TorchOPESBias):
            return obj
        record = graph.nodes.get(current)
        if record is None or record.inner_id is None:
            break
        current = record.inner_id
    raise RuntimeError(f"could not unwrap group-{group} TorchOPESBias")


def _group0_opes(graph: Any, *, device: str = "cpu") -> TorchOPESBias:
    """Return the shared group-0 Explore leaf."""
    return _opes_for_group(graph, 0, device=device)


def _opes_for_groups(
    graph: Any,
    groups: list[int],
    *,
    device: str = "cpu",
) -> list[TorchOPESBias]:
    """Load one OPES bank per requested group, skipping empty groups."""
    banks: list[TorchOPESBias] = []
    for group in groups:
        try:
            banks.append(_opes_for_group(graph, int(group), device=device))
        except StopIteration:
            continue
    if not banks:
        raise RuntimeError(f"no OPES banks for groups {groups}")
    return banks


def _write_sample_fes(
    rows: list[Any],
    *,
    dump: dict[str, Any],
    out_dir: Path,
    estimator: str,
    spec: FourFesSpec,
) -> dict[str, Any]:
    """Write one 1-D pooled FES JSON and return the payload."""
    name = {
        "per_replica": "fes_all_rung_normalized.json",
        "opes": "fes_snis.json",
        "mbar": "fes_mbar.json",
    }[estimator]
    summary = write_pooled_reweight_fes(
        rows,
        out_path=out_dir / name,
        cv_index=spec.ix,
        kbt=KBT,
        sigma=spec.sigma_1d,
        grid_min=spec.grid_x[0],
        grid_max=spec.grid_x[1],
        n_bins=spec.n_bins_1d,
        burnin_fraction=spec.burnin,
        tempering_mode=dump.get("tempering_mode"),
        estimator=estimator,
        replica_ladder=dump.get("replica_ladder"),
        bias_sharing="global" if estimator == "opes" else "per_group",
    )
    if summary is None:
        raise ValueError(f"{estimator} produced no FES")
    return summary


def _state_fes_1d(kernel: Any, spec: FourFesSpec, *, target_name: str) -> dict[str, Any]:
    """Marginal STATE FES along the first dumped CV."""
    result = estimate_opes_kernel_fes(
        kernel,
        target_name=target_name,
        cv_x=spec.cv_x,
        cv_y=spec.cv_y,
        n_grid_points=spec.n_bins_kernel_2d,
        axis_x_bounds=spec.grid_x,
        axis_y_bounds=spec.grid_y,
        device="cpu",
    )
    return {
        "grid_cv": result.x_centres.tolist(),
        "fes_kbt": result.fes_x_kbt.tolist(),
        "fes_kj_mol": (result.fes_x_kbt * result.kbt).tolist(),
        "estimator": "state",
        "n_kernels": int(result.n_kernels),
        "kbt": float(result.kbt),
        "method": result.method,
        "fes_2d_kbt": result.fes_2d_kbt,
        "x_centres": result.x_centres,
        "y_centres": result.y_centres,
    }


def live_state_payload(
    banks: list[Any],
    spec: FourFesSpec,
    *,
    target_name: str,
    vmax_kbt: float | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    """2-D + 1-D FES from the live OPES bank (``FES_from_State``)."""
    if not banks:
        raise RuntimeError("STATE kernel FES requires a live OPES bank")
    if vmax_kbt is not None:
        centers, heights, sigmas = _stack_live_kernels(banks)
        grid_x, grid_y = cutoff_span_from_kernels(
            centers, heights, sigmas, vmax=float(vmax_kbt),
        )
        spec = replace(spec, grid_x=grid_x, grid_y=grid_y)
    payload, centers = _state_fes_from_banks(banks, spec, target_name=target_name)
    payload["height_rule"] = "live"
    return payload, centers


def _state_fes_from_banks(
    kernels: list[Any],
    spec: FourFesSpec,
    *,
    target_name: str,
) -> tuple[dict[str, Any], np.ndarray]:
    """STATE FES from one or more group banks; overlay is the union of centers."""
    parts = [_state_fes_1d(kernel, spec, target_name=target_name) for kernel in kernels]
    centers = np.vstack([_kernel_centers(kernel) for kernel in kernels])
    if len(parts) == 1:
        return parts[0], centers
    fes_2d = combine_state_fes_kbt([part["fes_2d_kbt"] for part in parts])
    fes_x = -np.logaddexp.reduce(-fes_2d, axis=0)
    finite = np.isfinite(fes_x)
    if np.any(finite):
        fes_x = fes_x - float(np.min(fes_x[finite]))
    head = parts[0]
    kbt = float(head["kbt"])
    n_ker = int(sum(int(part["n_kernels"]) for part in parts))
    merged = {
        "grid_cv": np.asarray(head["x_centres"], dtype=np.float64).tolist(),
        "fes_kbt": fes_x.tolist(),
        "fes_kj_mol": (fes_x * kbt).tolist(),
        "estimator": "state",
        "n_kernels": n_ker,
        "kbt": kbt,
        "method": head["method"],
        "fes_2d_kbt": fes_2d,
        "x_centres": head["x_centres"],
        "y_centres": head["y_centres"],
    }
    return merged, centers


def _sample_fes_2d(
    rows: list[Any],
    log_w: np.ndarray,
    spec: FourFesSpec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Non-periodic 2-D reweight on the first two dumped CVs."""
    cv, _weights = _finite_cv_weights(rows, log_w, spec)
    axis_x = np.linspace(spec.grid_x[0], spec.grid_x[1], spec.n_bins_2d)
    axis_y = np.linspace(spec.grid_y[0], spec.grid_y[1], spec.n_bins_2d)
    flat, shape = meshgrid_2d(axis_x, axis_y)
    fes = fes_reweight_grid_kbt(
        torch.as_tensor(flat, dtype=torch.float64),
        torch.as_tensor(cv, dtype=torch.float64),
        torch.as_tensor(_weights, dtype=torch.float64),
        torch.as_tensor(spec.sigma_2d, dtype=torch.float64),
        mintozero=True,
    )
    return axis_x, axis_y, fes.detach().cpu().numpy().reshape(shape)


def snis_reweight_fes_2d(
    rows: list[Any],
    spec: FourFesSpec,
    *,
    dump: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """All-replica SNIS (``opes_global``) → PLUMED kernel FES on ``spec``.

    Heights are ``exp(log W + a βV)`` with one self-normalization over every
    finite post-burn-in sample. This is not the deposit-time path-weight
    softmax stored on the OPES bank.
    """
    log_w = reweight_log_weights_pooled(
        rows,
        kbt0=KBT,
        policy=SNIS_POLICY,
        tempering_mode=dump.get("tempering_mode"),
        bias_scale_by_replica=bias_scale_by_replica(dump) or None,
        burnin_fraction=spec.burnin,
    )
    cv, log_kept = _finite_cv_weights(rows, log_w, spec)
    n_grid = int(spec.n_bins_kernel_2d)
    axis_x = np.linspace(spec.grid_x[0], spec.grid_x[1], n_grid)
    axis_y = np.linspace(spec.grid_y[0], spec.grid_y[1], n_grid)
    flat, shape = meshgrid_2d(axis_x, axis_y)
    fes = fes_reweight_grid_kbt(
        torch.as_tensor(flat, dtype=torch.float64),
        torch.as_tensor(cv, dtype=torch.float64),
        torch.as_tensor(log_kept, dtype=torch.float64),
        torch.as_tensor(spec.sigma_2d, dtype=torch.float64),
        mintozero=True,
    )
    return axis_x, axis_y, fes.detach().cpu().numpy().reshape(shape), cv, log_kept


def snis_kernel_state_payload(
    rows: list[Any],
    spec: FourFesSpec,
    *,
    dump: dict[str, Any],
    vmax_kbt: float | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    """1-D + 2-D SNIS kernel FES in the STATE payload shape."""
    x, y, fes_2d, cv, log_kept = snis_reweight_fes_2d(rows, spec, dump=dump)
    if vmax_kbt is not None:
        spec = refine_spec_to_cutoff_mesh(spec, x, y, fes_2d, vmax=float(vmax_kbt))
        x, y, fes_2d, cv, log_kept = snis_reweight_fes_2d(rows, spec, dump=dump)
    x1, fes_1d = weighted_fes_plumed_kde_1d(
        cv[:, 0],
        log_kept,
        grid_min=spec.grid_x[0],
        grid_max=spec.grid_x[1],
        n_bins=spec.n_bins_1d,
        sigma=spec.sigma_1d,
    )
    n_used = int(cv.shape[0])
    return {
        "grid_cv": x1.tolist(),
        "fes_kbt": fes_1d.tolist(),
        "fes_kj_mol": (fes_1d * KBT).tolist(),
        "estimator": "snis_kernels",
        "n_kernels": n_used,
        "kbt": KBT,
        "method": "snis_reweight",
        "fes_2d_kbt": fes_2d,
        "x_centres": x,
        "y_centres": y,
    }, cv


def _journal_centers_xy(
    records: list[Any],
    spec: FourFesSpec,
) -> np.ndarray:
    """Deposit centers as ``(n, 2)`` on the plotted CV pair."""
    if not records:
        return np.zeros((0, 2), dtype=np.float64)
    return np.asarray(
        [[float(rec.cv[spec.ix]), float(rec.cv[spec.iy])] for rec in records],
        dtype=np.float64,
    )


def build_state_panel(
    *,
    state_rule: str,
    banks: list[TorchOPESBias],
    deposit_records: list[Any],
    rows: list[Any],
    dump: dict[str, Any],
    spec_state: FourFesSpec,
    title: str,
    fes_vmax_kbt: float | None,
) -> tuple[dict[str, Any], np.ndarray]:
    """Return STATE payload and overlay centers for one height rule."""
    if state_rule == "live":
        return live_state_payload(
            banks, spec_state, target_name=title, vmax_kbt=fes_vmax_kbt,
        )
    if state_rule == "snis_samples":
        return snis_kernel_state_payload(
            rows, spec_state, dump=dump, vmax_kbt=fes_vmax_kbt,
        )
    if state_rule in JOURNAL_HEIGHT_RULES:
        return journal_state_payload(
            deposit_records, spec_state, rule=state_rule, vmax_kbt=fes_vmax_kbt,
        )
    raise ValueError(f"unsupported STATE height rule {state_rule!r}")


def _finite_cv_weights(
    rows: list[Any],
    log_w: np.ndarray,
    spec: FourFesSpec,
) -> tuple[np.ndarray, np.ndarray]:
    """CV columns ``(n, 2)`` and log-weights for finite-weight rows."""
    finite = np.isfinite(log_w)
    kept = [row for row, keep in zip(rows, finite) if keep]
    if not kept:
        raise ValueError("no finite weights for 2D reweight")
    cv = np.asarray(
        [[row.cv[spec.ix], row.cv[spec.iy]] for row in kept],
        dtype=np.float64,
    )
    return cv, np.asarray(log_w[finite], dtype=np.float64)


def _kernel_centers(kernel: TorchOPESBias) -> np.ndarray:
    """Active kernel centers as ``(n_kernels, ndim)``."""
    n_ker = int(kernel.n_kernels)
    if n_ker <= 0:
        return np.zeros((0, 2), dtype=np.float64)
    return np.asarray(kernel.centers[:n_ker].detach().cpu().numpy(), dtype=np.float64)


def _kernel_xy_and_heights(kernel: TorchOPESBias) -> tuple[np.ndarray, np.ndarray]:
    """Active centers ``(n, ndim)`` and the matching kernel heights."""
    n_ker = int(kernel.n_kernels)
    if n_ker <= 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros(0, dtype=np.float64)
    xy = np.asarray(kernel.centers[:n_ker].detach().cpu().numpy(), dtype=np.float64)
    heights = np.asarray(kernel.heights[:n_ker].detach().cpu().numpy(), dtype=np.float64).ravel()
    return xy, heights


def _stack_live_kernels(
    banks: list[TorchOPESBias],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Union of live-bank centers, heights, and sigmas."""
    xys: list[np.ndarray] = []
    heights: list[np.ndarray] = []
    sigmas: list[np.ndarray] = []
    for bank in banks:
        xy, h = _kernel_xy_and_heights(bank)
        n_ker = int(xy.shape[0])
        if n_ker <= 0:
            continue
        xys.append(xy)
        heights.append(h)
        sigmas.append(
            np.asarray(bank.sigmas[:n_ker].detach().cpu().numpy(), dtype=np.float64),
        )
    if not xys:
        empty = np.zeros((0, 2), dtype=np.float64)
        return empty, np.zeros(0, dtype=np.float64), empty
    return np.vstack(xys), np.concatenate(heights), np.vstack(sigmas)


def _subsample_xy(
    xy: np.ndarray,
    *,
    max_points: int = MAX_SCATTER,
    seed: int = 0,
) -> np.ndarray:
    """Deterministic subsample so overlays stay readable."""
    pts = np.asarray(xy, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] <= int(max_points):
        return pts
    rng = np.random.default_rng(int(seed))
    idx = rng.choice(pts.shape[0], size=int(max_points), replace=False)
    idx.sort()
    return pts[idx]


def _overlay_points_2d(
    ax: Any,
    xy: np.ndarray,
    *,
    kind: str,
) -> None:
    """Draw samples or kernel centers on a 2-D FES panel."""
    pts = np.asarray(xy, dtype=np.float64)
    if pts.size == 0:
        return
    if kind == "kernels":
        if not OVERLAY_STATE_KERNELS:
            return
        ax.scatter(
            pts[:, 0],
            pts[:, 1],
            s=KERNEL_OVERLAY_SIZE,
            c="white",
            edgecolors="0.15",
            linewidths=0.2,
            alpha=KERNEL_OVERLAY_ALPHA,
            zorder=4,
            rasterized=True,
            label="kernels",
        )
        return
    shown = _subsample_xy(pts)
    ax.scatter(
        shown[:, 0],
        shown[:, 1],
        s=6,
        c="white",
        edgecolors="0.15",
        linewidths=0.2,
        alpha=0.1,
        zorder=3,
        rasterized=True,
        label="samples",
    )


def _plot_1d(
    surfaces: dict[str, dict[str, Any]],
    out_png: Path,
    title: str,
    spec: FourFesSpec,
    rugs: dict[str, np.ndarray] | None = None,
) -> None:
    colors = _plot_1d_colors()
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.4), sharex=True, sharey=True)
    for ax, (label, payload) in zip(axes.ravel(), surfaces.items()):
        x = np.asarray(payload["grid_cv"], dtype=np.float64)
        y = np.asarray(payload["fes_kbt"], dtype=np.float64)
        ax.plot(x, y, color=colors.get(label, "#333333"), lw=1.8)
        rug = None if rugs is None else rugs.get(label)
        if rug is not None and rug.size:
            shown = rug if rug.size <= MAX_SCATTER else _subsample_xy(
                np.column_stack([rug, np.zeros_like(rug)]),
            )[:, 0]
            ymin = np.full(shown.shape, -0.35)
            ymax = np.full(shown.shape, 0.0)
            ax.vlines(
                shown,
                ymin,
                ymax,
                colors=colors.get(label, "#333333"),
                lw=0.4,
                alpha=0.35,
                clip_on=False,
            )
            n_all = int(rug.size)
            extra = "kernels" if str(label).startswith("STATE") else "samples"
            ax.set_title(f"{label}  ({n_all} {extra})", fontsize=10)
        else:
            ax.set_title(label, fontsize=10)
        ax.set_xlim(*spec.grid_x)
        ax.set_ylim(-0.4, FES_VMAX_KBT)
        ax.axhline(0.0, color="0.7", lw=0.5)
    for ax in axes[1]:
        ax.set_xlabel(spec.xlabel)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$F$ ($k_{\mathrm{B}}T$)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def _plot_1d_colors() -> dict[str, str]:
    colors = {
        "all-rung normalized": "#1f77b4",
        SNIS_LABEL: "#d62728",
        "STATE kernels": "#2ca02c",
        "MBAR": "#9467bd",
        "MBAR histogram": "#1f77b4",
        "MBAR Scott KDE": "#ff7f0e",
        "MBAR spline": "#8c564b",
        "MBAR PLUMED KDE": "#9467bd",
    }
    for label in STATE_KERNEL_LABELS.values():
        colors[label] = "#2ca02c"
    return colors


def _plot_1d_overlay(
    surfaces: dict[str, dict[str, Any]],
    out_png: Path,
    title: str,
    spec: FourFesSpec,
) -> Any:
    """Draw every 1-D FES on one axes for overlay comparison."""
    colors = _plot_1d_colors()
    styles = {
        "MBAR histogram": "-",
        "MBAR Scott KDE": "-",
        "MBAR spline": "--",
        "STATE kernels": "-",
        "MBAR PLUMED KDE": ":",
    }
    for label in STATE_KERNEL_LABELS.values():
        styles[label] = "-"
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for label, payload in surfaces.items():
        x = np.asarray(payload["grid_cv"], dtype=np.float64)
        y = np.asarray(payload["fes_kbt"], dtype=np.float64)
        ax.plot(
            x,
            y,
            color=colors.get(label, "#333333"),
            ls=styles.get(label, "-"),
            lw=2.0,
            label=label,
        )
    ax.set_xlim(*spec.grid_x)
    ax.set_ylim(-0.4, FES_VMAX_KBT)
    ax.axhline(0.0, color="0.7", lw=0.5)
    ax.set_xlabel(spec.xlabel)
    ax.set_ylabel(r"$F$ ($k_{\mathrm{B}}T$)")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    return fig


def _plot_2d_panel(
    panels: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]],
    out_png: Path,
    title: str,
    spec: FourFesSpec,
    *,
    cell_edges: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    limits_by_label: dict[str, tuple[tuple[float, float], tuple[float, float]]] | None = None,
    share_axes: bool = True,
    vmax_kbt: float | None = None,
) -> Any:
    edges_by_label = cell_edges or {}
    limits = limits_by_label or {}
    fig, axes = plt.subplots(
        2, 2, figsize=(8.8, 7.4), sharex=share_axes, sharey=share_axes,
    )
    for ax, (label, x, y, fes, xy, kind) in zip(axes.ravel(), panels):
        masked = np.asarray(fes, dtype=np.float64)
        if vmax_kbt is None:
            masked = np.where(np.isfinite(masked), masked, np.nan)
            vmax = panel_vmax(masked)
        else:
            vmax = float(vmax_kbt)
            masked = np.where(np.isfinite(masked) & (masked <= vmax), masked, np.nan)
        edges = edges_by_label.get(label)
        if edges is not None:
            x_e, y_e = edges
            filled = ax.pcolormesh(
                x_e, y_e, masked, cmap="viridis", vmin=0.0, vmax=vmax, shading="flat",
            )
            _overlay_histogram_grid(ax, x_e, y_e)
        else:
            levels = fes_contour_levels(vmax=vmax)
            xx, yy = np.meshgrid(x, y)
            filled = ax.contourf(
                xx,
                yy,
                masked,
                levels=levels,
                cmap="viridis",
                vmin=0.0,
                vmax=vmax,
                extend="max",
            )
            lines = ax.contour(
                xx,
                yy,
                masked,
                levels=levels,
                colors="0.1",
                linewidths=0.35,
            )
            label_levels = levels if levels.size < 5 else levels[::5]
            if lines.levels.size > 0:
                ax.clabel(lines, label_levels, fontsize=6, fmt="%g", inline=True)
        _overlay_points_2d(ax, xy, kind=kind)
        n_pts = 0 if xy.size == 0 else int(xy.shape[0])
        extra = "kernels" if kind == "kernels" else "samples"
        if edges is not None:
            n_x = int(np.asarray(edges[0]).size - 1)
            n_y = int(np.asarray(edges[1]).size - 1)
            extra = f"{extra}, {n_x}x{n_y} cells"
        ax.set_title(f"{label}  ({n_pts} {extra})", fontsize=10)
        xlim, ylim = limits.get(label, (spec.grid_x, spec.grid_y))
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        fig.colorbar(filled, ax=ax, fraction=0.046, pad=0.04, label=r"$F/k_{\mathrm{B}}T$")
    for ax in axes[1]:
        ax.set_xlabel(spec.xlabel)
    for ax in axes[:, 0]:
        ax.set_ylabel(spec.ylabel)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    return fig


def plot_state_side_by_side(
    panels: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    out_png: Path,
    spec: FourFesSpec,
    *,
    title: str,
    overlay_points: bool = True,
    vmax_kbt: float | None = None,
    zoom_to_surface: bool = False,
    view_pad_frac: float = 0.20,
) -> Any:
    """Two STATE surfaces on one shared CV box and one shared color scale."""
    if len(panels) != 2:
        raise ValueError("plot_state_side_by_side expects exactly two panels")
    if vmax_kbt is None:
        vmax = max(panel_vmax(fes) for _label, _x, _y, fes, _xy in panels)
    else:
        vmax = float(vmax_kbt)
    if zoom_to_surface:
        view_x, view_y = shared_fes_surface_span(
            panels, vmax=vmax, pad_frac=float(view_pad_frac),
        )
    else:
        view_x, view_y = spec.grid_x, spec.grid_y
    levels = fes_contour_levels(vmax=vmax)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6), sharex=True, sharey=True)
    for ax, (label, x, y, fes, xy) in zip(axes, panels):
        masked = np.asarray(fes, dtype=np.float64)
        masked = np.where(np.isfinite(masked) & (masked <= vmax), masked, np.nan)
        xx, yy = np.meshgrid(x, y)
        filled = ax.contourf(
            xx,
            yy,
            masked,
            levels=levels,
            cmap="viridis",
            vmin=0.0,
            vmax=vmax,
            extend="neither",
        )
        lines = ax.contour(
            xx,
            yy,
            masked,
            levels=levels,
            colors="0.1",
            linewidths=0.35,
        )
        label_levels = levels if levels.size < 5 else levels[::2]
        if lines.levels.size > 0:
            ax.clabel(lines, label_levels, fontsize=6, fmt="%g", inline=True)
        if overlay_points:
            _overlay_points_2d(ax, xy, kind="kernels")
            n_pts = 0 if xy.size == 0 else int(xy.shape[0])
            ax.set_title(f"{label}  ({n_pts} kernels)", fontsize=10)
        else:
            ax.set_title(label, fontsize=10)
        ax.set_xlim(*view_x)
        ax.set_ylim(*view_y)
        ax.set_xlabel(spec.xlabel)
    axes[0].set_ylabel(spec.ylabel)
    fig.colorbar(filled, ax=axes, fraction=0.046, pad=0.04, label=r"$F/k_{\mathrm{B}}T$")
    fig.suptitle(title)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    return fig


def compare_state_output_path(
    run_dirs: list[Path],
    *,
    out_root: Path | None = None,
) -> Path:
    """Default PNG next to a shared parent, else under the first run."""
    if out_root is not None:
        return Path(out_root) / "fes_state_compare.png"
    parents = [Path(path).resolve().parent for path in run_dirs[:2]]
    if len(parents) == 2 and parents[0] == parents[1]:
        return parents[0] / "fes_state_compare.png"
    return Path(run_dirs[0]) / "fes_state_compare.png"


def compare_state_surface_paths(out_png: Path) -> tuple[Path, Path]:
    """Cached Explore / Metad STATE grids next to the compare PNG."""
    dest = Path(out_png)
    return dest.with_name(f"{dest.stem}_0.npz"), dest.with_name(f"{dest.stem}_1.npz")


def replot_state_compare_from_npz(
    out_png: Path,
    spec: FourFesSpec,
    *,
    labels: tuple[str, str],
    title: str,
    overlay_points: bool = False,
    vmax_kbt: float = 20.0,
    zoom_to_surface: bool = False,
    view_pad_frac: float = 0.20,
) -> None:
    """Redraw a cached two-panel STATE compare without resolving journals."""
    paths = compare_state_surface_paths(out_png)
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing STATE compare cache: {missing}")
    panels = []
    for label, path in zip(labels, paths):
        payload = np.load(path)
        panels.append(
            (
                label,
                np.asarray(payload["x"]),
                np.asarray(payload["y"]),
                np.asarray(payload["fes_kbt"]),
                np.zeros((0, 2), dtype=np.float64),
            ),
        )
    plot_state_side_by_side(
        panels,
        Path(out_png),
        spec,
        title=title,
        overlay_points=overlay_points,
        vmax_kbt=vmax_kbt,
        zoom_to_surface=zoom_to_surface,
        view_pad_frac=view_pad_frac,
    )


def compare_state_runs(
    run_dirs: list[Path],
    out_png: Path,
    *,
    pad_frac: float = 0.20,
    replica_idx_max: int | None = None,
    state_height_rule: str | None = None,
    state_from_samples: bool = False,
    fit_axes_from: str = "significant",
    overlay_points: bool = True,
    vmax_kbt: float | None = None,
) -> dict[str, Any]:
    """Re-evaluate live-bank STATE on one shared, padded CV box."""
    del state_from_samples
    if len(run_dirs) != 2:
        raise ValueError("compare_state_runs expects exactly two run directories")
    if state_height_rule not in (None, "", "auto", "live"):
        logger.info(
            "STATE compare uses the live bank; ignoring --state-height-rule %s",
            state_height_rule,
        )
    loaded: list[tuple[str, list[Any], FourFesSpec]] = []
    for run_dir in run_dirs:
        _mc_step, dump_path = newest_cv_dump(run_dir)
        dump = json.loads(dump_path.read_text(encoding="utf-8"))
        spec = resolve_four_fes_spec(dump)
        state_pt = dump_path.parent / "rank_000" / "state.pt"
        if not state_pt.is_file():
            state_pt = latest_state_pt(run_dir)
        payload = torch.load(state_pt, map_location="cpu", weights_only=False)
        graph, _completed, _rung = load_bias_graph_from_checkpoint_payload(payload)
        banks = _opes_for_groups(
            graph, state_bank_groups(replica_idx_max=replica_idx_max),
        )
        label = Path(run_dir).name
        if label == "replay":
            label = "Explore"
        elif label == "metad":
            label = "Metad"
        loaded.append((label, banks, spec))
    spec0 = loaded[0][2]
    spans_x: list[tuple[float, float]] = []
    spans_y: list[tuple[float, float]] = []
    height_cache: list[np.ndarray] = []
    center_cache: list[np.ndarray] = []
    sigma_cache: list[np.ndarray] = []
    for _label, banks, _spec in loaded:
        centers, heights, sigmas = _stack_live_kernels(banks)
        height_cache.append(heights)
        center_cache.append(centers)
        sigma_cache.append(sigmas)
        xy = state_axis_xy(centers, heights, fit_from=fit_axes_from)
        if xy.size == 0:
            xy = centers
        spans_x.append((float(np.min(xy[:, 0])), float(np.max(xy[:, 0]))))
        spans_y.append((float(np.min(xy[:, 1])), float(np.max(xy[:, 1]))))
    grid_x = shared_axis_from_spans(spans_x, pad_frac=pad_frac)
    grid_y = shared_axis_from_spans(spans_y, pad_frac=pad_frac)
    spec = replace(spec0, grid_x=grid_x, grid_y=grid_y)
    rule = "live"
    panels = []
    for (label, banks, _spec), heights, centers in zip(loaded, height_cache, center_cache):
        payload, _centers = live_state_payload(banks, spec, target_name=label)
        xy = state_axis_xy(centers, heights, fit_from=fit_axes_from)
        panels.append(
            (f"{label}  {state_kernel_label(rule)}", payload["x_centres"], payload["y_centres"], payload["fes_2d_kbt"], xy),
        )
    if vmax_kbt is not None:
        spans_x: list[tuple[float, float]] = []
        spans_y: list[tuple[float, float]] = []
        for centers, heights, sigmas in zip(center_cache, height_cache, sigma_cache):
            view_x, view_y = cutoff_span_from_kernels(
                centers, heights, sigmas, vmax=float(vmax_kbt), pad_frac=pad_frac,
            )
            spans_x.append(view_x)
            spans_y.append(view_y)
        view_x = shared_axis_from_spans(spans_x, pad_frac=0.0)
        view_y = shared_axis_from_spans(spans_y, pad_frac=0.0)
        spec = replace(spec, grid_x=view_x, grid_y=view_y)
        grid_x, grid_y = view_x, view_y
        refined = []
        for (label, banks, _spec), (_plabel, _x, _y, _fes, xy) in zip(loaded, panels):
            payload, _centers = live_state_payload(banks, spec, target_name=label)
            refined.append(
                (f"{label}  {state_kernel_label(rule)}", payload["x_centres"], payload["y_centres"], payload["fes_2d_kbt"], xy),
            )
        panels = refined
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    for idx, (_label, x, y, fes, _xy) in enumerate(panels):
        _save_2d_npz(out_png.with_name(f"{out_png.stem}_{idx}.npz"), x, y, fes)
    title = (
        f"STATE  {loaded[0][0]} vs {loaded[1][0]}  "
        f"{rule}  axes={fit_axes_from}  "
        f"shared + {100.0 * float(pad_frac):.0f}% pad"
    )
    if vmax_kbt is not None:
        title = f"{title}  cutoff mesh F<={float(vmax_kbt):g}"
    plot_state_side_by_side(
        panels,
        out_png,
        spec,
        title=title,
        overlay_points=overlay_points,
        vmax_kbt=vmax_kbt,
    )
    meta = {
        "out_png": str(out_png),
        "pad_frac": float(pad_frac),
        "grid_x": [float(grid_x[0]), float(grid_x[1])],
        "grid_y": [float(grid_y[0]), float(grid_y[1])],
        "cells": [loaded[0][0], loaded[1][0]],
        "height_rules": [rule, rule],
        "fit_axes_from": str(fit_axes_from),
        "overlay_points": bool(overlay_points),
        "vmax_kbt": None if vmax_kbt is None else float(vmax_kbt),
        "n_grid": int(spec.n_bins_kernel_2d),
    }
    (out_png.with_suffix(".json")).write_text(
        json.dumps(meta, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info("wrote %s", out_png)
    return meta


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _save_2d_npz(
    path: Path,
    x: np.ndarray,
    y: np.ndarray,
    fes: np.ndarray,
    *,
    fes_std: np.ndarray | None = None,
    x_edges: np.ndarray | None = None,
    y_edges: np.ndarray | None = None,
) -> None:
    payload: dict[str, np.ndarray] = {
        "x": np.asarray(x),
        "y": np.asarray(y),
        "fes_kbt": np.asarray(fes),
    }
    if fes_std is not None:
        payload["fes_std"] = np.asarray(fes_std)
    if x_edges is not None:
        payload["x_edges"] = np.asarray(x_edges)
    if y_edges is not None:
        payload["y_edges"] = np.asarray(y_edges)
    np.savez(path, **payload)


def _overlay_histogram_grid(ax: Any, x_edges: Any, y_edges: Any) -> None:
    """Draw every histogram cell edge on a 2-D axes."""
    x_e = np.asarray(x_edges, dtype=np.float64).ravel()
    y_e = np.asarray(y_edges, dtype=np.float64).ravel()
    if x_e.size < 2 or y_e.size < 2:
        return
    y0, y1 = float(y_e[0]), float(y_e[-1])
    x0, x1 = float(x_e[0]), float(x_e[-1])
    for x_val in x_e:
        ax.plot([x_val, x_val], [y0, y1], color="0.45", lw=0.45, zorder=2)
    for y_val in y_e:
        ax.plot([x0, x1], [y_val, y_val], color="0.45", lw=0.45, zorder=2)


def _npz_has_bins(path: Path, n_bins: int) -> bool:
    """True when a saved 2-D FES grid matches ``n_bins`` along both axes."""
    if not path.is_file():
        return False
    fes = np.asarray(np.load(path)["fes_kbt"])
    return fes.ndim == 2 and fes.shape[0] == int(n_bins) and fes.shape[1] == int(n_bins)


def generate_run(
    run_dir: Path,
    out_dir: Path,
    *,
    reuse: bool = False,
    plot_only: bool = False,
    replica_idx_max: int | None = None,
    pin_source_dump: Path | None = None,
    sample_density: str = "histogram",
    n_blocks: int = N_BLOCKS_DEFAULT,
    state_height_rule: str | None = None,
    state_from_samples: bool = False,
    fes_vmax_kbt: float | None = FES_VMAX_KBT,
    fit_axes_from: str = "significant",
) -> dict[str, Any]:
    """Build all four estimators for one run root."""
    density = str(sample_density).strip().lower()
    if density not in SAMPLE_DENSITIES:
        raise ValueError(f"sample_density must be one of {SAMPLE_DENSITIES}, got {sample_density!r}")
    out_dir.mkdir(parents=True, exist_ok=True)
    if pin_source_dump is not None:
        dump_path = Path(pin_source_dump)
        match = _STEP_RE.search(dump_path.parent.name)
        if match is None:
            raise ValueError(f"cannot parse step from pinned dump {dump_path}")
        mc_step = int(match.group(1))
    elif (reuse or plot_only) and (out_dir / "fes_four_summary.json").is_file():
        prev = _load_json(out_dir / "fes_four_summary.json")
        dump_path = Path(prev["source_dump"])
        mc_step = int(prev["mc_step"])
    else:
        mc_step, dump_path = newest_cv_dump(run_dir)
    dump = json.loads(dump_path.read_text(encoding="utf-8"))
    spec = resolve_four_fes_spec(dump)
    for msg in sample_density_warnings(spec, spec.n_bins_2d):
        logger.warning("%s", msg)
    rows_all = filter_replica_samples(dump.get("samples", []))
    if replica_idx_max is not None:
        rows = keep_replicas_upto(rows_all, max_idx=int(replica_idx_max))
        dump = dict(dump)
        dump["replica_ladder"] = filter_replica_ladder(
            list(dump.get("replica_ladder") or []),
            int(replica_idx_max),
        )
    else:
        rows = rows_all
    title = cell_title(run_dir)
    if replica_idx_max is not None:
        title = f"{title}  r0-r{int(replica_idx_max)}"
    logger.info(
        "run=%s mc_step=%s n_samples=%s reuse=%s plot_only=%s cvs=%s/%s",
        title,
        mc_step,
        len(rows),
        reuse,
        plot_only,
        spec.cv_x,
        spec.cv_y,
    )

    state_pt = dump_path.parent / "rank_000" / "state.pt"
    if not state_pt.is_file():
        state_pt = latest_state_pt(run_dir)
    payload = torch.load(state_pt, map_location="cpu", weights_only=False)
    graph, completed, _rung = load_bias_graph_from_checkpoint_payload(payload)
    sample_xy = (
        np.asarray(
            [[row.cv[spec.ix], row.cv[spec.iy]] for row in rows],
            dtype=np.float64,
        )
        if rows
        else np.zeros((0, 2), dtype=np.float64)
    )
    del state_from_samples
    deposit_records = load_run_deposit_journal(state_pt=state_pt, payload=payload)
    if replica_idx_max is not None:
        deposit_records = [
            rec
            for rec in deposit_records
            if int(rec.replica_idx) <= int(replica_idx_max)
        ]
    deposit_records = burnin_deposit_records(
        deposit_records, burnin_fraction=spec.burnin,
    )
    state_rule, _state_fallback = resolve_state_height_rule(
        state_height_rule,
        has_journal=bool(deposit_records),
    )
    state_label = state_kernel_label(state_rule)
    fit_axes = str(fit_axes_from).strip().lower()
    if fit_axes not in FIT_AXES_CHOICES:
        raise ValueError(
            f"fit_axes_from must be one of {FIT_AXES_CHOICES}, got {fit_axes_from!r}",
        )
    banks = _opes_for_groups(
        graph, state_bank_groups(replica_idx_max=replica_idx_max),
    )
    journal_xy = np.zeros((0, 2), dtype=np.float64)
    journal_heights = np.zeros(0, dtype=np.float64)
    if state_rule == "live":
        journal_xy, journal_heights, _sigmas = _stack_live_kernels(banks)
        axis_fit = "all" if fit_axes == "balanced" else fit_axes
        state_xy = state_axis_xy(journal_xy, journal_heights, fit_from=axis_fit)
        if fit_axes == "significant":
            logger.info(
                "STATE live bank kept %s/%s kernels with height >= %.1e of max",
                state_xy.shape[0],
                journal_xy.shape[0],
                STATE_KERNEL_HEIGHT_RELMIN,
            )
        elif fit_axes == "balanced":
            logger.info(
                "STATE live bank fit-axes=balanced [0, 2]^2: %s kernels",
                journal_xy.shape[0],
            )
        else:
            logger.info(
                "STATE live bank fit-axes=all: %s kernels",
                journal_xy.shape[0],
            )
    elif state_rule in JOURNAL_HEIGHT_RULES:
        journal_centers = _journal_centers_xy(deposit_records, spec)
        journal_heights = journal_height_scales(deposit_records, state_rule)
        journal_xy = journal_centers
        axis_fit = "all" if fit_axes == "balanced" else fit_axes
        state_xy = state_axis_xy(journal_centers, journal_heights, fit_from=axis_fit)
        if fit_axes == "significant":
            logger.info(
                "STATE journal %s kept %s/%s deposit centers with height >= %.1e of max",
                state_rule,
                state_xy.shape[0],
                journal_centers.shape[0],
                STATE_KERNEL_HEIGHT_RELMIN,
            )
        elif fit_axes == "balanced":
            logger.info(
                "STATE journal %s fit-axes=balanced F<=%g kBT within [0, 2]^2: %s deposit centers",
                state_rule,
                BALANCED_FES_VMAX_KBT,
                journal_centers.shape[0],
            )
        else:
            logger.info(
                "STATE journal %s fit-axes=all: %s deposit centers",
                state_rule,
                journal_centers.shape[0],
            )
    else:
        state_xy = sample_xy
    if fit_axes == "balanced":
        spec = clip_spec_to_balanced_window(spec)
        spec_state = spec
    elif fit_axes == "all":
        parts = [arr for arr in (sample_xy, journal_xy) if arr.size]
        all_xy = np.vstack(parts) if parts else sample_xy
        spec_wide = fit_spec_to_points(spec, all_xy) if all_xy.size else spec
        spec = spec_wide
        spec_state = spec_wide
    else:
        spec, spec_state = split_plot_specs(spec, sample_xy, state_xy)
    logger.info(
        "hist axes x=[%.4g, %.4g] y=[%.4g, %.4g]  state axes x=[%.4g, %.4g] y=[%.4g, %.4g]",
        *spec.grid_x,
        *spec.grid_y,
        *spec_state.grid_x,
        *spec_state.grid_y,
    )
    state_mesh_vmax = (
        BALANCED_FES_VMAX_KBT
        if fit_axes == "balanced"
        else (None if fit_axes == "all" else fes_vmax_kbt)
    )
    state_live, centers = build_state_panel(
        state_rule=state_rule,
        banks=banks,
        deposit_records=deposit_records,
        rows=rows,
        dump=dump,
        spec_state=spec_state,
        title=title,
        fes_vmax_kbt=state_mesh_vmax,
    )
    if fit_axes not in ("all", "balanced"):
        spec_state = replace(
            spec_state,
            grid_x=(
                float(np.min(state_live["x_centres"])),
                float(np.max(state_live["x_centres"])),
            ),
            grid_y=(
                float(np.min(state_live["y_centres"])),
                float(np.max(state_live["y_centres"])),
            ),
            n_bins_kernel_2d=int(np.asarray(state_live["x_centres"]).size),
            n_bins_2d=int(np.asarray(state_live["x_centres"]).size),
        )
        spec = replace(
            spec,
            grid_x=spec_state.grid_x,
            grid_y=spec_state.grid_y,
            n_bins_kernel_2d=spec_state.n_bins_kernel_2d,
            n_bins_2d=spec_state.n_bins_2d,
        )

    log_all = reweight_log_weights_pooled(
        rows,
        kbt0=KBT,
        policy="equal_rung_legacy",
        tempering_mode=dump.get("tempering_mode"),
        burnin_fraction=spec.burnin,
    )
    log_snis = reweight_log_weights_pooled(
        rows,
        kbt0=KBT,
        policy=SNIS_POLICY,
        tempering_mode=dump.get("tempering_mode"),
        bias_scale_by_replica=bias_scale_by_replica(dump) or None,
        burnin_fraction=spec.burnin,
    )

    if reuse or plot_only:
        all_rung = _load_json(out_dir / "fes_all_rung_normalized.json")
        if plot_only:
            snis = _load_json(out_dir / "fes_snis.json")
        else:
            snis = _write_sample_fes(
                rows, dump=dump, out_dir=out_dir, estimator="opes", spec=spec,
            )
        mbar = _load_json(out_dir / "fes_mbar.json")
        state = state_live
        log_mbar = None
        fallback = mbar.get("estimator_fallback_reason")
    else:
        all_rung = _write_sample_fes(
            rows, dump=dump, out_dir=out_dir, estimator="per_replica", spec=spec,
        )
        snis = _write_sample_fes(
            rows, dump=dump, out_dir=out_dir, estimator="opes", spec=spec,
        )
        log_mbar, mbar_extra, fallback = mbar_analysis_log_weights(
            rows,
            burnin_fraction=spec.burnin,
            replica_ladder=dump.get("replica_ladder"),
        )
        if fallback is not None or log_mbar is None:
            logger.warning("MBAR weights fell back: %s", fallback)
            log_mbar = log_all
        try:
            mbar = compute_replica0_reweight_fes(
                rows,
                cv_index=spec.ix,
                kbt=KBT,
                sigma=spec.sigma_1d,
                grid_min=spec.grid_x[0],
                grid_max=spec.grid_x[1],
                n_bins=spec.n_bins_1d,
                burnin_fraction=spec.burnin,
                log_weights=log_mbar,
                apply_burnin=True,
                n_blocks=int(n_blocks),
            )
        except ValueError as exc:
            logger.warning("block average skipped: %s", exc)
            mbar = compute_replica0_reweight_fes(
                rows,
                cv_index=spec.ix,
                kbt=KBT,
                sigma=spec.sigma_1d,
                grid_min=spec.grid_x[0],
                grid_max=spec.grid_x[1],
                n_bins=spec.n_bins_1d,
                burnin_fraction=spec.burnin,
                log_weights=log_mbar,
                apply_burnin=True,
            )
        mbar.update(mbar_extra)
        if fallback is not None:
            mbar["estimator_fallback_reason"] = fallback
        (out_dir / "fes_mbar.json").write_text(
            json.dumps(
                {k: v.tolist() if hasattr(v, "tolist") else v for k, v in mbar.items()},
                indent=2,
                default=str,
            )
            + "\n",
            encoding="utf-8",
        )
        state = state_live

    state = state_live
    state_json = {
        k: v for k, v in state.items() if k not in {"fes_2d_kbt", "x_centres", "y_centres"}
    }
    (out_dir / "fes_state_kernels.json").write_text(
        json.dumps(state_json, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "fes_state.json").write_text(
        json.dumps(state_json, indent=2) + "\n",
        encoding="utf-8",
    )
    _save_2d_npz(
        out_dir / "fes_state_kernels_2d.npz",
        state["x_centres"],
        state["y_centres"],
        state["fes_2d_kbt"],
    )
    _save_2d_npz(
        out_dir / "fes_state_2d.npz",
        state["x_centres"],
        state["y_centres"],
        state["fes_2d_kbt"],
    )

    xy_all, _w_all = _finite_cv_weights(rows, log_all, spec)
    xy_snis, _w_snis = _finite_cv_weights(rows, log_snis, spec)

    surfaces_1d = {
        "all-rung normalized": all_rung,
        SNIS_LABEL: snis,
        state_label: state,
        "MBAR": mbar,
    }
    rugs = {
        "all-rung normalized": xy_all[:, 0],
        SNIS_LABEL: xy_snis[:, 0],
        state_label: centers[:, 0] if centers.size else np.zeros(0),
        "MBAR": xy_all[:, 0],
    }

    if log_mbar is None:
        log_mbar, _extra, fallback = mbar_analysis_log_weights(
            rows,
            burnin_fraction=spec.burnin,
            replica_ladder=dump.get("replica_ladder"),
        )
        if fallback is not None or log_mbar is None:
            logger.warning("MBAR weights fell back: %s", fallback)
            log_mbar = log_all
    xy_est, log_est = _finite_cv_weights(rows, log_mbar, spec)
    rugs["MBAR"] = xy_est[:, 0]
    _plot_1d(
        surfaces_1d,
        out_dir / "fes_1d_four.png",
        f"{title}  round={completed}  {spec.xlabel}",
        spec,
        rugs=rugs,
    )

    n_hist_x, n_hist_y, hist_x_edges, hist_y_edges = shared_adaptive_histogram_mesh(
        xy_all, spec,
    )
    x_all, y_all, fes_all, _, _ = weighted_fes_histogram_2d(
        xy_all, _w_all, spec, n_bins_x=n_hist_x, n_bins_y=n_hist_y,
    )
    x_snis, y_snis, fes_snis, _, _ = weighted_fes_histogram_2d(
        xy_snis, _w_snis, spec, n_bins_x=n_hist_x, n_bins_y=n_hist_y,
    )
    hx, hy, fes_hist_2d, _, _ = weighted_fes_histogram_2d(
        xy_est, log_est, spec, n_bins_x=n_hist_x, n_bins_y=n_hist_y,
    )
    _save_2d_npz(
        out_dir / "fes_all_rung_2d.npz",
        x_all,
        y_all,
        fes_all,
        x_edges=hist_x_edges,
        y_edges=hist_y_edges,
    )
    _save_2d_npz(
        out_dir / "fes_snis_2d.npz",
        x_snis,
        y_snis,
        fes_snis,
        x_edges=hist_x_edges,
        y_edges=hist_y_edges,
    )
    _save_2d_npz(
        out_dir / "fes_mbar_histogram_2d.npz",
        hx,
        hy,
        fes_hist_2d,
        x_edges=hist_x_edges,
        y_edges=hist_y_edges,
    )

    plumed_npz = out_dir / "fes_mbar_2d.npz"
    if (reuse or plot_only) and _npz_has_bins(plumed_npz, spec.n_bins_2d):
        loaded_plumed = np.load(plumed_npz)
        x_mbar, y_mbar, fes_mbar = (
            loaded_plumed["x"],
            loaded_plumed["y"],
            loaded_plumed["fes_kbt"],
        )
    else:
        x_mbar, y_mbar, fes_mbar = _sample_fes_2d(rows, log_mbar, spec)
        _save_2d_npz(plumed_npz, x_mbar, y_mbar, fes_mbar)

    x_hist, fes_hist = weighted_fes_histogram_1d(
        xy_est[:, 0],
        log_est,
        grid_min=spec.grid_x[0],
        grid_max=spec.grid_x[1],
        n_bins=spec.n_bins_1d,
    )
    x_kde, fes_kde = weighted_fes_kde_1d(
        xy_est[:, 0],
        log_est,
        grid_min=spec.grid_x[0],
        grid_max=spec.grid_x[1],
        n_bins=spec.n_bins_1d,
    )
    x_spl, fes_spl = weighted_fes_spline_1d(
        xy_est[:, 0],
        log_est,
        grid_min=spec.grid_x[0],
        grid_max=spec.grid_x[1],
        n_bins=spec.n_bins_1d,
    )
    kx, ky, fes_kde_2d = weighted_fes_kde_2d(xy_est, log_est, spec)
    x_all_k, y_all_k, fes_all_k = _sample_fes_2d(rows, log_all, spec)
    x_snis_k, y_snis_k, fes_snis_k = _sample_fes_2d(rows, log_snis, spec)
    _save_2d_npz(out_dir / "fes_mbar_scott_kde_2d.npz", kx, ky, fes_kde_2d)
    _save_2d_npz(out_dir / "fes_all_rung_kernel_2d.npz", x_all_k, y_all_k, fes_all_k)
    _save_2d_npz(out_dir / "fes_snis_kernel_2d.npz", x_snis_k, y_snis_k, fes_snis_k)
    if density == "scott":
        x_mbar_plot, y_mbar_plot, fes_mbar_plot = kx, ky, fes_kde_2d
        mbar_label = "MBAR Scott KDE"
    else:
        x_mbar_plot, y_mbar_plot, fes_mbar_plot = x_mbar, y_mbar, fes_mbar
        mbar_label = "MBAR"
    four_panels = [
        ("all-rung normalized", x_all_k, y_all_k, fes_all_k, xy_all, "samples"),
        (SNIS_LABEL, x_snis_k, y_snis_k, fes_snis_k, xy_snis, "samples"),
        (state_label, state["x_centres"], state["y_centres"], state["fes_2d_kbt"], centers, "kernels"),
        (mbar_label, x_mbar_plot, y_mbar_plot, fes_mbar_plot, xy_est, "samples"),
    ]
    if fit_axes == "balanced":
        plot_vmax = BALANCED_FES_VMAX_KBT
        balanced_x, balanced_y = balanced_plot_limits(
            [
                (label, x, y, fes, xy)
                for label, x, y, fes, xy, _kind in four_panels
                if label != "all-rung normalized"
            ],
        )
        plot_limits = {
            label: (balanced_x, balanced_y)
            for label, _x, _y, _fes, _xy, _kind in four_panels
        }
        logger.info(
            "balanced plot limits x=[%.4g, %.4g] y=[%.4g, %.4g]  vmax=%g kBT",
            *balanced_x,
            *balanced_y,
            plot_vmax,
        )
    else:
        plot_vmax = fes_vmax_kbt
        plot_limits = {state_label: (spec_state.grid_x, spec_state.grid_y)}
    _plot_2d_panel(
        four_panels,
        out_dir / "fes_2d_four.png",
        f"{title}  round={completed}",
        spec,
        limits_by_label=plot_limits,
        share_axes=True,
        vmax_kbt=plot_vmax,
    )
    estimator_1d = {
        "MBAR histogram": {
            "grid_cv": x_hist.tolist(),
            "fes_kbt": fes_hist.tolist(),
        },
        "MBAR Scott KDE": {
            "grid_cv": x_kde.tolist(),
            "fes_kbt": fes_kde.tolist(),
        },
        "MBAR spline": {
            "grid_cv": x_spl.tolist(),
            "fes_kbt": fes_spl.tolist(),
        },
        state_label: state,
    }
    (out_dir / "fes_mbar_estimators_1d.json").write_text(
        json.dumps(
            {
                name: {
                    "grid_cv": payload["grid_cv"]
                    if "grid_cv" in payload
                    else np.asarray(payload.get("grid_cv", []), dtype=np.float64).tolist(),
                    "fes_kbt": np.asarray(payload["fes_kbt"], dtype=np.float64).tolist(),
                }
                for name, payload in estimator_1d.items()
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    _plot_1d_overlay(
        estimator_1d,
        out_dir / "fes_mbar_estimators_1d.png",
        f"{title}  round={completed}  MBAR density models  {spec.xlabel}",
        spec,
    )
    _plot_2d_panel(
        [
            ("MBAR histogram", hx, hy, fes_hist_2d, xy_est, "samples"),
            ("MBAR Scott KDE", kx, ky, fes_kde_2d, xy_est, "samples"),
            (
                state_label,
                state["x_centres"],
                state["y_centres"],
                state["fes_2d_kbt"],
                centers,
                "kernels",
            ),
            ("MBAR PLUMED KDE", x_mbar, y_mbar, fes_mbar, xy_est, "samples"),
        ],
        out_dir / "fes_mbar_estimators_2d.png",
        f"{title}  round={completed}  MBAR density models",
        spec,
        cell_edges={"MBAR histogram": (hist_x_edges, hist_y_edges)},
        limits_by_label={state_label: (spec_state.grid_x, spec_state.grid_y)},
        share_axes=False,
    )

    meta = {
        "run_dir": str(run_dir),
        "cell": title,
        "cv_x": spec.cv_x,
        "cv_y": spec.cv_y,
        "source_dump": str(dump_path),
        "mc_step": int(mc_step),
        "completed_round": int(completed),
        "n_samples": len(rows),
        "snis_policy": snis.get("opes_pooling_policy"),
        "snis_n_used": snis.get("opes_n_used"),
        "snis_ess_over_n": snis.get("opes_ess_over_n"),
        "mbar_ess_over_n": mbar.get("mbar_ess_over_n"),
        "mbar_overlap_min": mbar.get("mbar_overlap_min"),
        "mbar_n_states": mbar.get("mbar_n_states"),
        "mbar_converged": mbar.get("mbar_converged"),
        "mbar_fallback": mbar.get("estimator_fallback_reason"),
        "state_n_kernels": state.get("n_kernels"),
        "state_method": state.get("method"),
        "state_height_rule": state.get("height_rule", state_rule),
        "state_n_deposits": state.get("n_deposits"),
        "state_n_all_replicas": len(rows_all),
        "all_rung_ess": all_rung.get("effective_sample_size"),
        "replica_idx_max": replica_idx_max,
        "grid_x": [float(spec.grid_x[0]), float(spec.grid_x[1])],
        "grid_y": [float(spec.grid_y[0]), float(spec.grid_y[1])],
        "sample_density": density,
        "sample_density_warnings": sample_density_warnings(spec, spec.n_bins_2d),
        "hist_n_bins_x": int(n_hist_x),
        "hist_n_bins_y": int(n_hist_y),
        "state_bank_groups": state_bank_groups(replica_idx_max=replica_idx_max),
        "state_grid_x": [float(spec_state.grid_x[0]), float(spec_state.grid_x[1])],
        "state_grid_y": [float(spec_state.grid_y[0]), float(spec_state.grid_y[1])],
    }
    meta.update(block_average_summary_from_fes(mbar))
    if spec.cv_x == "ligand_rmsd" and rows:
        rmsd_nm = np.asarray([row.cv[spec.ix] for row in rows], dtype=np.float64)
        meta["rmsd_basin_occupancy"] = rmsd_basin_occupancy(rmsd_nm)
    (out_dir / "fes_four_summary.json").write_text(
        json.dumps(meta, indent=2) + "\n",
        encoding="utf-8",
    )
    return meta


def build_parser() -> argparse.ArgumentParser:
    """CLI for the four-estimator FES plotter."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument(
        "--out-root",
        type=Path,
        default=None,
        help="parent for per-run fes_four/ directories (default: each run_dir)",
    )
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="reuse MBAR / STATE / all-rung surfaces; always refresh SNIS",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="redraw PNGs from existing JSON/NPZ without recomputing surfaces",
    )
    parser.add_argument(
        "--replica-idx-max",
        type=int,
        default=None,
        help="keep only rungs replica_idx<=N (e.g. 1 = r0 and r1)",
    )
    parser.add_argument(
        "--sample-density",
        choices=SAMPLE_DENSITIES,
        default="histogram",
        help="MBAR panel density: histogram (default), Scott KDE, or PLUMED dump_sigma KDE",
    )
    parser.add_argument(
        "--state-height-rule",
        choices=STATE_HEIGHT_RULES,
        default=None,
        help="STATE kernel height rule: live OPES bank (default) or a journal "
        "replay rule (snis, mbar, equal_rung, path_weight, vanilla, snis_samples)",
    )
    parser.add_argument(
        "--state-from-samples",
        action="store_true",
        help="approximate a deposit journal from the CV dump (not 1-to-1 with deposits)",
    )
    parser.add_argument(
        "--compare-state",
        action="store_true",
        help="after the per-run figures, draw the two STATE surfaces side by side "
        "on one shared, padded CV box",
    )
    parser.add_argument(
        "--compare-pad-frac",
        type=float,
        default=0.20,
        help="padding on each side of the union STATE span (default 0.20)",
    )
    parser.add_argument(
        "--compare-fit-axes",
        choices=("significant", "all"),
        default="significant",
        help="STATE box from significant live kernels or every live kernel",
    )
    parser.add_argument(
        "--fit-axes",
        choices=FIT_AXES_CHOICES,
        default="significant",
        help="per-run FES axes: significant kernels (default), all samples+deposits, "
        "or balanced (crop to shared F<=100 kBT within [0, 2] nm)",
    )
    parser.add_argument(
        "--fes-vmax",
        type=float,
        default=FES_VMAX_KBT,
        help="F/kBT cutoff for the display mesh (default 1000). "
        "The mixture is re-evaluated on a fine grid over F<=this span.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for run_dir in args.run_dirs:
        subdir = fes_subdir(
            replica_idx_max=args.replica_idx_max,
            fit_axes_from=str(args.fit_axes),
        )
        out = (
            Path(args.out_root) / cell_title(run_dir) / subdir
            if args.out_root is not None
            else run_dir / subdir
        )
        pin = None
        sibling = run_dir / "fes_four" / "fes_four_summary.json"
        if args.replica_idx_max is not None and sibling.is_file():
            pin = Path(_load_json(sibling)["source_dump"])
        meta = generate_run(
            run_dir,
            out,
            reuse=bool(args.reuse),
            plot_only=bool(args.plot_only),
            replica_idx_max=args.replica_idx_max,
            pin_source_dump=pin,
            sample_density=str(args.sample_density),
            state_height_rule=args.state_height_rule,
            state_from_samples=bool(args.state_from_samples),
            fes_vmax_kbt=float(args.fes_vmax),
            fit_axes_from=str(args.fit_axes),
        )
        logger.info("wrote %s", out)
        logger.info("%s", json.dumps(meta, indent=2))
    if args.compare_state:
        if len(args.run_dirs) != 2:
            parser.error("--compare-state requires exactly two run directories")
        compare_out = compare_state_output_path(
            list(args.run_dirs),
            out_root=args.out_root,
        )
        compare_meta = compare_state_runs(
            list(args.run_dirs),
            compare_out,
            pad_frac=float(args.compare_pad_frac),
            replica_idx_max=args.replica_idx_max,
            state_height_rule=args.state_height_rule,
            state_from_samples=bool(args.state_from_samples),
            fit_axes_from=str(args.compare_fit_axes),
            overlay_points=True,
            vmax_kbt=float(args.fes_vmax),
        )
        logger.info("%s", json.dumps(compare_meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
