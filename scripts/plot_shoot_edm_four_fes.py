#!/usr/bin/env python3
"""Four OneOPES FES estimators from a live MW shoot-EDM run.

Methods (see ``docs/opes_postprocessing.md``):

* ``per_replica`` — all-rung normalized (equal-rung prior)
* ``opes`` — SNIS (``opes_global``: all rungs, Girsanov + ``bias_scale``)
* ``state`` — live OPES bank via ``FES_from_State`` (``TorchOPESBias``
  centers, widths, and heights). Histogram panels still follow
  ``--replica-idx-max``.
* ``mbar`` — multi-state mixture on the recorded ladder

Journal STATE SNIS uses a Torch-batched unmerged mixture (CUDA when
available). Balanced mode scouts on a coarse grid and skips the refine
pass when the cropped box is unchanged. Independent run dirs can be
processed with ``--parallel N``.

Example::

    pixi run python scripts/plot_shoot_edm_four_fes.py \\
        --state-height-rule snis --fit-axes balanced --device auto --parallel 4 \\
        outputs/tube_mw_mek1_alpha_scan/a05_pace1_geom_pergroup_shoot_edm
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import multiprocessing
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import torch

from scipy.interpolate import UnivariateSpline
from scipy.ndimage import label as ndimage_label

from tps_cofolding.evaluation.fes_histogram import compute_fes_1d, compute_fes_2d
from tps_cofolding.evaluation.fes_smoothing import compute_fes_1d_kde, compute_fes_2d_kde
from tps_cofolding.evaluation.tps.deposit_journal import (
    journal_height_scales,
    journal_is_live_bank,
    journal_kernel_fes_1d,
    journal_kernel_fes_2d,
    load_deposit_journal_jsonl,
    load_multithermal_journal_jsonl,
    multithermal_records_from_payload,
    records_from_payload,
    records_from_samples,
    resolve_journal_device,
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
STATE_LIVE_LABEL = "STATE (live bank)"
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
STATE_SAMPLE_LABELS = {
    "snis": "STATE (SNIS samples)",
    "mbar": "STATE (MBAR samples)",
    "equal_rung": "STATE (equal-rung samples)",
}
STATE_MBAR_SAMPLES_LABEL = STATE_SAMPLE_LABELS["mbar"]
STATE_MBAR_SAMPLES_NPZ = "fes_state_mbar_samples_2d.npz"
JOURNAL_HEIGHT_RULES = frozenset({"snis", "mbar", "equal_rung", "path_weight", "vanilla"})
N_BINS_1D = 100
N_BINS_2D = 80
N_BINS_KERNEL_2D = 160
N_BINS_KERNEL_SCOUT = 64
PANEL_NAMES = ("all_rung", "snis", "state", "mbar")
MBAR_CACHE_NAME = "mbar_log_weights.npz"
FES_VMAX_KBT = 1000.0
FES_CONTOUR_STEP = 5.0
FES_CMAP = "viridis"
MAX_SCATTER = 2500
OVERLAY_STATE_KERNELS = True
KERNEL_OVERLAY_SIZE = 6.0
KERNEL_OVERLAY_ALPHA = 0.1
REPLICA_OVERLAY_CMAP = LinearSegmentedColormap.from_list(
    "replica_on_viridis",
    ("#1f77b4", "#d627a8", "#d62728"),
)
REPLICA_HALO_SCALE = 2.4
REPLICA_HALO_ALPHA = 0.90
REPLICA_OVERLAY_ALPHA = 0.65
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


LENGTH_CVS = frozenset({"ligand_rmsd", "ligand_pocket_dist", "rmsd_to_bound"})
CV_SIGMA_DEFAULTS = {
    "ligand_rmsd": 0.02,
    "ligand_pocket_dist": 0.02,
    "rmsd_to_bound": 0.02,
    "ligand_contacts": 8.0,
    "ligand_theta": 0.15,
    "ligand_phi": 0.15,
}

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
    window_x: tuple[float, float] | None = None,
    window_y: tuple[float, float] | None = None,
    pad_frac: float = 0.08,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Shared axis limits for balanced mode: max extent with ``F <= vmax``.

    The span is the padded union of every panel's ``F <= vmax`` primary basin,
    then clipped to ``window`` (typically ``[0, 2]`` nm). Length CVs keep that
    box; contacts and angles pass an infinite window so the well stays in
    frame. Panels with no cells at or below ``vmax`` are skipped.
    """
    win_x = window if window_x is None else window_x
    win_y = window if window_y is None else window_y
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
        fallback_x = (lo, hi) if math.isfinite(win_x[0]) and math.isfinite(win_x[1]) else (0.0, 1.0)
        fallback_y = (lo, hi) if math.isfinite(win_y[0]) and math.isfinite(win_y[1]) else (0.0, 1.0)
        return fallback_x, fallback_y
    grid_x = shared_axis_from_spans(spans_x, pad_frac=float(pad_frac))
    grid_y = shared_axis_from_spans(spans_y, pad_frac=float(pad_frac))
    return (
        _clip_span_to_window(grid_x, win_x),
        _clip_span_to_window(grid_y, win_y),
    )


def state_bank_groups(*, replica_idx_max: int | None = None) -> list[int]:
    """Shared Explore STATE is always the group-0 bank."""
    del replica_idx_max
    return [0]


def state_kernel_label(rule: str, *, from_samples: bool = False) -> str:
    """Panel title for a STATE height rule."""
    name = str(rule).strip().lower()
    if from_samples and name in STATE_SAMPLE_LABELS:
        return STATE_SAMPLE_LABELS[name]
    if name not in STATE_KERNEL_LABELS:
        raise ValueError(f"unknown STATE height rule {rule!r}")
    return STATE_KERNEL_LABELS[name]


def resolve_state_height_rule(
    requested: str | None,
    *,
    has_journal: bool,
    journal_is_live_bank: bool = False,
    has_sample_path_weights: bool = False,
) -> tuple[str, bool]:
    """Pick a STATE rule. The default is the live OPES bank.

    SNIS / MBAR / equal-rung reconstruct heights from raw deposits. A
    ``live_bank`` journal has no path weights. When the CV dump carries
    usable path weights, those rules stay requested and the plotter
    synthesizes a sample journal. Otherwise they fall back to live
    ``FES_from_State``.
    """
    name = None if requested is None else str(requested).strip().lower()
    if name in (None, "", "auto", "live"):
        return "live", False
    if name not in STATE_HEIGHT_RULES:
        raise ValueError(
            f"state_height_rule must be one of {STATE_HEIGHT_RULES}, got {requested!r}",
        )
    if name in JOURNAL_HEIGHT_RULES and not has_journal and not has_sample_path_weights:
        raise ValueError(
            f"STATE height rule {name!r} needs a deposit journal",
        )
    if name in {"snis", "mbar", "equal_rung"} and journal_is_live_bank:
        if has_sample_path_weights:
            return name, False
        return "live", True
    return name, False


def samples_have_path_weights(rows: list[Any]) -> bool:
    """True when at least one dump row can produce a finite path weight."""
    for row in rows:
        if row.log_path_weight is not None and np.isfinite(float(row.log_path_weight)):
            return True
        sums = getattr(row, "stat_sums", None)
        if sums is not None:
            return True
    return False


def synthesize_journal_from_samples(rows: list[Any], dump: dict[str, Any]) -> list[Any]:
    """Build a raw-looking journal from CV-dump samples for STATE SNIS."""
    return records_from_samples(
        rows,
        sigma=dump_sigma_tuple(dump),
        bias_scale_by_replica=ladder_scale_by_replica(dump, "bias_scale"),
        score_scale_by_replica=ladder_scale_by_replica(dump, "score_scale"),
        noise_scale_by_replica=ladder_scale_by_replica(dump, "noise_scale"),
    )


def use_composite_journal_snis(*, from_samples: bool, has_mt_journal: bool) -> bool:
    """Replay checkpoint kernels only for raw deposit journals, not CV-dump rows."""
    return (not from_samples) and bool(has_mt_journal)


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


def load_run_multithermal_journal(
    *,
    state_pt: Path,
    payload: dict[str, Any],
) -> list[Any]:
    """Load ``multithermal_journal.jsonl`` beside ``state.pt``, else the payload."""
    sidecar = Path(state_pt).parent / "multithermal_journal.jsonl"
    if sidecar.is_file():
        return load_multithermal_journal_jsonl(sidecar)
    return multithermal_records_from_payload(payload.get("multithermal_journal") or [])


def _replica_kernel_map(
    graph: Any,
    *,
    replica_idx_max: int | None = None,
) -> dict[int, TorchOPESBias]:
    """Map replica index to the shared Explore OPES leaf for that group."""
    sharing = group_of_replica_from_bias_graph(graph)
    by_group: dict[int, TorchOPESBias] = {}
    out: dict[int, TorchOPESBias] = {}
    for slot, gid in sharing.items():
        rid = int(slot)
        if replica_idx_max is not None and rid > int(replica_idx_max):
            continue
        gid_i = int(gid)
        if gid_i not in by_group:
            try:
                by_group[gid_i] = _opes_for_group(graph, gid_i)
            except (StopIteration, RuntimeError):
                continue
        out[rid] = by_group[gid_i]
    return out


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
    *,
    backend: str = "auto",
    device: str | torch.device | None = "auto",
) -> np.ndarray:
    """1-D unmerged mixture along the first journaled CV."""
    return journal_kernel_fes_1d(
        records,
        heights,
        axis,
        backend=backend,
        device=device,
    )


def resolve_plot_device(device: str | torch.device | None = "auto") -> torch.device:
    """CLI device string → Torch device (``auto`` prefers CUDA)."""
    return resolve_journal_device(device)


def parse_panels(raw: str | None) -> frozenset[str]:
    """Parse ``--panels`` (comma-separated or ``all``)."""
    if raw is None or not str(raw).strip() or str(raw).strip().lower() == "all":
        return frozenset(PANEL_NAMES)
    names = {part.strip().lower() for part in str(raw).split(",") if part.strip()}
    unknown = names - set(PANEL_NAMES)
    if unknown:
        raise ValueError(f"unknown FES panel(s) {sorted(unknown)}; expected {PANEL_NAMES}")
    return frozenset(names)


def spec_axes_unchanged(
    left: FourFesSpec,
    right: FourFesSpec,
    *,
    atol: float = 1.0e-12,
) -> bool:
    """True when plot boxes and kernel bin counts match."""
    return (
        abs(float(left.grid_x[0]) - float(right.grid_x[0])) <= atol
        and abs(float(left.grid_x[1]) - float(right.grid_x[1])) <= atol
        and abs(float(left.grid_y[0]) - float(right.grid_y[0])) <= atol
        and abs(float(left.grid_y[1]) - float(right.grid_y[1])) <= atol
        and int(left.n_bins_kernel_2d) == int(right.n_bins_kernel_2d)
    )


def mbar_cache_fingerprint(
    *,
    dump_path: Path,
    burnin_fraction: float,
    replica_ladder: list[Any] | None,
) -> dict[str, Any]:
    """Identity for a cached MBAR weight vector."""
    path = Path(dump_path)
    stat = path.stat()
    ladder_blob = json.dumps(replica_ladder or [], sort_keys=True, default=str)
    ladder_hash = hashlib.sha256(ladder_blob.encode("utf-8")).hexdigest()[:16]
    return {
        "dump_path": str(path.resolve()),
        "dump_mtime_ns": int(stat.st_mtime_ns),
        "dump_size": int(stat.st_size),
        "burnin_fraction": float(burnin_fraction),
        "ladder_hash": ladder_hash,
    }


def save_mbar_cache(
    path: Path,
    log_weights: np.ndarray,
    fingerprint: dict[str, Any],
) -> None:
    """Write MBAR log-weights plus a JSON fingerprint sidecar in one NPZ."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(fingerprint, sort_keys=True).encode("utf-8")
    np.savez_compressed(
        path,
        log_weights=np.asarray(log_weights, dtype=np.float64),
        fingerprint_json=np.frombuffer(blob, dtype=np.uint8),
    )


def load_mbar_cache(
    path: Path,
    fingerprint: dict[str, Any],
) -> np.ndarray | None:
    """Return cached MBAR log-weights when the fingerprint matches."""
    dest = Path(path)
    if not dest.is_file():
        return None
    payload = np.load(dest, allow_pickle=False)
    raw = bytes(np.asarray(payload["fingerprint_json"], dtype=np.uint8).tobytes())
    stored = json.loads(raw.decode("utf-8"))
    if stored != fingerprint:
        return None
    return np.asarray(payload["log_weights"], dtype=np.float64)


def journal_state_payload(
    records: list[Any],
    spec: FourFesSpec,
    *,
    rule: str,
    vmax_kbt: float | None = None,
    heights: np.ndarray | None = None,
    scout_n_bins: int | None = None,
    backend: str = "auto",
    device: str | torch.device | None = "auto",
) -> tuple[dict[str, Any], np.ndarray]:
    """2-D + 1-D journal-mixture FES in the STATE payload shape.

    When ``vmax_kbt`` is set, a scout surface on ``spec`` is cropped to
    ``F <= vmax`` and the mixture is re-evaluated on that fine mesh.
    A second pass is skipped when the refined box and bin count match the
    scout evaluation.
    """
    n_fine = int(spec.n_bins_kernel_2d)
    if vmax_kbt is not None and scout_n_bins is not None:
        n_scout = max(2, int(scout_n_bins))
    else:
        n_scout = n_fine
    axis_x = np.linspace(spec.grid_x[0], spec.grid_x[1], n_scout)
    axis_y = np.linspace(spec.grid_y[0], spec.grid_y[1], n_scout)
    fes_2d, centers, heights = journal_kernel_fes_2d(
        records,
        rule,
        axis_x,
        axis_y,
        kbt=KBT,
        heights=heights,
        backend=backend,
        device=device,
    )
    n_refine_passes = 0
    if vmax_kbt is not None:
        refined = refine_spec_to_cutoff_mesh(
            spec, axis_x, axis_y, fes_2d, vmax=float(vmax_kbt),
        )
        try:
            span_x, span_y = fes_surface_span(
                axis_x, axis_y, fes_2d, vmax=float(vmax_kbt), keep="primary",
            )
        except ValueError:
            span_x, span_y = spec.grid_x, spec.grid_y
        cropped = not spec_axes_unchanged(
            replace(spec, n_bins_kernel_2d=n_scout),
            replace(spec, grid_x=span_x, grid_y=span_y, n_bins_kernel_2d=n_scout),
        )
        if n_scout != n_fine or cropped:
            spec = refined
            n_grid = int(spec.n_bins_kernel_2d)
            axis_x = np.linspace(spec.grid_x[0], spec.grid_x[1], n_grid)
            axis_y = np.linspace(spec.grid_y[0], spec.grid_y[1], n_grid)
            fes_2d, centers, heights = journal_kernel_fes_2d(
                records,
                rule,
                axis_x,
                axis_y,
                kbt=KBT,
                heights=heights,
                backend=backend,
                device=device,
            )
            n_refine_passes = 1
    axis_1d = np.linspace(spec.grid_x[0], spec.grid_x[1], int(spec.n_bins_1d))
    fes_1d = _journal_mixture_fes_1d(
        records, heights, axis_1d, backend=backend, device=device,
    )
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
        "n_refine_passes": n_refine_passes,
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


def dump_cv_names(dump: dict[str, Any]) -> list[str]:
    """CV names stored on each dump sample."""
    names = [str(name) for name in (dump.get("dump_cvs") or dump.get("stored_cv_names") or [])]
    return names


def peek_dump_cv_names(dump_path: Path) -> list[str]:
    """Read ``dump_cvs`` from the start of a dump without loading samples."""
    with Path(dump_path).open(encoding="utf-8") as handle:
        chunk = handle.read(8192)
    match = re.search(r'"dump_cvs"\s*:\s*\[(.*?)\]', chunk, flags=re.S)
    if match is None:
        raise ValueError(f"cannot read dump_cvs from {dump_path}")
    return [
        token.strip().strip('"').strip("'")
        for token in match.group(1).split(",")
        if token.strip()
    ]


def iter_cv_pairs(names: Sequence[str]) -> list[tuple[str, str]]:
    """Every unordered pair ``(cv_i, cv_j)`` with ``i < j``."""
    labels = [str(name) for name in names]
    return [
        (labels[i], labels[j])
        for i in range(len(labels))
        for j in range(i + 1, len(labels))
    ]


def spec_uses_balanced_window(spec: FourFesSpec) -> bool:
    """True when both axes are nm length CVs that share the ``[0, 2]`` box."""
    return spec.cv_x in LENGTH_CVS and spec.cv_y in LENGTH_CVS


def cv_axis_window(name: str) -> tuple[float, float]:
    """``[0, 2]`` nm for length CVs; no clip for contacts or angles."""
    if str(name) in LENGTH_CVS:
        return (float(BALANCED_WINDOW[0]), float(BALANCED_WINDOW[1]))
    return (float("-inf"), float("inf"))


def _clip_span_to_window(
    span: tuple[float, float],
    window: tuple[float, float],
) -> tuple[float, float]:
    """Intersect ``span`` with ``window``; keep ``span`` if the clip is empty."""
    lo, hi = float(window[0]), float(window[1])
    left, right = float(span[0]), float(span[1])
    clipped = (max(lo, left), min(hi, right))
    if clipped[0] < clipped[1]:
        return clipped
    return (left, right)


def cv_sigma(dump: dict[str, Any], name: str, index: int) -> float:
    """Kernel width for one dumped CV."""
    raw = [float(v) for v in (dump.get("sigma") or ())]
    names = dump_cv_names(dump)
    if 0 <= index < len(raw) and index < 2 and names and names[index] == name:
        return float(raw[index])
    if name in CV_SIGMA_DEFAULTS:
        return float(CV_SIGMA_DEFAULTS[name])
    if raw:
        return float(raw[min(index, len(raw) - 1)])
    return 0.05


def _cv_grid_bounds(
    dump: dict[str, Any],
    name: str,
    index: int,
    sample_cv: np.ndarray | None,
) -> tuple[float, float]:
    names = dump_cv_names(dump)
    if names and index == 0 and name == names[0] and dump.get("grid0") is not None:
        return grid_bounds_from_centers(dump["grid0"])
    if names and index == 1 and name == names[1] and dump.get("grid1") is not None:
        return grid_bounds_from_centers(dump["grid1"])
    if sample_cv is not None:
        pts = np.asarray(sample_cv, dtype=np.float64)
        if pts.ndim == 2 and pts.shape[1] > index:
            col = pts[:, index]
            col = col[np.isfinite(col)]
            if col.size:
                lo, hi = float(np.min(col)), float(np.max(col))
                pad = 0.05 * (hi - lo) if hi > lo else 0.1
                return lo - pad, hi + pad
    if dump.get("grid0") is not None and index == 0:
        return grid_bounds_from_centers(dump["grid0"])
    if dump.get("grid1") is not None and index == 1:
        return grid_bounds_from_centers(dump["grid1"])
    raise ValueError(f"cannot infer grid for CV {name!r} (index {index})")


def resolve_four_fes_spec(
    dump: dict[str, Any],
    *,
    cv_x: str | None = None,
    cv_y: str | None = None,
    sample_cv: np.ndarray | None = None,
) -> FourFesSpec:
    """Read 2-D plot axes from a pooled CV dump.

    The default pair is the first two ``dump_cvs``. ``cv_x`` / ``cv_y`` select
    any stored pair; grids for extra CVs come from ``sample_cv`` columns.
    """
    names = dump_cv_names(dump)
    if len(names) < 2:
        raise ValueError("dump_cvs must list at least two collective variables")
    x_name = names[0] if cv_x is None else str(cv_x)
    y_name = names[1] if cv_y is None else str(cv_y)
    if x_name not in names or y_name not in names:
        raise ValueError(f"unknown CV pair {x_name!r}, {y_name!r}; have {names}")
    ix = names.index(x_name)
    iy = names.index(y_name)
    if dump.get("grid0") is None or dump.get("grid1") is None:
        if sample_cv is None and {ix, iy} != {0, 1}:
            raise ValueError("dump is missing grid0/grid1")
        if sample_cv is None:
            raise ValueError("dump is missing grid0/grid1")
    grid_x = _cv_grid_bounds(dump, x_name, ix, sample_cv)
    grid_y = _cv_grid_bounds(dump, y_name, iy, sample_cv)
    sigma_x = cv_sigma(dump, x_name, ix)
    sigma_y = cv_sigma(dump, y_name, iy)
    burnin = float(dump.get("burnin_fraction", 0.4))
    return FourFesSpec(
        cv_x=x_name,
        cv_y=y_name,
        ix=ix,
        iy=iy,
        grid_x=grid_x,
        grid_y=grid_y,
        sigma_1d=sigma_x,
        sigma_2d=(sigma_x, sigma_y),
        burnin=burnin,
    )


def project_deposit_records_to_spec(
    records: list[Any],
    spec: FourFesSpec,
) -> list[Any]:
    """Rewrite journal CVs so ``cv[:2]`` is the plotted pair."""
    sx, sy = (float(spec.sigma_2d[0]), float(spec.sigma_2d[1]))
    projected: list[Any] = []
    for rec in records:
        cv = tuple(float(v) for v in rec.cv)
        if spec.ix >= len(cv) or spec.iy >= len(cv):
            raise ValueError(
                f"deposit CV dim {len(cv)} cannot plot indices {spec.ix}, {spec.iy}",
            )
        projected.append(
            replace(rec, cv=(cv[spec.ix], cv[spec.iy]), sigma=(sx, sy)),
        )
    return projected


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
    device: str | torch.device | None = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """PLUMED ``FES_from_Reweighting`` kernel with a fixed bandwidth."""
    grid = np.linspace(float(grid_min), float(grid_max), int(n_bins))
    torch_device = resolve_plot_device(device)
    fes = fes_reweight_grid_kbt(
        torch.as_tensor(grid.reshape(-1, 1), dtype=torch.float64, device=torch_device),
        torch.as_tensor(
            np.asarray(cv, dtype=np.float64).reshape(-1, 1),
            dtype=torch.float64,
            device=torch_device,
        ),
        torch.as_tensor(
            np.asarray(log_w, dtype=np.float64).ravel(),
            dtype=torch.float64,
            device=torch_device,
        ),
        torch.as_tensor([float(sigma)], dtype=torch.float64, device=torch_device),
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
    cv_x: str | None = None,
    cv_y: str | None = None,
    default_cv_pair: tuple[str, str] | None = None,
) -> str:
    """Output folder: full ladder or ``fes_four_r0r{max}``; ``_full`` / ``_balanced`` suffixes."""
    base = "fes_four" if replica_idx_max is None else f"fes_four_r0r{int(replica_idx_max)}"
    name = str(fit_axes_from).strip().lower()
    if name == "all":
        base = f"{base}_full"
    elif name == "balanced":
        base = f"{base}_balanced"
    if cv_x is None or cv_y is None:
        return base
    pair = (str(cv_x), str(cv_y))
    if default_cv_pair is not None and pair == tuple(default_cv_pair):
        return base
    return f"{base}/cvpairs/{pair[0]}__{pair[1]}"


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
    device: str | torch.device | None = "auto",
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
        device=device,
    )
    if summary is None:
        raise ValueError(f"{estimator} produced no FES")
    return summary


def _copy_opes_to_device(kernel: TorchOPESBias, device: str | torch.device | None) -> TorchOPESBias:
    """Return ``kernel`` on ``device``, copying the bank when the device differs."""
    target = resolve_plot_device(device)
    current = torch.device(kernel.device)
    if current == target:
        return kernel
    return TorchOPESBias.from_state_dict(
        kernel.state_dict(),
        device=target,
        dtype=kernel.dtype,
    )


def _state_fes_1d(
    kernel: Any,
    spec: FourFesSpec,
    *,
    target_name: str,
    device: str | torch.device | None = "auto",
) -> dict[str, Any]:
    """Marginal STATE FES along the first dumped CV."""
    plot_device = resolve_plot_device(device)
    kernel = _copy_opes_to_device(kernel, plot_device)
    result = estimate_opes_kernel_fes(
        kernel,
        target_name=target_name,
        cv_x=spec.cv_x,
        cv_y=spec.cv_y,
        n_grid_points=spec.n_bins_kernel_2d,
        axis_x_bounds=spec.grid_x,
        axis_y_bounds=spec.grid_y,
        device=str(plot_device),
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
    device: str | torch.device | None = "auto",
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
    payload, centers = _state_fes_from_banks(
        banks, spec, target_name=target_name, device=device,
    )
    payload["height_rule"] = "live"
    return payload, centers


def _state_fes_from_banks(
    kernels: list[Any],
    spec: FourFesSpec,
    *,
    target_name: str,
    device: str | torch.device | None = "auto",
) -> tuple[dict[str, Any], np.ndarray]:
    """STATE FES from one or more group banks; overlay is the union of centers."""
    parts = [
        _state_fes_1d(kernel, spec, target_name=target_name, device=device)
        for kernel in kernels
    ]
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
    device: str | torch.device | None = "auto",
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
    torch_device = resolve_plot_device(device)
    fes = fes_reweight_grid_kbt(
        torch.as_tensor(flat, dtype=torch.float64, device=torch_device),
        torch.as_tensor(cv, dtype=torch.float64, device=torch_device),
        torch.as_tensor(log_kept, dtype=torch.float64, device=torch_device),
        torch.as_tensor(spec.sigma_2d, dtype=torch.float64, device=torch_device),
        mintozero=True,
    )
    return axis_x, axis_y, fes.detach().cpu().numpy().reshape(shape), cv, log_kept


def snis_kernel_state_payload(
    rows: list[Any],
    spec: FourFesSpec,
    *,
    dump: dict[str, Any],
    vmax_kbt: float | None = None,
    device: str | torch.device | None = "auto",
) -> tuple[dict[str, Any], np.ndarray]:
    """1-D + 2-D SNIS kernel FES in the STATE payload shape."""
    x, y, fes_2d, cv, log_kept = snis_reweight_fes_2d(
        rows, spec, dump=dump, device=device,
    )
    if vmax_kbt is not None:
        spec = refine_spec_to_cutoff_mesh(spec, x, y, fes_2d, vmax=float(vmax_kbt))
        x, y, fes_2d, cv, log_kept = snis_reweight_fes_2d(
            rows, spec, dump=dump, device=device,
        )
    x1, fes_1d = weighted_fes_plumed_kde_1d(
        cv[:, 0],
        log_kept,
        grid_min=spec.grid_x[0],
        grid_max=spec.grid_x[1],
        n_bins=spec.n_bins_1d,
        sigma=spec.sigma_1d,
        device=device,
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
    if len(records[0].cv) == 2:
        return np.asarray(
            [[float(rec.cv[0]), float(rec.cv[1])] for rec in records],
            dtype=np.float64,
        )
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
    scout_n_bins: int | None = None,
    device: str | torch.device | None = "auto",
    backend: str = "auto",
) -> tuple[dict[str, Any], np.ndarray]:
    """Return STATE payload and overlay centers for one height rule."""
    if state_rule == "live":
        return live_state_payload(
            banks,
            spec_state,
            target_name=title,
            vmax_kbt=fes_vmax_kbt,
            device=device,
        )
    if state_rule == "snis_samples":
        return snis_kernel_state_payload(
            rows, spec_state, dump=dump, vmax_kbt=fes_vmax_kbt, device=device,
        )
    if state_rule in JOURNAL_HEIGHT_RULES:
        return journal_state_payload(
            deposit_records,
            spec_state,
            rule=state_rule,
            vmax_kbt=fes_vmax_kbt,
            scout_n_bins=scout_n_bins,
            backend=backend,
            device=device,
        )
    raise ValueError(f"unsupported STATE height rule {state_rule!r}")


def softmax_log_weights(log_w: np.ndarray) -> np.ndarray:
    """Finite-weight softmax; ``-inf`` / NaN rows get height 0."""
    logits = np.asarray(log_w, dtype=np.float64)
    finite = np.isfinite(logits)
    if not np.any(finite):
        return np.zeros_like(logits, dtype=np.float64)
    shifted = np.where(finite, logits - float(np.max(logits[finite])), -np.inf)
    weights = np.exp(shifted)
    weights = np.where(np.isfinite(weights), weights, 0.0)
    total = float(weights.sum())
    if total <= 0.0:
        return np.zeros_like(logits, dtype=np.float64)
    return weights / total


def build_state_mbar_samples_surface(
    rows: list[Any],
    dump: dict[str, Any],
    spec: FourFesSpec,
    *,
    log_mbar: np.ndarray,
    vmax_kbt: float | None,
    scout_n_bins: int | None,
    device: str | torch.device | None = "cpu",
    cache_npz: Path | None = None,
    reuse: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Journal-mixture FES with CV-dump centers and MBAR softmax heights."""
    cache = Path(cache_npz) if cache_npz is not None else None
    if reuse and cache is not None and cache.is_file():
        return load_2d_fes_npz(cache)
    records = project_deposit_records_to_spec(
        synthesize_journal_from_samples(rows, dump),
        spec,
    )
    weights = np.asarray(log_mbar, dtype=np.float64)
    if len(records) != int(weights.size):
        raise ValueError(
            "STATE (MBAR samples) weight length "
            f"{int(weights.size)} != synthesized samples {len(records)}",
        )
    payload, _centers = journal_state_payload(
        records,
        spec,
        rule="mbar",
        heights=softmax_log_weights(weights),
        vmax_kbt=vmax_kbt,
        scout_n_bins=scout_n_bins,
        device=device,
    )
    x = np.asarray(payload["x_centres"], dtype=np.float64)
    y = np.asarray(payload["y_centres"], dtype=np.float64)
    fes = np.asarray(payload["fes_2d_kbt"], dtype=np.float64)
    if cache is not None:
        _save_2d_npz(cache, x, y, fes)
    return x, y, fes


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


def _subsample_indices(
    n_points: int,
    *,
    max_points: int = MAX_SCATTER,
    seed: int = 0,
) -> np.ndarray:
    """Deterministic indices so overlays stay readable and colors stay aligned."""
    n = int(n_points)
    cap = int(max_points)
    if n <= cap:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    idx = rng.choice(n, size=cap, replace=False)
    idx.sort()
    return np.asarray(idx, dtype=np.int64)


def _subsample_xy(
    xy: np.ndarray,
    *,
    max_points: int = MAX_SCATTER,
    seed: int = 0,
) -> np.ndarray:
    """Deterministic subsample so overlays stay readable."""
    pts = np.asarray(xy, dtype=np.float64)
    if pts.ndim != 2:
        return pts
    return pts[_subsample_indices(pts.shape[0], max_points=max_points, seed=seed)]


def overlay_n_rungs(dump: dict[str, Any], rows: list[Any] | None = None) -> int:
    """Number of ladder rungs for the replica overlay (r0 … rN)."""
    ids: list[int] = []
    for rung in dump.get("replica_ladder") or []:
        if "replica_idx" in rung:
            ids.append(int(rung["replica_idx"]))
    if rows:
        ids.extend(int(row.replica_idx) for row in rows)
    if not ids:
        return 1
    return int(max(ids)) + 1


def sample_overlay_xy(
    rows: list[Any],
    spec: FourFesSpec,
) -> tuple[np.ndarray, np.ndarray]:
    """Dump CV points and matching ``replica_idx`` for 2-D overlays."""
    if not rows:
        return np.zeros((0, 2), dtype=np.float64), np.zeros(0, dtype=np.int64)
    xy = np.asarray(
        [[row.cv[spec.ix], row.cv[spec.iy]] for row in rows],
        dtype=np.float64,
    )
    ridx = np.asarray([int(row.replica_idx) for row in rows], dtype=np.int64)
    return xy, ridx


def replica_overlay_colors(
    replica_idx: np.ndarray,
    n_rungs: int,
    *,
    cmap: Any = REPLICA_OVERLAY_CMAP,
) -> np.ndarray:
    """Saturated r0-blue → rN-red, no white midpoint (readable on viridis)."""
    ridx = np.asarray(replica_idx, dtype=np.float64).ravel()
    n = max(int(n_rungs), 1)
    if n <= 1:
        t = np.zeros_like(ridx)
    else:
        t = np.clip(ridx, 0.0, float(n - 1)) / float(n - 1)
    color_map = plt.get_cmap(cmap) if isinstance(cmap, str) else cmap
    return np.asarray(color_map(t), dtype=np.float64)


def _overlay_points_2d(
    ax: Any,
    xy: np.ndarray,
    *,
    kind: str,
    replica_idx: np.ndarray | None = None,
    n_rungs: int | None = None,
) -> None:
    """Draw samples or kernel centers on a 2-D FES panel."""
    pts = np.asarray(xy, dtype=np.float64)
    if pts.size == 0:
        return
    if kind == "kernels" and not OVERLAY_STATE_KERNELS:
        return
    ridx = None if replica_idx is None else np.asarray(replica_idx).ravel()
    if ridx is not None and ridx.size != pts.shape[0]:
        raise ValueError(
            f"replica_idx length {ridx.size} != overlay points {pts.shape[0]}",
        )
    subsample = kind != "kernels" or ridx is not None
    if subsample:
        keep = _subsample_indices(pts.shape[0])
        pts = pts[keep]
        if ridx is not None:
            ridx = ridx[keep]
    is_kernel = kind == "kernels"
    size = KERNEL_OVERLAY_SIZE if is_kernel else 6.0
    zorder = 4 if is_kernel else 3
    label = "kernels" if is_kernel else "samples"
    if ridx is None:
        ax.scatter(
            pts[:, 0],
            pts[:, 1],
            s=size,
            c="white",
            edgecolors="0.15",
            linewidths=0.2,
            alpha=KERNEL_OVERLAY_ALPHA if is_kernel else 0.1,
            zorder=zorder,
            rasterized=True,
            label=label,
        )
        return
    n_color = int(n_rungs) if n_rungs is not None else (
        int(np.max(ridx)) + 1 if ridx.size else 1
    )
    facecolors = replica_overlay_colors(ridx, n_color)
    ax.scatter(
        pts[:, 0],
        pts[:, 1],
        s=size * REPLICA_HALO_SCALE,
        c="white",
        edgecolors="none",
        linewidths=0.0,
        alpha=REPLICA_HALO_ALPHA,
        zorder=zorder,
        rasterized=True,
    )
    ax.scatter(
        pts[:, 0],
        pts[:, 1],
        s=size,
        c=facecolors,
        edgecolors="0.15",
        linewidths=0.25,
        alpha=REPLICA_OVERLAY_ALPHA,
        zorder=zorder + 1,
        rasterized=True,
        label=label,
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


def _unpack_fes_panel(
    panel: tuple[Any, ...],
) -> tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, np.ndarray | None]:
    """Accept the 6-field panel tuple or the 7-field replica-colored form."""
    if len(panel) == 7:
        label, x, y, fes, xy, kind, ridx = panel
        replica = None if ridx is None else np.asarray(ridx)
        return str(label), x, y, fes, xy, str(kind), replica
    if len(panel) != 6:
        raise ValueError(f"FES panel tuple must have 6 or 7 fields, got {len(panel)}")
    label, x, y, fes, xy, kind = panel
    return str(label), x, y, fes, xy, str(kind), None


def _plot_2d_panel(
    panels: list[tuple[Any, ...]],
    out_png: Path,
    title: str,
    spec: FourFesSpec,
    *,
    cell_edges: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    limits_by_label: dict[str, tuple[tuple[float, float], tuple[float, float]]] | None = None,
    share_axes: bool = True,
    vmax_kbt: float | None = None,
    n_rungs: int | None = None,
    contour_step: float = FES_CONTOUR_STEP,
) -> Any:
    edges_by_label = cell_edges or {}
    limits = limits_by_label or {}
    fig, axes = plt.subplots(
        2, 2, figsize=(8.8, 7.4), sharex=share_axes, sharey=share_axes,
    )
    for ax, panel in zip(axes.ravel(), panels):
        label, x, y, fes, xy, kind, ridx = _unpack_fes_panel(tuple(panel))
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
                x_e, y_e, masked, cmap=FES_CMAP, vmin=0.0, vmax=vmax, shading="flat",
            )
            _overlay_histogram_grid(ax, x_e, y_e)
        else:
            levels = fes_contour_levels(vmax=vmax, step=contour_step)
            xx, yy = np.meshgrid(x, y)
            filled = ax.contourf(
                xx,
                yy,
                masked,
                levels=levels,
                cmap=FES_CMAP,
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
        _overlay_points_2d(ax, xy, kind=kind, replica_idx=ridx, n_rungs=n_rungs)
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
    if n_rungs is not None and int(n_rungs) > 1:
        title = f"{title}   dots: r0 blue → r{int(n_rungs) - 1} red"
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
            cmap=FES_CMAP,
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


def load_2d_fes_npz(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load a saved 2-D FES surface ``(x, y, fes_kbt)``."""
    dest = Path(path)
    if not dest.is_file():
        raise FileNotFoundError(dest)
    data = np.load(dest)
    return (
        np.asarray(data["x"], dtype=np.float64),
        np.asarray(data["y"], dtype=np.float64),
        np.asarray(data["fes_kbt"], dtype=np.float64),
    )


def load_saved_state_panel(out_dir: Path) -> dict[str, Any]:
    """Rebuild the STATE payload from ``fes_state.json`` + ``fes_state_2d.npz``."""
    dest = Path(out_dir)
    x, y, fes = load_2d_fes_npz(dest / "fes_state_2d.npz")
    json_path = dest / "fes_state.json"
    payload: dict[str, Any] = dict(_load_json(json_path)) if json_path.is_file() else {}
    payload["x_centres"] = x
    payload["y_centres"] = y
    payload["fes_2d_kbt"] = fes
    return payload


def _state_label_from_saved(
    prev: dict[str, Any],
    *,
    state_height_rule: str | None,
    state_from_samples: bool,
) -> str:
    rule = str(state_height_rule or prev.get("state_height_rule") or "live")
    n_ker = int(prev.get("state_n_kernels") or 0)
    n_snis = int(prev.get("snis_n_used") or -1)
    from_samples = bool(state_from_samples) or (n_ker > 0 and n_ker == n_snis)
    return state_kernel_label(rule, from_samples=from_samples)


def _optional_2d_npz(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if not Path(path).is_file():
        return None
    return load_2d_fes_npz(path)


def redraw_from_saved_fes(
    out_dir: Path,
    *,
    rows: list[Any],
    dump: dict[str, Any],
    spec: FourFesSpec,
    title: str,
    fit_axes_from: str,
    balanced_fes_vmax_kbt: float,
    fes_vmax_kbt: float | None,
    sample_density: str,
    state_height_rule: str | None = None,
    state_from_samples: bool = False,
    contour_step: float = FES_CONTOUR_STEP,
    dump_path: Path | None = None,
    device: str = "cpu",
    mbar_cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Redraw PNGs from saved JSON/NPZ surfaces. Does not recompute FES."""
    dest = Path(out_dir)
    summary_path = dest / "fes_four_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(summary_path)
    prev = _load_json(summary_path)
    completed = int(prev.get("completed_round", prev.get("mc_step", 0)))
    state_label = _state_label_from_saved(
        prev,
        state_height_rule=state_height_rule,
        state_from_samples=state_from_samples,
    )
    state = load_saved_state_panel(dest)
    all_rung = _load_json(dest / "fes_all_rung_normalized.json")
    snis = _load_json(dest / "fes_snis.json")
    mbar = _load_json(dest / "fes_mbar.json")
    x_snis_k, y_snis_k, fes_snis_k = load_2d_fes_npz(dest / "fes_snis_kernel_2d.npz")
    density = str(sample_density).strip().lower()
    if density == "scott":
        x_mbar_plot, y_mbar_plot, fes_mbar_plot = load_2d_fes_npz(
            dest / "fes_mbar_scott_kde_2d.npz",
        )
        mbar_label = "MBAR Scott KDE"
    else:
        x_mbar_plot, y_mbar_plot, fes_mbar_plot = load_2d_fes_npz(dest / "fes_mbar_2d.npz")
        mbar_label = "MBAR"
    overlay_xy, overlay_ridx = sample_overlay_xy(rows, spec)
    n_rungs = overlay_n_rungs(dump, rows)
    spec_state = spec
    if prev.get("state_grid_x") and prev.get("state_grid_y"):
        spec_state = replace(
            spec,
            grid_x=(float(prev["state_grid_x"][0]), float(prev["state_grid_x"][1])),
            grid_y=(float(prev["state_grid_y"][0]), float(prev["state_grid_y"][1])),
        )
    source_dump = Path(dump_path) if dump_path is not None else Path(prev["source_dump"])
    log_mbar, _extra, fallback = resolve_mbar_log_weights(
        rows,
        dump=dump,
        dump_path=source_dump,
        spec=spec,
        out_dir=dest,
        reuse=True,
        device=device,
        cache_dir=mbar_cache_dir,
    )
    if fallback is not None or log_mbar is None:
        raise RuntimeError(
            f"STATE (MBAR samples) needs cached MBAR log weights: {fallback}",
        )
    state_mesh_vmax = (
        float(balanced_fes_vmax_kbt)
        if str(fit_axes_from) == "balanced"
        else fes_vmax_kbt
    )
    x_state_mbar, y_state_mbar, fes_state_mbar = build_state_mbar_samples_surface(
        rows,
        dump,
        spec_state,
        log_mbar=log_mbar,
        vmax_kbt=state_mesh_vmax,
        scout_n_bins=N_BINS_KERNEL_SCOUT,
        device=device,
        cache_npz=dest / STATE_MBAR_SAMPLES_NPZ,
        reuse=True,
    )
    surfaces_1d = {
        "all-rung normalized": all_rung,
        SNIS_LABEL: snis,
        state_label: state,
        "MBAR": mbar,
    }
    rugs = {
        "all-rung normalized": overlay_xy[:, 0],
        SNIS_LABEL: overlay_xy[:, 0],
        state_label: overlay_xy[:, 0],
        "MBAR": overlay_xy[:, 0],
    }
    _plot_1d(
        surfaces_1d,
        dest / "fes_1d_four.png",
        f"{title}  round={completed}  {spec.xlabel}",
        spec,
        rugs=rugs,
    )
    four_panels = [
        (
            STATE_MBAR_SAMPLES_LABEL,
            x_state_mbar,
            y_state_mbar,
            fes_state_mbar,
            overlay_xy,
            "kernels",
            overlay_ridx,
        ),
        (SNIS_LABEL, x_snis_k, y_snis_k, fes_snis_k, overlay_xy, "samples", overlay_ridx),
        (
            state_label,
            state["x_centres"],
            state["y_centres"],
            state["fes_2d_kbt"],
            overlay_xy,
            "kernels",
            overlay_ridx,
        ),
        (mbar_label, x_mbar_plot, y_mbar_plot, fes_mbar_plot, overlay_xy, "samples", overlay_ridx),
    ]
    if str(fit_axes_from) == "balanced":
        plot_vmax = float(balanced_fes_vmax_kbt)
        balanced_x, balanced_y = balanced_plot_limits(
            [
                (label, x, y, fes, xy)
                for label, x, y, fes, xy, _kind, _ridx in four_panels
            ],
            vmax=plot_vmax,
            window_x=cv_axis_window(spec.cv_x),
            window_y=cv_axis_window(spec.cv_y),
        )
        plot_limits = {
            label: (balanced_x, balanced_y)
            for label, _x, _y, _fes, _xy, _kind, _ridx in four_panels
        }
    else:
        plot_vmax = fes_vmax_kbt
        plot_limits = {state_label: (spec_state.grid_x, spec_state.grid_y)}
    _plot_2d_panel(
        four_panels,
        dest / "fes_2d_four.png",
        f"{title}  round={completed}",
        spec,
        limits_by_label=plot_limits,
        share_axes=True,
        vmax_kbt=plot_vmax,
        n_rungs=n_rungs,
        contour_step=contour_step,
    )
    estimator_json = dest / "fes_mbar_estimators_1d.json"
    if estimator_json.is_file():
        estimator_1d = _load_json(estimator_json)
        _plot_1d_overlay(
            estimator_1d,
            dest / "fes_mbar_estimators_1d.png",
            f"{title}  round={completed}  MBAR density models  {spec.xlabel}",
            spec,
        )
    hist = _optional_2d_npz(dest / "fes_mbar_histogram_2d.npz")
    kde = _optional_2d_npz(dest / "fes_mbar_scott_kde_2d.npz")
    plumed = _optional_2d_npz(dest / "fes_mbar_2d.npz")
    if hist is not None and kde is not None and plumed is not None:
        hx, hy, fes_hist_2d = hist
        kx, ky, fes_kde_2d = kde
        x_mbar, y_mbar, fes_mbar = plumed
        hist_npz = np.load(dest / "fes_mbar_histogram_2d.npz")
        cell_edges = None
        if "x_edges" in hist_npz.files and "y_edges" in hist_npz.files:
            cell_edges = {
                "MBAR histogram": (
                    np.asarray(hist_npz["x_edges"]),
                    np.asarray(hist_npz["y_edges"]),
                ),
            }
        _plot_2d_panel(
            [
                ("MBAR histogram", hx, hy, fes_hist_2d, overlay_xy, "samples", overlay_ridx),
                ("MBAR Scott KDE", kx, ky, fes_kde_2d, overlay_xy, "samples", overlay_ridx),
                (
                    state_label,
                    state["x_centres"],
                    state["y_centres"],
                    state["fes_2d_kbt"],
                    overlay_xy,
                    "kernels",
                    overlay_ridx,
                ),
                ("MBAR PLUMED KDE", x_mbar, y_mbar, fes_mbar, overlay_xy, "samples", overlay_ridx),
            ],
            dest / "fes_mbar_estimators_2d.png",
            f"{title}  round={completed}  MBAR density models",
            spec,
            cell_edges=cell_edges,
            limits_by_label={state_label: (spec_state.grid_x, spec_state.grid_y)},
            share_axes=False,
            n_rungs=n_rungs,
            contour_step=contour_step,
        )
    logger.info("redrawn PNGs from saved FES in %s", dest)
    return prev


def run_intra_fes_tasks(
    run_state: Any,
    run_sample: Any,
    run_mbar: Any,
    *,
    intra_workers: int,
) -> tuple[Any, Any, Any]:
    """Run STATE, sample FES, and MBAR, overlapping them when ``intra_workers>1``."""
    if int(intra_workers) > 1:
        with ThreadPoolExecutor(max_workers=max(3, int(intra_workers))) as pool:
            fut_state = pool.submit(run_state)
            fut_sample = pool.submit(run_sample)
            fut_mbar = pool.submit(run_mbar)
            return fut_state.result(), fut_sample.result(), fut_mbar.result()
    return run_state(), run_sample(), run_mbar()


def resolve_mbar_log_weights(
    rows: list[Any],
    *,
    dump: dict[str, Any],
    dump_path: Path,
    spec: FourFesSpec,
    out_dir: Path,
    reuse: bool,
    backend: str = "auto",
    device: str | torch.device | None = "auto",
    cache_dir: Path | None = None,
) -> tuple[np.ndarray | None, dict[str, Any], str | None]:
    """MBAR pooled weights, loaded from cache when the dump fingerprint matches."""
    fingerprint = mbar_cache_fingerprint(
        dump_path=dump_path,
        burnin_fraction=spec.burnin,
        replica_ladder=list(dump.get("replica_ladder") or []),
    )
    cache_path = Path(cache_dir or out_dir) / MBAR_CACHE_NAME
    cached = load_mbar_cache(cache_path, fingerprint)
    if cached is not None:
        logger.info("reused MBAR log weights from %s", cache_path)
        return cached, {}, None
    if reuse:
        local = load_mbar_cache(out_dir / MBAR_CACHE_NAME, fingerprint)
        if local is not None:
            logger.info("reused MBAR log weights from %s", out_dir / MBAR_CACHE_NAME)
            return local, {}, None
    log_mbar, extra, fallback = mbar_analysis_log_weights(
        rows,
        burnin_fraction=spec.burnin,
        replica_ladder=dump.get("replica_ladder"),
        backend=backend,
        device=None if device is None else str(device),
    )
    if log_mbar is not None and fallback is None:
        save_mbar_cache(cache_path, log_mbar, fingerprint)
    return log_mbar, extra, fallback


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
    balanced_fes_vmax_kbt: float = BALANCED_FES_VMAX_KBT,
    device: str = "auto",
    panels: frozenset[str] | None = None,
    scout_n_bins: int | None = N_BINS_KERNEL_SCOUT,
    intra_workers: int = 3,
    cv_x: str | None = None,
    cv_y: str | None = None,
    mbar_cache_dir: Path | None = None,
    contour_step: float = FES_CONTOUR_STEP,
) -> dict[str, Any]:
    """Build all four estimators for one run root."""
    density = str(sample_density).strip().lower()
    if density not in SAMPLE_DENSITIES:
        raise ValueError(f"sample_density must be one of {SAMPLE_DENSITIES}, got {sample_density!r}")
    wanted = frozenset(panels) if panels is not None else parse_panels(None)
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
    sample_cv = (
        np.asarray([list(row.cv) for row in rows], dtype=np.float64)
        if rows
        else None
    )
    spec = resolve_four_fes_spec(
        dump, cv_x=cv_x, cv_y=cv_y, sample_cv=sample_cv,
    )
    for msg in sample_density_warnings(spec, spec.n_bins_2d):
        logger.warning("%s", msg)
    title = cell_title(run_dir)
    if replica_idx_max is not None:
        title = f"{title}  r0-r{int(replica_idx_max)}"
    names = dump_cv_names(dump)
    if names and (spec.cv_x, spec.cv_y) != (names[0], names[1]):
        title = f"{title}  {spec.cv_x} vs {spec.cv_y}"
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
    fit_axes = str(fit_axes_from).strip().lower()
    if fit_axes not in FIT_AXES_CHOICES:
        raise ValueError(
            f"fit_axes_from must be one of {FIT_AXES_CHOICES}, got {fit_axes_from!r}",
        )
    if plot_only:
        spec_plot = (
            clip_spec_to_balanced_window(spec)
            if fit_axes == "balanced" and spec_uses_balanced_window(spec)
            else spec
        )
        return redraw_from_saved_fes(
            out_dir,
            rows=rows,
            dump=dump,
            spec=spec_plot,
            title=title,
            fit_axes_from=fit_axes,
            balanced_fes_vmax_kbt=float(balanced_fes_vmax_kbt),
            fes_vmax_kbt=fes_vmax_kbt,
            sample_density=density,
            state_height_rule=state_height_rule,
            state_from_samples=bool(state_from_samples),
            contour_step=float(contour_step),
            dump_path=dump_path,
            device=device,
            mbar_cache_dir=mbar_cache_dir,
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
    live_bank = journal_is_live_bank(deposit_records)
    has_sample_weights = samples_have_path_weights(rows)
    state_rule, state_fallback = resolve_state_height_rule(
        state_height_rule,
        has_journal=bool(deposit_records),
        journal_is_live_bank=live_bank,
        has_sample_path_weights=has_sample_weights,
    )
    from_samples = False
    if state_rule in {"snis", "mbar", "equal_rung"} and (
        live_bank or not deposit_records
    ) and has_sample_weights:
        deposit_records = synthesize_journal_from_samples(rows, dump)
        deposit_records = burnin_deposit_records(
            deposit_records, burnin_fraction=spec.burnin,
        )
        from_samples = True
        logger.info(
            "STATE %s synthesized %s CV-dump centers (live_bank journal has no path weights)",
            state_rule,
            len(deposit_records),
        )
    elif state_fallback:
        logger.warning(
            "STATE height rule %r needs a raw deposit journal or CV-dump path weights; "
            "live_bank snapshot used with FES_from_State (live heights)",
            state_height_rule,
        )
    if deposit_records:
        deposit_records = project_deposit_records_to_spec(deposit_records, spec)
    state_label = state_kernel_label(state_rule, from_samples=from_samples)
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
        mt_records = load_run_multithermal_journal(state_pt=state_pt, payload=payload)
        kernels = None
        if state_rule == "snis" and use_composite_journal_snis(
            from_samples=from_samples, has_mt_journal=bool(mt_records),
        ):
            kernels = _replica_kernel_map(graph, replica_idx_max=replica_idx_max)
            if not kernels:
                kernels = None
        journal_heights = journal_height_scales(
            deposit_records,
            state_rule,
            multithermal_records=mt_records if kernels is not None else None,
            kernels=kernels,
        )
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
                float(balanced_fes_vmax_kbt),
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
    if fit_axes == "balanced" and spec_uses_balanced_window(spec):
        spec = clip_spec_to_balanced_window(spec)
        spec_state = spec
    elif fit_axes == "balanced":
        parts = [arr for arr in (sample_xy, journal_xy) if arr.size]
        all_xy = np.vstack(parts) if parts else sample_xy
        spec_wide = fit_spec_to_points(spec, all_xy) if all_xy.size else spec
        spec = spec_wide
        spec_state = spec_wide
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
        float(balanced_fes_vmax_kbt)
        if fit_axes == "balanced"
        else (None if fit_axes == "all" else fes_vmax_kbt)
    )
    logger.info("panels=%s device=%s intra_workers=%s", sorted(wanted), device, intra_workers)

    def _run_state_panel() -> tuple[dict[str, Any], np.ndarray]:
        return build_state_panel(
            state_rule=state_rule,
            banks=banks,
            deposit_records=deposit_records,
            rows=rows,
            dump=dump,
            spec_state=spec_state,
            title=title,
            fes_vmax_kbt=state_mesh_vmax,
            scout_n_bins=(
                scout_n_bins
                if fit_axes == "balanced" or state_mesh_vmax is not None
                else None
            ),
            device=device,
            backend="auto",
        )

    def _run_sample_bundle() -> tuple[dict[str, Any], dict[str, Any], np.ndarray, np.ndarray]:
        all_w = reweight_log_weights_pooled(
            rows,
            kbt0=KBT,
            policy="equal_rung_legacy",
            tempering_mode=dump.get("tempering_mode"),
            burnin_fraction=spec.burnin,
        )
        snis_w = reweight_log_weights_pooled(
            rows,
            kbt0=KBT,
            policy=SNIS_POLICY,
            tempering_mode=dump.get("tempering_mode"),
            bias_scale_by_replica=bias_scale_by_replica(dump) or None,
            burnin_fraction=spec.burnin,
        )
        all_rung_local = _write_sample_fes(
            rows,
            dump=dump,
            out_dir=out_dir,
            estimator="per_replica",
            spec=spec,
            device=device,
        )
        snis_local = _write_sample_fes(
            rows,
            dump=dump,
            out_dir=out_dir,
            estimator="opes",
            spec=spec,
            device=device,
        )
        return all_rung_local, snis_local, all_w, snis_w

    def _run_mbar_bundle() -> tuple[np.ndarray | None, dict[str, Any], str | None, dict[str, Any] | None]:
        log_w, extra, reason = resolve_mbar_log_weights(
            rows,
            dump=dump,
            dump_path=dump_path,
            spec=spec,
            out_dir=out_dir,
            reuse=bool(reuse),
            device=device,
            cache_dir=mbar_cache_dir,
        )
        if reason is not None or log_w is None:
            return None, extra, reason, None
        try:
            payload = compute_replica0_reweight_fes(
                rows,
                cv_index=spec.ix,
                kbt=KBT,
                sigma=spec.sigma_1d,
                grid_min=spec.grid_x[0],
                grid_max=spec.grid_x[1],
                n_bins=spec.n_bins_1d,
                burnin_fraction=spec.burnin,
                log_weights=log_w,
                apply_burnin=True,
                n_blocks=int(n_blocks),
                device=device,
            )
        except ValueError as exc:
            logger.warning("block average skipped: %s", exc)
            payload = compute_replica0_reweight_fes(
                rows,
                cv_index=spec.ix,
                kbt=KBT,
                sigma=spec.sigma_1d,
                grid_min=spec.grid_x[0],
                grid_max=spec.grid_x[1],
                n_bins=spec.n_bins_1d,
                burnin_fraction=spec.burnin,
                log_weights=log_w,
                apply_burnin=True,
                device=device,
            )
        return log_w, extra, None, payload

    if reuse or plot_only:
        state_live, centers = _run_state_panel()
        all_rung = _load_json(out_dir / "fes_all_rung_normalized.json")
        if plot_only:
            snis = _load_json(out_dir / "fes_snis.json")
        else:
            snis = _write_sample_fes(
                rows,
                dump=dump,
                out_dir=out_dir,
                estimator="opes",
                spec=spec,
                device=device,
            )
        mbar = _load_json(out_dir / "fes_mbar.json")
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
        log_mbar = None
        fallback = mbar.get("estimator_fallback_reason")
    else:
        (state_live, centers), sample_bundle, mbar_bundle = run_intra_fes_tasks(
            _run_state_panel,
            _run_sample_bundle,
            _run_mbar_bundle,
            intra_workers=int(intra_workers),
        )
        all_rung, snis, log_all, log_snis = sample_bundle
        log_mbar, mbar_extra, fallback, mbar = mbar_bundle
        if fallback is not None or log_mbar is None:
            logger.warning("MBAR weights fell back: %s", fallback)
            log_mbar = log_all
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
                device=device,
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
        log_mbar, _extra, fallback = resolve_mbar_log_weights(
            rows,
            dump=dump,
            dump_path=dump_path,
            spec=spec,
            out_dir=out_dir,
            reuse=True,
            device=device,
            cache_dir=mbar_cache_dir,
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
    overlay_xy, overlay_ridx = sample_overlay_xy(rows, spec)
    n_rungs = overlay_n_rungs(dump, rows)
    x_state_mbar, y_state_mbar, fes_state_mbar = build_state_mbar_samples_surface(
        rows,
        dump,
        spec_state,
        log_mbar=log_mbar,
        vmax_kbt=state_mesh_vmax,
        scout_n_bins=(
            scout_n_bins
            if fit_axes == "balanced" or state_mesh_vmax is not None
            else None
        ),
        device=device,
        cache_npz=out_dir / STATE_MBAR_SAMPLES_NPZ,
        reuse=reuse,
    )
    four_panels = [
        (
            STATE_MBAR_SAMPLES_LABEL,
            x_state_mbar,
            y_state_mbar,
            fes_state_mbar,
            overlay_xy,
            "kernels",
            overlay_ridx,
        ),
        (SNIS_LABEL, x_snis_k, y_snis_k, fes_snis_k, overlay_xy, "samples", overlay_ridx),
        (
            state_label,
            state["x_centres"],
            state["y_centres"],
            state["fes_2d_kbt"],
            overlay_xy,
            "kernels",
            overlay_ridx,
        ),
        (mbar_label, x_mbar_plot, y_mbar_plot, fes_mbar_plot, overlay_xy, "samples", overlay_ridx),
    ]
    if fit_axes == "balanced":
        plot_vmax = float(balanced_fes_vmax_kbt)
        balanced_x, balanced_y = balanced_plot_limits(
            [
                (label, x, y, fes, xy)
                for label, x, y, fes, xy, _kind, _ridx in four_panels
            ],
            vmax=plot_vmax,
            window_x=cv_axis_window(spec.cv_x),
            window_y=cv_axis_window(spec.cv_y),
        )
        plot_limits = {
            label: (balanced_x, balanced_y)
            for label, _x, _y, _fes, _xy, _kind, _ridx in four_panels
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
        n_rungs=n_rungs,
        contour_step=float(contour_step),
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
            ("MBAR histogram", hx, hy, fes_hist_2d, overlay_xy, "samples", overlay_ridx),
            ("MBAR Scott KDE", kx, ky, fes_kde_2d, overlay_xy, "samples", overlay_ridx),
            (
                state_label,
                state["x_centres"],
                state["y_centres"],
                state["fes_2d_kbt"],
                overlay_xy,
                "kernels",
                overlay_ridx,
            ),
            ("MBAR PLUMED KDE", x_mbar, y_mbar, fes_mbar, overlay_xy, "samples", overlay_ridx),
        ],
        out_dir / "fes_mbar_estimators_2d.png",
        f"{title}  round={completed}  MBAR density models",
        spec,
        cell_edges={"MBAR histogram": (hist_x_edges, hist_y_edges)},
        limits_by_label={state_label: (spec_state.grid_x, spec_state.grid_y)},
        share_axes=False,
        n_rungs=n_rungs,
        contour_step=float(contour_step),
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
        help="load saved JSON/NPZ FES and redraw PNGs (skip STATE/MBAR/KDE)",
    )
    parser.add_argument(
        "--replica-idx-max",
        type=int,
        default=None,
        help="keep only rungs replica_idx<=N (e.g. 1 = r0 and r1)",
    )
    parser.add_argument(
        "--cv-x",
        default=None,
        help="X-axis dump CV (default: first dump_cvs entry)",
    )
    parser.add_argument(
        "--cv-y",
        default=None,
        help="Y-axis dump CV (default: second dump_cvs entry)",
    )
    parser.add_argument(
        "--all-cv-pairs",
        action="store_true",
        help="write fes_2d_four for every unordered dump_cvs pair",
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
        "or balanced (crop to shared F<= --balanced-fes-vmax-kbt within [0, 2] nm)",
    )
    parser.add_argument(
        "--balanced-fes-vmax-kbt",
        type=float,
        default=BALANCED_FES_VMAX_KBT,
        help="F/kBT cutoff for balanced mode: STATE mesh, axis crop, and color scale "
        f"(default {BALANCED_FES_VMAX_KBT:g}).",
    )
    parser.add_argument(
        "--fes-vmax",
        type=float,
        default=FES_VMAX_KBT,
        help="F/kBT cutoff for the display mesh (default 1000). "
        "The mixture is re-evaluated on a fine grid over F<=this span.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="journal/SNIS mixture device (default auto: CUDA if available)",
    )
    parser.add_argument(
        "--panels",
        default="all",
        help="comma-separated estimators to refresh: all_rung,snis,state,mbar "
        "or all (default)",
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="process-parallel over run dirs (default 1)",
    )
    parser.add_argument(
        "--kernel-scout-bins",
        type=int,
        default=N_BINS_KERNEL_SCOUT,
        help=f"coarse STATE scout grid before vmax refine (default {N_BINS_KERNEL_SCOUT})",
    )
    parser.add_argument(
        "--intra-workers",
        type=int,
        default=3,
        help="threads for STATE + sample logs inside one run (default 3)",
    )
    parser.add_argument(
        "--fes-contour-step",
        type=float,
        default=FES_CONTOUR_STEP,
        help=f"FES contour spacing in kBT (default {FES_CONTOUR_STEP:g})",
    )
    return parser


def _cli_run_job(payload: dict[str, Any]) -> dict[str, Any]:
    """One ``generate_run`` invocation for process-pool workers."""
    gpu_index = payload.get("gpu_index")
    if gpu_index is not None and torch.cuda.is_available():
        os.environ["CUDA_VISIBLE_DEVICES"] = str(int(gpu_index))
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cache = payload.get("mbar_cache_dir")
    meta = generate_run(
        Path(payload["run_dir"]),
        Path(payload["out_dir"]),
        reuse=bool(payload["reuse"]),
        plot_only=bool(payload["plot_only"]),
        replica_idx_max=payload["replica_idx_max"],
        pin_source_dump=(
            Path(payload["pin_source_dump"]) if payload["pin_source_dump"] else None
        ),
        sample_density=str(payload["sample_density"]),
        state_height_rule=payload["state_height_rule"],
        state_from_samples=bool(payload["state_from_samples"]),
        fes_vmax_kbt=float(payload["fes_vmax_kbt"]),
        fit_axes_from=str(payload["fit_axes_from"]),
        balanced_fes_vmax_kbt=float(payload["balanced_fes_vmax_kbt"]),
        device=str(payload["device"]),
        panels=parse_panels(payload["panels"]),
        scout_n_bins=int(payload["scout_n_bins"]),
        intra_workers=int(payload["intra_workers"]),
        cv_x=payload.get("cv_x"),
        cv_y=payload.get("cv_y"),
        mbar_cache_dir=Path(cache) if cache else None,
        contour_step=float(payload.get("fes_contour_step", FES_CONTOUR_STEP)),
    )
    logger.info("wrote %s", payload["out_dir"])
    logger.info("%s", json.dumps(meta, indent=2))
    return meta


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parse_panels(args.panels)
    if (args.cv_x is None) ^ (args.cv_y is None):
        parser.error("--cv-x and --cv-y must be passed together")
    jobs: list[dict[str, Any]] = []
    n_gpu = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    job_i = 0
    for run_dir in args.run_dirs:
        pin = None
        sibling = run_dir / "fes_four" / "fes_four_summary.json"
        if args.replica_idx_max is not None and sibling.is_file():
            pin = Path(_load_json(sibling)["source_dump"])
        default_subdir = fes_subdir(
            replica_idx_max=args.replica_idx_max,
            fit_axes_from=str(args.fit_axes),
        )
        default_out = (
            Path(args.out_root) / cell_title(run_dir) / default_subdir
            if args.out_root is not None
            else run_dir / default_subdir
        )
        cache_dir = default_out if (default_out / MBAR_CACHE_NAME).is_file() else None
        pairs: list[tuple[str | None, str | None]]
        if args.all_cv_pairs:
            dump_path = pin
            if dump_path is None and (default_out / "fes_four_summary.json").is_file():
                dump_path = Path(_load_json(default_out / "fes_four_summary.json")["source_dump"])
            if dump_path is None:
                dump_path = newest_cv_dump(run_dir)[1]
            names = peek_dump_cv_names(Path(dump_path))
            pairs = list(iter_cv_pairs(names))
            logger.info("run=%s cv pairs=%s", run_dir, len(pairs))
        elif args.cv_x is not None:
            pairs = [(str(args.cv_x), str(args.cv_y))]
        else:
            pairs = [(None, None)]
        for cv_x, cv_y in pairs:
            subdir = fes_subdir(
                replica_idx_max=args.replica_idx_max,
                fit_axes_from=str(args.fit_axes),
                cv_x=cv_x,
                cv_y=cv_y,
            )
            out = (
                Path(args.out_root) / cell_title(run_dir) / subdir
                if args.out_root is not None
                else run_dir / subdir
            )
            jobs.append(
                {
                    "run_dir": str(run_dir),
                    "out_dir": str(out),
                    "reuse": bool(args.reuse),
                    "plot_only": bool(args.plot_only),
                    "replica_idx_max": args.replica_idx_max,
                    "pin_source_dump": str(pin) if pin is not None else None,
                    "sample_density": str(args.sample_density),
                    "state_height_rule": args.state_height_rule,
                    "state_from_samples": bool(args.state_from_samples),
                    "fes_vmax_kbt": float(args.fes_vmax),
                    "fit_axes_from": str(args.fit_axes),
                    "balanced_fes_vmax_kbt": float(args.balanced_fes_vmax_kbt),
                    "device": str(args.device),
                    "panels": str(args.panels),
                    "scout_n_bins": int(args.kernel_scout_bins),
                    "intra_workers": int(args.intra_workers),
                    "cv_x": cv_x,
                    "cv_y": cv_y,
                    "fes_contour_step": float(args.fes_contour_step),
                    "mbar_cache_dir": str(cache_dir) if cache_dir is not None else None,
                    "gpu_index": (job_i % n_gpu) if n_gpu > 0 else None,
                },
            )
            job_i += 1
    workers = max(1, int(args.parallel))
    if workers == 1 or len(jobs) == 1:
        for job in jobs:
            _cli_run_job(job)
    else:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=min(workers, len(jobs)),
            mp_context=ctx,
        ) as pool:
            for meta in pool.map(_cli_run_job, jobs):
                logger.info("worker finished mc_step=%s", meta.get("mc_step"))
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
