#!/usr/bin/env python3
"""Four OneOPES FES estimators from a live MW shoot-EDM run.

Methods (see ``docs/opes_postprocessing.md``):

* ``per_replica`` — all-rung normalized (equal-rung prior)
* ``opes`` — SNIS (``opes_global``: all rungs, Girsanov + ``bias_scale``)
* ``state`` — group-0 OPES STATE kernels
* ``mbar`` — multi-state mixture on the recorded ladder

Example::

    pixi run python scripts/plot_shoot_edm_four_fes.py \\
        outputs/tube_mw_mek1_alpha_scan/a05_pace1_geom_pergroup_shoot_edm
"""

from __future__ import annotations

import argparse
import json
import logging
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

from tps_cofolding.evaluation.fes_histogram import compute_fes_1d, compute_fes_2d
from tps_cofolding.evaluation.fes_smoothing import compute_fes_1d_kde, compute_fes_2d_kde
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
N_BLOCKS_DEFAULT = 5

logger = logging.getLogger(__name__)

KBT = 2.4943398
SNIS_POLICY = "opes_global"
SNIS_LABEL = "SNIS (opes_global)"
N_BINS_1D = 100
N_BINS_2D = 80
N_BINS_KERNEL_2D = 160
FES_VMAX_KBT = 50.0
FES_CONTOUR_STEP = 2.0
MAX_SCATTER = 2500
OVERLAY_STATE_KERNELS = False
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """MBAR/SNIS weights → 2-D histogram FES in ``k_B T``."""
    pts = np.asarray(cv, dtype=np.float64)
    return compute_fes_2d(
        pts[:, 0],
        pts[:, 1],
        _positive_weights(log_w),
        n_bins_x=int(spec.n_bins_2d),
        n_bins_y=int(spec.n_bins_2d),
        kbt=1.0,
        x_min=float(spec.grid_x[0]),
        x_max=float(spec.grid_x[1]),
        y_min=float(spec.grid_y[0]),
        y_max=float(spec.grid_y[1]),
    )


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


def fes_subdir(*, replica_idx_max: int | None = None) -> str:
    """Output folder: full ladder or ``fes_four_r0r{max}``."""
    if replica_idx_max is None:
        return "fes_four"
    return f"fes_four_r0r{int(replica_idx_max)}"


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
            s=28,
            facecolors="none",
            edgecolors="white",
            linewidths=0.9,
            zorder=4,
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
        alpha=0.45,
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
            extra = "kernels" if label == "STATE kernels" else "samples"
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
    return {
        "all-rung normalized": "#1f77b4",
        SNIS_LABEL: "#d62728",
        "STATE kernels": "#2ca02c",
        "MBAR": "#9467bd",
        "MBAR histogram": "#1f77b4",
        "MBAR Scott KDE": "#ff7f0e",
        "MBAR spline": "#8c564b",
        "MBAR PLUMED KDE": "#9467bd",
    }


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
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 7.4), sharex=True, sharey=True)
    for ax, (label, x, y, fes, xy, kind) in zip(axes.ravel(), panels):
        masked = np.asarray(fes, dtype=np.float64)
        masked = np.where(np.isfinite(masked), masked, np.nan)
        vmax = panel_vmax(masked)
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
        ax.set_title(f"{label}  ({n_pts} {extra})", fontsize=10)
        ax.set_xlim(*spec.grid_x)
        ax.set_ylim(*spec.grid_y)
        fig.colorbar(filled, ax=ax, fraction=0.046, pad=0.04, label=r"$F/k_{\mathrm{B}}T$")
    for ax in axes[1]:
        ax.set_xlabel(spec.xlabel)
    for ax in axes[:, 0]:
        ax.set_ylabel(spec.ylabel)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _save_2d_npz(path: Path, x: np.ndarray, y: np.ndarray, fes: np.ndarray) -> None:
    np.savez(path, x=np.asarray(x), y=np.asarray(y), fes_kbt=np.asarray(fes))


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
    sample_density: str = "plumed",
    n_blocks: int = N_BLOCKS_DEFAULT,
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
    rows = filter_replica_samples(dump.get("samples", []))
    if replica_idx_max is not None:
        rows = keep_replicas_upto(rows, max_idx=int(replica_idx_max))
        dump = dict(dump)
        dump["replica_ladder"] = filter_replica_ladder(
            list(dump.get("replica_ladder") or []),
            int(replica_idx_max),
        )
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
    if replica_idx_max is None:
        kernels = [_group0_opes(graph)]
    else:
        kernels = _opes_for_groups(graph, list(range(int(replica_idx_max) + 1)))
    fit_parts: list[np.ndarray] = []
    if rows:
        fit_parts.append(
            np.asarray(
                [[row.cv[spec.ix], row.cv[spec.iy]] for row in rows],
                dtype=np.float64,
            )
        )
    for bank in kernels:
        bank_xy = _kernel_centers(bank)
        if bank_xy.size:
            fit_parts.append(bank_xy[:, :2])
    if fit_parts:
        spec = fit_spec_to_points(spec, np.vstack(fit_parts))
    logger.info("axes x=[%.4g, %.4g] y=[%.4g, %.4g]", *spec.grid_x, *spec.grid_y)
    state_live, centers = _state_fes_from_banks(kernels, spec, target_name=title)
    kernel = kernels[0]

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
        state_npz = out_dir / "fes_state_kernels_2d.npz"
        if _npz_has_bins(state_npz, spec.n_bins_kernel_2d):
            state_json = _load_json(out_dir / "fes_state_kernels.json")
            state_2d = np.load(state_npz)
            state = dict(state_json)
            state["fes_2d_kbt"] = state_2d["fes_kbt"]
            state["x_centres"] = state_2d["x"]
            state["y_centres"] = state_2d["y"]
        else:
            state = state_live
            state_json = {
                k: v
                for k, v in state.items()
                if k not in {"fes_2d_kbt", "x_centres", "y_centres"}
            }
            (out_dir / "fes_state_kernels.json").write_text(
                json.dumps(state_json, indent=2) + "\n",
                encoding="utf-8",
            )
            _save_2d_npz(
                state_npz,
                state["x_centres"],
                state["y_centres"],
                state["fes_2d_kbt"],
            )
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
        state_json = {
            k: v for k, v in state.items() if k not in {"fes_2d_kbt", "x_centres", "y_centres"}
        }
        (out_dir / "fes_state_kernels.json").write_text(
            json.dumps(state_json, indent=2) + "\n",
            encoding="utf-8",
        )
        _save_2d_npz(
            out_dir / "fes_state_kernels_2d.npz",
            state["x_centres"],
            state["y_centres"],
            state["fes_2d_kbt"],
        )

    xy_all, _w_all = _finite_cv_weights(rows, log_all, spec)
    xy_snis, _w_snis = _finite_cv_weights(rows, log_snis, spec)

    surfaces_1d = {
        "all-rung normalized": all_rung,
        SNIS_LABEL: snis,
        "STATE kernels": state,
        "MBAR": mbar,
    }
    rugs = {
        "all-rung normalized": xy_all[:, 0],
        SNIS_LABEL: xy_snis[:, 0],
        "STATE kernels": centers[:, 0] if centers.size else np.zeros(0),
        "MBAR": xy_all[:, 0],
    }
    _plot_1d(
        surfaces_1d,
        out_dir / "fes_1d_four.png",
        f"{title}  round={completed}  {spec.xlabel}",
        spec,
        rugs=rugs,
    )

    sample_2d_npz = {
        "all-rung normalized": out_dir / "fes_all_rung_2d.npz",
        SNIS_LABEL: out_dir / "fes_snis_2d.npz",
        "MBAR": out_dir / "fes_mbar_2d.npz",
    }
    have_all_2d = all(
        _npz_has_bins(path, spec.n_bins_2d) for path in sample_2d_npz.values()
    )
    have_other_2d = all(
        _npz_has_bins(sample_2d_npz[name], spec.n_bins_2d)
        for name in ("all-rung normalized", "MBAR")
    )
    if plot_only and have_all_2d:
        loaded_all = np.load(sample_2d_npz["all-rung normalized"])
        loaded_snis = np.load(sample_2d_npz[SNIS_LABEL])
        loaded_mbar = np.load(sample_2d_npz["MBAR"])
        x_all, y_all, fes_all = loaded_all["x"], loaded_all["y"], loaded_all["fes_kbt"]
        x_snis, y_snis, fes_snis = loaded_snis["x"], loaded_snis["y"], loaded_snis["fes_kbt"]
        x_mbar, y_mbar, fes_mbar = loaded_mbar["x"], loaded_mbar["y"], loaded_mbar["fes_kbt"]
        xy_mbar = xy_all
    elif reuse and have_other_2d:
        loaded_all = np.load(sample_2d_npz["all-rung normalized"])
        loaded_mbar = np.load(sample_2d_npz["MBAR"])
        x_all, y_all, fes_all = loaded_all["x"], loaded_all["y"], loaded_all["fes_kbt"]
        x_mbar, y_mbar, fes_mbar = loaded_mbar["x"], loaded_mbar["y"], loaded_mbar["fes_kbt"]
        x_snis, y_snis, fes_snis = _sample_fes_2d(rows, log_snis, spec)
        _save_2d_npz(sample_2d_npz[SNIS_LABEL], x_snis, y_snis, fes_snis)
        xy_mbar = xy_all
    else:
        if log_mbar is None:
            log_mbar, _extra, fallback = mbar_analysis_log_weights(
                rows,
                burnin_fraction=spec.burnin,
                replica_ladder=dump.get("replica_ladder"),
            )
            if fallback is not None or log_mbar is None:
                logger.warning("MBAR 2D weights fell back: %s", fallback)
                log_mbar = log_all
        xy_mbar, _w_mbar = _finite_cv_weights(rows, log_mbar, spec)
        x_all, y_all, fes_all = _sample_fes_2d(rows, log_all, spec)
        x_snis, y_snis, fes_snis = _sample_fes_2d(rows, log_snis, spec)
        x_mbar, y_mbar, fes_mbar = _sample_fes_2d(rows, log_mbar, spec)
        _save_2d_npz(sample_2d_npz["all-rung normalized"], x_all, y_all, fes_all)
        _save_2d_npz(sample_2d_npz[SNIS_LABEL], x_snis, y_snis, fes_snis)
        _save_2d_npz(sample_2d_npz["MBAR"], x_mbar, y_mbar, fes_mbar)
        rugs["MBAR"] = xy_mbar[:, 0]
        _plot_1d(
            surfaces_1d,
            out_dir / "fes_1d_four.png",
            f"{title}  round={completed}  {spec.xlabel}",
            spec,
            rugs=rugs,
        )

    if log_mbar is None:
        log_mbar, _extra, fallback = mbar_analysis_log_weights(
            rows,
            burnin_fraction=spec.burnin,
            replica_ladder=dump.get("replica_ladder"),
        )
        if fallback is not None or log_mbar is None:
            logger.warning("MBAR estimator weights fell back: %s", fallback)
            log_mbar = log_snis
    xy_est, log_est = _finite_cv_weights(rows, log_mbar, spec)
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
    hx, hy, fes_hist_2d = weighted_fes_histogram_2d(xy_est, log_est, spec)
    kx, ky, fes_kde_2d = weighted_fes_kde_2d(xy_est, log_est, spec)
    _save_2d_npz(out_dir / "fes_mbar_histogram_2d.npz", hx, hy, fes_hist_2d)
    _save_2d_npz(out_dir / "fes_mbar_scott_kde_2d.npz", kx, ky, fes_kde_2d)
    if density == "histogram":
        x_mbar_plot, y_mbar_plot, fes_mbar_plot = hx, hy, fes_hist_2d
        mbar_label = "MBAR histogram"
    elif density == "scott":
        x_mbar_plot, y_mbar_plot, fes_mbar_plot = kx, ky, fes_kde_2d
        mbar_label = "MBAR Scott KDE"
    else:
        x_mbar_plot, y_mbar_plot, fes_mbar_plot = x_mbar, y_mbar, fes_mbar
        mbar_label = "MBAR"
    _plot_2d_panel(
        [
            ("all-rung normalized", x_all, y_all, fes_all, xy_all, "samples"),
            (SNIS_LABEL, x_snis, y_snis, fes_snis, xy_snis, "samples"),
            ("STATE kernels", state["x_centres"], state["y_centres"], state["fes_2d_kbt"], centers, "kernels"),
            (mbar_label, x_mbar_plot, y_mbar_plot, fes_mbar_plot, xy_est, "samples"),
        ],
        out_dir / "fes_2d_four.png",
        f"{title}  round={completed}",
        spec,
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
        "STATE kernels": state,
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
                "STATE kernels",
                state["x_centres"],
                state["y_centres"],
                state["fes_2d_kbt"],
                centers,
                "kernels",
            ),
            ("MBAR PLUMED KDE", x_mbar, y_mbar, fes_mbar, xy_mbar, "samples"),
        ],
        out_dir / "fes_mbar_estimators_2d.png",
        f"{title}  round={completed}  MBAR density models",
        spec,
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
        "all_rung_ess": all_rung.get("effective_sample_size"),
        "replica_idx_max": replica_idx_max,
        "grid_x": [float(spec.grid_x[0]), float(spec.grid_x[1])],
        "grid_y": [float(spec.grid_y[0]), float(spec.grid_y[1])],
        "sample_density": density,
        "sample_density_warnings": sample_density_warnings(spec, spec.n_bins_2d),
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


def main(argv: list[str] | None = None) -> int:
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
        default="plumed",
        help="MBAR panel density: PLUMED dump_sigma KDE, histogram, or Scott KDE",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for run_dir in args.run_dirs:
        subdir = fes_subdir(replica_idx_max=args.replica_idx_max)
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
        )
        logger.info("wrote %s", out)
        logger.info("%s", json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
