#!/usr/bin/env python3
"""One figure per ablation target: REWEIGHT + STATE (+ i.i.d.) method board.

Layout (2×5 GridSpec):

* Row 0: OPES Metad (REWEIGHT | STATE) | OPES Explore (REWEIGHT | STATE)
  | I.I.D Sampling.
* Row 1: OPES Composite Metad (REWEIGHT | STATE) | OPES Composite Explore
  (REWEIGHT | STATE) | shared colorbar.

STATE is PLUMED ``FES_from_State`` on the live OPES kernel bank (Explore banks
carry the ``γ`` prefactor). Composite STATE uses the r0 bank only: hot-rung
banks estimate a tempered distribution, so the REWEIGHT ESS rung cap does not
apply to STATE.

OPES REWEIGHT surfaces are recomputed from pooled samples with a per-panel
OPES/Silverman bandwidth (``--bandwidth-rule opes_silverman``, default).
Composite REWEIGHT uses the **same** analysis grid and σ as OPES Metad; only
SNIS weights and the composite rung cap differ.
``--bandwidth-rule campaign`` keeps the stored dump ``fes_kbt`` and YAML
``dump_sigma``. The i.i.d. cell is an unsmoothed histogram FES. Composite
rung cap is chosen by pooled SNIS ``ESS/N`` on prefixes ``r0..k``. Support
is masked at ``F <= F_min + 12 kBT`` on a bicubic upsampled field (isoline
boundary).

All panels on one target share the same CV axis limits: union of visible
``F <= fes_vmax_kbt`` regions on each surface plus pooled CV samples from
every non-composite method, plus visible composite FES on each panel.

Example::

    pixi run python scripts/plot_ablation_5x11_system_fes.py --target chignolin
    pixi run python scripts/plot_ablation_5x11_system_fes.py --all-boltz
    pixi run python scripts/plot_ablation_5x11_system_fes.py --all-targets --with-dumps-only
    pixi run python scripts/plot_ablation_5x11_system_fes.py --run-root outputs/ablation_5x11 --target cryptic
    pixi run python scripts/plot_ablation_5x11_system_fes.py --target mek1 --marginal-1d x
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.special import logsumexp

from tps_cofolding.evaluation.tps.oneopes_checkpoint import (
    load_bias_graph_from_checkpoint_payload,
)
from tps_cofolding.evaluation.tps.studies.oneopes import load_campaign_yaml
from tps_cofolding.paths import repo_root

_REPO = repo_root()
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

_SHOOT_FES = _REPO / "scripts" / "plot_shoot_edm_four_fes.py"
_P4: Any = None


def _shoot_fes() -> Any:
    global _P4
    if _P4 is not None:
        return _P4
    spec = importlib.util.spec_from_file_location("plot_shoot_edm_four_fes", _SHOOT_FES)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {_SHOOT_FES}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    _P4 = mod
    return mod

from scripts.ablation_matrix import (  # noqa: E402
    ACTIVE_ABLATION_RUN_ROOT,
    BOLTZ_TARGETS,
    METHODS,
    OUTPUT_ROOT,
    STUDIES_ROOT,
    TARGETS,
    TARGET_SLUGS,
    METHOD_YAML_SUFFIX,
    decode_pair,
)
from tps_cofolding.evaluation.tps.fes_bandwidth import (
    BandwidthDiagnostics,
    analysis_bandwidth_from_samples,
    analysis_grid_from_samples,
)
from tps_cofolding.evaluation.tps.oneopes_fes import (
    CompositeReplicaEssCut,
    filter_replica_samples,
    max_replica_idx_for_pooled_ess,
)

_STEP_RE = re.compile(r"step_(\d+)")

# Hard cap for masking / axis discovery (not the colorbar top — see ``shared_board_color_vmax``).
DEFAULT_FES_VMAX_KBT = 25.0
# Only paint grid cells with F <= (panel minimum + this span). Gray outside is *not*
# the outer contour level — it is a per-bin cutoff on the stored grid (see module doc).
FES_RELATIVE_SPAN_KBT = 12.0
# Shared colorbar ceiling per board: min(cap, painted peak), never below this.
FES_COLOR_VMAX_FLOOR_KBT = 4.0
BOARD_FIG_DPI = 180
# Upsample coarse dump / STATE grids before contouring (display only; data unchanged).
DISPLAY_CONTOUR_MIN_AXIS = 960
DISPLAY_UPSAMPLE_MAX_FACTOR = 16
# Axes / masked cells (not F=0 — unsupported regions are not data).
MASK_FACE_COLOR = (0.96, 0.96, 0.96)
COMPOSITE_METHODS: frozenset[str] = frozenset({"composite_metad", "composite_explore"})
# Composite REWEIGHT uses this method's OPES/Silverman grid + σ (same KDE as top-row OPES).
COMPOSITE_ANALYSIS_REFERENCE_METHOD = "opes_metad"
# Tight-basin panels: outer edge is F_min + ``FES_RELATIVE_SPAN_KBT`` (a contour level).
NARROW_BASIN_PANEL_METHODS: frozenset[str] = frozenset(
    {"opes_metad", "opes_explore", "iid"},
)
# Score-ladder composite: search rungs r0..rN (139 rungs otherwise dominates / breaks pooling).
DEFAULT_COMPOSITE_REPLICA_IDX_MAX = 9
DEFAULT_COMPOSITE_ESS_MIN = 0.1
BandwidthRule = Literal["opes_silverman", "campaign"]
DEFAULT_BANDWIDTH_RULE: BandwidthRule = "opes_silverman"
DEFAULT_BANDWIDTH_FLOOR_FRAC = 1.0 / 500.0
# Padding around the holistic CV view shared by every panel on one target board.
VIEW_PAD_FRAC = 0.04
# Sample percentiles when merging CV coordinates across methods (trim tails).
VIEW_SAMPLE_PERCENTILE = (0.5, 99.5)
# i.i.d. histogram: require this many replica-0 counts per 2-D bin before painting FES.
DEFAULT_IID_MIN_BIN_COUNT = 5
# i.i.d. histogram: mask supported bins above this F/kBT (after min-to-zero).
DEFAULT_IID_DENSITY_FLOOR_KBT = 15.0

FONT_SUPTITLE = 17
FONT_PANEL_TITLE = 14
FONT_AXIS_LABEL = 15
FONT_TICK = 13
FONT_CBAR_LABEL = 15
FONT_EMPTY = 13
_PLOT_STYLE_APPLIED = False


EstKind = Literal["state", "reweight"]
MarginalAxis = Literal["x", "y"]

MARGINAL_LINE_COLORS: dict[str, str] = {
    "opes_metad": "#440154",
    "opes_explore": "#31688e",
    "iid": "#35b779",
    "composite_metad": "#fde725",
    "composite_explore": "#443a83",
}


@dataclass(frozen=True)
class PanelSpec:
    method: str
    kind: EstKind | None  # None → i.i.d.


def panel_layout() -> list[list[PanelSpec]]:
    """Return two rows of panel descriptors (colorbar occupies row-1 col-4)."""
    return [
        [
            PanelSpec("opes_metad", "reweight"),
            PanelSpec("opes_metad", "state"),
            PanelSpec("opes_explore", "reweight"),
            PanelSpec("opes_explore", "state"),
            PanelSpec("iid", None),
        ],
        [
            PanelSpec("composite_metad", "reweight"),
            PanelSpec("composite_metad", "state"),
            PanelSpec("composite_explore", "reweight"),
            PanelSpec("composite_explore", "state"),
        ],
    ]


BOARD_N_COLS = 5
BOARD_FIGSIZE = (23.0, 8.0)
COMPOSITE_STATE_REPLICA_IDX_MAX = 0


def targets_with_cv_dumps() -> list[str]:
    """Ablation targets with at least one checkpoint ``all_replicas_cv_dump.json``."""
    out: list[str] = []
    for target in TARGETS:
        for method in METHODS:
            cell_dir = decode_pair(target, method).output_dir
            if _newest_cv_dump_json(cell_dir) is not None:
                out.append(target)
                break
    return sorted(out)


def resolve_board_targets(
    *,
    explicit: Sequence[str] | None,
    all_boltz: bool,
    all_targets: bool,
    with_dumps_only: bool,
) -> list[str]:
    """Merge CLI target flags into a deduplicated target list."""
    if sum((bool(explicit), all_boltz, all_targets)) == 0:
        raise ValueError("pass --target NAME, --all-boltz, and/or --all-targets")
    targets: list[str] = []
    if explicit:
        targets.extend(explicit)
    if all_boltz:
        targets.extend(BOLTZ_TARGETS)
    if all_targets:
        targets.extend(TARGETS)
    seen: set[str] = set()
    ordered: list[str] = []
    for target in targets:
        if target not in seen:
            seen.add(target)
            ordered.append(target)
    if with_dumps_only:
        have = frozenset(targets_with_cv_dumps())
        ordered = [t for t in ordered if t in have]
    return ordered


def apply_run_root(run_root: Path | None) -> None:
    """Point ``decode_pair(...).output_dir`` at an alternate ablation tree."""
    if run_root is None:
        return
    import scripts.ablation_matrix as am_module

    am_module.OUTPUT_ROOT = run_root


def campaign_yaml_for(target: str, method: str) -> Path:
    slug = TARGET_SLUGS[target]
    suffix = METHOD_YAML_SUFFIX[method]
    return STUDIES_ROOT / f"oneopes_{slug}_{suffix}.yaml"


def fes_spec_from_campaign(yaml_path: Path) -> Any:
    """Build plot axes from ``study.fes`` in a campaign YAML."""
    campaign = load_campaign_yaml(yaml_path if yaml_path.is_absolute() else _REPO / yaml_path)
    fes_cfg = (campaign.get("study") or {}).get("fes") or {}
    dump_cvs = list(fes_cfg.get("dump_cvs") or [])
    if len(dump_cvs) < 2:
        raise ValueError(f"{yaml_path}: need at least two dump_cvs")
    g_min = fes_cfg.get("dump_grid_min")
    g_max = fes_cfg.get("dump_grid_max")
    n_bins = fes_cfg.get("dump_n_bins")
    sig = fes_cfg.get("dump_sigma")
    if g_min is None or g_max is None or n_bins is None:
        raise ValueError(f"{yaml_path}: missing dump grid metadata")
    sx = float(sig[0]) if sig else 0.12
    sy = float(sig[1]) if len(sig) > 1 else sx
    nb = int(n_bins[0])
    return _shoot_fes().FourFesSpec(
        cv_x=str(dump_cvs[0]),
        cv_y=str(dump_cvs[1]),
        ix=0,
        iy=1,
        grid_x=(float(g_min[0]), float(g_max[0])),
        grid_y=(float(g_min[1]), float(g_max[1])),
        sigma_1d=sx,
        sigma_2d=(sx, sy),
        burnin=float(fes_cfg.get("burnin_fraction", 0.4)),
        n_bins_2d=nb,
        n_bins_kernel_2d=nb,
    )


def load_fes_2d_from_cv_dump(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load ``(grid0, grid1, fes_kbt)`` from a CV dump JSON sidecar."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    x = np.asarray(payload["grid0"], dtype=np.float64)
    y = np.asarray(payload["grid1"], dtype=np.float64)
    fes = np.asarray(payload["fes_kbt"], dtype=np.float64)
    if fes.ndim != 2:
        raise ValueError(f"{path}: expected 2-D fes_kbt, got shape {fes.shape}")
    return x, y, fes


def histogram_bin_counts_from_density(
    density: np.ndarray,
    n_samples: int,
    *,
    bin_area: float,
) -> np.ndarray:
    """Integer bin counts from ``histogram2d(..., density=True)`` stored in CV dumps."""
    d = np.asarray(density, dtype=np.float64)
    if d.ndim != 2:
        raise ValueError(f"density must be 2-D; got {d.shape}")
    n = int(n_samples)
    if n <= 0:
        return np.zeros_like(d)
    area = float(bin_area)
    if area <= 0.0:
        raise ValueError(f"bin_area must be positive; got {bin_area}")
    return d * float(n) * area


def histogram_fes_kbt_from_counts(
    counts: np.ndarray,
    *,
    min_bin_count: int = 1,
    density_floor_kbt: float | None = None,
) -> np.ndarray:
    """Unsmoothed 2-D FES from histogram counts (i.i.d. panel)."""
    c = np.asarray(counts, dtype=np.float64)
    if c.ndim != 2:
        raise ValueError(f"counts must be 2-D; got {c.shape}")
    min_c = max(1, int(min_bin_count))
    supported = c >= float(min_c)
    if not np.any(supported):
        return np.full_like(c, np.nan)
    total = float(c[supported].sum())
    prob = np.zeros_like(c)
    prob[supported] = c[supported] / total
    with np.errstate(divide="ignore", invalid="ignore"):
        fes = -np.log(np.maximum(prob, 1e-300))
    fes = np.where(supported, fes - float(np.min(fes[supported])), np.nan)
    if density_floor_kbt is not None:
        floor = float(density_floor_kbt)
        fes = np.where(np.isfinite(fes) & (fes > floor), np.nan, fes)
    return fes


def histogram_fes_kbt_from_density(density: np.ndarray) -> np.ndarray:
    """Legacy: FES from normalized density without count metadata (no min-count gate)."""
    d = np.asarray(density, dtype=np.float64)
    if d.ndim != 2:
        raise ValueError(f"density must be 2-D; got {d.shape}")
    prob = np.where(d > 0.0, d, 0.0)
    total = float(prob.sum())
    if total <= 0.0:
        return np.full_like(d, np.nan)
    prob = prob / total
    with np.errstate(divide="ignore", invalid="ignore"):
        fes = -np.log(np.maximum(prob, 1e-300))
    occupied = prob > 0.0
    if not np.any(occupied):
        return np.full_like(d, np.nan)
    fes = np.where(occupied, fes - float(np.min(fes[occupied])), np.nan)
    return fes


def filter_sample_xy_by_bin_support(
    sample_xy: np.ndarray,
    replica_idx: np.ndarray,
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    counts: np.ndarray,
    *,
    min_bin_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Drop overlay points in histogram bins below ``min_bin_count``."""
    xy = np.asarray(sample_xy, dtype=np.float64)
    ridx = np.asarray(replica_idx, dtype=np.int64)
    if xy.size == 0:
        return xy, ridx
    c = np.asarray(counts, dtype=np.float64)
    min_c = max(1, int(min_bin_count))
    x_edges = _bin_edges_from_centers(np.asarray(x_centers, dtype=np.float64))
    y_edges = _bin_edges_from_centers(np.asarray(y_centers, dtype=np.float64))
    ix = np.digitize(xy[:, 0], x_edges) - 1
    iy = np.digitize(xy[:, 1], y_edges) - 1
    ix = np.clip(ix, 0, c.shape[1] - 1)
    iy = np.clip(iy, 0, c.shape[0] - 1)
    keep = c[iy, ix] >= float(min_c)
    return xy[keep], ridx[keep]


def _newest_replica0_dump(cell_dir: Path) -> Path:
    root = cell_dir / "checkpoints"
    candidates: list[tuple[int, Path]] = []
    if root.is_dir():
        for child in root.iterdir():
            match = _STEP_RE.search(child.name)
            dump = child / "replica0_cv_dump.json"
            if match and child.is_dir() and dump.is_file():
                candidates.append((int(match.group(1)), dump))
    if not candidates:
        raise FileNotFoundError(f"no replica0_cv_dump.json under {root}")
    return max(candidates, key=lambda item: item[0])[1]


def _iid_bin_area_from_grid(x: np.ndarray, y: np.ndarray) -> float:
    x_edges = _bin_edges_from_centers(np.asarray(x, dtype=np.float64))
    y_edges = _bin_edges_from_centers(np.asarray(y, dtype=np.float64))
    return float((x_edges[1] - x_edges[0]) * (y_edges[1] - y_edges[0]))


def _dump_rows_and_logw(
    cell_dir: Path,
    spec: Any,
    *,
    replica_idx_max: int | None = None,
) -> tuple[Path, list[Any], np.ndarray, dict[str, Any]]:
    """Newest CV dump, replica rows, pooled SNIS log-weights, raw payload."""
    dump_path = _newest_cv_dump_json(cell_dir)
    if dump_path is None:
        raise FileNotFoundError(f"no CV dump under {cell_dir}/checkpoints")
    p4 = _shoot_fes()
    dump = json.loads(dump_path.read_text(encoding="utf-8"))
    rows = p4.filter_replica_samples(dump.get("samples") or [])
    if replica_idx_max is not None:
        rows = p4.keep_replicas_upto(rows, max_idx=int(replica_idx_max))
    if not rows:
        raise ValueError(f"no samples in {dump_path}")
    log_w = p4.reweight_log_weights_pooled(
        rows,
        kbt0=p4.KBT,
        policy=p4.SNIS_POLICY,
        tempering_mode=dump.get("tempering_mode"),
        bias_scale_by_replica=p4.bias_scale_by_replica(dump) or None,
        burnin_fraction=float(spec.burnin),
    )
    return dump_path, rows, log_w, dump


def refine_analysis_spec(
    spec: Any,
    rows: Sequence[Any],
    log_w: np.ndarray,
    *,
    bandwidth_rule: BandwidthRule = DEFAULT_BANDWIDTH_RULE,
    floor_frac: float = DEFAULT_BANDWIDTH_FLOOR_FRAC,
) -> tuple[Any, BandwidthDiagnostics | None]:
    """OPES/Silverman sigma + auto-cropped grid; ``campaign`` leaves ``spec`` as-is."""
    if bandwidth_rule == "campaign":
        return spec, None
    p4 = _shoot_fes()
    cv, log_kept = p4._finite_cv_weights(list(rows), log_w, spec)
    sigma, diag = analysis_bandwidth_from_samples(
        cv, log_kept, ndim=2, floor_frac_of_span=float(floor_frac),
    )
    grid_x, grid_y, n_bins = analysis_grid_from_samples(cv, log_kept, sigma)
    refined = replace(
        spec,
        sigma_1d=float(sigma[0]),
        sigma_2d=(float(sigma[0]), float(sigma[1])),
        grid_x=grid_x,
        grid_y=grid_y,
        n_bins_2d=int(n_bins),
        n_bins_kernel_2d=int(n_bins),
    )
    return refined, diag


def reference_reweight_analysis_spec(
    target: str,
    spec: Any,
    *,
    reference_method: str = COMPOSITE_ANALYSIS_REFERENCE_METHOD,
    bandwidth_rule: BandwidthRule = DEFAULT_BANDWIDTH_RULE,
    floor_frac: float = DEFAULT_BANDWIDTH_FLOOR_FRAC,
) -> tuple[Any, BandwidthDiagnostics | None]:
    """Analysis KDE box + Silverman bandwidth from a single-ladder OPES REWEIGHT panel."""
    if bandwidth_rule == "campaign":
        return spec, None
    cell = decode_pair(target, reference_method)
    dump_path, rows, log_w, _dump = _dump_rows_and_logw(cell.output_dir, spec)
    return refine_analysis_spec(
        spec,
        rows,
        log_w,
        bandwidth_rule=bandwidth_rule,
        floor_frac=floor_frac,
    )


def board_shared_composite_analysis(
    target: str,
    spec: Any,
    *,
    bandwidth_rule: BandwidthRule = DEFAULT_BANDWIDTH_RULE,
    floor_frac: float = DEFAULT_BANDWIDTH_FLOOR_FRAC,
) -> tuple[Any | None, BandwidthDiagnostics | None]:
    """OPES Metad Silverman grid/σ for composite REWEIGHT KDE (optional)."""
    try:
        return reference_reweight_analysis_spec(
            target,
            spec,
            bandwidth_rule=bandwidth_rule,
            floor_frac=floor_frac,
        )
    except (FileNotFoundError, ValueError, OSError):
        return None, None


def _bandwidth_note(note: str, diag: BandwidthDiagnostics | None) -> str:
    if diag is None:
        return note
    sx, sy = float(diag.sigma_used[0]), float(diag.sigma_used[1])
    return f"{note} σ=({sx:.4g},{sy:.4g})"


def _reweight_panel_note(
    step: str,
    diag: BandwidthDiagnostics | None,
    *,
    shared_kde_from: str | None = None,
    shared_diag: BandwidthDiagnostics | None = None,
) -> str:
    if shared_kde_from is not None:
        ref = _bandwidth_note("", shared_diag)
        ref = ref.strip()
        suffix = f" KDE={shared_kde_from}"
        if ref:
            suffix = f"{suffix} {ref}"
        return f"{step}{suffix}"
    return _bandwidth_note(step, diag)


def _diag_json(diag: BandwidthDiagnostics | None, spec: Any) -> dict[str, Any]:
    if diag is None:
        return {}
    width_x = float(spec.grid_x[1] - spec.grid_x[0])
    width_y = float(spec.grid_y[1] - spec.grid_y[0])
    n = max(int(spec.n_bins_2d), 1)
    return {
        "sigma0_data": [float(v) for v in diag.sigma0_data],
        "n_eff": float(diag.n_eff),
        "n_samples": int(diag.n_samples),
        "shrink_factor": float(diag.shrink_factor),
        "sigma_used": [float(v) for v in diag.sigma_used],
        "bin_width": [width_x / n, width_y / n],
        "grid_x": [float(spec.grid_x[0]), float(spec.grid_x[1])],
        "grid_y": [float(spec.grid_y[0]), float(spec.grid_y[1])],
        "n_bins": int(spec.n_bins_2d),
    }


def _load_iid_fes_kde(
    cell_dir: Path,
    spec: Any,
    *,
    bandwidth_rule: BandwidthRule = DEFAULT_BANDWIDTH_RULE,
    floor_frac: float = DEFAULT_BANDWIDTH_FLOOR_FRAC,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, BandwidthDiagnostics | None, Any]:
    """i.i.d. panel: SNIS kernel FES from pooled samples."""
    dump_path, rows, log_w, _dump = _dump_rows_and_logw(cell_dir, spec)
    spec_use, diag = refine_analysis_spec(
        spec, rows, log_w, bandwidth_rule=bandwidth_rule, floor_frac=floor_frac,
    )
    x, y, fes = _shoot_fes()._sample_fes_2d(rows, log_w, spec_use)
    return x, y, fes, dump_path.parent.name, diag, spec_use


def _replica_subset_note(
    step: str,
    replica_idx_max: int | None,
    *,
    ess_over_n: float | None = None,
) -> str:
    if replica_idx_max is None:
        return step
    note = f"{step} r0-r{int(replica_idx_max)}"
    if ess_over_n is not None and np.isfinite(ess_over_n):
        note = f"{note} ess/n={float(ess_over_n):.3f}"
    return note


def _resolve_composite_replica_cap(
    cell_dir: Path,
    spec: Any,
    *,
    hard_max: int,
    ess_min: float,
) -> CompositeReplicaEssCut:
    """ESS/N ladder diagnostic for composite OPES REWEIGHT / STATE panels."""
    p4 = _shoot_fes()
    dump_path = _newest_cv_dump_json(cell_dir)
    if dump_path is None:
        raise FileNotFoundError(f"no CV dump under {cell_dir}/checkpoints")
    dump = json.loads(dump_path.read_text(encoding="utf-8"))
    return max_replica_idx_for_pooled_ess(
        dump.get("samples") or [],
        kbt0=float(p4.KBT),
        policy=str(p4.SNIS_POLICY),
        tempering_mode=dump.get("tempering_mode"),
        bias_scale_by_replica=p4.bias_scale_by_replica(dump) or None,
        burnin_fraction=float(spec.burnin),
        ess_min=float(ess_min),
        hard_max_replica_idx=int(hard_max),
    )


def _load_reweight_fes(
    cell_dir: Path,
    spec: Any,
    *,
    replica_idx_max: int | None = None,
    ess_over_n: float | None = None,
    bandwidth_rule: BandwidthRule = DEFAULT_BANDWIDTH_RULE,
    floor_frac: float = DEFAULT_BANDWIDTH_FLOOR_FRAC,
    analysis_spec: Any | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, BandwidthDiagnostics | None, Any]:
    p4 = _shoot_fes()
    if bandwidth_rule == "campaign" and replica_idx_max is None:
        _step, dump_path = p4.newest_cv_dump(cell_dir)
        x, y, fes = load_fes_2d_from_cv_dump(dump_path)
        return x, y, fes, dump_path.parent.name, None, spec
    dump_path, rows, log_w, _dump = _dump_rows_and_logw(
        cell_dir, spec, replica_idx_max=replica_idx_max,
    )
    if analysis_spec is not None:
        spec_use = analysis_spec
        diag = None
    else:
        spec_use, diag = refine_analysis_spec(
            spec, rows, log_w, bandwidth_rule=bandwidth_rule, floor_frac=floor_frac,
        )
    x, y, fes = p4._sample_fes_2d(rows, log_w, spec_use)
    note = _replica_subset_note(
        dump_path.parent.name, replica_idx_max, ess_over_n=ess_over_n,
    )
    return x, y, fes, note, diag, spec_use


def _sample_fes_1d(
    rows: Sequence[Any],
    log_w: np.ndarray,
    spec: Any,
    *,
    axis: MarginalAxis,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """SNIS kernel FES on one CV (same bandwidth / grid as the 2-D board)."""
    p4 = _shoot_fes()
    cv, log_kept = p4._finite_cv_weights(list(rows), log_w, spec)
    if axis == "x":
        grid_min, grid_max = float(spec.grid_x[0]), float(spec.grid_x[1])
        sigma = float(spec.sigma_1d)
        coord = cv[:, int(spec.ix)]
    else:
        grid_min, grid_max = float(spec.grid_y[0]), float(spec.grid_y[1])
        sigma = float(spec.sigma_2d[1])
        coord = cv[:, int(spec.iy)]
    n_bins = int(spec.n_bins_2d)
    return p4.weighted_fes_plumed_kde_1d(
        coord,
        log_kept,
        grid_min=grid_min,
        grid_max=grid_max,
        n_bins=n_bins,
        sigma=sigma,
        device=device,
    )


def marginal_fes_kbt_from_2d_grid(
    axis_grid: np.ndarray,
    orth_grid: np.ndarray,
    fes: np.ndarray,
    *,
    axis: MarginalAxis,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate a stored 2-D ``fes_kbt`` grid to a min-zero 1-D marginal."""
    z = np.asarray(fes, dtype=np.float64)
    x_g = np.asarray(axis_grid, dtype=np.float64).ravel()
    y_g = np.asarray(orth_grid, dtype=np.float64).ravel()
    if axis == "x":
        if z.shape != (y_g.size, x_g.size):
            raise ValueError(f"expected z shape {(y_g.size, x_g.size)}; got {z.shape}")
        out = np.full(x_g.size, np.nan, dtype=np.float64)
        for j in range(x_g.size):
            col = z[:, j]
            ok = np.isfinite(col)
            if not np.any(ok):
                continue
            out[j] = -float(logsumexp(-col[ok]))
    else:
        if z.shape != (y_g.size, x_g.size):
            raise ValueError(f"expected z shape {(y_g.size, x_g.size)}; got {z.shape}")
        out = np.full(y_g.size, np.nan, dtype=np.float64)
        for i in range(y_g.size):
            row = z[i, :]
            ok = np.isfinite(row)
            if not np.any(ok):
                continue
            out[i] = -float(logsumexp(-row[ok]))
    finite = np.isfinite(out)
    if np.any(finite):
        out[finite] -= float(np.min(out[finite]))
    grid = x_g if axis == "x" else y_g
    return grid, out


def _load_iid_fes_1d_kde(
    cell_dir: Path,
    spec: Any,
    *,
    axis: MarginalAxis,
    device: str = "cpu",
    bandwidth_rule: BandwidthRule = DEFAULT_BANDWIDTH_RULE,
    floor_frac: float = DEFAULT_BANDWIDTH_FLOOR_FRAC,
) -> tuple[np.ndarray, np.ndarray, str, BandwidthDiagnostics | None, Any]:
    dump_path, rows, log_w, _dump = _dump_rows_and_logw(cell_dir, spec)
    spec_use, diag = refine_analysis_spec(
        spec, rows, log_w, bandwidth_rule=bandwidth_rule, floor_frac=floor_frac,
    )
    grid, fes = _sample_fes_1d(rows, log_w, spec_use, axis=axis, device=device)
    return grid, fes, dump_path.parent.name, diag, spec_use


def _load_reweight_fes_1d(
    cell_dir: Path,
    spec: Any,
    *,
    axis: MarginalAxis,
    device: str = "cpu",
    replica_idx_max: int | None = None,
    ess_over_n: float | None = None,
    bandwidth_rule: BandwidthRule = DEFAULT_BANDWIDTH_RULE,
    floor_frac: float = DEFAULT_BANDWIDTH_FLOOR_FRAC,
    analysis_spec: Any | None = None,
) -> tuple[np.ndarray, np.ndarray, str, BandwidthDiagnostics | None, Any]:
    p4 = _shoot_fes()
    if bandwidth_rule == "campaign" and replica_idx_max is None:
        _step, dump_path = p4.newest_cv_dump(cell_dir)
        x, y, fes2 = load_fes_2d_from_cv_dump(dump_path)
        grid, fes = marginal_fes_kbt_from_2d_grid(x, y, fes2, axis=axis)
        return grid, fes, dump_path.parent.name, None, spec
    dump_path, rows, log_w, _dump = _dump_rows_and_logw(
        cell_dir, spec, replica_idx_max=replica_idx_max,
    )
    if analysis_spec is not None:
        spec_use = analysis_spec
        diag = None
    else:
        spec_use, diag = refine_analysis_spec(
            spec, rows, log_w, bandwidth_rule=bandwidth_rule, floor_frac=floor_frac,
        )
    grid, fes = _sample_fes_1d(rows, log_w, spec_use, axis=axis, device=device)
    note = _replica_subset_note(
        dump_path.parent.name, replica_idx_max, ess_over_n=ess_over_n,
    )
    return grid, fes, note, diag, spec_use


def _live_opes_banks(
    cell_dir: Path,
    *,
    device: str = "cpu",
    replica_idx_max: int | None = None,
) -> list[Any]:
    p4 = _shoot_fes()
    state_pt = p4.latest_state_pt(cell_dir)
    payload = torch.load(state_pt, map_location="cpu", weights_only=False)
    graph, _completed, _rung = load_bias_graph_from_checkpoint_payload(payload)
    if replica_idx_max is None:
        return p4._opes_for_groups(graph, p4.state_bank_groups(), device=device)
    kernel_map = p4._replica_kernel_map(
        graph, replica_idx_max=int(replica_idx_max),
    )
    if not kernel_map:
        raise RuntimeError(
            f"no OPES banks for replica_idx <= {replica_idx_max}",
        )
    seen: set[int] = set()
    banks: list[Any] = []
    for bank in kernel_map.values():
        key = id(bank)
        if key in seen:
            continue
        seen.add(key)
        banks.append(bank)
    return banks


def _kernel_centers_xy(banks: Sequence[Any]) -> np.ndarray:
    p4 = _shoot_fes()
    chunks: list[np.ndarray] = []
    for bank in banks:
        centers = p4._kernel_centers(bank)
        if centers.size == 0:
            continue
        chunks.append(np.asarray(centers[:, :2], dtype=np.float64))
    if not chunks:
        return np.zeros((0, 2), dtype=np.float64)
    return np.vstack(chunks)


def _load_state_fes(
    cell_dir: Path,
    spec: Any,
    *,
    target: str,
    device: str = "cpu",
    replica_idx_max: int | None = None,
    ess_over_n: float | None = None,
    bandwidth_rule: BandwidthRule = DEFAULT_BANDWIDTH_RULE,
    floor_frac: float = DEFAULT_BANDWIDTH_FLOOR_FRAC,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, BandwidthDiagnostics | None, Any]:
    p4 = _shoot_fes()
    state_pt = p4.latest_state_pt(cell_dir)
    step = state_pt.parent.parent.name
    spec_use = spec
    diag: BandwidthDiagnostics | None = None
    try:
        _dump_path, rows, log_w, _dump = _dump_rows_and_logw(
            cell_dir, spec, replica_idx_max=replica_idx_max,
        )
        spec_use, diag = refine_analysis_spec(
            spec, rows, log_w, bandwidth_rule=bandwidth_rule, floor_frac=floor_frac,
        )
    except (FileNotFoundError, ValueError):
        spec_use = spec
    banks = _live_opes_banks(
        cell_dir, device=device, replica_idx_max=replica_idx_max,
    )
    state_payload, _centers = p4._state_fes_from_banks(
        banks,
        spec_use,
        target_name=target,
        device=device,
    )
    x = np.asarray(state_payload["x_centres"], dtype=np.float64)
    y = np.asarray(state_payload["y_centres"], dtype=np.float64)
    fes = np.asarray(state_payload["fes_2d_kbt"], dtype=np.float64)
    note = _replica_subset_note(step, replica_idx_max, ess_over_n=ess_over_n)
    return x, y, fes, note, diag, spec_use


def _overlay_samples_from_cell(
    cell_dir: Path,
    spec: Any,
    *,
    replica_idx_max: int | None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """CV samples + replica indices for tempered overlay coloring."""
    p4 = _shoot_fes()
    dump_path = _newest_cv_dump_json(cell_dir)
    if dump_path is None:
        return np.zeros((0, 2), dtype=np.float64), np.zeros(0, dtype=np.int64), 1
    dump = json.loads(dump_path.read_text(encoding="utf-8"))
    rows = filter_replica_samples(dump.get("samples") or [])
    if replica_idx_max is not None:
        rows = p4.keep_replicas_upto(rows, max_idx=int(replica_idx_max))
    if not rows:
        return np.zeros((0, 2), dtype=np.float64), np.zeros(0, dtype=np.int64), 1
    xy, ridx = p4.sample_overlay_xy(rows, spec)
    n_rungs = p4.overlay_n_rungs(dump, rows)
    return xy, ridx, int(n_rungs)


@dataclass
class LoadedPanel:
    title: str
    x: np.ndarray | None
    y: np.ndarray | None
    fes: np.ndarray | None
    method: str = ""
    note: str = ""
    histogram_fes: bool = False
    overlay_sample_xy: np.ndarray | None = None
    overlay_sample_ridx: np.ndarray | None = None
    overlay_kernel_xy: np.ndarray | None = None
    overlay_n_rungs: int = 1
    composite_ess_cut: CompositeReplicaEssCut | None = None
    smoothed_isoline_mask: bool = False
    bandwidth_diag: BandwidthDiagnostics | None = None
    analysis_spec: Any = None


@dataclass
class LoadedPanel1d:
    title: str
    method: str
    grid: np.ndarray | None
    fes: np.ndarray | None
    note: str = ""
    sample_coord: np.ndarray | None = None
    kind: EstKind | None = None


def apply_board_plot_style(*, use_latex: bool = True) -> None:
    """Serif / Computer Modern typography (LaTeX when available)."""
    global _PLOT_STYLE_APPLIED
    if _PLOT_STYLE_APPLIED:
        return
    _PLOT_STYLE_APPLIED = True
    plt.rcParams.update(
        {
            "font.size": FONT_TICK,
            "axes.labelsize": FONT_AXIS_LABEL,
            "axes.titlesize": FONT_PANEL_TITLE,
            "xtick.labelsize": FONT_TICK,
            "ytick.labelsize": FONT_TICK,
            "figure.titlesize": FONT_SUPTITLE,
            "mathtext.fontset": "cm",
            "font.family": "serif",
            "font.serif": ["Computer Modern Roman", "DejaVu Serif", "STIXGeneral"],
            "axes.unicode_minus": False,
        },
    )
    if use_latex:
        plt.rcParams["text.usetex"] = True
        plt.rcParams["text.latex.preamble"] = (
            r"\usepackage{amsmath}" + "\n" + r"\usepackage{amssymb}"
        )
        try:
            fig, ax = plt.subplots(figsize=(0.3, 0.3))
            ax.set_title(r"{\fontfamily{cmr}\selectfont $x$}")
            fig.canvas.draw()
            plt.close(fig)
        except Exception:
            plt.rcParams["text.usetex"] = False
            plt.rcParams["mathtext.fontset"] = "cm"


def _latex_cv_label(cv_name: str) -> str:
    """Matplotlib/LaTeX axis label for a dump CV name."""
    parts = [p for p in str(cv_name).split("_") if p]
    if not parts:
        return r"$s$"
    if len(parts) == 1:
        return rf"$\mathrm{{{parts[0]}}}$"
    head, tail = parts[0], "-".join(parts[1:])
    return rf"$\mathrm{{{head}}}\text{{-}}\mathrm{{{tail}}}$"


def _panel_title(method: str, kind: EstKind | None) -> str:
    labels = {
        "iid": r"I.I.D Sampling",
        "opes_metad": r"OPES Metad",
        "opes_explore": r"OPES Explore",
        "composite_metad": r"OPES Composite Metad",
        "composite_explore": r"OPES Composite Explore",
    }
    base = labels.get(method, method)
    if kind is None:
        return base
    return rf"{base} ({kind.upper()})"


def _pad_limits(
    x_lim: tuple[float, float],
    y_lim: tuple[float, float],
    *,
    pad_frac: float,
) -> tuple[tuple[float, float], tuple[float, float]]:
    x0, x1 = x_lim
    y0, y1 = y_lim
    sx = max(x1 - x0, 1e-6)
    sy = max(y1 - y0, 1e-6)
    px = float(pad_frac) * sx
    py = float(pad_frac) * sy
    return (x0 - px, x1 + px), (y0 - py, y1 + py)


def display_fes_grid(
    fes: np.ndarray,
    *,
    vmax: float,
    relative_span_kbt: float = FES_RELATIVE_SPAN_KBT,
) -> np.ndarray:
    """Clip to ``vmax``; unsupported / far-tail cells become NaN (not 0 or vmax)."""
    z = np.asarray(fes, dtype=np.float64)
    finite = np.isfinite(z)
    if not np.any(finite):
        return np.full_like(z, np.nan)
    z = np.where(finite, np.clip(z, 0.0, float(vmax)), np.nan)
    z_min = float(np.nanmin(z))
    in_band = finite & (z <= z_min + float(relative_span_kbt))
    return np.where(in_band, z, np.nan)


def f_min_kbt_from_fes(fes: np.ndarray, *, vmax: float) -> float:
    """Minimum finite F on the grid after clipping to ``[0, vmax]``."""
    z = np.asarray(fes, dtype=np.float64)
    finite = np.isfinite(z)
    if not np.any(finite):
        return 0.0
    return float(np.min(np.clip(z[finite], 0.0, float(vmax))))


def _gaussian_smooth_fes_grid(z: np.ndarray, *, sigma_px: float) -> np.ndarray:
    """NaN-aware Gaussian smooth for display masking (not the stored FES)."""
    from scipy.ndimage import gaussian_filter

    z_arr = np.asarray(z, dtype=np.float64)
    sigma = float(sigma_px)
    if sigma <= 0.0:
        return z_arr
    finite = np.isfinite(z_arr)
    if not np.any(finite):
        return z_arr
    fill = np.where(finite, z_arr, 0.0)
    weight = finite.astype(np.float64)
    z_blur = gaussian_filter(fill, sigma=sigma)
    w_blur = gaussian_filter(weight, sigma=sigma)
    return np.where(w_blur > 1e-3, z_blur / np.maximum(w_blur, 1e-12), np.nan)


def display_fes_on_smoothed_isoline(
    x: np.ndarray,
    y: np.ndarray,
    fes: np.ndarray,
    *,
    vmax: float,
    relative_span_kbt: float = FES_RELATIVE_SPAN_KBT,
    display_ceiling_kbt: float | None = None,
    smooth_sigma_px: float = 1.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Upsample, smooth, mask at a fixed F ceiling (default ``F_min + span`` on fine grid)."""
    z_raw = np.asarray(fes, dtype=np.float64)
    finite = np.isfinite(z_raw)
    z_clip = np.where(finite, np.clip(z_raw, 0.0, float(vmax)), np.nan)
    x_f, y_f, z_f = upsample_fes_for_display(
        np.asarray(x, dtype=np.float64),
        np.asarray(y, dtype=np.float64),
        z_clip,
    )
    z_smooth = _gaussian_smooth_fes_grid(z_f, sigma_px=float(smooth_sigma_px))
    on_fine = np.isfinite(z_smooth)
    if not np.any(on_fine):
        return x_f, y_f, z_f
    if display_ceiling_kbt is not None:
        f_cut = float(display_ceiling_kbt)
    else:
        z_min = float(np.nanmin(z_smooth))
        f_cut = z_min + float(relative_span_kbt)
    in_band = on_fine & (z_smooth <= f_cut)
    return x_f, y_f, np.where(in_band, z_smooth, np.nan)


def display_upsample_factors(
    n_x: int,
    n_y: int,
    *,
    min_axis: int = DISPLAY_CONTOUR_MIN_AXIS,
    max_factor: int = DISPLAY_UPSAMPLE_MAX_FACTOR,
) -> tuple[int, int]:
    """Per-axis upsample factors so each axis reaches at least ``min_axis`` cells.

    Using ``max(n_x, n_y)`` for a single factor skipped upsampling whenever one
    axis was already long (e.g. campaign dumps), leaving the other axis blocky.
    """
    fx = int(min(max_factor, max(1, math.ceil(float(min_axis) / max(int(n_x), 1)))))
    fy = int(min(max_factor, max(1, math.ceil(float(min_axis) / max(int(n_y), 1)))))
    return fx, fy


def upsample_fes_for_display(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    *,
    min_axis: int = DISPLAY_CONTOUR_MIN_AXIS,
    max_factor: int = DISPLAY_UPSAMPLE_MAX_FACTOR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bicubic upsample of a masked FES grid for smooth ``contourf`` / ``pcolormesh``."""
    from scipy.ndimage import zoom

    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    z_arr = np.asarray(z, dtype=np.float64)
    if z_arr.shape != (y_arr.size, x_arr.size):
        raise ValueError(
            f"expected z shape {(y_arr.size, x_arr.size)}; got {z_arr.shape}",
        )
    n_x, n_y = int(x_arr.size), int(y_arr.size)
    if n_x < 2 or n_y < 2:
        return x_arr, y_arr, z_arr
    factor_x, factor_y = display_upsample_factors(
        n_x, n_y, min_axis=min_axis, max_factor=max_factor,
    )
    if factor_x <= 1 and factor_y <= 1:
        return x_arr, y_arr, z_arr

    weight = np.isfinite(z_arr).astype(np.float64)
    z_num = np.where(np.isfinite(z_arr), z_arr, 0.0)
    w_up = zoom(weight, (factor_y, factor_x), order=0)
    z_up = zoom(z_num, (factor_y, factor_x), order=3)
    z_f = np.where(w_up > 0.5, z_up / np.maximum(w_up, 1e-12), np.nan)
    ny_up, nx_up = int(z_f.shape[0]), int(z_f.shape[1])
    x_f = np.linspace(float(x_arr[0]), float(x_arr[-1]), nx_up)
    y_f = np.linspace(float(y_arr[0]), float(y_arr[-1]), ny_up)
    return x_f, y_f, z_f


def _contour_step_kbt(peak_kbt: float) -> float:
    peak = float(peak_kbt)
    if peak <= 6.0:
        return 0.5
    if peak <= 14.0:
        return 1.0
    return 2.0


def panel_display_baseline_kbt(
    fes: np.ndarray,
    *,
    vmax: float,
    relative_span_kbt: float = FES_RELATIVE_SPAN_KBT,
) -> float:
    """Reasonable outer contour: ``F_min + span``, capped by data and snapped to levels.

    Used for OPES / i.i.d. panels so the last contour line matches the painted
    support boundary instead of a blocky per-cell cutoff on the coarse grid.
    """
    cap = float(vmax)
    f_min = f_min_kbt_from_fes(fes, vmax=cap)
    ceiling = f_min + float(relative_span_kbt)
    z = np.asarray(fes, dtype=np.float64)
    finite = np.isfinite(z)
    if np.any(finite):
        peak = float(np.max(np.clip(z[finite], 0.0, cap)))
        ceiling = min(ceiling, peak)
    ceiling = min(ceiling, cap)
    step = _contour_step_kbt(ceiling)
    baseline = float(math.ceil(ceiling / step) * step)
    return float(min(cap, max(baseline, f_min + step, step)))


def shared_board_color_vmax(
    panels: Sequence[LoadedPanel],
    *,
    display_cap_kbt: float,
    relative_span_kbt: float = FES_RELATIVE_SPAN_KBT,
    floor_kbt: float = FES_COLOR_VMAX_FLOOR_KBT,
) -> float:
    """Per-target colorbar top: use the painted basin, not a fixed 50 kBT."""
    cap = float(display_cap_kbt)
    peaks: list[float] = []
    for panel in panels:
        if panel.fes is None:
            continue
        z = display_fes_grid(
            panel.fes,
            vmax=cap,
            relative_span_kbt=relative_span_kbt,
        )
        finite = z[np.isfinite(z)]
        if finite.size:
            peaks.append(float(np.max(finite)))
    if not peaks:
        return min(cap, float(floor_kbt))
    peak = max(peaks)
    step = _contour_step_kbt(peak)
    color_top = math.ceil((peak + 0.35) / step) * step
    return float(min(cap, max(float(floor_kbt), color_top)))


def visible_fes_axis_bounds(
    x: np.ndarray,
    y: np.ndarray,
    fes: np.ndarray,
    *,
    vmax: float,
    relative_span_kbt: float = FES_RELATIVE_SPAN_KBT,
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Tight axis span where painted FES support exists on the 2D grid."""
    z = display_fes_grid(
        fes, vmax=vmax, relative_span_kbt=relative_span_kbt,
    )
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    vis = np.isfinite(z)
    if not np.any(vis):
        return None
    xi = np.where(np.any(vis, axis=0))[0]
    yi = np.where(np.any(vis, axis=1))[0]
    if xi.size == 0 or yi.size == 0:
        return None
    return (
        (float(x_arr[xi[0]]), float(x_arr[xi[-1]])),
        (float(y_arr[yi[0]]), float(y_arr[yi[-1]])),
    )


def _newest_cv_dump_json(cell_dir: Path) -> Path | None:
    p4 = _shoot_fes()
    ck = cell_dir / "checkpoints"
    if not ck.is_dir():
        return None
    try:
        return p4.newest_cv_dump(cell_dir)[1]
    except FileNotFoundError:
        pass
    try:
        return _newest_replica0_dump(cell_dir)
    except FileNotFoundError:
        return None


def collect_holistic_cv_xy(target: str) -> np.ndarray:
    """Pooled (N, 2) CV samples from every method cell for one target."""
    chunks: list[np.ndarray] = []
    for method in METHODS:
        cell_dir = decode_pair(target, method).output_dir
        dump_path = _newest_cv_dump_json(cell_dir)
        if dump_path is None:
            continue
        dump = json.loads(dump_path.read_text(encoding="utf-8"))
        # Composite raw CV tails can span far outside the basin; those rungs
        # still enter the view via each composite panel's visible FES extent.
        if method in COMPOSITE_METHODS:
            continue
        rows = filter_replica_samples(dump.get("samples") or [])
        if not rows:
            continue
        xy = np.asarray([list(row.cv[:2]) for row in rows], dtype=np.float64)
        finite = np.isfinite(xy).all(axis=1)
        xy = xy[finite]
        if xy.size:
            chunks.append(xy)
    if not chunks:
        return np.zeros((0, 2), dtype=np.float64)
    return np.vstack(chunks)


def shared_xy_view_limits(
    loaded: Sequence[LoadedPanel],
    *,
    sample_xy: np.ndarray,
    vmax: float,
    fallback_x: tuple[float, float],
    fallback_y: tuple[float, float],
    pad_frac: float = VIEW_PAD_FRAC,
    sample_percentile: tuple[float, float] = VIEW_SAMPLE_PERCENTILE,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """One CV box for all panels: union of visible FES + cross-method samples."""
    x_lo: list[float] = []
    x_hi: list[float] = []
    y_lo: list[float] = []
    y_hi: list[float] = []

    for panel in loaded:
        if panel.x is None or panel.y is None or panel.fes is None:
            continue
        ext = visible_fes_axis_bounds(panel.x, panel.y, panel.fes, vmax=vmax)
        if ext is None:
            continue
        (xa0, xa1), (ya0, ya1) = ext
        x_lo.append(xa0)
        x_hi.append(xa1)
        y_lo.append(ya0)
        y_hi.append(ya1)

    if sample_xy.size:
        lo_p, hi_p = sample_percentile
        x_lo.append(float(np.percentile(sample_xy[:, 0], lo_p)))
        x_hi.append(float(np.percentile(sample_xy[:, 0], hi_p)))
        y_lo.append(float(np.percentile(sample_xy[:, 1], lo_p)))
        y_hi.append(float(np.percentile(sample_xy[:, 1], hi_p)))

    if not x_lo:
        return fallback_x, fallback_y

    return _pad_limits(
        (min(x_lo), max(x_hi)),
        (min(y_lo), max(y_hi)),
        pad_frac=pad_frac,
    )


def _fill_panel_overlays(
    panel: LoadedPanel,
    *,
    cell_dir: Path,
    method: str,
    kind: EstKind | None,
    spec: Any,
    device: str,
    replica_cap: int | None,
    show_overlays: bool,
) -> None:
    if not show_overlays or panel.fes is None:
        return
    sample_xy, sample_ridx, n_rungs = _overlay_samples_from_cell(
        cell_dir, spec, replica_idx_max=replica_cap,
    )
    panel.overlay_sample_xy = sample_xy
    panel.overlay_sample_ridx = sample_ridx
    panel.overlay_n_rungs = n_rungs
    if kind == "state":
        banks = _live_opes_banks(
            cell_dir, device=device, replica_idx_max=replica_cap,
        )
        panel.overlay_kernel_xy = _kernel_centers_xy(banks)


def load_panel(
    target: str,
    panel: PanelSpec,
    *,
    spec: Any,
    device: str = "cpu",
    composite_replica_idx_max: int = DEFAULT_COMPOSITE_REPLICA_IDX_MAX,
    composite_ess_min: float = DEFAULT_COMPOSITE_ESS_MIN,
    show_overlays: bool = True,
    iid_min_bin_count: int = DEFAULT_IID_MIN_BIN_COUNT,
    iid_density_floor_kbt: float = DEFAULT_IID_DENSITY_FLOOR_KBT,
    bandwidth_rule: BandwidthRule = DEFAULT_BANDWIDTH_RULE,
    bandwidth_floor_frac: float = DEFAULT_BANDWIDTH_FLOOR_FRAC,
    shared_analysis_spec: Any | None = None,
    shared_analysis_diag: BandwidthDiagnostics | None = None,
) -> LoadedPanel:
    cell = decode_pair(target, panel.method)
    title = _panel_title(panel.method, panel.kind)
    if not cell.output_dir.is_dir():
        return LoadedPanel(title, None, None, None, method=panel.method, note="missing output dir")
    composite_cut: CompositeReplicaEssCut | None = None
    replica_cap: int | None = None
    if panel.method in COMPOSITE_METHODS and panel.kind == "state":
        replica_cap = COMPOSITE_STATE_REPLICA_IDX_MAX
    elif panel.method in COMPOSITE_METHODS:
        try:
            composite_cut = _resolve_composite_replica_cap(
                cell.output_dir,
                spec,
                hard_max=int(composite_replica_idx_max),
                ess_min=float(composite_ess_min),
            )
            replica_cap = int(composite_cut.replica_idx_max)
        except FileNotFoundError:
            replica_cap = int(composite_replica_idx_max)
    try:
        if panel.kind is None:
            x, y, fes, step, diag, spec_use = _load_iid_fes_kde(
                cell.output_dir,
                spec,
                bandwidth_rule=bandwidth_rule,
                floor_frac=bandwidth_floor_frac,
            )
            loaded = LoadedPanel(
                title,
                x,
                y,
                fes,
                method=panel.method,
                note=_bandwidth_note(step, diag),
                smoothed_isoline_mask=True,
                bandwidth_diag=diag,
                analysis_spec=spec_use,
            )
            if show_overlays:
                sample_xy, sample_ridx, n_rungs = _overlay_samples_from_cell(
                    cell.output_dir, spec, replica_idx_max=None,
                )
                loaded.overlay_sample_xy = sample_xy
                loaded.overlay_sample_ridx = sample_ridx
                loaded.overlay_n_rungs = n_rungs
        elif panel.kind == "reweight":
            kde_ref = (
                COMPOSITE_ANALYSIS_REFERENCE_METHOD
                if panel.method in COMPOSITE_METHODS and shared_analysis_spec is not None
                else None
            )
            x, y, fes, step, diag, spec_use = _load_reweight_fes(
                cell.output_dir,
                spec,
                replica_idx_max=replica_cap,
                ess_over_n=(
                    composite_cut.ess_over_n if composite_cut is not None else None
                ),
                bandwidth_rule=bandwidth_rule,
                floor_frac=bandwidth_floor_frac,
                analysis_spec=shared_analysis_spec if kde_ref else None,
            )
            loaded = LoadedPanel(
                title,
                x,
                y,
                fes,
                method=panel.method,
                note=_reweight_panel_note(
                    step,
                    diag,
                    shared_kde_from=kde_ref,
                    shared_diag=shared_analysis_diag,
                ),
                bandwidth_diag=shared_analysis_diag if kde_ref else diag,
                analysis_spec=spec_use,
            )
        else:
            x, y, fes, step, diag, spec_use = _load_state_fes(
                cell.output_dir,
                spec,
                target=target,
                device=device,
                replica_idx_max=replica_cap,
                ess_over_n=(
                    composite_cut.ess_over_n if composite_cut is not None else None
                ),
                bandwidth_rule=bandwidth_rule,
                floor_frac=bandwidth_floor_frac,
            )
            loaded = LoadedPanel(
                title,
                x,
                y,
                fes,
                method=panel.method,
                note=_bandwidth_note(step, diag),
                bandwidth_diag=diag,
                analysis_spec=spec_use,
            )
        if composite_cut is not None:
            loaded.composite_ess_cut = composite_cut
        if panel.kind is not None:
            _fill_panel_overlays(
                loaded,
                cell_dir=cell.output_dir,
                method=panel.method,
                kind=panel.kind,
                spec=spec,
                device=device,
                replica_cap=replica_cap,
                show_overlays=show_overlays,
            )
        return loaded
    except FileNotFoundError as exc:
        return LoadedPanel(title, None, None, None, method=panel.method, note=str(exc))
    except Exception as exc:  # noqa: BLE001 — surface per-panel failures on the board
        return LoadedPanel(
            title,
            None,
            None,
            None,
            method=panel.method,
            note=f"{type(exc).__name__}: {exc}",
        )


def _state_marginal_1d(
    x: np.ndarray,
    y: np.ndarray,
    fes_2d: np.ndarray,
    *,
    axis: MarginalAxis,
) -> tuple[np.ndarray, np.ndarray]:
    """Marginalize a ``(ny, nx)`` STATE surface onto one CV (min-to-zero)."""
    fes_2d = np.asarray(fes_2d, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        fes = -np.logaddexp.reduce(-fes_2d, axis=0 if axis == "x" else 1)
    finite = np.isfinite(fes)
    if np.any(finite):
        fes = fes - float(np.min(fes[finite]))
    return (np.asarray(x) if axis == "x" else np.asarray(y)), fes


def load_panel_1d(
    target: str,
    panel: PanelSpec,
    *,
    axis: MarginalAxis,
    spec: Any,
    device: str = "cpu",
    composite_replica_idx_max: int = DEFAULT_COMPOSITE_REPLICA_IDX_MAX,
    composite_ess_min: float = DEFAULT_COMPOSITE_ESS_MIN,
    show_overlays: bool = True,
    bandwidth_rule: BandwidthRule = DEFAULT_BANDWIDTH_RULE,
    bandwidth_floor_frac: float = DEFAULT_BANDWIDTH_FLOOR_FRAC,
    shared_analysis_spec: Any | None = None,
    shared_analysis_diag: BandwidthDiagnostics | None = None,
) -> LoadedPanel1d:
    """One panel of a 1-D marginal FES (same estimators / bandwidth as the 2-D board)."""
    cell = decode_pair(target, panel.method)
    title = _panel_title(panel.method, panel.kind)
    if not cell.output_dir.is_dir():
        return LoadedPanel1d(title, panel.method, None, None, note="missing output dir")
    composite_cut: CompositeReplicaEssCut | None = None
    replica_cap: int | None = None
    if panel.method in COMPOSITE_METHODS and panel.kind == "state":
        replica_cap = COMPOSITE_STATE_REPLICA_IDX_MAX
    elif panel.method in COMPOSITE_METHODS:
        try:
            composite_cut = _resolve_composite_replica_cap(
                cell.output_dir,
                spec,
                hard_max=int(composite_replica_idx_max),
                ess_min=float(composite_ess_min),
            )
            replica_cap = int(composite_cut.replica_idx_max)
        except FileNotFoundError:
            replica_cap = int(composite_replica_idx_max)
    try:
        if panel.kind is None:
            grid, fes, step, diag, spec_use = _load_iid_fes_1d_kde(
                cell.output_dir,
                spec,
                axis=axis,
                device=device,
                bandwidth_rule=bandwidth_rule,
                floor_frac=bandwidth_floor_frac,
            )
            loaded = LoadedPanel1d(
                title,
                panel.method,
                grid,
                fes,
                note=_bandwidth_note(step, diag),
            )
            if show_overlays:
                sample_xy, _ridx, _n = _overlay_samples_from_cell(
                    cell.output_dir, spec, replica_idx_max=None,
                )
                col = 0 if axis == "x" else 1
                loaded.sample_coord = (
                    sample_xy[:, col] if sample_xy.size else np.zeros(0, dtype=np.float64)
                )
        elif panel.kind == "reweight":
            kde_ref = (
                COMPOSITE_ANALYSIS_REFERENCE_METHOD
                if panel.method in COMPOSITE_METHODS and shared_analysis_spec is not None
                else None
            )
            grid, fes, step, diag, spec_use = _load_reweight_fes_1d(
                cell.output_dir,
                spec,
                axis=axis,
                device=device,
                replica_idx_max=replica_cap,
                ess_over_n=(
                    composite_cut.ess_over_n if composite_cut is not None else None
                ),
                bandwidth_rule=bandwidth_rule,
                floor_frac=bandwidth_floor_frac,
                analysis_spec=shared_analysis_spec if kde_ref else None,
            )
            loaded = LoadedPanel1d(
                title,
                panel.method,
                grid,
                fes,
                note=_reweight_panel_note(
                    step,
                    diag,
                    shared_kde_from=kde_ref,
                    shared_diag=shared_analysis_diag,
                ),
            )
            if show_overlays:
                sample_xy, _ridx, _n = _overlay_samples_from_cell(
                    cell.output_dir,
                    spec,
                    replica_idx_max=replica_cap,
                )
                col = 0 if axis == "x" else 1
                loaded.sample_coord = (
                    sample_xy[:, col] if sample_xy.size else np.zeros(0, dtype=np.float64)
                )
        else:
            x, y, fes_2d, step, diag, _spec_use = _load_state_fes(
                cell.output_dir,
                spec,
                target=target,
                device=device,
                replica_idx_max=replica_cap,
                bandwidth_rule=bandwidth_rule,
                floor_frac=bandwidth_floor_frac,
            )
            grid, fes = _state_marginal_1d(x, y, fes_2d, axis=axis)
            loaded = LoadedPanel1d(
                title,
                panel.method,
                grid,
                fes,
                note=_bandwidth_note(step, diag),
            )
            if show_overlays:
                sample_xy, _ridx, _n = _overlay_samples_from_cell(
                    cell.output_dir,
                    spec,
                    replica_idx_max=replica_cap,
                )
                col = 0 if axis == "x" else 1
                loaded.sample_coord = (
                    sample_xy[:, col] if sample_xy.size else np.zeros(0, dtype=np.float64)
                )
        loaded.kind = panel.kind
        return loaded
    except FileNotFoundError as exc:
        return LoadedPanel1d(title, panel.method, None, None, note=str(exc))
    except Exception as exc:  # noqa: BLE001
        return LoadedPanel1d(
            title,
            panel.method,
            None,
            None,
            note=f"{type(exc).__name__}: {exc}",
        )


def display_fes_1d_curve(
    fes: np.ndarray,
    *,
    vmax: float,
    relative_span_kbt: float = FES_RELATIVE_SPAN_KBT,
    display_ceiling_kbt: float | None = None,
) -> np.ndarray:
    """Clip and mask a 1-D FES curve (same band rule as the 2-D board)."""
    z = np.asarray(fes, dtype=np.float64)
    finite = np.isfinite(z)
    if not np.any(finite):
        return np.full_like(z, np.nan)
    z = np.where(finite, np.clip(z, 0.0, float(vmax)), np.nan)
    f_min = float(np.nanmin(z))
    if display_ceiling_kbt is not None:
        f_cut = float(display_ceiling_kbt)
    else:
        f_cut = f_min + float(relative_span_kbt)
    in_band = finite & (z <= f_cut)
    return np.where(in_band, z, np.nan)


def visible_fes_1d_bounds(
    grid: np.ndarray,
    fes: np.ndarray,
    *,
    vmax: float,
    relative_span_kbt: float = FES_RELATIVE_SPAN_KBT,
    display_ceiling_kbt: float | None = None,
) -> tuple[float, float] | None:
    """Axis span where the painted 1-D FES is finite."""
    z = display_fes_1d_curve(
        fes,
        vmax=vmax,
        relative_span_kbt=relative_span_kbt,
        display_ceiling_kbt=display_ceiling_kbt,
    )
    g = np.asarray(grid, dtype=np.float64).ravel()
    ok = np.isfinite(z)
    if not np.any(ok):
        return None
    idx = np.where(ok)[0]
    return float(g[idx[0]]), float(g[idx[-1]])


def shared_marginal_x_limits(
    panels: Sequence[LoadedPanel1d],
    sample_coord: np.ndarray,
    *,
    vmax: float,
    fallback: tuple[float, float],
    pad_frac: float = VIEW_PAD_FRAC,
    sample_percentile: tuple[float, float] = VIEW_SAMPLE_PERCENTILE,
) -> tuple[float, float]:
    """Shared x limits for 1-D marginal boards."""
    lo: list[float] = []
    hi: list[float] = []
    for panel in panels:
        if panel.grid is None or panel.fes is None:
            continue
        ceiling: float | None = None
        if panel.method in NARROW_BASIN_PANEL_METHODS:
            ceiling = panel_display_baseline_kbt(panel.fes, vmax=vmax)
        ext = visible_fes_1d_bounds(
            panel.grid,
            panel.fes,
            vmax=vmax,
            display_ceiling_kbt=ceiling,
        )
        if ext is not None:
            lo.append(ext[0])
            hi.append(ext[1])
    if sample_coord.size:
        lo_p, hi_p = sample_percentile
        lo.append(float(np.percentile(sample_coord, lo_p)))
        hi.append(float(np.percentile(sample_coord, hi_p)))
    if not lo:
        return fallback
    return _pad_limits((min(lo), max(hi)), (0.0, 1.0), pad_frac=pad_frac)[0]


def _cv_slug(cv_name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", str(cv_name)).strip("_").lower()
    return slug or "cv"


def _draw_fes_1d_ax(
    ax: Any,
    panel: LoadedPanel1d,
    *,
    display_cap_kbt: float,
    color_vmax_kbt: float,
    view_x: tuple[float, float],
    show_overlays: bool = True,
) -> None:
    if panel.fes is None or panel.grid is None:
        ax.text(
            0.5,
            0.5,
            "no data",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=FONT_EMPTY,
            wrap=True,
        )
        ax.set_xlim(view_x)
        ax.set_ylim(0.0, color_vmax_kbt)
        ax.set_title(panel.title, fontsize=FONT_PANEL_TITLE)
        return
    narrow = panel.method in NARROW_BASIN_PANEL_METHODS
    ceiling: float | None = None
    if narrow:
        ceiling = panel_display_baseline_kbt(panel.fes, vmax=float(display_cap_kbt))
    y_plot = display_fes_1d_curve(
        panel.fes,
        vmax=float(display_cap_kbt),
        display_ceiling_kbt=ceiling,
    )
    x_plot = np.asarray(panel.grid, dtype=np.float64)
    color = MARGINAL_LINE_COLORS.get(panel.method, "#333333")
    ax.plot(x_plot, y_plot, color=color, lw=2.0, solid_capstyle="round")
    if narrow and ceiling is not None:
        ax.axhline(float(ceiling), color="0.25", lw=0.55, ls="--", alpha=0.65)
    if show_overlays and panel.sample_coord is not None and panel.sample_coord.size:
        rug = panel.sample_coord
        p4 = _shoot_fes()
        if rug.size > p4.MAX_SCATTER:
            rug = p4._subsample_xy(np.column_stack([rug, np.zeros_like(rug)]))[:, 0]
        ax.vlines(
            rug,
            np.full(rug.shape, -0.06 * color_vmax_kbt),
            np.zeros_like(rug),
            colors=color,
            lw=0.35,
            alpha=0.35,
            clip_on=False,
        )
    ax.set_xlim(view_x)
    ax.set_ylim(-0.08 * color_vmax_kbt, float(color_vmax_kbt))
    ax.axhline(0.0, color="0.75", lw=0.5)
    ax.set_title(panel.title, fontsize=FONT_PANEL_TITLE)
    ax.tick_params(axis="both", which="major", labelsize=FONT_TICK)


def plot_system_marginal_board(
    target: str,
    out_path: Path,
    *,
    axis: MarginalAxis,
    device: str = "cpu",
    fes_vmax_kbt: float = DEFAULT_FES_VMAX_KBT,
    composite_replica_idx_max: int = DEFAULT_COMPOSITE_REPLICA_IDX_MAX,
    composite_ess_min: float = DEFAULT_COMPOSITE_ESS_MIN,
    show_overlays: bool = True,
    bandwidth_rule: BandwidthRule = DEFAULT_BANDWIDTH_RULE,
    bandwidth_floor_frac: float = DEFAULT_BANDWIDTH_FLOOR_FRAC,
) -> dict[str, Any]:
    """2×5 board of 1-D marginals (REWEIGHT + STATE per OPES method, i.i.d., overlay)."""
    apply_board_plot_style()
    yaml_path = campaign_yaml_for(target, "iid")
    spec = fes_spec_from_campaign(yaml_path)
    shared_spec, shared_diag = board_shared_composite_analysis(
        target,
        spec,
        bandwidth_rule=bandwidth_rule,
        floor_frac=bandwidth_floor_frac,
    )
    layout = panel_layout()
    loaded: list[LoadedPanel1d] = []
    for row in layout:
        for p in row:
            loaded.append(
                load_panel_1d(
                    target,
                    p,
                    axis=axis,
                    spec=spec,
                    device=device,
                    composite_replica_idx_max=composite_replica_idx_max,
                    composite_ess_min=composite_ess_min,
                    show_overlays=show_overlays,
                    bandwidth_rule=bandwidth_rule,
                    bandwidth_floor_frac=bandwidth_floor_frac,
                    shared_analysis_spec=shared_spec,
                    shared_analysis_diag=shared_diag,
                ),
            )

    display_cap = float(fes_vmax_kbt)
    peaks: list[float] = []
    for panel in loaded:
        if panel.fes is None:
            continue
        ceiling: float | None = None
        if panel.method in NARROW_BASIN_PANEL_METHODS:
            ceiling = panel_display_baseline_kbt(panel.fes, vmax=display_cap)
        z = display_fes_1d_curve(
            panel.fes,
            vmax=display_cap,
            display_ceiling_kbt=ceiling,
        )
        finite = z[np.isfinite(z)]
        if finite.size:
            peaks.append(float(np.max(finite)))
    color_vmax = (
        float(min(display_cap, max(peaks))) if peaks else min(display_cap, FES_COLOR_VMAX_FLOOR_KBT)
    )
    step = _contour_step_kbt(color_vmax)
    color_vmax = float(min(display_cap, max(FES_COLOR_VMAX_FLOOR_KBT, math.ceil(color_vmax / step) * step)))

    sample_xy = collect_holistic_cv_xy(target)
    col = 0 if axis == "x" else 1
    sample_coord = sample_xy[:, col] if sample_xy.size else np.zeros(0, dtype=np.float64)
    fallback = spec.grid_x if axis == "x" else spec.grid_y
    view_x = shared_marginal_x_limits(
        loaded,
        sample_coord,
        vmax=display_cap,
        fallback=fallback,
    )

    cv_label = _latex_cv_label(spec.cv_x if axis == "x" else spec.cv_y)
    fig = plt.figure(figsize=BOARD_FIGSIZE)
    gs = fig.add_gridspec(
        2, BOARD_N_COLS, height_ratios=[1.0, 1.0], hspace=0.32, wspace=0.28,
    )
    last_col = BOARD_N_COLS - 1
    idx = 0
    for row_i, row in enumerate(layout):
        for col_i, p in enumerate(row):
            lp = loaded[idx]
            idx += 1
            ax = fig.add_subplot(gs[row_i, col_i])
            _draw_fes_1d_ax(
                ax,
                lp,
                display_cap_kbt=display_cap,
                color_vmax_kbt=color_vmax,
                view_x=view_x,
                show_overlays=show_overlays,
            )
            if col_i == 0:
                ax.set_ylabel(r"$F/k_{\mathrm{B}}T$", fontsize=FONT_AXIS_LABEL)
            if row_i == 1 or col_i == last_col:
                ax.set_xlabel(cv_label, fontsize=FONT_AXIS_LABEL)

    ax_ov = fig.add_subplot(gs[1, last_col])
    for lp in loaded:
        if lp.fes is None or lp.grid is None:
            continue
        ceiling = (
            panel_display_baseline_kbt(lp.fes, vmax=display_cap)
            if lp.method in NARROW_BASIN_PANEL_METHODS
            else None
        )
        y_plot = display_fes_1d_curve(
            lp.fes,
            vmax=display_cap,
            display_ceiling_kbt=ceiling,
        )
        color = MARGINAL_LINE_COLORS.get(lp.method, "#333333")
        ax_ov.plot(
            lp.grid,
            y_plot,
            color=color,
            lw=1.8,
            ls="--" if lp.kind == "state" else "-",
            label=_panel_title(lp.method, lp.kind),
        )
    ax_ov.set_xlim(view_x)
    ax_ov.set_ylim(-0.08 * color_vmax, color_vmax)
    ax_ov.axhline(0.0, color="0.75", lw=0.5)
    ax_ov.set_xlabel(cv_label, fontsize=FONT_AXIS_LABEL)
    ax_ov.set_ylabel(r"$F/k_{\mathrm{B}}T$", fontsize=FONT_AXIS_LABEL)
    ax_ov.set_title(r"Overlay", fontsize=FONT_PANEL_TITLE)
    ax_ov.legend(frameon=False, fontsize=FONT_TICK - 2, loc="upper right")
    ax_ov.tick_params(axis="both", which="major", labelsize=FONT_TICK)

    target_tex = target.replace("_", r"\_")
    axis_note = "cv-x" if axis == "x" else "cv-y"
    fig.suptitle(
        rf"Ablation 5$\times$11 --- {target_tex}\quad 1-D marginal ({axis_note}: {cv_label})",
        fontsize=FONT_SUPTITLE,
    )
    out_path = out_path.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=BOARD_FIG_DPI, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "target": target,
        "marginal_axis": axis,
        "output": str(out_path),
        "display_cap_kbt": display_cap,
        "color_vmax_kbt": color_vmax,
        "view_x": list(view_x),
        "composite_analysis_reference": COMPOSITE_ANALYSIS_REFERENCE_METHOD,
        **_diag_json(shared_diag, shared_spec or spec),
        "panels": [
            {"title": lp.title, "ok": lp.fes is not None, "note": lp.note}
            for lp in loaded
        ],
    }
    meta_path = out_path.with_suffix(".json")
    meta_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _bin_edges_from_centers(centers: np.ndarray) -> np.ndarray:
    """Cell edges for ``pcolormesh`` from 1D bin-centre coordinates."""
    c = np.asarray(centers, dtype=np.float64).ravel()
    if c.size == 0:
        return c
    if c.size == 1:
        return np.array([c[0] - 0.5, c[0] + 0.5], dtype=np.float64)
    dx = np.diff(c)
    edges = np.empty(c.size + 1, dtype=np.float64)
    edges[1:-1] = c[:-1] + 0.5 * dx
    edges[0] = c[0] - 0.5 * dx[0]
    edges[-1] = c[-1] + 0.5 * dx[-1]
    return edges


def _gapless_fes_cmap(name: str) -> Any:
    """Colormap for finite FES cells; masked cells use neutral gray (not F=0)."""
    base = plt.get_cmap(name)
    cmap = base.copy() if hasattr(base, "copy") else base
    cmap.set_bad(MASK_FACE_COLOR)
    cmap.set_over(base(1.0))
    return cmap


def _draw_panel_overlays(ax: Any, panel: LoadedPanel, *, show_overlays: bool) -> None:
    if not show_overlays:
        return
    p4 = _shoot_fes()
    if panel.overlay_kernel_xy is not None and panel.overlay_kernel_xy.size:
        p4._overlay_points_2d(ax, panel.overlay_kernel_xy, kind="kernels")
    if panel.overlay_sample_xy is not None and panel.overlay_sample_xy.size:
        p4._overlay_points_2d(
            ax,
            panel.overlay_sample_xy,
            kind="samples",
            replica_idx=panel.overlay_sample_ridx,
            n_rungs=panel.overlay_n_rungs,
        )


def _draw_fes_ax(
    ax: Any,
    panel: LoadedPanel,
    *,
    spec: Any,
    display_cap_kbt: float,
    color_vmax_kbt: float,
    view_x: tuple[float, float],
    view_y: tuple[float, float],
    show_overlays: bool = True,
) -> Any:
    if panel.fes is None or panel.x is None or panel.y is None:
        ax.text(
            0.5,
            0.5,
            "no data",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=FONT_EMPTY,
            wrap=True,
        )
        ax.set_xlim(view_x)
        ax.set_ylim(view_y)
        ax.set_title(panel.title, fontsize=FONT_PANEL_TITLE)
        return None
    p4 = _shoot_fes()
    x_c = np.asarray(panel.x, dtype=np.float64)
    y_c = np.asarray(panel.y, dtype=np.float64)
    color_top = float(color_vmax_kbt)
    board_step = _contour_step_kbt(color_top)
    narrow = panel.method in NARROW_BASIN_PANEL_METHODS
    display_baseline: float | None = None
    if narrow:
        display_baseline = panel_display_baseline_kbt(
            panel.fes,
            vmax=float(display_cap_kbt),
        )
    x_plot, y_plot, z_plot = display_fes_on_smoothed_isoline(
        x_c,
        y_c,
        panel.fes,
        vmax=float(display_cap_kbt),
        display_ceiling_kbt=display_baseline,
    )
    cmap = _gapless_fes_cmap(p4.FES_CMAP)
    ax.set_facecolor(MASK_FACE_COLOR)
    level_top = float(display_baseline if narrow and display_baseline is not None else color_top)
    levels = p4.fes_contour_levels(vmax=level_top, step=board_step)
    xx, yy = np.meshgrid(x_plot, y_plot)
    filled = ax.contourf(
        xx,
        yy,
        z_plot,
        levels=levels,
        cmap=cmap,
        vmin=0.0,
        vmax=color_top,
        extend="max",
        antialiased=True,
    )
    lines = ax.contour(
        xx,
        yy,
        z_plot,
        levels=levels,
        colors="0.15",
        linewidths=0.28,
        alpha=0.55,
    )
    if lines.levels.size > 0:
        label_levels = levels if levels.size <= 6 else levels[::2]
        ax.clabel(
            lines,
            label_levels,
            fontsize=FONT_TICK - 2,
            fmt="%g",
            inline=True,
        )
    if narrow and display_baseline is not None:
        edge = ax.contour(
            xx,
            yy,
            z_plot,
            levels=[float(display_baseline)],
            colors="0.12",
            linewidths=0.65,
            alpha=0.85,
        )
        ax.clabel(
            edge,
            [float(display_baseline)],
            fontsize=FONT_TICK - 1,
            fmt="%g",
            inline=False,
        )
    _draw_panel_overlays(ax, panel, show_overlays=show_overlays)
    ax.set_title(panel.title, fontsize=FONT_PANEL_TITLE)
    ax.tick_params(axis="both", which="major", labelsize=FONT_TICK)
    ax.set_xlim(view_x)
    ax.set_ylim(view_y)
    ax.set_aspect("auto")
    return filled


def plot_system_board(
    target: str,
    out_path: Path,
    *,
    device: str = "cpu",
    fes_vmax_kbt: float = DEFAULT_FES_VMAX_KBT,
    composite_replica_idx_max: int = DEFAULT_COMPOSITE_REPLICA_IDX_MAX,
    composite_ess_min: float = DEFAULT_COMPOSITE_ESS_MIN,
    show_overlays: bool = True,
    iid_min_bin_count: int = DEFAULT_IID_MIN_BIN_COUNT,
    iid_density_floor_kbt: float = DEFAULT_IID_DENSITY_FLOOR_KBT,
    bandwidth_rule: BandwidthRule = DEFAULT_BANDWIDTH_RULE,
    bandwidth_floor_frac: float = DEFAULT_BANDWIDTH_FLOOR_FRAC,
) -> dict[str, Any]:
    """Render and save the 2×5 REWEIGHT + STATE (+ i.i.d.) board for one target."""
    apply_board_plot_style()
    yaml_path = campaign_yaml_for(target, "iid")
    spec = fes_spec_from_campaign(yaml_path)
    shared_spec, shared_diag = board_shared_composite_analysis(
        target,
        spec,
        bandwidth_rule=bandwidth_rule,
        floor_frac=bandwidth_floor_frac,
    )
    layout = panel_layout()
    loaded: list[LoadedPanel] = []
    for row in layout:
        for p in row:
            loaded.append(
                load_panel(
                    target,
                    p,
                    spec=spec,
                    device=device,
                    composite_replica_idx_max=composite_replica_idx_max,
                    composite_ess_min=composite_ess_min,
                    show_overlays=show_overlays,
                    iid_min_bin_count=iid_min_bin_count,
                    iid_density_floor_kbt=iid_density_floor_kbt,
                    bandwidth_rule=bandwidth_rule,
                    bandwidth_floor_frac=bandwidth_floor_frac,
                    shared_analysis_spec=shared_spec,
                    shared_analysis_diag=shared_diag,
                ),
            )

    display_cap = float(fes_vmax_kbt)
    color_vmax = shared_board_color_vmax(loaded, display_cap_kbt=display_cap)
    sample_xy = collect_holistic_cv_xy(target)
    view_x, view_y = shared_xy_view_limits(
        loaded,
        sample_xy=sample_xy,
        vmax=display_cap,
        fallback_x=spec.grid_x,
        fallback_y=spec.grid_y,
    )

    fig = plt.figure(figsize=BOARD_FIGSIZE)
    gs = fig.add_gridspec(
        2, BOARD_N_COLS, height_ratios=[1.0, 1.0], hspace=0.32, wspace=0.28,
    )
    last_col = BOARD_N_COLS - 1

    mesh = None
    idx = 0
    for row_i, row in enumerate(layout):
        for col_i, p in enumerate(row):
            lp = loaded[idx]
            idx += 1
            ax = fig.add_subplot(gs[row_i, col_i])
            m = _draw_fes_ax(
                ax,
                lp,
                spec=spec,
                display_cap_kbt=display_cap,
                color_vmax_kbt=color_vmax,
                view_x=view_x,
                view_y=view_y,
                show_overlays=show_overlays,
            )
            if m is not None:
                mesh = m
            if col_i == 0:
                ax.set_ylabel(_latex_cv_label(spec.cv_y), fontsize=FONT_AXIS_LABEL)
            if row_i == 1 or col_i == last_col:
                ax.set_xlabel(_latex_cv_label(spec.cv_x), fontsize=FONT_AXIS_LABEL)

    cbar_host = fig.add_subplot(gs[1, last_col])
    cbar_host.set_axis_off()
    if mesh is not None:
        cbar_cax = cbar_host.inset_axes([0.52, 0.08, 0.07, 0.84])
        cbar = fig.colorbar(mesh, cax=cbar_cax, orientation="vertical")
        cbar.set_label(r"$F/k_{\mathrm{B}}T$", fontsize=FONT_CBAR_LABEL)
        tick_step = _contour_step_kbt(color_vmax)
        tick_top = float(color_vmax)
        ticks = np.arange(0.0, tick_top + 0.25 * tick_step, tick_step)
        cbar.set_ticks(ticks)
        cbar.ax.tick_params(labelsize=FONT_TICK, length=3.0, width=0.6)
        cbar.ax.set_yticklabels([f"{v:g}" for v in ticks])
    max_rungs = max((lp.overlay_n_rungs for lp in loaded), default=1)
    cv_x = _latex_cv_label(spec.cv_x)
    cv_y = _latex_cv_label(spec.cv_y)
    target_tex = target.replace("_", r"\_")
    title = rf"Ablation 5$\times$11 --- {target_tex}\quad ({cv_x} vs.\ {cv_y})"
    if show_overlays and max_rungs > 1:
        title = (
            rf"{title}\quad "
            rf"{{\small samples: $r_0$ blue $\rightarrow$ $r_{{{max_rungs - 1}}}$ red}}"
        )
    fig.suptitle(title, fontsize=FONT_SUPTITLE)
    out_path = out_path.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=BOARD_FIG_DPI, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "target": target,
        "output": str(out_path),
        "display_cap_kbt": display_cap,
        "color_vmax_kbt": color_vmax,
        "vmax_kbt": color_vmax,
        "composite_replica_idx_max": int(composite_replica_idx_max),
        "composite_ess_min": float(composite_ess_min),
        "view_x": list(view_x),
        "view_y": list(view_y),
        "n_holistic_cv_samples": int(sample_xy.shape[0]),
        "show_overlays": bool(show_overlays),
        "iid_min_bin_count": int(iid_min_bin_count),
        "iid_density_floor_kbt": float(iid_density_floor_kbt),
        "bandwidth_rule": str(bandwidth_rule),
        "bandwidth_floor_frac": float(bandwidth_floor_frac),
        "composite_analysis_reference": COMPOSITE_ANALYSIS_REFERENCE_METHOD,
        **_diag_json(shared_diag, shared_spec or spec),
        "panels": [
            {
                "title": lp.title,
                "ok": lp.fes is not None,
                "note": lp.note,
                **_diag_json(lp.bandwidth_diag, lp.analysis_spec or spec),
                **(
                    {
                        "composite_replica_max": int(cut.replica_idx_max),
                        "composite_ess_over_n": float(cut.ess_over_n),
                        "composite_ess_curve": [
                            {
                                "replica_max": int(k),
                                "ess_over_n": float(ess_n),
                                "n_finite_weights": int(n_fin),
                            }
                            for k, ess_n, n_fin in cut.curve
                        ],
                    }
                    if (cut := lp.composite_ess_cut) is not None
                    else {}
                ),
            }
            for lp in loaded
        ],
    }
    meta_path = out_path.with_suffix(".json")
    meta_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", action="append", dest="targets", help="Target name (repeatable)")
    parser.add_argument(
        "--all-boltz",
        action="store_true",
        help=f"Plot all Boltz targets: {', '.join(BOLTZ_TARGETS)}",
    )
    parser.add_argument(
        "--all-targets",
        action="store_true",
        help=f"Plot all {len(TARGETS)} ablation targets (Boltz + ConforNet / OF3p)",
    )
    parser.add_argument(
        "--with-dumps-only",
        action="store_true",
        help="Skip targets with no checkpoint CV dump in the selected run tree",
    )
    parser.add_argument(
        "--run-root",
        type=Path,
        default=ACTIVE_ABLATION_RUN_ROOT,
        metavar="DIR",
        help=(
            f"Ablation checkpoint tree (default {ACTIVE_ABLATION_RUN_ROOT}). "
            f"Legacy partial matrix: --run-root {OUTPUT_ROOT}"
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory for PNG outputs (default: RUN_ROOT/fes_figures)",
    )
    parser.add_argument("--device", default="cpu", help="Torch device for STATE FES")
    parser.add_argument(
        "--fes-vmax-kbt",
        type=float,
        default=DEFAULT_FES_VMAX_KBT,
        help=(
            "Mask/axis cap (kBT); shared colorbar auto-scales up to this "
            f"(default {DEFAULT_FES_VMAX_KBT:g})"
        ),
    )
    parser.add_argument(
        "--no-overlays",
        action="store_true",
        help="Disable sample / kernel scatter overlays",
    )
    parser.add_argument(
        "--composite-replica-max",
        type=int,
        default=DEFAULT_COMPOSITE_REPLICA_IDX_MAX,
        help=(
            "Upper bound on composite rung search (inclusive max replica index; "
            f"default {DEFAULT_COMPOSITE_REPLICA_IDX_MAX})"
        ),
    )
    parser.add_argument(
        "--composite-ess-min",
        type=float,
        default=DEFAULT_COMPOSITE_ESS_MIN,
        help=(
            "Composite panels: keep largest r0..k prefix with pooled SNIS "
            f"ESS/N >= this (default {DEFAULT_COMPOSITE_ESS_MIN:g})"
        ),
    )
    parser.add_argument(
        "--iid-min-bin-count",
        type=int,
        default=DEFAULT_IID_MIN_BIN_COUNT,
        help=(
            "i.i.d. panel: minimum replica-0 histogram counts per bin "
            f"(default {DEFAULT_IID_MIN_BIN_COUNT})"
        ),
    )
    parser.add_argument(
        "--iid-density-floor-kbt",
        type=float,
        default=DEFAULT_IID_DENSITY_FLOOR_KBT,
        help=(
            "i.i.d. panel: mask bins above this F/kBT after min-to-zero "
            f"(default {DEFAULT_IID_DENSITY_FLOOR_KBT:g})"
        ),
    )
    parser.add_argument(
        "--bandwidth-rule",
        choices=("opes_silverman", "campaign"),
        default=DEFAULT_BANDWIDTH_RULE,
        help=(
            "REWEIGHT/i.i.d. kernel width: OPES/Silverman from samples "
            f"(default {DEFAULT_BANDWIDTH_RULE}) or YAML dump_sigma"
        ),
    )
    parser.add_argument(
        "--bandwidth-floor-frac",
        type=float,
        default=DEFAULT_BANDWIDTH_FLOOR_FRAC,
        help=(
            "Minimum sigma as a fraction of the 0.5–99.5 CV span "
            f"(default {DEFAULT_BANDWIDTH_FLOOR_FRAC:g})"
        ),
    )
    parser.add_argument(
        "--marginal-1d",
        choices=("x", "y"),
        default=None,
        help=(
            "Also write a 1-D marginal FES board (``x`` = first dump CV, e.g. ligand-rmsd)"
        ),
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    apply_run_root(args.run_root)
    out_dir = args.out_dir if args.out_dir is not None else args.run_root / "fes_figures"

    try:
        targets = resolve_board_targets(
            explicit=args.targets,
            all_boltz=bool(args.all_boltz),
            all_targets=bool(args.all_targets),
            with_dumps_only=bool(args.with_dumps_only),
        )
    except ValueError as exc:
        parser.error(str(exc))
    if not targets:
        print("No targets to plot (empty list after --with-dumps-only filter).")
        return 0

    for target in targets:
        out_png = out_dir / f"{target}_fes_board.png"
        try:
            summary = plot_system_board(
                target,
                out_png,
                device=str(args.device),
                fes_vmax_kbt=args.fes_vmax_kbt,
                composite_replica_idx_max=int(args.composite_replica_max),
                composite_ess_min=float(args.composite_ess_min),
                show_overlays=not args.no_overlays,
                iid_min_bin_count=int(args.iid_min_bin_count),
                iid_density_floor_kbt=float(args.iid_density_floor_kbt),
                bandwidth_rule=str(args.bandwidth_rule),
                bandwidth_floor_frac=float(args.bandwidth_floor_frac),
            )
        except Exception as exc:  # noqa: BLE001 — keep batch alive for partial outputs
            print(f"{target}: FAILED ({type(exc).__name__}: {exc})")
            continue
        n_ok = sum(1 for p in summary["panels"] if p["ok"])
        print(f"{target}: wrote {out_png} ({n_ok}/{len(summary['panels'])} panels)")
        if args.marginal_1d is not None:
            yaml_path = campaign_yaml_for(target, "iid")
            spec_cv = fes_spec_from_campaign(yaml_path)
            cv_name = spec_cv.cv_x if args.marginal_1d == "x" else spec_cv.cv_y
            marg_png = out_dir / f"{target}_fes_marginal_{_cv_slug(cv_name)}.png"
            try:
                marg_summary = plot_system_marginal_board(
                    target,
                    marg_png,
                    axis=str(args.marginal_1d),
                    device=str(args.device),
                    fes_vmax_kbt=args.fes_vmax_kbt,
                    composite_replica_idx_max=int(args.composite_replica_max),
                    composite_ess_min=float(args.composite_ess_min),
                    show_overlays=not args.no_overlays,
                    bandwidth_rule=str(args.bandwidth_rule),
                    bandwidth_floor_frac=float(args.bandwidth_floor_frac),
                )
            except Exception as exc:  # noqa: BLE001
                print(f"{target}: marginal FAILED ({type(exc).__name__}: {exc})")
            else:
                n_marg = sum(1 for p in marg_summary["panels"] if p["ok"])
                print(f"{target}: wrote {marg_png} ({n_marg}/{len(marg_summary['panels'])} marginals)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
