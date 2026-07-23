#!/usr/bin/env python3
"""OneOPES Ramachandran diagnostic: state FES (kernels) + sample overlays.

Default (4 panels, state method):
  (a) OPES state FES from deposited kernels (ε-floor masked)
  (b) same FES + kernel centre scatter
  (c) same FES + sample histogram overlay
  (d) combined: FES + kernels + sample hexbin

Optional extras via flags:
  --include-reweight-panel  add sample-reweighted FES panel (2×3 layout)
  --include-coverage-panel  add raw unweighted sample scatter (2×3 layout)
  --show-funnel-walls       overlay funnel soft-wall contours (trypsin-style)

Usage:
  pixi run python scripts/plot_alanine_oneopes_fes_kernels_samples.py \\
    --checkpoint-dir outputs/oneopes/alanine_explore_v2_cuda1/checkpoints

  pixi run python scripts/plot_alanine_oneopes_fes_kernels_samples.py \\
    --checkpoint-dir outputs/oneopes/trypsin_score_tempering_prod_cuda0/checkpoints \\
    --show-funnel-walls \\
    --campaign-yaml data/campaigns/studies/oneopes_trypsin_score_tempering_aggressive.yaml \\
    --grid-x-min 0 --grid-x-max 2.5 --grid-y-min 0 --grid-y-max 1.0
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from tps_cofolding.backends.boltz.cv_pose import funnel_wall_radius_boundary
from tps_cofolding.evaluation.tps.oneopes_fes import (
    Replica0Sample,
    ReplicaCVSample,
    compute_samples_reweight_fes_2d,
    filter_replica_samples,
    has_noise_tempering_metadata,
    has_thermal_tempering_metadata,
    reweight_log_weights_for_samples,
    samples_to_arrays,
)
from tps_cofolding.physics.bias.opes_postprocess.fes_reweight import effective_sample_size_np
from tps_cofolding.physics.bias.opes_postprocess.fes_state import (
    fes_state_grid_2d,
    prob_grid_from_state_cpu,
)
from tps_cofolding.paths import repo_root

_ANGSTROM_TO_NM = 0.1

PERIOD = 2.0 * math.pi
COMPARE_VMAX_KBT = 8.0  # MD / Boltz i.i.d. reference scale for non-AMARO runs


def _funnel_wall_overlay_from_campaign(
    yaml_path: Path | None,
    *,
    alpha: float | None,
    zcc_nm: float | None,
    rcyl_nm: float | None,
    cone_offset_nm: float | None,
    wall_at: float | None,
    proj_lo: float | None,
    proj_hi: float | None,
) -> dict[str, Any]:
    """Resolve funnel soft-wall overlay params (nm) from CLI and optional campaign YAML."""
    cfg: dict[str, Any] = {
        "alpha": 0.5 if alpha is None else float(alpha),
        "zcc_nm": 1.2 if zcc_nm is None else float(zcc_nm),
        "rcyl_nm": 0.2 if rcyl_nm is None else float(rcyl_nm),
        "cone_offset_nm": 1.6 if cone_offset_nm is None else float(cone_offset_nm),
        "wall_at": 0.0 if wall_at is None else float(wall_at),
        "proj_lo": proj_lo,
        "proj_hi": proj_hi,
    }
    if yaml_path is None:
        return cfg

    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    funnel = (raw.get("study") or {}).get("funnel") or {}
    if alpha is None and funnel.get("alpha") is not None:
        cfg["alpha"] = float(funnel["alpha"])
    if zcc_nm is None and funnel.get("zcc_a") is not None:
        cfg["zcc_nm"] = float(funnel["zcc_a"]) * _ANGSTROM_TO_NM
    if rcyl_nm is None and funnel.get("rcyl_a") is not None:
        cfg["rcyl_nm"] = float(funnel["rcyl_a"]) * _ANGSTROM_TO_NM
    if cone_offset_nm is None and funnel.get("cone_offset_a") is not None:
        cfg["cone_offset_nm"] = float(funnel["cone_offset_a"]) * _ANGSTROM_TO_NM

    walls = (raw.get("bias") or {}).get("walls") or []
    proj_bounds: list[float] = []
    for wall in walls:
        if not isinstance(wall, dict):
            continue
        cv = str(wall.get("cv") or "")
        if cv == "funnel_wall" and wall.get("at") is not None and wall_at is None:
            cfg["wall_at"] = float(wall["at"])
        if cv == "funnel_proj" and wall.get("at") is not None:
            proj_bounds.append(float(wall["at"]))
    if proj_bounds:
        if proj_lo is None:
            cfg["proj_lo"] = min(proj_bounds)
        if proj_hi is None:
            cfg["proj_hi"] = max(proj_bounds)
    return cfg


def _overlay_funnel_soft_walls(
    ax,
    *,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    alpha: float,
    zcc_nm: float,
    rcyl_nm: float,
    cone_offset_nm: float,
    wall_at: float,
    proj_lo: float | None,
    proj_hi: float | None,
    with_label: bool = False,
) -> None:
    """Draw funnel soft-constraint contours on a funnel_proj × funnel_radial panel."""
    z = np.linspace(float(x_min), float(x_max), 400, dtype=np.float64)
    r = (
        funnel_wall_radius_boundary(
            torch.as_tensor(z, dtype=torch.float64),
            alpha=float(alpha),
            zcc=float(zcc_nm),
            rcyl=float(rcyl_nm),
            cone_offset=float(cone_offset_nm),
            at=float(wall_at),
        )
        .detach()
        .cpu()
        .numpy()
    )
    inside = (r >= float(y_min)) & (r <= float(y_max))
    label = "funnel wall" if with_label else None
    if np.any(inside):
        ax.plot(
            z[inside],
            r[inside],
            color="white",
            linestyle="--",
            linewidth=1.8,
            zorder=8,
            label=label,
        )
        ax.plot(
            z[inside],
            r[inside],
            color="#111111",
            linestyle="--",
            linewidth=1.0,
            zorder=9,
        )
    if float(x_min) < float(zcc_nm) < float(x_max):
        ax.axvline(
            float(zcc_nm),
            color="#333333",
            linestyle=":",
            linewidth=1.0,
            alpha=0.9,
            zorder=7,
            label="zcc" if with_label else None,
        )
    for bound, name in ((proj_lo, "proj lower"), (proj_hi, "proj upper")):
        if bound is None:
            continue
        if float(x_min) <= float(bound) <= float(x_max):
            ax.axvline(
                float(bound),
                color="#222222",
                linestyle="-.",
                linewidth=1.1,
                alpha=0.85,
                zorder=7,
                label=name if with_label else None,
            )


def _load_checkpoint(checkpoint_dir: Path) -> tuple[dict[str, Any], str]:
    latest = checkpoint_dir / "LATEST"
    if not latest.is_file():
        raise FileNotFoundError(f"Missing {latest}")
    gen = latest.read_text(encoding="utf-8").strip()
    state_path = checkpoint_dir / gen / "rank_000" / "state.pt"
    st = torch.load(state_path, map_location="cpu", weights_only=False)
    return st, gen


def _shared_explore_state_dict(st: dict[str, Any]) -> dict[str, Any]:
    bg = st.get("bias_graph") or {}
    nodes = bg.get("nodes") or {}
    slots = bg.get("replica_slots") or []
    if not nodes:
        raise ValueError("checkpoint has no bias_graph.nodes")

    def _resolve_from(node_id: str | None) -> dict[str, Any] | None:
        seen: set[str] = set()
        current = node_id
        while current and current not in seen:
            seen.add(current)
            node = nodes.get(current) or {}
            state = node.get("state")
            if isinstance(state, dict) and ("kernels" in state or "ndim" in state):
                if state.get("kernels") is not None:
                    return dict(state)
            current = node.get("inner_id")
        return None

    if slots and slots[0].get("explore"):
        resolved = _resolve_from(str(slots[0]["explore"]))
        if resolved is not None:
            return resolved

    for node in nodes.values():
        state = node.get("state")
        if isinstance(state, dict) and state.get("kernels"):
            return dict(state)
    raise ValueError("no shared TorchOPESBias state found in bias_graph")


def _select_sample_rows(
    st: dict[str, Any],
    *,
    scope: str,
) -> tuple[list[ReplicaCVSample], str]:
    all_rows = filter_replica_samples(st.get("all_replica_samples") or [])
    replica0_rows = filter_replica_samples(st.get("replica0_samples") or [], replica_idx=0)

    if scope == "all" and all_rows:
        rows = all_rows
        label = f"all replicas (n={len({r.replica_idx for r in rows})})"
    elif scope == "both" and all_rows:
        rows = all_rows
        label = f"all replicas pooled (n={len({r.replica_idx for r in rows})})"
    else:
        rows = replica0_rows
        label = "replica 0 only"
    return rows, label


def _apply_burnin(
    rows: list[ReplicaCVSample],
    *,
    burnin_fraction: float,
) -> tuple[list[ReplicaCVSample], int]:
    n_total = len(rows)
    start = min(n_total, max(0, int(math.ceil(float(burnin_fraction) * n_total))))
    return rows[start:], n_total


def _load_cv_samples(
    st: dict[str, Any],
    *,
    scope: str,
    burnin_fraction: float,
    kbt0: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, int, int, str, str]:
    """Return phi, psi, weights, n_used, n_total, label, reweight_mode."""
    rows, label = _select_sample_rows(st, scope=scope)
    rows, n_total = _apply_burnin(rows, burnin_fraction=burnin_fraction)
    _, cv, _ = samples_to_arrays(rows)
    if cv.shape[0] == 0 or cv.shape[1] < 2:
        return np.empty(0), np.empty(0), None, 0, n_total, label, "none"
    thermal = has_thermal_tempering_metadata(rows)
    noise = has_noise_tempering_metadata(rows)
    reweight_mode = (
        "thermal"
        if thermal
        else "noise_tempering_edm"
        if noise
        else "cv_tempering"
    )
    weights: np.ndarray | None = None
    if thermal or noise:
        log_w = reweight_log_weights_for_samples(rows, kbt0=float(kbt0))
        weights = np.exp(np.clip(log_w, -700.0, 700.0))
        label = (
            f"{label}, thermal-reweighted"
            if thermal
            else f"{label}, noise-reweighted"
        )
    return cv[:, 0], cv[:, 1], weights, int(cv.shape[0]), n_total, label, reweight_mode


def _replica0_phi_psi(
    st: dict[str, Any],
    *,
    burnin_fraction: float,
    kbt0: float,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    phi, psi, _, n_used, n_total, _, _ = _load_cv_samples(
        st,
        scope="replica0",
        burnin_fraction=burnin_fraction,
        kbt0=kbt0,
    )
    return phi, psi, n_used, n_total


def _sample_hist2d(
    phi: np.ndarray,
    psi: np.ndarray,
    *,
    n_bins: int,
    weights: np.ndarray | None = None,
    x_min: float = -np.pi,
    x_max: float = np.pi,
    y_min: float = -np.pi,
    y_max: float = np.pi,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_edges = np.linspace(x_min, x_max, n_bins + 1)
    y_edges = np.linspace(y_min, y_max, n_bins + 1)
    x_centres = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centres = 0.5 * (y_edges[:-1] + y_edges[1:])
    if phi.size == 0:
        return x_centres, y_centres, np.full((n_bins, n_bins), np.nan)
    hist, _, _ = np.histogram2d(phi, psi, bins=[x_edges, y_edges], weights=weights)
    return x_centres, y_centres, hist.T.astype(np.float64)


def _kernel_arrays(bias_state: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    kernels = bias_state.get("kernels") or []
    if not kernels:
        return np.empty((0, 2)), np.empty(0)
    centers = np.asarray([k["center"] for k in kernels], dtype=np.float64)
    heights = np.asarray([k["height"] for k in kernels], dtype=np.float64)
    if centers.ndim == 1:
        centers = centers.reshape(-1, 1)
    return centers[:, :2], heights


def _state_fes(
    bias_state: dict[str, Any],
    *,
    n_bins: int,
    eps_rel: float,
    x_min: float = -np.pi,
    x_max: float = np.pi,
    y_min: float = -np.pi,
    y_max: float = np.pi,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    kernels = bias_state.get("kernels") or []
    if not kernels:
        raise ValueError("shared OPES explore bias has zero kernels deposited")
    axis_x = np.linspace(x_min, x_max, n_bins)
    axis_y = np.linspace(y_min, y_max, n_bins)
    raw_period = bias_state.get("cv_period")
    period = (
        np.asarray(raw_period, dtype=np.float64)
        if raw_period is not None
        else None
    )
    fes = fes_state_grid_2d(
        bias_state,
        axis_x,
        axis_y,
        device="cpu",
        mintozero=True,
        cv_period=period,
    )
    grid = np.stack(np.meshgrid(axis_x, axis_y, indexing="xy"), axis=-1).reshape(-1, 2)
    prob = prob_grid_from_state_cpu(bias_state, grid, period=period).reshape(n_bins, n_bins)
    eps = float(bias_state["epsilon"])
    supported = prob > eps * (1.0 + float(eps_rel))
    out = np.asarray(fes, dtype=np.float64).copy()
    out[~supported] = np.nan
    f_sup = float(np.nanmax(out)) if np.isfinite(out).any() else float("nan")
    meta = {
        "n_kernels": len(kernels),
        "epsilon": eps,
        "frac_supported": float(supported.mean()),
        "f_max_supported": f_sup,
        "biasfactor": bias_state.get("biasfactor"),
        "barrier": bias_state.get("barrier"),
    }
    return axis_x, axis_y, out, meta


def _base_cmap():
    try:
        cmap = plt.colormaps["viridis"].copy()
    except AttributeError:
        import matplotlib.cm as cm

        cmap = cm.get_cmap("viridis").copy()
    cmap.set_bad(color="#d9d9d9")
    return cmap


def _plot_fes_panel(
    ax,
    *,
    x: np.ndarray,
    y: np.ndarray,
    fes: np.ndarray,
    title: str,
    vmax: float,
    cmap,
    xlabel: str = r"$\phi$ (rad)",
    ylabel: str = r"$\psi$ (rad)",
):
    xx, yy = np.meshgrid(x, y, indexing="xy")
    im = ax.pcolormesh(xx, yy, fes, shading="auto", cmap=cmap, vmin=0.0, vmax=vmax)
    ax.set_xlim(float(x.min()), float(x.max()))
    ax.set_ylim(float(y.min()), float(y.max()))
    ax.set_aspect("equal")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=9)
    return im


def main(argv: list[str] | None = None) -> int:
    root = repo_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=root / "outputs/oneopes/alanine_explore_v2_cuda1/checkpoints",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--n-bins", type=int, default=100)
    parser.add_argument("--sample-bins", type=int, default=48)
    parser.add_argument("--burnin-fraction", type=float, default=0.1)
    parser.add_argument(
        "--samples",
        choices=("auto", "replica0", "all"),
        default="auto",
        help="Sample overlay scope: auto prefers all replicas when logged",
    )
    parser.add_argument("--eps-rel", type=float, default=1e-3)
    parser.add_argument(
        "--state-vmax",
        type=float,
        default=None,
        help="FES color scale max (kBT); default auto from supported cells",
    )
    parser.add_argument(
        "--reweight-vmax",
        type=float,
        default=None,
        help="Color scale max for sample-reweight panel (kBT); default auto",
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=0.2,
        help="Gaussian bandwidth for optional sample-reweight panel (kBT units)",
    )
    parser.add_argument(
        "--include-reweight-panel",
        action="store_true",
        help="Add a dedicated sample-reweighted FES panel (off by default; prefer state)",
    )
    parser.add_argument(
        "--include-coverage-panel",
        action="store_true",
        help="Add raw unweighted sample scatter panel (off by default)",
    )
    parser.add_argument("--grid-x-min", type=float, default=-np.pi)
    parser.add_argument("--grid-x-max", type=float, default=np.pi)
    parser.add_argument("--grid-y-min", type=float, default=-np.pi)
    parser.add_argument("--grid-y-max", type=float, default=np.pi)
    parser.add_argument("--cv-x-label", default=r"$\phi$ (rad)")
    parser.add_argument("--cv-y-label", default=r"$\psi$ (rad)")
    parser.add_argument(
        "--show-funnel-walls",
        action="store_true",
        help="Overlay funnel soft-wall contours (cone/cylinder + optional proj walls)",
    )
    parser.add_argument(
        "--campaign-yaml",
        type=Path,
        default=None,
        help="Campaign YAML used to fill funnel wall params (study.funnel / bias.walls)",
    )
    parser.add_argument("--funnel-alpha", type=float, default=None)
    parser.add_argument("--funnel-zcc-nm", type=float, default=None)
    parser.add_argument("--funnel-rcyl-nm", type=float, default=None)
    parser.add_argument("--funnel-cone-offset-nm", type=float, default=None)
    parser.add_argument("--funnel-wall-at", type=float, default=None)
    parser.add_argument("--funnel-proj-lo", type=float, default=None)
    parser.add_argument("--funnel-proj-hi", type=float, default=None)
    parser.add_argument(
        "--checkpoint-step",
        default=None,
        help="Optional checkpoint generation name (default: read LATEST)",
    )
    args = parser.parse_args(argv)

    if args.output is None:
        args.output = (
            args.checkpoint_dir.parent
            / "ramachandran_oneopes_fes_kernels_samples_4panel.png"
        )

    if args.checkpoint_step:
        gen = str(args.checkpoint_step).strip()
        state_path = args.checkpoint_dir / gen / "rank_000" / "state.pt"
        st = torch.load(state_path, map_location="cpu", weights_only=False)
    else:
        st, gen = _load_checkpoint(args.checkpoint_dir)
    bias_state = _shared_explore_state_dict(st)
    kbt0 = float(bias_state.get("kbt") or 2.4943398)
    completed_round = int(st.get("completed_round", 0))
    sample_scope = args.samples
    if sample_scope == "auto":
        sample_scope = "all" if st.get("all_replica_samples") else "replica0"
    x, y, fes, meta = _state_fes(
        bias_state,
        n_bins=args.n_bins,
        eps_rel=args.eps_rel,
        x_min=args.grid_x_min,
        x_max=args.grid_x_max,
        y_min=args.grid_y_min,
        y_max=args.grid_y_max,
    )
    centers, heights = _kernel_arrays(bias_state)
    sample_rows, sample_scope_label = _select_sample_rows(st, scope=sample_scope)
    sample_rows_burned, n_total = _apply_burnin(
        sample_rows,
        burnin_fraction=args.burnin_fraction,
    )
    is_thermal = bool(sample_rows_burned) and has_thermal_tempering_metadata(
        sample_rows_burned,
    )
    phi, psi, sample_weights, n_used, _, sample_label, reweight_mode = _load_cv_samples(
        st,
        scope=sample_scope,
        burnin_fraction=args.burnin_fraction,
        kbt0=kbt0,
    )
    sample_ess = (
        float(effective_sample_size_np(sample_weights))
        if sample_weights is not None and sample_weights.size
        else None
    )
    reweight_meta: dict[str, Any] = {}
    fes_rw = None
    vmax_rw = float("nan")
    if args.include_reweight_panel and sample_rows_burned:
        try:
            _, _, fes_rw, reweight_meta = compute_samples_reweight_fes_2d(
                sample_rows_burned,
                kbt0=kbt0,
                n_bins=args.n_bins,
                sigma=args.sigma,
                burnin_fraction=0.0,
                mintozero=True,
            )
            f_rw_max = float(np.nanmax(fes_rw)) if np.isfinite(fes_rw).any() else float("nan")
            if args.reweight_vmax is not None:
                vmax_rw = float(args.reweight_vmax)
            elif not is_thermal:
                vmax_rw = COMPARE_VMAX_KBT
            elif np.isfinite(f_rw_max) and f_rw_max > 0:
                vmax_rw = max(1.0, float(math.ceil(f_rw_max * 20.0) / 20.0))
            else:
                vmax_rw = COMPARE_VMAX_KBT
        except ValueError as exc:
            reweight_meta = {"error": str(exc)}
    sx, sy, sample_hist = _sample_hist2d(
        phi,
        psi,
        n_bins=args.sample_bins,
        weights=sample_weights,
        x_min=args.grid_x_min,
        x_max=args.grid_x_max,
        y_min=args.grid_y_min,
        y_max=args.grid_y_max,
    )

    f_sup = meta["f_max_supported"]
    if args.state_vmax is not None:
        vmax = float(args.state_vmax)
    elif not is_thermal:
        vmax = COMPARE_VMAX_KBT
    elif np.isfinite(f_sup) and f_sup > 0:
        vmax = max(1.0, float(math.ceil(f_sup * 20.0) / 20.0))
    else:
        vmax = COMPARE_VMAX_KBT

    cmap = _base_cmap()
    use_extended = args.include_reweight_panel or args.include_coverage_panel
    if use_extended:
        fig, axes = plt.subplots(2, 3, figsize=(16.5, 10.0), constrained_layout=True)
        ax_a, ax_b, ax_rw_slot = axes[0, 0], axes[0, 1], axes[0, 2]
        ax_hist, ax_hex, ax_cov_slot = axes[1, 0], axes[1, 1], axes[1, 2]
    else:
        fig, axes = plt.subplots(2, 2, figsize=(11.5, 10.0), constrained_layout=True)
        ax_a, ax_b = axes[0, 0], axes[0, 1]
        ax_hist, ax_hex = axes[1, 0], axes[1, 1]
        ax_rw_slot = ax_cov_slot = None

    title_a = (
        f"(a) OPES state FES (kernels)\n"
        f"round={completed_round}  n_kernels={meta['n_kernels']}  "
        f"γ={meta['biasfactor']}  supported={100*meta['frac_supported']:.1f}%"
    )
    title_b = f"(b) FES + kernel centres\nn_kernels={centers.shape[0]}"
    title_hist = (
        f"(c) FES + sample histogram ({sample_label})\n"
        f"n={n_used} (burn-in {args.burnin_fraction:.0%} of {n_total})"
        + (f"  ESS={sample_ess:.1f}" if sample_ess is not None else "")
    )
    title_hex = f"(d) FES + kernels + sample hexbin ({sample_label})"

    panel_kw = {
        "xlabel": args.cv_x_label,
        "ylabel": args.cv_y_label,
    }
    im_fes = _plot_fes_panel(
        ax_a,
        x=x,
        y=y,
        fes=fes,
        title=title_a,
        vmax=vmax,
        cmap=cmap,
        **panel_kw,
    )
    for ax, title in ((ax_b, title_b), (ax_hist, title_hist), (ax_hex, title_hex)):
        _plot_fes_panel(
            ax,
            x=x,
            y=y,
            fes=fes,
            title=title,
            vmax=vmax,
            cmap=cmap,
            **panel_kw,
        )

    funnel_overlay = None
    if args.show_funnel_walls:
        funnel_overlay = _funnel_wall_overlay_from_campaign(
            args.campaign_yaml,
            alpha=args.funnel_alpha,
            zcc_nm=args.funnel_zcc_nm,
            rcyl_nm=args.funnel_rcyl_nm,
            cone_offset_nm=args.funnel_cone_offset_nm,
            wall_at=args.funnel_wall_at,
            proj_lo=args.funnel_proj_lo,
            proj_hi=args.funnel_proj_hi,
        )
        wall_axes = [ax_a, ax_b, ax_hist, ax_hex]
        for i, ax in enumerate(wall_axes):
            _overlay_funnel_soft_walls(
                ax,
                x_min=args.grid_x_min,
                x_max=args.grid_x_max,
                y_min=args.grid_y_min,
                y_max=args.grid_y_max,
                with_label=(i == 0),
                **funnel_overlay,
            )
        ax_a.legend(fontsize=7, loc="upper right", framealpha=0.85)

    if args.include_reweight_panel and ax_rw_slot is not None:
        rw_mode = reweight_meta.get("reweight_mode", reweight_mode)
        ess_rw = reweight_meta.get("ess", sample_ess)
        title_rw = (
            f"(e) Sample-reweighted FES ({sample_scope_label})\n"
            f"n={n_used}  mode={rw_mode}"
            + (f"  ESS={ess_rw:.1f}" if ess_rw is not None else "")
            + (f"  vmax={vmax_rw:.2g}" if np.isfinite(vmax_rw) else "")
        )
        if fes_rw is not None and np.isfinite(vmax_rw):
            im_rw = _plot_fes_panel(
                ax_rw_slot,
                x=x,
                y=y,
                fes=fes_rw,
                title=title_rw,
                vmax=vmax_rw,
                cmap=cmap,
                **panel_kw,
            )
            fig.colorbar(
                im_rw,
                ax=ax_rw_slot,
                fraction=0.046,
                pad=0.02,
                label=r"$F / k_{\mathrm{B}}T$ (reweight)",
            )
        else:
            ax_rw_slot.set_title(title_rw, fontsize=9)
            ax_rw_slot.text(
                0.5,
                0.5,
                reweight_meta.get("error", "no samples for reweighting"),
                transform=ax_rw_slot.transAxes,
                ha="center",
                va="center",
                fontsize=9,
            )
            ax_rw_slot.set_xlim(args.grid_x_min, args.grid_x_max)
            ax_rw_slot.set_ylim(args.grid_y_min, args.grid_y_max)
            ax_rw_slot.set_aspect("equal")
    elif ax_rw_slot is not None:
        ax_rw_slot.axis("off")

    # (b) kernel centres
    ax_k = ax_b
    if centers.size:
        sizes = 8.0 + 40.0 * np.sqrt(np.clip(heights / max(heights.max(), 1e-12), 0, None))
        ax_k.scatter(
            centers[:, 0],
            centers[:, 1],
            s=sizes,
            c="none",
            edgecolors="#ff7f0e",
            linewidths=0.6,
            alpha=0.75,
            zorder=5,
        )

    # (c) sample histogram overlay
    ax_s = ax_hist
    if phi.size:
        xx_s, yy_s = np.meshgrid(sx, sy, indexing="xy")
        sample_masked = np.ma.masked_where(sample_hist <= 0, sample_hist)
        ax_s.pcolormesh(
            xx_s,
            yy_s,
            sample_masked,
            shading="auto",
            cmap="magma",
            alpha=0.55,
            vmin=0,
            zorder=4,
        )
        cbar_s = fig.colorbar(
            plt.cm.ScalarMappable(cmap="magma"),
            ax=ax_s,
            fraction=0.035,
            pad=0.02,
        )
        cbar_s.set_label(
            "weighted counts" if reweight_mode == "thermal" else "sample counts",
            fontsize=8,
        )

    # (d) combined hexbin / replica scatter
    ax_c = ax_hex
    if centers.size:
        ax_c.scatter(
            centers[:, 0],
            centers[:, 1],
            s=10,
            c="none",
            edgecolors="#ff7f0e",
            linewidths=0.5,
            alpha=0.6,
            zorder=5,
            label=f"kernels ({centers.shape[0]})",
        )
    if phi.size and sample_scope == "all":
        all_rows = filter_replica_samples(st.get("all_replica_samples") or [])
        rep_ids = sorted({row.replica_idx for row in all_rows})
        cmap_rep = plt.colormaps.get_cmap("tab10")
        for rep_id in rep_ids:
            rep_rows = filter_replica_samples(all_rows, replica_idx=rep_id)
            _, rep_cv, _ = samples_to_arrays(rep_rows)
            n_rep = int(rep_cv.shape[0])
            if n_rep == 0 or rep_cv.shape[1] < 2:
                continue
            start = min(n_rep, max(0, int(math.ceil(float(args.burnin_fraction) * n_rep))))
            rep_cv = rep_cv[start:]
            ax_c.scatter(
                rep_cv[:, 0],
                rep_cv[:, 1],
                s=8,
                c=[cmap_rep(rep_id % 10)],
                edgecolors="none",
                alpha=0.45,
                zorder=6,
                label=f"rep {rep_id}",
            )
    elif phi.size:
        ax_c.scatter(
            phi,
            psi,
            s=6,
            c="white",
            edgecolors="k",
            linewidths=0.2,
            alpha=0.35,
            zorder=6,
            label=f"samples ({n_used})",
        )
    if phi.size:
        hexbin_kwargs: dict[str, Any] = {
            "gridsize": max(12, min(28, int(math.sqrt(max(n_used, 1))) + 6)),
            "cmap": "PuRd",
            "mincnt": 1,
            "alpha": 0.65,
            "linewidths": 0.0,
            "zorder": 4,
            "extent": (args.grid_x_min, args.grid_x_max, args.grid_y_min, args.grid_y_max),
        }
        if sample_weights is not None:
            hexbin_kwargs["C"] = sample_weights
            hexbin_kwargs["reduce_C_function"] = np.sum
        hb = ax_c.hexbin(phi, psi, **hexbin_kwargs)
        fig.colorbar(
            hb,
            ax=ax_c,
            fraction=0.035,
            pad=0.02,
            label="weighted hex" if reweight_mode == "thermal" else "hex counts",
        )
        ax_c.legend(fontsize=7, loc="upper right", markerscale=0.8)

    # optional coverage panel
    if args.include_coverage_panel and ax_cov_slot is not None:
        ax_cov = ax_cov_slot
        ax_cov.set_xlim(args.grid_x_min, args.grid_x_max)
        ax_cov.set_ylim(args.grid_y_min, args.grid_y_max)
        ax_cov.set_aspect("equal")
        ax_cov.set_xlabel(args.cv_x_label)
        ax_cov.set_ylabel(args.cv_y_label)
        if phi.size and sample_scope == "all":
            rep_ids = sorted({row.replica_idx for row in sample_rows_burned})
            cmap_rep = plt.colormaps.get_cmap("tab10")
            for rep_id in rep_ids:
                rep_rows = [row for row in sample_rows_burned if row.replica_idx == rep_id]
                rep_cv = np.asarray([row.cv for row in rep_rows], dtype=np.float64)
                if rep_cv.shape[0] == 0 or rep_cv.shape[1] < 2:
                    continue
                ax_cov.scatter(
                    rep_cv[:, 0],
                    rep_cv[:, 1],
                    s=10,
                    c=[cmap_rep(rep_id % 10)],
                    edgecolors="none",
                    alpha=0.65,
                    label=f"rep {rep_id}",
                )
            ax_cov.legend(fontsize=7, loc="upper right", markerscale=0.8)
        elif phi.size:
            ax_cov.scatter(phi, psi, s=10, c="#1f77b4", edgecolors="none", alpha=0.65)
        cov_title = (
            f"(f) Raw sample coverage (unweighted)\n"
            f"n={n_used}  replicas={len({r.replica_idx for r in sample_rows_burned})}"
        )
        ax_cov.set_title(cov_title, fontsize=9)
        ax_cov.grid(True, alpha=0.2, linewidth=0.4)
    elif ax_cov_slot is not None:
        ax_cov_slot.axis("off")

    if funnel_overlay is not None:
        if args.include_reweight_panel and ax_rw_slot is not None and fes_rw is not None:
            _overlay_funnel_soft_walls(
                ax_rw_slot,
                x_min=args.grid_x_min,
                x_max=args.grid_x_max,
                y_min=args.grid_y_min,
                y_max=args.grid_y_max,
                **funnel_overlay,
            )
        if args.include_coverage_panel and ax_cov_slot is not None:
            _overlay_funnel_soft_walls(
                ax_cov_slot,
                x_min=args.grid_x_min,
                x_max=args.grid_x_max,
                y_min=args.grid_y_min,
                y_max=args.grid_y_max,
                **funnel_overlay,
            )

    state_axes = [ax_a, ax_b, ax_hist, ax_hex]
    cbar = fig.colorbar(im_fes, ax=state_axes, shrink=0.92, pad=0.02)
    cbar.set_label(r"$F / k_{\mathrm{B}}T$ (OPES state)")

    fig.suptitle(
        f"OneOPES explore diagnostic — {args.checkpoint_dir.parent.name}\n"
        f"checkpoint={gen}  barrier={meta.get('barrier')}  ε={meta['epsilon']:.2e}",
        fontsize=11,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)

    summary = {
        "checkpoint_gen": gen,
        "completed_round": completed_round,
        "n_kernels": int(meta["n_kernels"]),
        "n_replica0_used": n_used,
        "n_replica0_total": n_total,
        "sample_scope": sample_scope,
        "sample_label": sample_label,
        "estimator": "state",
        "include_reweight_panel": bool(args.include_reweight_panel),
        "sample_ess": sample_ess,
        "kbt0": kbt0,
        "frac_supported": meta["frac_supported"],
        "f_max_supported_kbt": meta["f_max_supported"],
        "vmax_plot": vmax,
        "vmax_reweight": vmax_rw if np.isfinite(vmax_rw) else None,
        "reweight_fes_meta": reweight_meta,
        "funnel_wall_overlay": funnel_overlay,
        "output": str(args.output),
    }
    summary_path = args.output.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    ess_msg = f" ess={sample_ess:.1f}" if sample_ess is not None else ""
    rw_msg = (
        f" rw_vmax={vmax_rw:.2g}"
        if fes_rw is not None and np.isfinite(vmax_rw)
        else ""
    )
    print(
        f"round={completed_round} gen={gen} "
        f"n_kernels={meta['n_kernels']} n_samples={n_used}/{n_total} "
        f"estimator=state{ess_msg}{rw_msg} "
        f"frac_supported={meta['frac_supported']:.3f} state_vmax={vmax:.2g}",
    )
    print(f"Wrote {args.output}")
    print(f"Wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
