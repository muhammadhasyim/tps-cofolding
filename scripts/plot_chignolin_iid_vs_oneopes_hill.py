#!/usr/bin/env python3
"""Chignolin Hill-plane FES: Boltz i.i.d. vs OneOPES (three figure variants).

Variants
--------
1. ``v1_iid_zoom`` — IID-only panel, tightly zoomed (``zoom_vmax``, default 4 kBT).
2. ``v2_shared_zoom`` — IID | OneOPES on the *same* tight axes and same kBT
   color scale (local comparison in the IID basin).
3. ``v3_zoom_out`` — IID | OneOPES on the full Hill axes with the wide
   color scale (``vmax``, default 20 kBT) to show explore-mode coverage.

Usage:
  pixi run python scripts/plot_chignolin_iid_vs_oneopes_hill.py \\
      --iid-dir outputs/boltz_iid/chignolin_hill_cuda0 \\
      --opes-fes outputs/oneopes/chignolin_score_tempering_dumpwide_cuda1_v3/model_cv_fes/model_fes_2d_hill_plane.json \\
      -o outputs/boltz_iid/chignolin_hill_cuda0/iid_vs_oneopes_hill
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from tps_cofolding.evaluation.tps.model_cv_fes import (
    compute_model_fes_2d,
    stored_cv_names_from_campaign,
)
from tps_cofolding.evaluation.tps.oneopes_fes import (
    filter_replica_samples,
    samples_to_arrays,
)
from tps_cofolding.evaluation.tps.studies.oneopes import load_campaign_yaml


def inlier_mask_sigma(
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_sigma: float = 2.5,
) -> np.ndarray:
    """Boolean mask keeping the dense core (independent axis-wise sigma cut)."""
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.size == 0 or y.size == 0:
        raise ValueError("empty samples")
    sx = float(np.std(x))
    sy = float(np.std(y))
    # Degenerate clouds: keep everything.
    if sx <= 0.0 and sy <= 0.0:
        return np.ones(x.shape, dtype=bool)
    mx = float(np.mean(x))
    my = float(np.mean(y))
    nx = float(n_sigma) * sx if sx > 0.0 else np.inf
    ny = float(n_sigma) * sy if sy > 0.0 else np.inf
    return (np.abs(x - mx) <= nx) & (np.abs(y - my) <= ny)


def tight_limits_from_samples(
    x: np.ndarray,
    y: np.ndarray,
    *,
    pad_frac: float = 0.35,
    min_pad: float = 0.05,
    percentile_lo: float = 0.5,
    percentile_hi: float = 99.5,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Axis limits padded around the dense sample cloud (independent x/y).

    Uses percentiles so a few outliers do not inflate the zoom box.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.size == 0 or y.size == 0:
        raise ValueError("empty samples")
    xmin, xmax = np.percentile(x, [percentile_lo, percentile_hi])
    ymin, ymax = np.percentile(y, [percentile_lo, percentile_hi])
    xmin, xmax = float(xmin), float(xmax)
    ymin, ymax = float(ymin), float(ymax)
    dx = max((xmax - xmin) * float(pad_frac), float(min_pad))
    dy = max((ymax - ymin) * float(pad_frac), float(min_pad))
    return (xmin - dx, xmax + dx), (ymin - dy, ymax + dy)


def fes_from_hist2d(
    x: np.ndarray,
    y: np.ndarray,
    *,
    grid_min: tuple[float, float],
    grid_max: tuple[float, float],
    n_bins: tuple[int, int],
    min_count: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unbiased histogram FES in units of F/kBT (shifted so min = 0).

    Bins with count ``< min_count`` are masked as NaN (shown as bad-color).
    """
    h, xedges, yedges = np.histogram2d(
        np.asarray(x, dtype=np.float64).ravel(),
        np.asarray(y, dtype=np.float64).ravel(),
        bins=n_bins,
        range=[[grid_min[0], grid_max[0]], [grid_min[1], grid_max[1]]],
    )
    counts = h.T.astype(np.float64)
    supported = counts >= float(min_count)
    prob = np.where(supported, counts, 0.0)
    prob = prob / max(float(prob.sum()), 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        fes = -np.log(np.maximum(prob, 0.0))
    finite = np.isfinite(fes) & supported
    if finite.any():
        fes = fes - np.min(fes[finite])
        fes = np.where(finite, fes, np.nan)
    else:
        fes = np.full_like(counts, np.nan)
    xc = 0.5 * (xedges[:-1] + xedges[1:])
    yc = 0.5 * (yedges[:-1] + yedges[1:])
    return xc, yc, fes


def load_opes_hill_fes_json(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    gx = np.asarray(raw["grid_x"], dtype=np.float64)
    gy = np.asarray(raw["grid_y"], dtype=np.float64)
    fes = np.asarray(raw["fes_kbt"], dtype=np.float64)
    if fes.shape != (gy.size, gx.size):
        raise ValueError(f"fes shape {fes.shape} != ({gy.size}, {gx.size})")
    return {
        "cv_x": str(raw.get("cv_x", "d_asp3n_gly7o")),
        "cv_y": str(raw.get("cv_y", "d_asp3n_thr8o")),
        "grid_x": gx,
        "grid_y": gy,
        "fes_kbt": fes,
        "source": str(path),
    }


def load_oneopes_replica_samples(checkpoint_dir: Path) -> tuple[list[Any], float, str]:
    """Load pooled replica samples + kBT from a OneOPES checkpoint tree."""
    latest = checkpoint_dir / "LATEST"
    if not latest.is_file():
        raise FileNotFoundError(f"Missing {latest}")
    gen = latest.read_text(encoding="utf-8").strip()
    state_path = checkpoint_dir / gen / "rank_000" / "state.pt"
    st = torch.load(state_path, map_location="cpu", weights_only=False)
    rows = filter_replica_samples(st.get("all_replica_samples") or [])
    if not rows:
        rows = filter_replica_samples(st.get("replica0_samples") or [], replica_idx=0)
    if not rows:
        raise ValueError(f"No replica samples in {state_path}")
    kbt = 2.4943398
    bg = st.get("bias_graph") or {}
    nodes = bg.get("nodes") or {}
    for node in nodes.values():
        if isinstance(node, dict) and isinstance(node.get("state"), dict):
            if node["state"].get("kbt") is not None:
                kbt = float(node["state"]["kbt"])
                break
    return rows, float(kbt), gen


def compute_opes_fes_on_zoom(
    *,
    checkpoint_dir: Path,
    campaign_yaml: Path,
    zoom_x: tuple[float, float],
    zoom_y: tuple[float, float],
    n_bins: tuple[int, int],
    cv_names: tuple[str, str],
    burnin_fraction: float = 0.1,
) -> dict[str, Any]:
    """Model-reweight FES on the IID zoom window (fine local grid)."""
    rows, kbt, gen = load_oneopes_replica_samples(checkpoint_dir)
    campaign = load_campaign_yaml(campaign_yaml)
    stored = list(stored_cv_names_from_campaign(campaign))
    # Local bandwidth: a few zoom-bin widths.
    dx = (zoom_x[1] - zoom_x[0]) / max(n_bins[0], 1)
    dy = (zoom_y[1] - zoom_y[0]) / max(n_bins[1], 1)
    sigma = (max(2.5 * dx, 1e-3), max(2.5 * dy, 1e-3))
    out = compute_model_fes_2d(
        rows,
        cv_x=cv_names[0],
        cv_y=cv_names[1],
        stored_cv_names=stored,
        kbt=kbt,
        grid_min=(zoom_x[0], zoom_y[0]),
        grid_max=(zoom_x[1], zoom_y[1]),
        n_bins=n_bins,
        sigma=sigma,
        burnin_fraction=burnin_fraction,
        tempering_mode="score_tempering",
    )
    out["source"] = f"{checkpoint_dir}:{gen}"
    out["sigma"] = list(sigma)
    return out


def _imshow_fes(
    ax: Any,
    *,
    fes: np.ndarray,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    vmax: float,
    cmap: Any,
    data_xlim: tuple[float, float] | None = None,
    data_ylim: tuple[float, float] | None = None,
) -> Any:
    """Show ``fes`` with optional data extent different from the view window."""
    dx = data_xlim if data_xlim is not None else xlim
    dy = data_ylim if data_ylim is not None else ylim
    extent = [dx[0], dx[1], dy[0], dy[1]]
    im = ax.imshow(
        fes,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap=cmap,
        vmin=0.0,
        vmax=float(vmax),
        interpolation="nearest",
    )
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    return im


def _style_panel(
    ax: Any,
    *,
    xlabel: str,
    ylabel: str,
    title: str,
) -> None:
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)


def write_comparison_figures(
    *,
    iid_xy: np.ndarray,
    opes: dict[str, Any],
    out_dir: Path,
    cv_names: tuple[str, str],
    iid_n_bins: tuple[int, int] = (60, 60),
    vmax: float = 20.0,
    zoom_vmax: float | None = 4.0,
    dpi: int = 160,
    pad_frac: float = 0.25,
    min_pad: float = 0.02,
    scatter_on_zoom: bool = False,
    scatter_alpha: float = 0.25,
    scatter_size: float = 4.0,
    # Axis box only: drop extreme outliers when choosing zoom limits.
    # Histogram + scatter still use every sample that lands in that box.
    zoom_axis_n_sigma: float = 6.0,
    opes_checkpoint_dir: Path | None = None,
    campaign_yaml: Path | None = None,
) -> dict[str, Path]:
    """Write the three variants; return mapping name -> png path."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    x_all = np.asarray(iid_xy[:, 0], dtype=np.float64)
    y_all = np.asarray(iid_xy[:, 1], dtype=np.float64)
    # Only the far tail (e.g. the single y≈4.5 point) is ignored for axis choice.
    axis_keep = inlier_mask_sigma(x_all, y_all, n_sigma=zoom_axis_n_sigma)
    zoom_x, zoom_y = tight_limits_from_samples(
        x_all[axis_keep],
        y_all[axis_keep],
        pad_frac=pad_frac,
        min_pad=min_pad,
    )
    in_zoom = (
        (x_all >= zoom_x[0])
        & (x_all <= zoom_x[1])
        & (y_all >= zoom_y[0])
        & (y_all <= zoom_y[1])
    )
    x_zoom = x_all[in_zoom]
    y_zoom = y_all[in_zoom]

    gx = np.asarray(opes["grid_x"], dtype=np.float64)
    gy = np.asarray(opes["grid_y"], dtype=np.float64)
    fes_op = np.asarray(opes["fes_kbt"], dtype=np.float64)
    opes_xlim = (float(gx[0]), float(gx[-1]))
    opes_ylim = (float(gy[0]), float(gy[-1]))

    _, _, fes_iid_zoom = fes_from_hist2d(
        x_zoom,
        y_zoom,
        grid_min=(zoom_x[0], zoom_y[0]),
        grid_max=(zoom_x[1], zoom_y[1]),
        n_bins=iid_n_bins,
        min_count=1,
    )
    _, _, fes_iid_full = fes_from_hist2d(
        x_all,
        y_all,
        grid_min=(opes_xlim[0], opes_ylim[0]),
        grid_max=(opes_xlim[1], opes_ylim[1]),
        n_bins=iid_n_bins,
        min_count=1,
    )

    # v2 uses the deposited OneOPES FES cropped to the IID zoom window.
    # Optional fine local reweight is only used when the zoom actually contains
    # OneOPES samples (the IID micro-basin often has zero OPES hits).
    opes_zoom_meta: dict[str, Any] | None = None
    fes_op_zoom = fes_op
    op_zoom_data_xlim = opes_xlim
    op_zoom_data_ylim = opes_ylim
    if opes_checkpoint_dir is not None and campaign_yaml is not None:
        candidate = compute_opes_fes_on_zoom(
            checkpoint_dir=Path(opes_checkpoint_dir),
            campaign_yaml=Path(campaign_yaml),
            zoom_x=zoom_x,
            zoom_y=zoom_y,
            n_bins=iid_n_bins,
            cv_names=cv_names,
        )
        rows, _kbt, _gen = load_oneopes_replica_samples(Path(opes_checkpoint_dir))
        _burn = max(0, int(0.1 * len(rows)))
        _cvs = samples_to_arrays(rows[_burn:])[1]
        n_in = int(
            (
                (_cvs[:, 0] >= zoom_x[0])
                & (_cvs[:, 0] <= zoom_x[1])
                & (_cvs[:, 1] >= zoom_y[0])
                & (_cvs[:, 1] <= zoom_y[1])
            ).sum()
        )
        if n_in >= 20:
            opes_zoom_meta = candidate
            opes_zoom_meta["n_in_zoom"] = n_in
            fes_op_zoom = np.asarray(candidate["fes_kbt"], dtype=np.float64)
            op_zoom_data_xlim = zoom_x
            op_zoom_data_ylim = zoom_y
        else:
            opes_zoom_meta = {
                "source": candidate.get("source"),
                "n_in_zoom": n_in,
                "fallback": "deposited_fes_crop",
            }

    try:
        cmap = plt.colormaps["viridis"].copy()
    except AttributeError:
        import matplotlib.cm as cm

        cmap = cm.get_cmap("viridis").copy()
    cmap = cmap.with_extremes(bad="#d9d9d9")

    n_iid = int(x_all.size)
    n_zoom = int(x_zoom.size)
    cv_x, cv_y = cv_names
    paths: dict[str, Path] = {}
    vmax_zoom = float(vmax if zoom_vmax is None else zoom_vmax)
    zoom_title_n = f"$n={n_zoom:,}$" + (
        f" of {n_iid:,}" if n_zoom != n_iid else ""
    )

    # --- v1: IID zoom only -------------------------------------------------
    fig, ax = plt.subplots(figsize=(5.6, 4.8), constrained_layout=True)
    im = _imshow_fes(
        ax,
        fes=fes_iid_zoom,
        xlim=zoom_x,
        ylim=zoom_y,
        vmax=vmax_zoom,
        cmap=cmap,
    )
    if scatter_on_zoom:
        ax.scatter(
            x_zoom,
            y_zoom,
            s=scatter_size,
            c="white",
            alpha=scatter_alpha,
            linewidths=0,
            rasterized=True,
        )
    _style_panel(
        ax,
        xlabel=cv_x,
        ylabel=cv_y,
        title=f"Boltz i.i.d. (zoom)\n{zoom_title_n}",
    )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=r"$F/k_{\mathrm{B}}T$")
    paths["v1_iid_zoom"] = out_dir / "v1_iid_zoom.png"
    fig.savefig(paths["v1_iid_zoom"], dpi=dpi)
    plt.close(fig)

    # --- v2: same tight axes + same kBT scale (IID | OneOPES) --------------
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8), constrained_layout=True)
    im0 = _imshow_fes(
        axes[0],
        fes=fes_iid_zoom,
        xlim=zoom_x,
        ylim=zoom_y,
        vmax=vmax_zoom,
        cmap=cmap,
    )
    if scatter_on_zoom:
        axes[0].scatter(
            x_zoom,
            y_zoom,
            s=scatter_size,
            c="white",
            alpha=scatter_alpha,
            linewidths=0,
            rasterized=True,
        )
    _style_panel(
        axes[0],
        xlabel=cv_x,
        ylabel=cv_y,
        title=f"Boltz i.i.d.\n{zoom_title_n}",
    )
    im1 = _imshow_fes(
        axes[1],
        fes=fes_op_zoom,
        xlim=zoom_x,
        ylim=zoom_y,
        vmax=vmax_zoom,
        cmap=cmap,
        data_xlim=op_zoom_data_xlim,
        data_ylim=op_zoom_data_ylim,
    )
    if opes_zoom_meta is not None and opes_zoom_meta.get("fallback") is None:
        opes_v2_note = "local reweight"
    else:
        opes_v2_note = "FES crop"
    _style_panel(
        axes[1],
        xlabel=str(opes["cv_x"]),
        ylabel=str(opes["cv_y"]),
        title=(
            f"OneOPES ({opes_v2_note})\n"
            f"same zoom, $F\\leq{vmax_zoom:.0f}\\,k_BT$"
        ),
    )
    axes[0].set_xlim(zoom_x)
    axes[0].set_ylim(zoom_y)
    axes[1].set_xlim(zoom_x)
    axes[1].set_ylim(zoom_y)
    cbar = fig.colorbar(im1, ax=axes.ravel().tolist(), fraction=0.03, pad=0.02)
    cbar.set_label(r"$F/k_{\mathrm{B}}T$")
    del im0
    paths["v2_shared_zoom"] = out_dir / "v2_shared_zoom.png"
    fig.savefig(paths["v2_shared_zoom"], dpi=dpi)
    plt.close(fig)

    # --- v3: zoomed-out full axes + wide kBT scale -------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8), constrained_layout=True)
    im0 = _imshow_fes(
        axes[0],
        fes=fes_iid_full,
        xlim=opes_xlim,
        ylim=opes_ylim,
        vmax=vmax,
        cmap=cmap,
    )
    _style_panel(
        axes[0],
        xlabel=cv_x,
        ylabel=cv_y,
        title=f"Boltz i.i.d. (zoomed out)\n$n={n_iid:,}$",
    )
    im1 = _imshow_fes(
        axes[1],
        fes=fes_op,
        xlim=opes_xlim,
        ylim=opes_ylim,
        vmax=vmax,
        cmap=cmap,
    )
    _style_panel(
        axes[1],
        xlabel=str(opes["cv_x"]),
        ylabel=str(opes["cv_y"]),
        title=f"TPS-OPES-PT (full axes, $F\\leq{vmax:.0f}\\,k_BT$)",
    )
    axes[0].set_xlim(opes_xlim)
    axes[0].set_ylim(opes_ylim)
    axes[1].set_xlim(opes_xlim)
    axes[1].set_ylim(opes_ylim)
    cbar = fig.colorbar(im1, ax=axes.ravel().tolist(), fraction=0.03, pad=0.02)
    cbar.set_label(r"$F/k_{\mathrm{B}}T$")
    del im0
    paths["v3_zoom_out"] = out_dir / "v3_zoom_out.png"
    fig.savefig(paths["v3_zoom_out"], dpi=dpi)
    plt.close(fig)

    summary = {
        "n_iid": n_iid,
        "n_in_zoom_box": n_zoom,
        "zoom_axis_n_sigma": float(zoom_axis_n_sigma),
        "zoom_vmax": float(vmax_zoom),
        "cv_names": list(cv_names),
        "opes_source": opes.get("source"),
        "opes_zoom_source": None if opes_zoom_meta is None else opes_zoom_meta.get("source"),
        "iid_zoom_limits": {"x": list(zoom_x), "y": list(zoom_y)},
        "opes_full_limits": {"x": list(opes_xlim), "y": list(opes_ylim)},
        "vmax": float(vmax),
        "variants": {
            "v1": {
                "file": paths["v1_iid_zoom"].name,
                "panels": ["iid_zoom"],
                "vmax": float(vmax_zoom),
            },
            "v2": {
                "file": paths["v2_shared_zoom"].name,
                "panels": ["iid_zoom", "opes_same_zoom"],
                "shared_zoom_axes": True,
                "shared_vmax": float(vmax_zoom),
                "opes_local_reweight": opes_zoom_meta is not None,
            },
            "v3": {
                "file": paths["v3_zoom_out"].name,
                "panels": ["iid_full", "opes_full"],
                "shared_opes_axes": True,
                "vmax": float(vmax),
            },
        },
    }
    (out_dir / "comparison_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return paths


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--iid-dir", type=Path, required=True)
    p.add_argument(
        "--opes-fes",
        type=Path,
        required=True,
        help="Path to model_fes_2d_hill_plane.json from eval_oneopes_model_cv_fes",
    )
    p.add_argument(
        "--opes-checkpoint-dir",
        type=Path,
        default=None,
        help="OneOPES checkpoints/ dir; if set, v2 uses a fine local reweight FES",
    )
    p.add_argument(
        "--campaign-yaml",
        type=Path,
        default=None,
        help="Campaign YAML (required with --opes-checkpoint-dir for CV names)",
    )
    p.add_argument("-o", "--output-dir", type=Path, required=True)
    p.add_argument("--n-bins", type=int, nargs=2, default=[60, 60])
    p.add_argument("--vmax", type=float, default=20.0, help="Color scale for OneOPES panels")
    p.add_argument(
        "--zoom-vmax",
        type=float,
        default=4.0,
        help="Color scale for IID zoom panels (local FES)",
    )
    p.add_argument(
        "--scatter-on-zoom",
        action="store_true",
        help="Overlay IID sample dots on zoom panels (off by default)",
    )
    p.add_argument("--pad-frac", type=float, default=0.25)
    p.add_argument("--min-pad", type=float, default=0.02)
    p.add_argument(
        "--zoom-axis-n-sigma",
        type=float,
        default=6.0,
        help="Ignore samples beyond n·σ only when choosing zoom axis limits",
    )
    p.add_argument("--dpi", type=int, default=160)
    args = p.parse_args(argv)

    iid_dir = args.iid_dir.expanduser().resolve()
    cvs_path = iid_dir / "cv_samples.npy"
    if not cvs_path.is_file():
        raise FileNotFoundError(cvs_path)
    cvs = np.load(cvs_path)
    if cvs.ndim != 2 or cvs.shape[1] < 2:
        raise ValueError(f"expected (N, >=2) CV array; got {cvs.shape}")

    names = ["d_asp3n_gly7o", "d_asp3n_thr8o"]
    summary_path = iid_dir / "iid_cv_summary.json"
    if summary_path.is_file():
        meta = json.loads(summary_path.read_text(encoding="utf-8"))
        stored = meta.get("cv_names") or []
        if len(stored) >= 2:
            names = [str(stored[0]), str(stored[1])]

    opes = load_opes_hill_fes_json(args.opes_fes.expanduser().resolve())
    ckpt = (
        args.opes_checkpoint_dir.expanduser().resolve()
        if args.opes_checkpoint_dir is not None
        else None
    )
    camp = (
        args.campaign_yaml.expanduser().resolve()
        if args.campaign_yaml is not None
        else None
    )
    if ckpt is not None and camp is None:
        raise SystemExit("--campaign-yaml is required with --opes-checkpoint-dir")
    paths = write_comparison_figures(
        iid_xy=cvs[:, :2],
        opes=opes,
        out_dir=args.output_dir.expanduser().resolve(),
        cv_names=(names[0], names[1]),
        iid_n_bins=(int(args.n_bins[0]), int(args.n_bins[1])),
        vmax=float(args.vmax),
        dpi=int(args.dpi),
        pad_frac=float(args.pad_frac),
        min_pad=float(args.min_pad),
        zoom_vmax=float(args.zoom_vmax),
        zoom_axis_n_sigma=float(args.zoom_axis_n_sigma),
        scatter_on_zoom=bool(args.scatter_on_zoom),
        opes_checkpoint_dir=ckpt,
        campaign_yaml=camp,
    )
    for name, path in paths.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
