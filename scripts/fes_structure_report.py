#!/usr/bin/env python3
"""FES structure / quality report for assessable perturbation-matrix cells.

For every cell with a latest ``all_replicas_cv_dump.json``, build a 2D
OPES-reweighted FES on the first two dump CVs and report:

  * number of resolved basins (local minima below a free-energy cutoff)
  * inter-basin barrier height (saddle between the two deepest wells)
  * dynamic range (max − min of finite FES, kBT)
  * support fraction and FES ESS
  * physical-plausibility flag (grid_mismatch / out-of-basin)

Optionally overlays MD reference FES for MDD targets that have
``outputs/mdd_fes/{target}/fes_ligand_rmsd_ligand_contacts.npz``.

Example::

    pixi run python scripts/fes_structure_report.py \\
        --inventory outputs/analysis/perturbation_matrix_inventory.json \\
        --out-json outputs/analysis/fes_structure_summary.json \\
        --plot-dir outputs/analysis/fes_qc \\
        --gallery outputs/analysis/fes_structure_gallery.png
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.ndimage import label, minimum_filter

from tps_cofolding.evaluation.tps.oneopes_fes import (
    reweight_log_weights_for_samples,
    filter_replica_samples,
    samples_to_arrays,
)
from tps_cofolding.paths import repo_root
from tps_cofolding.physics.bias.opes_postprocess.fes_reweight import (
    effective_sample_size_np,
    fes_reweight_grid_kbt,
)
from tps_cofolding.physics.bias.opes_postprocess.fes_state import meshgrid_2d

logger = logging.getLogger(__name__)

_STEP_RE = re.compile(r"step_0*(\d+)")
_KBT0 = 2.4943398
_MDD_TARGETS = {
    "1a9u", "1br5", "1dzm", "1qy1", "1std", "1sv3", "2nq6", "3nwb", "4dgm", "4huo",
}


def _latest_dump(run_dir: Path) -> tuple[int, dict] | None:
    cps = []
    ckpt_root = run_dir / "checkpoints"
    if not ckpt_root.is_dir():
        return None
    for p in ckpt_root.iterdir():
        m = _STEP_RE.search(p.name)
        if m and p.is_dir():
            cps.append((int(m.group(1)), p))
    for step, cp in sorted(cps, key=lambda x: x[0], reverse=True):
        path = cp / "all_replicas_cv_dump.json"
        if path.is_file():
            return step, json.loads(path.read_text())
    return None


def _fes_2d_from_dump(dump: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Use pre-baked FES from checkpoint dump (fixed YAML grid + sigma)."""
    grid0 = dump.get("grid0")
    grid1 = dump.get("grid1")
    fes_raw = dump.get("fes_kbt")
    if grid0 is None or grid1 is None or fes_raw is None:
        raise ValueError("dump missing grid0/grid1/fes_kbt")
    ax0 = np.asarray(grid0, dtype=np.float64)
    ax1 = np.asarray(grid1, dtype=np.float64)
    fes = np.asarray(fes_raw, dtype=np.float64)
    if fes.ndim != 2:
        raise ValueError(f"expected 2D fes_kbt, got shape {fes.shape}")
    sigma = dump.get("sigma") or [float("nan"), float("nan")]
    if isinstance(sigma, (list, tuple)):
        sigma_out = [float(sigma[0]), float(sigma[1]) if len(sigma) > 1 else float(sigma[0])]
    else:
        sigma_out = [float(sigma), float(sigma)]
    ess = dump.get("effective_sample_size")
    if ess is None:
        ess = float("nan")
    return ax0, ax1, fes, {
        "n_used": int(dump.get("n_samples", 0)),
        "n_total": int(dump.get("n_total", 0)),
        "ess": float(ess),
        "cv_lo": [float(ax0[0]), float(ax1[0])],
        "cv_hi": [float(ax0[-1]), float(ax1[-1])],
        "sigma": sigma_out,
        "fes_source": "dump_grid",
    }


def _reweight_fes_2d_datadriven(
    samples: list[dict],
    *,
    kbt0: float = _KBT0,
    n_bins: int = 80,
    burnin_fraction: float = 0.1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """2D reweighted FES with CV bounds taken from the sample cloud."""
    rows = filter_replica_samples(samples)
    for row in rows:
        # frozen_bias preference already applied upstream when present
        pass
    n_total = len(rows)
    if n_total < 20:
        raise ValueError(f"too few samples ({n_total})")
    start = min(n_total, max(0, int(math.ceil(float(burnin_fraction) * n_total))))
    rows = rows[start:]
    _, cv, _ = samples_to_arrays(rows)
    if cv.shape[1] < 2:
        raise ValueError("need ≥2 CVs for 2D FES")
    xy = cv[:, :2]
    lo = xy.min(axis=0)
    hi = xy.max(axis=0)
    span = np.maximum(hi - lo, 1e-3)
    lo = lo - 0.05 * span
    hi = hi + 0.05 * span

    log_w = reweight_log_weights_for_samples(rows, kbt0=float(kbt0), tempering_mode="score_tempering")
    ax0 = np.linspace(float(lo[0]), float(hi[0]), int(n_bins))
    ax1 = np.linspace(float(lo[1]), float(hi[1]), int(n_bins))
    # meshgrid_2d expects two 1d axes and returns flat (N,2) + shape
    flat, shape = meshgrid_2d(ax0, ax1)
    grid_t = torch.as_tensor(flat, dtype=torch.float64)
    sample_t = torch.as_tensor(xy, dtype=torch.float64)
    bias_t = torch.as_tensor(log_w, dtype=torch.float64)
    sigma = np.maximum(span / 20.0, 1e-3)
    sigma_t = torch.as_tensor(sigma, dtype=torch.float64)
    fes_flat = fes_reweight_grid_kbt(
        grid_t, sample_t, bias_t, sigma_t, period=None, mintozero=True,
    )
    fes = fes_flat.detach().cpu().numpy().reshape(shape)
    w = np.exp(np.clip(log_w, -700.0, 700.0))
    ess = effective_sample_size_np(w)
    return ax0, ax1, fes, {
        "n_used": int(xy.shape[0]),
        "n_total": n_total,
        "ess": float(ess),
        "cv_lo": [float(lo[0]), float(lo[1])],
        "cv_hi": [float(hi[0]), float(hi[1])],
        "sigma": [float(sigma[0]), float(sigma[1])],
        "fes_source": "datadriven",
    }


def _count_local_minima(
    fes: np.ndarray,
    *,
    max_fes_kbt: float = 12.0,
) -> tuple[int, list[tuple[int, int, float]]]:
    """Count local minima with F ≤ max_fes_kbt via 3×3 neighborhood test."""
    finite = np.isfinite(fes)
    work = np.where(finite, fes, np.inf)
    neigh = minimum_filter(work, size=3, mode="nearest")
    is_min = finite & (work <= neigh + 1e-9) & (work <= float(max_fes_kbt))
    # suppress plateaus: keep one per connected component of minima
    labeled, nlab = label(is_min)
    minima: list[tuple[int, int, float]] = []
    for lab_id in range(1, nlab + 1):
        mask = labeled == lab_id
        vals = work[mask]
        # pick the lowest point in the component
        flat_idx = np.argmin(vals)
        ys, xs = np.where(mask)
        y, x = int(ys[flat_idx]), int(xs[flat_idx])
        minima.append((y, x, float(work[y, x])))
    minima.sort(key=lambda t: t[2])
    return len(minima), minima


def _barrier_between_two_deepest(
    fes: np.ndarray,
    minima: list[tuple[int, int, float]],
) -> float | None:
    """Approximate barrier height between the two deepest minima.

    Uses the lowest point on the saddle ridge separating them: for each
    pair of wells, take the min of the max-FES along a straight-line path
    on the grid (Bresenham-like sampling).
    """
    if len(minima) < 2:
        return None
    (y0, x0, f0), (y1, x1, f1) = minima[0], minima[1]
    n = max(abs(y1 - y0), abs(x1 - x0), 1)
    ys = np.linspace(y0, y1, n + 1).astype(int)
    xs = np.linspace(x0, x1, n + 1).astype(int)
    ridge = []
    for y, x in zip(ys, xs):
        if 0 <= y < fes.shape[0] and 0 <= x < fes.shape[1] and np.isfinite(fes[y, x]):
            ridge.append(float(fes[y, x]))
    if not ridge:
        return None
    saddle = max(ridge)
    well = min(f0, f1)
    return float(saddle - well)


def _load_md_ref(target: str, repo: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    path = repo / "outputs" / "mdd_fes" / target / "fes_ligand_rmsd_ligand_contacts.npz"
    if not path.is_file():
        return None
    data = np.load(path)
    # tolerate common key names
    for xk, yk, fk in (
        ("x_centres", "y_centres", "fes_2d"),
        ("x", "y", "fes"),
        ("grid_x", "grid_y", "fes_kbt"),
        ("ligand_rmsd", "ligand_contacts", "fes_2d_kbt"),
    ):
        if xk in data and yk in data and fk in data:
            return (
                np.asarray(data[xk], dtype=np.float64),
                np.asarray(data[yk], dtype=np.float64),
                np.asarray(data[fk], dtype=np.float64),
            )
    keys = list(data.keys())
    logger.warning("MD ref %s has unexpected keys %s", path, keys)
    return None


def analyze_cell(
    run_dir: Path,
    *,
    inventory_row: dict[str, Any],
    plot_dir: Path | None,
    repo: Path,
    fes_grid: str = "dump",
) -> dict[str, Any]:
    model = inventory_row["model"]
    target = inventory_row["target"]
    out: dict[str, Any] = {
        "model": model,
        "target": target,
        "campaign_root": inventory_row.get("campaign_root"),
        "diversity_tier": inventory_row.get("diversity_tier"),
        "dump_step": inventory_row.get("dump_step"),
        "grid_coverage": inventory_row.get("grid_coverage"),
        "ess_over_n_pooled": inventory_row.get("ess_over_n_pooled"),
        "reversible_transitions": inventory_row.get("reversible_transitions"),
    }

    dump_info = _latest_dump(run_dir)
    if dump_info is None:
        out["status"] = "no_dump"
        return out
    step, dump = dump_info
    out["dump_step"] = step
    samples: list[dict] = dump.get("samples", [])
    for row in samples:
        if row.get("frozen_bias_kbt") is not None:
            row["explore_bias_kbt"] = float(row["frozen_bias_kbt"])

    cv_names = list(dump.get("dump_cvs") or [])
    if not cv_names and samples:
        cv_names = [f"cv{i}" for i in range(len(samples[0].get("cv", [])))]
    out["dump_cvs"] = cv_names[:2]

    fes_errors: list[str] = []
    ax0 = ax1 = fes = None
    meta: dict[str, Any] = {}
    if fes_grid == "dump":
        try:
            ax0, ax1, fes, meta = _fes_2d_from_dump(dump)
        except Exception as exc:
            fes_errors.append(f"dump_grid: {exc}")
    if fes is None and fes_grid in {"dump", "datadriven"}:
        try:
            ax0, ax1, fes, meta = _reweight_fes_2d_datadriven(samples)
        except Exception as exc:
            fes_errors.append(f"datadriven: {exc}")
    if fes is None or ax0 is None or ax1 is None:
        logger.warning("2D FES failed %s/%s: %s", model, target, "; ".join(fes_errors))
        out["status"] = "fes_failed"
        out["error"] = "; ".join(fes_errors)
        return out

    finite = fes[np.isfinite(fes)]
    support = float(np.isfinite(fes).mean())
    # Raw max−min is inflated by empty-grid edges; report the 95th percentile
    # of finite FES (mintozero ⇒ min≈0) as a robust dynamic-range proxy.
    dyn_range_raw = float(finite.max() - finite.min()) if finite.size else float("nan")
    dyn_range = (
        float(np.percentile(finite, 95)) if finite.size else float("nan")
    )
    n_basins, minima = _count_local_minima(fes, max_fes_kbt=12.0)
    barrier = _barrier_between_two_deepest(fes, minima)

    # 1D well depths from inventory fes_1d if present
    fes_1d = inventory_row.get("fes_1d") or []
    fes_ranges = []
    for item in fes_1d:
        rng = item.get("fes_range_kbt")
        if rng:
            fes_ranges.append(float(rng[1]) - float(rng[0]))

    tier = inventory_row.get("diversity_tier")
    plausibility = "plausible"
    if tier == "grid_mismatch":
        plausibility = "out_of_basin"
    elif tier == "red":
        plausibility = "under_sampled"
    elif dyn_range < 1.0:
        plausibility = "flat"

    out.update({
        "status": "ok",
        "fes_ess": meta["ess"],
        "fes_support_fraction": support,
        "n_basins": n_basins,
        "basin_depths_kbt": [m[2] for m in minima[:5]],
        "barrier_kbt": barrier,
        "dynamic_range_kbt": dyn_range,
        "dynamic_range_raw_kbt": dyn_range_raw,
        "fes_1d_max_range_kbt": max(fes_ranges) if fes_ranges else None,
        "plausibility": plausibility,
        "n_samples_used": meta["n_used"],
        "n_samples_total": meta.get("n_total"),
        "fes_source": meta.get("fes_source", fes_grid),
        "fes_sigma": meta.get("sigma"),
        "has_md_reference": target in _MDD_TARGETS,
    })

    # MD qualitative note
    md = _load_md_ref(target, repo) if target in _MDD_TARGETS else None
    out["md_overlay"] = md is not None

    if plot_dir is not None:
        cell_dir = plot_dir / model / target
        cell_dir.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(
            1, 2 if md is not None else 1,
            figsize=(10.0 if md is not None else 5.5, 4.5),
            constrained_layout=True,
        )
        if md is None:
            axes = [axes]
        ax = axes[0]
        vmax = min(20.0, float(np.nanpercentile(fes, 98)) if finite.size else 20.0)
        im = ax.pcolormesh(ax0, ax1, fes, shading="auto", cmap="viridis_r", vmin=0, vmax=vmax)
        for y, x, fval in minima[:4]:
            ax.plot(ax0[x], ax1[y], "o", color="white", ms=6, markeredgecolor="k")
            ax.annotate(f"{fval:.1f}", (ax0[x], ax1[y]), color="w", fontsize=7,
                        xytext=(4, 4), textcoords="offset points")
        ax.set_xlabel(cv_names[0] if cv_names else "cv0")
        ax.set_ylabel(cv_names[1] if len(cv_names) > 1 else "cv1")
        ax.set_title(f"{model}/{target}  step={step}\n"
                     f"basins={n_basins}  ΔF={dyn_range:.1f} kBT  "
                     f"barrier={barrier if barrier is not None else float('nan'):.1f}")
        fig.colorbar(im, ax=ax, fraction=0.046, label=r"$F/k_{\mathrm{B}}T$")

        if md is not None:
            rx, ry, rf = md
            ax2 = axes[1]
            rf_plot = np.asarray(rf, dtype=np.float64)
            if np.isfinite(rf_plot).any():
                rf_plot = rf_plot - np.nanmin(rf_plot)
            vmax_r = min(20.0, float(np.nanpercentile(rf_plot, 98)))
            im2 = ax2.pcolormesh(rx, ry, rf_plot, shading="auto", cmap="viridis_r",
                                 vmin=0, vmax=vmax_r)
            ax2.set_xlabel("ligand_rmsd")
            ax2.set_ylabel("ligand_contacts")
            ax2.set_title(f"MD reference ({target})")
            fig.colorbar(im2, ax=ax2, fraction=0.046, label=r"$F/k_{\mathrm{B}}T$")

        fname = cell_dir / f"fes_2d_structure_step{step}.png"
        fig.savefig(fname, dpi=140)
        plt.close(fig)
        out["plot_2d"] = str(fname)

        # also save npz for gallery
        npz_path = cell_dir / f"fes_2d_structure_step{step}.npz"
        np.savez_compressed(
            npz_path,
            ax0=ax0, ax1=ax1, fes=fes,
            cv_names=np.asarray(cv_names[:2], dtype=object),
            minima=np.asarray([[m[0], m[1], m[2]] for m in minima], dtype=np.float64),
        )
        out["npz_2d"] = str(npz_path)

    return out


def _make_gallery(
    rows: list[dict[str, Any]],
    *,
    out_path: Path,
) -> Path:
    """2×2 gallery: three green representatives + one grid_mismatch."""
    prefer_green = [
        ("confornet_phi", "chignolin"),
        ("confornet_phi", "cryptic"),
        ("confornet_phi", "mek1"),
    ]
    prefer_mismatch = ("boltz2", "chignolin")
    by_key = {(r["model"], r["target"]): r for r in rows if r.get("npz_2d")}

    picks: list[dict[str, Any]] = []
    for key in prefer_green:
        if key in by_key:
            picks.append(by_key[key])
    if prefer_mismatch in by_key:
        picks.append(by_key[prefer_mismatch])
    # fill if missing
    for r in rows:
        if len(picks) >= 4:
            break
        if r not in picks and r.get("npz_2d"):
            picks.append(r)
    picks = picks[:4]
    if not picks:
        raise RuntimeError("no 2D FES npz available for gallery")

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.0), constrained_layout=True)
    for ax, row in zip(axes.ravel(), picks):
        data = np.load(row["npz_2d"], allow_pickle=True)
        ax0 = data["ax0"]
        ax1 = data["ax1"]
        fes = data["fes"]
        finite = fes[np.isfinite(fes)]
        vmax = min(20.0, float(np.nanpercentile(fes, 98)) if finite.size else 20.0)
        im = ax.pcolormesh(ax0, ax1, fes, shading="auto", cmap="viridis_r", vmin=0, vmax=vmax)
        mins = data["minima"]
        for i in range(min(len(mins), 4)):
            y, x, fval = mins[i]
            ax.plot(ax0[int(x)], ax1[int(y)], "o", color="white", ms=5, markeredgecolor="k")
        cvs = list(data["cv_names"])
        ax.set_xlabel(str(cvs[0]) if cvs else "cv0")
        ax.set_ylabel(str(cvs[1]) if len(cvs) > 1 else "cv1")
        tag = row.get("plausibility", "")
        ax.set_title(
            f"{row['model']}/{row['target']}  [{row.get('diversity_tier')}]"
            f"\nbasins={row.get('n_basins')}  "
            f"ΔF={row.get('dynamic_range_kbt', float('nan')):.1f} kBT  "
            f"({tag})",
            fontsize=9,
        )
        fig.colorbar(im, ax=ax, fraction=0.046)
    for ax in axes.ravel()[len(picks):]:
        ax.axis("off")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inventory",
        type=Path,
        default=Path("outputs/analysis/perturbation_matrix_inventory.json"),
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("outputs/analysis/fes_structure_summary.json"),
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=Path("outputs/analysis/fes_structure_summary.csv"),
    )
    parser.add_argument(
        "--plot-dir",
        type=Path,
        default=Path("outputs/analysis/fes_qc"),
    )
    parser.add_argument(
        "--gallery",
        type=Path,
        default=Path("outputs/analysis/fes_structure_gallery.png"),
    )
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument(
        "--fes-grid",
        choices=("dump", "datadriven"),
        default="dump",
        help="FES source: pre-baked checkpoint grid (default) or data-driven rebins",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    repo = repo_root()
    inv_path = args.inventory if args.inventory.is_absolute() else repo / args.inventory
    inventory = json.loads(inv_path.read_text())
    cells = [c for c in inventory["cells"] if c.get("has_cv_dump")]
    logger.info("Analyzing %d cells with cv_dump", len(cells))

    plot_dir = None
    if not args.no_plots:
        plot_dir = args.plot_dir if args.plot_dir.is_absolute() else repo / args.plot_dir
        plot_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for c in cells:
        run_dir = Path(c["run_dir"])
        if not run_dir.is_absolute():
            run_dir = repo / run_dir
        logger.info("structure %s/%s", c["model"], c["target"])
        rows.append(
            analyze_cell(
                run_dir,
                inventory_row=c,
                plot_dir=plot_dir,
                repo=repo,
                fes_grid=str(args.fes_grid),
            ),
        )

    out_json = args.out_json if args.out_json.is_absolute() else repo / args.out_json
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "n_cells": len(rows),
        "n_ok": sum(1 for r in rows if r.get("status") == "ok"),
        "cells": rows,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    logger.info("Wrote %s", out_json)

    out_csv = args.out_csv if args.out_csv.is_absolute() else repo / args.out_csv
    fields = [
        "model", "target", "diversity_tier", "dump_step", "status",
        "n_basins", "barrier_kbt", "dynamic_range_kbt", "fes_support_fraction",
        "fes_ess", "plausibility", "has_md_reference", "md_overlay",
        "grid_coverage", "ess_over_n_pooled", "reversible_transitions",
    ]
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    logger.info("Wrote %s", out_csv)

    if not args.no_plots:
        gallery = args.gallery if args.gallery.is_absolute() else repo / args.gallery
        try:
            path = _make_gallery(rows, out_path=gallery)
            logger.info("Wrote gallery %s", path)
            print(f"gallery: {path}")
        except Exception as exc:
            logger.warning("gallery failed: %s", exc)

    print("\n=== FES Structure Summary ===")
    print(f"ok cells: {payload['n_ok']} / {payload['n_cells']}")
    for r in sorted(rows, key=lambda x: (x.get("diversity_tier", "z"), x["model"], x["target"])):
        if r.get("status") != "ok":
            print(f"  {r['model']}/{r['target']}: {r.get('status')}")
            continue
        print(
            f"  {r['model']:<18} {r['target']:<10} basins={r['n_basins']}  "
            f"ΔF={r['dynamic_range_kbt']:.1f}  "
            f"barrier={r['barrier_kbt'] if r['barrier_kbt'] is not None else float('nan'):.1f}  "
            f"[{r['plausibility']}]"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
