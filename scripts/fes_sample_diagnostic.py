#!/usr/bin/env python3
"""Sample-location diagnostics for OneOPES CV dumps.

Plots what is actually deposited in CV space:

1. **Raw histogram** — occupancy counts (not KDE).
2. **Per-replica scatter** — terminal samples coloured by replica index.
3. **Per-replica histogram contours** — where each replica visited.
4. **FES comparison** — sample-reweighted KDE FES vs OPES kernel STATE FES.

Terminal samples (collected every ``collect_replica0_interval`` MC steps) are
*not* the same as OPES Gaussian kernel deposits in the explore bias.  Stage-B
runs freeze bias updates after ``update_until``; the frozen snapshot typically
holds tens of merged kernels, while sample buffers can hold 10⁴–10⁵ points.

Example::

    pixi run python scripts/fes_sample_diagnostic.py \\
        --run-dir outputs/focused_paper_stage_b/boltz2/chignolin/opes_pt \\
        --out outputs/analysis/fes_qc/showcase/boltz2/chignolin/sample_diagnostic.png

    pixi run python scripts/fes_sample_diagnostic.py \\
        --inventory outputs/analysis/fes_qc/showcase/showcase_inventory.json \\
        --plot-dir outputs/analysis/fes_qc/showcase \\
        --gallery outputs/analysis/fes_qc/showcase/fes_sample_diagnostic_gallery.png
"""

from __future__ import annotations

import argparse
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

from tps_cofolding.evaluation.tps.oneopes_fes import filter_replica_samples
from tps_cofolding.physics.bias.opes_postprocess.fes_state import fes_state_grid_2d
from tps_cofolding.paths import repo_root

logger = logging.getLogger(__name__)

_STEP_RE = re.compile(r"step_0*(\d+)")
_REPLICA_COLORS = plt.cm.tab10(np.linspace(0, 1, 10))


def _latest_dump(run_dir: Path) -> tuple[int, Path, dict[str, Any]] | None:
    ckpt_root = run_dir / "checkpoints"
    if not ckpt_root.is_dir():
        return None
    candidates: list[tuple[int, Path]] = []
    for p in ckpt_root.iterdir():
        m = _STEP_RE.search(p.name)
        if m and p.is_dir():
            dump_path = p / "all_replicas_cv_dump.json"
            if dump_path.is_file():
                candidates.append((int(m.group(1)), dump_path))
    if not candidates:
        return None
    step, dump_path = max(candidates, key=lambda item: item[0])
    return step, dump_path, json.loads(dump_path.read_text())


def _burnin_rows(samples: list[dict], *, burnin_fraction: float) -> list[dict]:
    rows = filter_replica_samples(samples)
    n_total = len(rows)
    if n_total == 0:
        return []
    start = min(n_total, max(0, int(math.ceil(float(burnin_fraction) * n_total))))
    return rows[start:]


def _grid_edges(
    dump: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    grid0 = np.asarray(dump["grid0"], dtype=np.float64)
    grid1 = np.asarray(dump["grid1"], dtype=np.float64)
    if grid0.size < 2 or grid1.size < 2:
        raise ValueError("dump grid must have at least two points per axis")
    dx0 = float(grid0[1] - grid0[0])
    dx1 = float(grid1[1] - grid1[0])
    edges0 = np.linspace(float(grid0[0]) - 0.5 * dx0, float(grid0[-1]) + 0.5 * dx0, grid0.size + 1)
    edges1 = np.linspace(float(grid1[0]) - 0.5 * dx1, float(grid1[-1]) + 0.5 * dx1, grid1.size + 1)
    return grid0, grid1, edges0, edges1


def _histogram_counts(
    xy: np.ndarray,
    edges0: np.ndarray,
    edges1: np.ndarray,
) -> np.ndarray:
    hist, _, _ = np.histogram2d(xy[:, 0], xy[:, 1], bins=[edges0, edges1])
    return hist.T.astype(np.float64)


def _load_frozen_kernel_fes(
    dump_path: Path,
    grid0: np.ndarray,
    grid1: np.ndarray,
) -> tuple[np.ndarray | None, int | None]:
    frozen = dump_path.parent / "frozen_opes_bias.json"
    if not frozen.is_file():
        return None, None
    state = json.loads(frozen.read_text())
    kernels = state.get("kernels") or []
    if not kernels:
        return None, 0
    fes = fes_state_grid_2d(state, grid0, grid1, mintozero=True)
    return fes, len(kernels)


def plot_sample_diagnostic(
    dump: dict[str, Any],
    *,
    dump_path: Path,
    step: int,
    model: str,
    target: str,
    out_path: Path,
) -> dict[str, Any]:
    """Write a 2×2 diagnostic figure; return summary metadata."""
    cv_names = list(dump.get("dump_cvs") or ["cv0", "cv1"])
    burnin_fraction = float(dump.get("burnin_fraction", 0.1))
    rows = _burnin_rows(dump.get("samples") or [], burnin_fraction=burnin_fraction)
    if len(rows) < 20:
        raise ValueError(f"too few post-burnin samples ({len(rows)})")

    grid0, grid1, edges0, edges1 = _grid_edges(dump)
    xy = np.asarray([row.cv[:2] for row in rows], dtype=np.float64)
    replica_idx = np.asarray([row.replica_idx for row in rows], dtype=np.int64)

    pooled_counts = _histogram_counts(xy, edges0, edges1)
    dump_density = np.asarray(dump.get("density"), dtype=np.float64)
    per_rep_density = dump.get("per_replica_density") or {}
    fes_kbt = np.asarray(dump.get("fes_kbt"), dtype=np.float64)
    kernel_fes, n_kernels = _load_frozen_kernel_fes(dump_path, grid0, grid1)

    extent = [float(grid0[0]), float(grid0[-1]), float(grid1[0]), float(grid1[-1])]
    per_rep_counts: dict[str, int] = {}
    for key, rep_rows in _group_by_replica(rows).items():
        rep_xy = np.asarray([r.cv[:2] for r in rep_rows], dtype=np.float64)
        per_rep_counts[str(key)] = int(rep_xy.shape[0])

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 9.5), constrained_layout=True)

    ax = axes[0, 0]
    nonzero = pooled_counts[pooled_counts > 0]
    vmax_hist = float(np.percentile(nonzero, 99)) if nonzero.size else 1.0
    im0 = ax.imshow(
        pooled_counts,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap="magma",
        vmin=0,
        vmax=max(vmax_hist, 1.0),
    )
    ax.set_title(f"Pooled sample histogram (counts)\nn={xy.shape[0]:,} post-burnin")
    ax.set_xlabel(str(cv_names[0]))
    ax.set_ylabel(str(cv_names[1]))
    fig.colorbar(im0, ax=ax, fraction=0.046, label="count / bin")

    ax = axes[0, 1]
    for rep in sorted(set(replica_idx.tolist())):
        mask = replica_idx == rep
        ax.scatter(
            xy[mask, 0],
            xy[mask, 1],
            s=4,
            alpha=0.25,
            c=[_REPLICA_COLORS[int(rep) % len(_REPLICA_COLORS)]],
            label=f"rep {rep} (n={int(mask.sum())})",
            linewidths=0,
        )
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_title("Per-replica terminal samples")
    ax.set_xlabel(str(cv_names[0]))
    ax.set_ylabel(str(cv_names[1]))
    ax.legend(fontsize=7, loc="upper right", markerscale=2)

    ax = axes[1, 0]
    im1 = ax.imshow(
        dump_density,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap="cividis",
    )
    ax.set_title("Per-replica occupancy contours (dump density)")
    ax.set_xlabel(str(cv_names[0]))
    ax.set_ylabel(str(cv_names[1]))
    fig.colorbar(im1, ax=ax, fraction=0.046, label="normalized density")
    for rep_key, dens in sorted(per_rep_density.items(), key=lambda kv: int(kv[0])):
        field = np.asarray(dens, dtype=np.float64)
        if not np.isfinite(field).any() or field.max() <= 0:
            continue
        level = 0.35 * float(field.max())
        color = _REPLICA_COLORS[int(rep_key) % len(_REPLICA_COLORS)]
        ax.contour(
            grid0,
            grid1,
            field,
            levels=[level],
            colors=[color],
            linewidths=1.0,
            alpha=0.9,
        )

    ax = axes[1, 1]
    if fes_kbt.size:
        finite = fes_kbt[np.isfinite(fes_kbt)]
        vmax = min(20.0, float(np.percentile(finite, 95)) if finite.size else 20.0)
        im2 = ax.imshow(
            fes_kbt,
            origin="lower",
            extent=extent,
            aspect="auto",
            cmap="viridis_r",
            vmin=0,
            vmax=vmax,
        )
        fig.colorbar(im2, ax=ax, fraction=0.046, label=r"$F/k_BT$ (sample reweight KDE)")
        title = "Sample-reweighted FES (KDE over terminals)"
        if kernel_fes is not None and n_kernels is not None:
            title += f"\n+ {n_kernels} frozen OPES kernels (inset)"
            inset = ax.inset_axes([0.58, 0.08, 0.38, 0.38])
            kmax = min(20.0, float(np.percentile(kernel_fes, 95)))
            inset.imshow(
                kernel_fes,
                origin="lower",
                extent=extent,
                aspect="auto",
                cmap="viridis_r",
                vmin=0,
                vmax=max(kmax, 0.5),
            )
            inset.set_title("Kernel STATE FES", fontsize=8)
            inset.tick_params(labelsize=6)
    ax.set_title(title)
    ax.set_xlabel(str(cv_names[0]))
    ax.set_ylabel(str(cv_names[1]))

    fig.suptitle(
        f"{model}/{target}  step={step:,}  "
        f"total_samples={int(dump.get('n_total', 0)):,}  "
        f"frozen_kernels={n_kernels if n_kernels is not None else 'n/a'}",
        fontsize=11,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

    return {
        "model": model,
        "target": target,
        "dump_step": step,
        "n_total": int(dump.get("n_total", 0)),
        "n_post_burnin": int(xy.shape[0]),
        "per_replica_n_samples": per_rep_counts,
        "n_frozen_kernels": n_kernels,
        "occupied_bins_pooled": int((pooled_counts > 0).sum()),
        "occupied_bins_total": int(pooled_counts.size),
        "plot": str(out_path),
    }


def _group_by_replica(rows: list[Any]) -> dict[int, list[Any]]:
    grouped: dict[int, list[Any]] = {}
    for row in rows:
        grouped.setdefault(int(row.replica_idx), []).append(row)
    return grouped


def _make_gallery(rows: list[dict[str, Any]], out_path: Path) -> Path:
    picks = [r for r in rows if r.get("plot")]
    prefer = [
        ("confornet_phi", "chignolin"),
        ("confornet_phi", "cryptic"),
        ("confornet_phi", "mek1"),
        ("boltz2", "chignolin"),
    ]
    by_key = {(r["model"], r["target"]): r for r in picks}
    ordered = [by_key[key] for key in prefer if key in by_key]
    for r in picks:
        if r not in ordered:
            ordered.append(r)
    ordered = ordered[:4]
    if not ordered:
        raise RuntimeError("no diagnostic plots available for gallery")

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 10.0), constrained_layout=True)
    for ax, row in zip(axes.ravel(), ordered):
        img = plt.imread(row["plot"])
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(
            f"{row['model']}/{row['target']}  n={row['n_post_burnin']:,}  "
            f"kernels={row.get('n_frozen_kernels', 'n/a')}",
            fontsize=9,
        )
    for ax in axes.ravel()[len(ordered):]:
        ax.axis("off")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument(
        "--inventory",
        type=Path,
        default=None,
        help="JSON inventory with cells[].run_dir (used when --run-dir omitted)",
    )
    parser.add_argument("--plot-dir", type=Path, default=Path("outputs/analysis/fes_qc/sample_diag"))
    parser.add_argument("--gallery", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    repo = repo_root()

    cells: list[tuple[str, str, Path]] = []
    if args.run_dir is not None:
        run_dir = args.run_dir if args.run_dir.is_absolute() else repo / args.run_dir
        cells.append(("manual", run_dir.name, run_dir))
    elif args.inventory is not None:
        inv_path = args.inventory if args.inventory.is_absolute() else repo / args.inventory
        inventory = json.loads(inv_path.read_text())
        for cell in inventory.get("cells", []):
            if not cell.get("has_cv_dump"):
                continue
            run_dir = Path(cell["run_dir"])
            if not run_dir.is_absolute():
                run_dir = repo / run_dir
            cells.append((cell["model"], cell["target"], run_dir))
    else:
        parser.error("provide --run-dir or --inventory")

    plot_dir = args.plot_dir if args.plot_dir.is_absolute() else repo / args.plot_dir
    rows: list[dict[str, Any]] = []
    for model, target, run_dir in cells:
        info = _latest_dump(run_dir)
        if info is None:
            logger.warning("no dump for %s", run_dir)
            continue
        step, dump_path, dump = info
        out_path = plot_dir / model / target / f"sample_diagnostic_step{step}.png"
        logger.info("diagnostic %s/%s step=%s", model, target, step)
        try:
            meta = plot_sample_diagnostic(
                dump,
                dump_path=dump_path,
                step=step,
                model=model,
                target=target,
                out_path=out_path,
            )
            rows.append(meta)
            print(
                f"  {model}/{target}: samples={meta['n_post_burnin']:,} "
                f"kernels={meta['n_frozen_kernels']} bins={meta['occupied_bins_pooled']}/"
                f"{meta['occupied_bins_total']}"
            )
        except Exception as exc:
            logger.warning("failed %s/%s: %s", model, target, exc)

    if args.out_json is not None:
        out_json = args.out_json if args.out_json.is_absolute() else repo / args.out_json
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps({"cells": rows}, indent=2) + "\n")

    if args.gallery is not None and rows:
        gallery = args.gallery if args.gallery.is_absolute() else repo / args.gallery
        path = _make_gallery(rows, gallery)
        print(f"gallery: {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
