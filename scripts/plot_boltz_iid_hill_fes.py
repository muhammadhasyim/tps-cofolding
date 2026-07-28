#!/usr/bin/env python3
"""Histogram FES on Hill CVs from unbiased Boltz i.i.d. ``cv_samples.npy``.

Expects columns ``[d_asp3n_gly7o, d_asp3n_thr8o, ...]`` in Å (same order as
the chignolin study bias CVs).

Usage:
  pixi run python scripts/plot_boltz_iid_hill_fes.py \\
      -i outputs/boltz_iid/chignolin_hill_cuda0 \\
      -o outputs/boltz_iid/chignolin_hill_cuda0/hill_fes
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _fes_from_hist2d(
    x: np.ndarray,
    y: np.ndarray,
    *,
    grid_min: tuple[float, float],
    grid_max: tuple[float, float],
    n_bins: tuple[int, int],
    kbt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, xedges, yedges = np.histogram2d(
        x,
        y,
        bins=n_bins,
        range=[[grid_min[0], grid_max[0]], [grid_min[1], grid_max[1]]],
    )
    # Transpose so imshow rows = y
    prob = h.T.astype(np.float64)
    prob = prob / max(prob.sum(), 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        fes = -np.log(np.maximum(prob, 0.0))
    finite = np.isfinite(fes)
    if finite.any():
        fes = fes - np.min(fes[finite])
        fes = np.where(finite, fes, np.nan)
    else:
        fes = np.zeros_like(prob)
    # Convert nat -> kBT units already ( -ln p ); keep as F/kBT
    _ = kbt
    xc = 0.5 * (xedges[:-1] + xedges[1:])
    yc = 0.5 * (yedges[:-1] + yedges[1:])
    return xc, yc, fes


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-i", "--input-dir", type=Path, required=True)
    p.add_argument("-o", "--output-dir", type=Path, required=True)
    p.add_argument("--grid-min", type=float, nargs=2, default=[0.0, 0.0])
    p.add_argument("--grid-max", type=float, nargs=2, default=[50.0, 50.0])
    p.add_argument("--n-bins", type=int, nargs=2, default=[100, 100])
    p.add_argument("--kbt", type=float, default=2.4943398)
    p.add_argument("--vmax", type=float, default=25.0)
    args = p.parse_args(argv)

    in_dir = args.input_dir.expanduser().resolve()
    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cvs_path = in_dir / "cv_samples.npy"
    if not cvs_path.is_file():
        raise FileNotFoundError(cvs_path)
    cvs = np.load(cvs_path)
    if cvs.ndim != 2 or cvs.shape[1] < 2:
        raise ValueError(f"expected (N, >=2) CV array; got {cvs.shape}")

    names = ["d_asp3n_gly7o", "d_asp3n_thr8o"]
    summary_path = in_dir / "iid_cv_summary.json"
    if summary_path.is_file():
        meta = json.loads(summary_path.read_text(encoding="utf-8"))
        stored = meta.get("cv_names") or []
        if len(stored) >= 2:
            names = [str(stored[0]), str(stored[1])]

    x = cvs[:, 0]
    y = cvs[:, 1]
    xc, yc, fes = _fes_from_hist2d(
        x,
        y,
        grid_min=(float(args.grid_min[0]), float(args.grid_min[1])),
        grid_max=(float(args.grid_max[0]), float(args.grid_max[1])),
        n_bins=(int(args.n_bins[0]), int(args.n_bins[1])),
        kbt=float(args.kbt),
    )

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    extent = [
        float(args.grid_min[0]),
        float(args.grid_max[0]),
        float(args.grid_min[1]),
        float(args.grid_max[1]),
    ]
    im = ax.imshow(
        fes,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap="viridis",
        vmin=0.0,
        vmax=float(args.vmax),
        interpolation="nearest",
    )
    ax.scatter(x, y, s=2, c="white", alpha=0.15, linewidths=0)
    ax.set_xlabel(names[0])
    ax.set_ylabel(names[1])
    ax.set_title(f"Boltz i.i.d. histogram FES  n={cvs.shape[0]}")
    fig.colorbar(im, ax=ax, label=r"$F/k_BT$")
    fig.tight_layout()
    png = out_dir / "iid_hill_fes.png"
    fig.savefig(png, dpi=160)
    plt.close(fig)

    np.savez_compressed(
        out_dir / "iid_hill_fes.npz",
        grid_x=xc,
        grid_y=yc,
        fes_kbt=fes,
        n_samples=np.asarray([cvs.shape[0]]),
    )
    (out_dir / "iid_hill_fes_summary.json").write_text(
        json.dumps(
            {
                "n_samples": int(cvs.shape[0]),
                "cv_names": names,
                "grid_min": list(map(float, args.grid_min)),
                "grid_max": list(map(float, args.grid_max)),
                "png": str(png),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"wrote {png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
