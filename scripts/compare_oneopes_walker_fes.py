#!/usr/bin/env python3
"""Overlay two replica-0 OPES-reweighted 1D FES curves (e.g. 1 vs W walkers)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return (
        np.asarray(data["grid_cv"], dtype=np.float64),
        np.asarray(data["fes_kbt"], dtype=np.float64),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--left-label", default="1 walker")
    parser.add_argument("--right-label", default="W walkers")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    gx, gy = _load(args.left)
    rx, ry = _load(args.right)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.0, 4.0), constrained_layout=True)
    ax.plot(gx, gy, lw=2.0, label=args.left_label)
    ax.plot(rx, ry, lw=2.0, ls="--", label=args.right_label)
    ax.set_xlabel("CV")
    ax.set_ylabel(r"$F / k_{\mathrm{B}}T$")
    ax.set_title("OPES-reweighted FES agreement")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)

    # L2 on shared grid (interpolate right onto left)
    if gx.shape == rx.shape and np.allclose(gx, rx):
        diff = gy - ry
    else:
        ry_i = np.interp(gx, rx, ry)
        diff = gy - ry_i
    rmse = float(np.sqrt(np.mean(diff**2)))
    left_range = float(np.max(gy) - np.min(gy))
    right_range = float(np.max(ry) - np.min(ry))
    if left_range < 1e-6 and right_range < 1e-6:
        print(
            "WARNING: both FES curves are flat (range < 1e-6); "
            "check cv_index / OPES deposition (pace vs n_rounds)",
        )
    print(f"RMSE(F/kBT) between curves: {rmse:.4f}")
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
