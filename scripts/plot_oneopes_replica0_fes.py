#!/usr/bin/env python3
"""Plot replica-0 OPES-reweighted 1D FES from a completed OneOPES study directory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--study-dir",
        type=Path,
        required=True,
        help="Directory containing replica0_reweight_fes.json",
    )
    parser.add_argument(
        "--cv-label",
        default=None,
        help="Axis label (default: read cv_index from JSON)",
    )
    parser.add_argument("--output", type=Path, default=None, help="PNG path (default: study-dir/fes_replica0.png)")
    args = parser.parse_args(argv)

    fes_path = args.study_dir / "replica0_reweight_fes.json"
    if not fes_path.is_file():
        raise FileNotFoundError(fes_path)

    data = json.loads(fes_path.read_text(encoding="utf-8"))
    grid = np.asarray(data["grid_cv"], dtype=np.float64)
    fes_kbt = np.asarray(data["fes_kbt"], dtype=np.float64)
    cv_index = int(data.get("cv_index", 0))
    label = args.cv_label or f"cv[{cv_index}]"

    out = args.output or (args.study_dir / "fes_replica0.png")
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5.5, 3.8), constrained_layout=True)
    ax.plot(grid, fes_kbt, lw=2.0, color="C0")
    ax.set_xlabel(label)
    ax.set_ylabel(r"$F / k_{\mathrm{B}}T$ (OPES reweighted)")
    ax.set_title(
        f"Replica 0  n={data.get('n_samples')}  ESS={data.get('effective_sample_size', 0):.1f}",
    )
    ax.grid(alpha=0.3)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
