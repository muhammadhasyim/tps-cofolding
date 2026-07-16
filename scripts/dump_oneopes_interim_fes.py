#!/usr/bin/env python3
"""Dump interim replica-0 FES / Ramachandran from a OneOPES checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from tps_cofolding.evaluation.tps.oneopes_fes import (
    Replica0Sample,
    compute_replica0_reweight_fes,
)


def _load_samples(checkpoint_dir: Path) -> tuple[list[Replica0Sample], int]:
    latest = checkpoint_dir / "LATEST"
    if not latest.is_file():
        raise FileNotFoundError(f"Missing {latest}")
    gen = latest.read_text().strip()
    state_path = checkpoint_dir / gen / "rank_000" / "state.pt"
    if not state_path.is_file():
        raise FileNotFoundError(state_path)
    st = torch.load(state_path, map_location="cpu", weights_only=False)
    raw = st.get("replica0_samples") or []
    samples: list[Replica0Sample] = []
    for item in raw:
        if isinstance(item, Replica0Sample):
            samples.append(item)
        elif isinstance(item, dict):
            samples.append(
                Replica0Sample(
                    mc_step=int(item["mc_step"]),
                    cv=tuple(float(v) for v in item["cv"]),
                    explore_bias_kbt=float(item["explore_bias_kbt"]),
                ),
            )
    return samples, int(st.get("completed_round", 0))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        required=True,
        help="Study checkpoints/ directory",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--cv-index", type=int, default=0, help="Reweight CV index (0=phi, 1=psi for alanine)")
    parser.add_argument("--sigma", type=float, default=0.2)
    parser.add_argument("--grid-min", type=float, default=-3.14)
    parser.add_argument("--grid-max", type=float, default=3.14)
    parser.add_argument("--n-bins", type=int, default=100)
    args = parser.parse_args(argv)

    samples, completed_round = _load_samples(args.checkpoint_dir)
    out = args.output_dir or args.checkpoint_dir.parent
    out.mkdir(parents=True, exist_ok=True)

    summary = {
        "completed_round": completed_round,
        "n_replica0_samples": len(samples),
    }
    if not samples:
        summary_path = out / "interim_fes_status.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"No replica-0 samples yet at round {completed_round}; wrote {summary_path}")
        return 0

    fes = compute_replica0_reweight_fes(
        samples,
        cv_index=args.cv_index,
        kbt=2.4943398,
        sigma=args.sigma,
        grid_min=args.grid_min,
        grid_max=args.grid_max,
        n_bins=args.n_bins,
    )

    def _json_default(obj: object) -> object:
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.floating, np.integer)):
            return obj.item()
        raise TypeError(f"not JSON serializable: {type(obj)!r}")

    fes_path = out / "interim_replica0_reweight_fes.json"
    fes_path.write_text(
        json.dumps(fes, indent=2, default=_json_default),
        encoding="utf-8",
    )

    grid = np.asarray(fes["grid_cv"], dtype=np.float64)
    fes_kbt = np.asarray(fes["fes_kbt"], dtype=np.float64)
    fig, ax = plt.subplots(figsize=(5.5, 3.8), constrained_layout=True)
    ax.plot(grid, fes_kbt, lw=2.0, color="C0")
    ax.set_xlabel(f"cv[{args.cv_index}]")
    ax.set_ylabel(r"$F / k_{\mathrm{B}}T$ (OPES reweighted)")
    ax.set_title(
        f"Interim replica-0  round={completed_round}  "
        f"n={fes.get('n_samples')}  ESS={fes.get('effective_sample_size', 0):.1f}",
    )
    ax.grid(alpha=0.3)
    png_path = out / "interim_fes_replica0.png"
    fig.savefig(png_path, dpi=160)
    plt.close(fig)

    if samples and len(samples[0].cv) >= 2:
        phi = np.asarray([s.cv[0] for s in samples], dtype=np.float64)
        psi = np.asarray([s.cv[1] for s in samples], dtype=np.float64)
        fig2, ax2 = plt.subplots(figsize=(5, 5), constrained_layout=True)
        ax2.hist2d(phi, psi, bins=36, cmap="magma")
        ax2.set_xlabel(r"$\phi$ (rad)")
        ax2.set_ylabel(r"$\psi$ (rad)")
        ax2.set_title(f"Replica-0 samples round={completed_round} n={len(samples)}")
        ram_path = out / "interim_ramachandran_replica0.png"
        fig2.savefig(ram_path, dpi=160)
        plt.close(fig2)
        print(f"Wrote {ram_path}")

    summary.update({"fes_json": str(fes_path), "fes_png": str(png_path)})
    status_path = out / "interim_fes_status.json"
    status_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {fes_path}")
    print(f"Wrote {png_path}")
    print(f"Wrote {status_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
