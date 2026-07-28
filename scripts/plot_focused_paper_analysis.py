#!/usr/bin/env python3
"""Batch FES/coverage-vs-NFE analysis for the focused paper campaign."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from tps_cofolding.paths import repo_root


def _load_coverage(report_path: Path) -> list[dict]:
    if not report_path.is_file():
        return []
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    return list(payload.get("cells") or [])


def plot_coverage_vs_nfe(cells: list[dict], out_png: Path) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    for sampler, marker in (("iid", "o"), ("opes", "s"), ("opes_pt", "^")):
        subset = [c for c in cells if c.get("sampler") == sampler]
        xs = [float(c.get("n_model_forwards") or 0) for c in subset]
        ys = [
            float(
                c.get("cv_bin_occupancy")
                or c.get("grid_coverage_fraction")
                or 0.0
            )
            for c in subset
        ]
        if xs:
            ax.scatter(xs, ys, label=sampler, marker=marker, alpha=0.7)
    ax.set_xlabel("NFE (denoiser forwards)")
    ax.set_ylabel("Coverage (grid / CV occupancy)")
    ax.set_title("Focused paper: coverage vs NFE")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_by_target(cells: list[dict], out_png: Path) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    targets = sorted({str(c.get("target")) for c in cells if c.get("target")})
    fig, axes = plt.subplots(1, max(1, len(targets)), figsize=(4 * max(1, len(targets)), 4))
    if len(targets) == 1:
        axes = [axes]
    for ax, target in zip(axes, targets, strict=False):
        subset = [c for c in cells if c.get("target") == target]
        for sampler, color in (("iid", "C0"), ("opes", "C1"), ("opes_pt", "C2")):
            pts = [c for c in subset if c.get("sampler") == sampler]
            xs = [float(c.get("n_model_forwards") or 0) for c in pts]
            ys = [
                float(c.get("grid_coverage_fraction") or c.get("cv_bin_occupancy") or 0)
                for c in pts
            ]
            if xs:
                ax.scatter(xs, ys, label=sampler, color=color, alpha=0.8)
        ax.set_title(target)
        ax.set_xlabel("NFE")
        ax.set_ylabel("Coverage")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--campaign-root",
        type=Path,
        default=Path("outputs/focused_paper"),
    )
    parser.add_argument(
        "--coverage-json",
        type=Path,
        default=Path("outputs/focused_paper/analysis/coverage_report.json"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/focused_paper/analysis"),
    )
    args = parser.parse_args()
    root = repo_root()
    report_path = args.coverage_json if args.coverage_json.is_absolute() else root / args.coverage_json
    if not report_path.is_file():
        import subprocess

        subprocess.check_call(
            [
                "pixi",
                "run",
                "--frozen",
                "python",
                "scripts/conformational_coverage_report.py",
                "--root",
                str(args.campaign_root),
                "--out-json",
                str(report_path),
            ],
            cwd=str(root),
        )
    cells = _load_coverage(report_path)
    out_dir = args.out_dir if args.out_dir.is_absolute() else root / args.out_dir
    plot_coverage_vs_nfe(cells, out_dir / "coverage_vs_nfe.png")
    plot_by_target(cells, out_dir / "coverage_vs_nfe_by_target.png")
    summary = {
        "n_cells": len(cells),
        "report": str(report_path),
        "figures": [
            str(out_dir / "coverage_vs_nfe.png"),
            str(out_dir / "coverage_vs_nfe_by_target.png"),
        ],
    }
    (out_dir / "analysis_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
