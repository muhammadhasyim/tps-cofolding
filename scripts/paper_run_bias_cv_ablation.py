#!/usr/bin/env python3
"""Run bias-CV ablation (generic vs rmsd_to_{state}) for trypsin/benzamidine."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from tps_cofolding._deprecation import warn_deprecated

warn_deprecated(
    "scripts/paper_run_bias_cv_ablation.py",
    replacement="tps-cofolding study replica-exchange",
)

REPO_ROOT = Path(__file__).resolve().parents[1]

ARMS = (
    {
        "name": "ligand_rmsd",
        "manifest": REPO_ROOT / "data/benchmarks/ablations/ablation_trypsin_ligand_rmsd_cv.yaml",
        "campaign": REPO_ROOT / "data/campaigns/ablations/trypsin_ligand_rmsd.yaml",
    },
    {
        "name": "rmsd_to_bound",
        "manifest": REPO_ROOT / "data/benchmarks/ablations/ablation_trypsin_rmsd_to_bound_cv.yaml",
        "campaign": REPO_ROOT / "data/campaigns/ablations/trypsin_rmsd_to_bound.yaml",
    },
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "outputs/paper/ablations")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--n-mc-steps", type=int, default=200)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    for arm in ARMS:
        out = args.output_root / arm["name"]
        cmd = [
            "pixi",
            "run",
            "tps-cofolding",
            "suite",
            "baseline",
            "enhanced",
            "--manifest",
            str(arm["manifest"]),
            "--yaml",
            str(arm["campaign"]),
            "--output",
            str(out),
            "--n-mc-steps",
            str(args.n_mc_steps),
            "--device",
            args.device,
        ]
        print(" ".join(cmd))
        if not args.dry_run:
            code = subprocess.call(cmd, cwd=REPO_ROOT)
            if code != 0:
                return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
