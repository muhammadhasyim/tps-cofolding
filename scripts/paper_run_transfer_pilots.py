#!/usr/bin/env python3
"""Run Figure 6 transfer pilots (kinase DFG-in/out, cryptic apo/holo)."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PILOT_DIR = REPO_ROOT / "data/benchmarks/pilot"
DEFAULT_CAMPAIGN = REPO_ROOT / "data/campaigns/eval/mdd_tps_boltz_eval.yaml"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "outputs/paper/pilot")
    parser.add_argument("--campaign", type=Path, default=DEFAULT_CAMPAIGN)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--n-mc-steps", type=int, default=200)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    manifests = sorted(PILOT_DIR.glob("*.yaml"))
    for manifest in manifests:
        out = args.output_root / manifest.stem
        cmd = [
            "pixi",
            "run",
            "tps-cofolding",
            "suite",
            "baseline",
            "enhanced",
            "--manifest",
            str(manifest),
            "--yaml",
            str(args.campaign),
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
