#!/usr/bin/env python3
"""Run Figure 4 trypsin funnel MetaD TPS+OPES study."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from tps_cofolding._deprecation import warn_deprecated

warn_deprecated(
    "scripts/paper_run_funnel_metad.py",
    replacement="tps-cofolding study replica-exchange",
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CAMPAIGN = REPO_ROOT / "data/campaigns/studies/funnel_metad_trypsin.yaml"
DEFAULT_OUTPUT = REPO_ROOT / "outputs/funnel_metad/benzamidine"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=DEFAULT_CAMPAIGN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--target", default="benzamidine")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--n-mc-steps", type=int, default=200)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cmd = [
        "pixi",
        "run",
        "tps-cofolding",
        "study",
        "funnel-metad",
        "trypsin",
        "--target",
        args.target,
        "--yaml",
        str(args.campaign),
        "--output",
        str(args.output.parent),
        "--n-mc-steps",
        str(args.n_mc_steps),
        "--device",
        args.device,
    ]
    print(" ".join(cmd))
    if args.dry_run:
        return 0
    return subprocess.call(cmd, cwd=REPO_ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
