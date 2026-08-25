#!/usr/bin/env python3
"""Run Figure 1 hero MEK1/FZC (7XLP) enhanced TPS+OPES."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from tps_cofolding._deprecation import warn_deprecated

warn_deprecated(
    "scripts/paper_run_hero.py",
    replacement="tps-cofolding study replica-exchange",
)

REPO_ROOT = Path(__file__).resolve().parents[1]
HERO_MANIFEST = REPO_ROOT / "data/benchmarks/hero/mek1_fzc_7xlp.yaml"
HERO_CAMPAIGN = REPO_ROOT / "data/campaigns/studies/hero_mek1_fzc_7xlp.yaml"
DEFAULT_OUTPUT = REPO_ROOT / "outputs/paper/hero/mek1_fzc_7xlp"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--n-mc-steps", type=int, default=400)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cmd = [
        "pixi",
        "run",
        "tps-cofolding",
        "suite",
        "baseline",
        "enhanced",
        "--manifest",
        str(HERO_MANIFEST),
        "--yaml",
        str(HERO_CAMPAIGN),
        "--output",
        str(args.output),
        "--target",
        "mek1_fzc_7xlp",
        "--n-mc-steps",
        str(args.n_mc_steps),
        "--device",
        args.device,
        "--cv-x",
        "rmsd_to_bound",
        "--cv-y",
        "ligand_contacts",
    ]
    print(" ".join(cmd))
    if args.dry_run:
        return 0
    return subprocess.call(cmd, cwd=REPO_ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
