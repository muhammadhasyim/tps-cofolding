#!/usr/bin/env python3
"""Offline bake helper for Amber/GB99dms energy artifacts.

Runtime TPS Boltzmann sampling loads pre-baked ``.pt`` files from
``data/energy_artifacts/``. Baking requires OpenMM and a Boltz all-atom
topology; keep that dependency in the sibling ``cofolding-boltzmann`` repo.

Examples
--------
Copy pre-baked TorchMD Amber artifacts (no OpenMM)::

    python scripts/bake_energy_artifacts.py copy-torchmd-amber \\
        --source /path/to/cofolding-boltzmann/cache/torchmd_amber

Bake GB99dms parameters for one target (OpenMM env in cofolding-boltzmann)::

    cd ../cofolding-boltzmann
    python -m genai_tps.scripts.bake_gb99dms_params --target ubiquitin \\
        --output ../tps-cofolding/data/energy_artifacts/gb99dms/ubiquitin.pt

This wrapper documents the expected output layout; GB99dms baking is delegated
to the monorepo baker until a target-specific topology hook is wired here.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from tps_cofolding.paths import repo_root


def _copy_torchmd_amber(source: Path, dest: Path) -> int:
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    for src in sorted(source.glob("*.pt")):
        shutil.copy2(src, dest / src.name)
        n += 1
    return n


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    copy_p = sub.add_parser("copy-torchmd-amber", help="Copy monorepo torchmd_amber *.pt files")
    copy_p.add_argument(
        "--source",
        type=Path,
        default=Path("/scratch/mh7373/cofolding-boltzmann/cache/torchmd_amber"),
        help="Directory with pre-baked TorchMD Amber .pt files",
    )
    copy_p.add_argument(
        "--dest",
        type=Path,
        default=repo_root() / "data/energy_artifacts/torchmd_amber",
        help="Destination under this repo",
    )

    doc_p = sub.add_parser("gb99dms-instructions", help="Print GB99dms bake instructions")
    doc_p.add_argument("--target", default="ubiquitin")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.command == "copy-torchmd-amber":
        if not args.source.is_dir():
            print(f"source directory not found: {args.source}", file=sys.stderr)
            return 1
        n = _copy_torchmd_amber(args.source, args.dest)
        print(f"Copied {n} artifact(s) to {args.dest}")
        return 0
    if args.command == "gb99dms-instructions":
        target = str(args.target)
        out = repo_root() / "data/energy_artifacts/gb99dms" / f"{target}.pt"
        print(
            "GB99dms artifacts are baked offline with OpenMM in cofolding-boltzmann.\n"
            f"Expected output: {out}\n"
            "Run from cofolding-boltzmann (adjust module path to your checkout):\n"
            f"  python -m genai_tps.scripts.bake_gb99dms_params --target {target} "
            f"--output {out}\n"
            "Then verify with:\n"
            f"  python -c \"from tps_cofolding.physics.torchmd_amber.gb99dms_params "
            f"import TorchGB99dmsParams; TorchGB99dmsParams.load('{out}')\""
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
