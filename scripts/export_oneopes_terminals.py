#!/usr/bin/env python3
"""Export OneOPES checkpoint terminals to ``tps_terminal_ensemble.npz`` + ``samples.parquet``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tps_cofolding.evaluation.tps.terminal_ensemble_export import export_oneopes_terminals


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        required=True,
        help="Study checkpoints/ directory containing LATEST",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Write artifacts here (default: parent of checkpoints/)",
    )
    parser.add_argument(
        "--campaign-yaml",
        type=Path,
        default=None,
        help="Campaign YAML for stored CV column names",
    )
    parser.add_argument(
        "--generation",
        type=str,
        default=None,
        help="Explicit checkpoint generation id (default: LATEST)",
    )
    parser.add_argument("--kbt0", type=float, default=None, help="Base kBT for reweighting")
    parser.add_argument(
        "--tempering-mode",
        type=str,
        default=None,
        help="Override tempering mode for reweighting",
    )
    parser.add_argument(
        "--partial",
        action="store_true",
        help="Mark ensemble NPZ as partial (crash-recovery snapshot)",
    )
    parser.add_argument(
        "--no-compress",
        action="store_true",
        help="Write uncompressed NPZ (faster for large ensembles)",
    )
    args = parser.parse_args(argv)

    summary = export_oneopes_terminals(
        args.checkpoint_dir,
        output_dir=args.output_dir,
        campaign_yaml=args.campaign_yaml,
        kbt0=args.kbt0,
        tempering_mode=args.tempering_mode,
        partial=bool(args.partial),
        compress=not args.no_compress,
        generation=args.generation,
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary.get("n_samples", 0) >= 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
