"""Unified pool download dispatcher."""

from __future__ import annotations

import argparse
import sys


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Download training pool data.")
    p.add_argument(
        "--source",
        choices=("torchmd", "protenix", "rcsb"),
        required=True,
        help="Pool corpus: torchmd trajectories, protenix tarball, or RCSB PDB IDs.",
    )
    p.add_argument("--verbose", "-v", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args, rest = build_parser().parse_known_args(argv)
    if args.source == "torchmd":
        from tps_cofolding.data.prep.download_torchmd import main as torchmd_main

        return int(torchmd_main(rest) or 0)
    if args.source == "rcsb":
        from tps_cofolding.data.prep.download_rcsb import main as rcsb_main

        return int(rcsb_main(rest) or 0)
    from tps_cofolding.data.prep.download_protenix import main as protenix_main

    return int(protenix_main(rest) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
