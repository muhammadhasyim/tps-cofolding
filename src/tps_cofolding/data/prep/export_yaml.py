"""Export Boltz YAML from Protenix bioassemblies or RCSB PDB IDs."""

from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Export Boltz-2 prediction YAMLs.")
    p.add_argument(
        "--from",
        dest="from_source",
        choices=("protenix", "rcsb", "plinder"),
        required=True,
        help="Source format for YAML export.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args, rest = build_parser().parse_known_args(argv)
    if args.from_source == "protenix":
        from tps_cofolding.data.prep.export_yaml_protenix import main as protenix_main

        return int(protenix_main(rest) or 0)
    if args.from_source == "plinder":
        from tps_cofolding.data.prep.export_yaml_plinder import main as plinder_main

        return int(plinder_main(rest) or 0)
    from tps_cofolding.data.prep.export_yaml_rcsb import main as rcsb_main

    return int(rcsb_main(rest) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
