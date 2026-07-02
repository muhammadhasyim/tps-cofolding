"""Export Boltz YAMLs from RCSB PDB IDs."""

from __future__ import annotations

import argparse


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv or [])
    return 0


__all__ = ["main"]
