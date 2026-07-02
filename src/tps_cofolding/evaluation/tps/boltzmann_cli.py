"""Shared Boltzmann-sampling CLI arguments for eval drivers."""

from __future__ import annotations

import argparse
from pathlib import Path


def add_boltzmann_cli_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--backend",
        choices=("boltz2", "decaf_boltz1", "protenix"),
        default=None,
        help="Cofolding backend (default: boltz2 or legacy --kernel boltz)",
    )
    parser.add_argument(
        "--energy-backend",
        choices=("auto", "none", "amber_gb", "gb99dms", "amaro"),
        default="auto",
        help="Physical energy for Boltzmann-sampling Metropolis (default: auto)",
    )
    parser.add_argument(
        "--energy-artifact",
        type=Path,
        default=None,
        help="Baked Amber/GB99dms .pt artifact",
    )
    parser.add_argument(
        "--amaro-checkpoint",
        type=Path,
        default=None,
        help="Optional local AMARO checkpoint (heavy-atom backends)",
    )
