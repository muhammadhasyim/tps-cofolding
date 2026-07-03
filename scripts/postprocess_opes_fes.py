#!/usr/bin/env python3
"""Post-process OPES kernel FES from a completed TPS+OPES run directory.

Use after ``eval_chignolin_hill_fes.py`` (or any driver that writes ``STATE`` /
``KERNELS`` and ``tps_terminal_ensemble.npz``) when FES finalization failed or
plots need regeneration.

Example::

    python scripts/postprocess_opes_fes.py \\
        --output outputs/chignolin_hill_fes/boltz2_amaro \\
        --target chignolin \\
        --cv-x d_asp3n_gly7o --cv-y d_asp3n_thr8o
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from tps_cofolding.evaluation.tps.opes_fes_estimate import postprocess_opes_kernel_fes_from_dir
from tps_cofolding.utils.runtime_env import configure_runtime_defaults

logger = logging.getLogger(__name__)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="TPS+OPES run directory")
    parser.add_argument("--target", default="chignolin", help="Target label for FES metadata")
    parser.add_argument("--cv-x", required=True, help="First OPES CV name")
    parser.add_argument("--cv-y", required=True, help="Second OPES CV name")
    parser.add_argument("--min-kernels", type=int, default=1, help="Minimum deposited kernels")
    parser.add_argument("--n-grid-points", type=int, default=80, help="Grid points per axis")
    parser.add_argument("--fes-grid-min", type=float, default=0.0, help="Fixed grid minimum (Å)")
    parser.add_argument("--fes-grid-max", type=float, default=20.0, help="Fixed grid maximum (Å)")
    parser.add_argument("--reference-fes", type=Path, default=None, help="Optional MD reference npz")
    parser.add_argument("--native-cv", type=float, nargs=2, default=None, metavar=("X", "Y"))
    parser.add_argument("--no-plots", action="store_true", help="Write npz only, skip PNGs")
    return parser


def main(argv: list[str] | None = None) -> None:
    configure_runtime_defaults()
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s  %(message)s",
    )
    axis = (float(args.fes_grid_min), float(args.fes_grid_max))
    native_cv = tuple(args.native_cv) if args.native_cv is not None else None
    result = postprocess_opes_kernel_fes_from_dir(
        args.output,
        target_name=str(args.target),
        cv_x=str(args.cv_x),
        cv_y=str(args.cv_y),
        cv_names=(str(args.cv_x), str(args.cv_y)),
        min_kernels=int(args.min_kernels),
        n_grid_points=int(args.n_grid_points),
        axis_x_bounds=axis,
        axis_y_bounds=axis,
        native_cv=native_cv,
        reference_fes=args.reference_fes,
        write_plots=not args.no_plots,
    )
    finite = result.fes_2d_kbt[np.isfinite(result.fes_2d_kbt)]
    min_f = float(finite.min()) if finite.size else float("nan")
    logger.info(
        "OPES kernel FES: n_kernels=%d min(F/kBT)=%.3f -> %s",
        result.n_kernels,
        min_f,
        args.output,
    )


if __name__ == "__main__":
    main()
