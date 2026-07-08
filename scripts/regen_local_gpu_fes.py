#!/usr/bin/env python3
"""Regenerate OPES kernel and sample-reweighted FES for all local GPU TPS runs.

For each run directory under ``outputs/chignolin_hill_fes``,
``outputs/tps_fes/ubiquitin``, and ``outputs/hero/mek1_fzc_7xlp`` that contains
PLUMED ``KERNELS`` / ``STATE`` artifacts:

1. **Kernel FES** — OPES kernel STATE (``postprocess_opes_kernel_fes_from_dir``).
2. **Sample FES** — reweighted terminal ensemble (``postprocess_opes_reweight_fes_from_dir``).

Example::

    python scripts/regen_local_gpu_fes.py
    python scripts/regen_local_gpu_fes.py --only hero/mek1_fzc_7xlp/opes_metad_60k
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path

import numpy as np

from tps_cofolding.evaluation.tps.opes_fes_estimate import (
    postprocess_opes_kernel_fes_from_dir,
    postprocess_opes_reweight_fes_from_dir,
)
from tps_cofolding.utils.runtime_env import configure_runtime_defaults

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[1]

LOCAL_PREFIXES = (
    "chignolin_hill_fes",
    "tps_fes/ubiquitin",
    "hero/mek1_fzc_7xlp",
)


def _is_local_gpu_run(rel: str) -> bool:
    if rel.startswith("chignolin_hill_fes"):
        return True
    if rel.startswith("hero/mek1_fzc_7xlp"):
        return True
    if rel.startswith("tps_fes/ubiquitin"):
        return True
    return False


@dataclass(frozen=True)
class RunSpec:
    rel_dir: str
    target: str
    cv_x: str
    cv_y: str
    native_cv: tuple[float, float] | None = None
    axis_bounds: tuple[float, float] | None = None
    reference_fes: Path | None = None


def _default_specs() -> list[RunSpec]:
    chig_ref = REPO / "outputs/torchmd_fes/chignolin/fes_d_asp3n_gly7o_d_asp3n_thr8o.npz"
    ubiq_ref = REPO / "outputs/ref_fes/ubiquitin/fes_rg_rmsd.npz"
    chig_axis = (0.0, 30.0)
    chig_native = (6.856, 3.127)
    ubiq_native = (1.1634, 0.0)
    hero_cvs = ("ligand_rmsd", "ligand_pocket_dist")

    specs: list[RunSpec] = []
    outputs = REPO / "outputs"
    if not outputs.is_dir():
        return specs
    for state_path in sorted(outputs.rglob("KERNELS")) + sorted(outputs.rglob("STATE")):
        run_dir = state_path.parent
        rel = str(run_dir.relative_to(outputs))
        if not _is_local_gpu_run(rel):
            continue
        if rel.endswith("/viz") or "/viz/" in rel:
            continue
        if any(s.rel_dir == rel for s in specs):
            continue
        if not _has_opes_state(run_dir):
            continue

        if rel.startswith("chignolin_hill_fes"):
            specs.append(
                RunSpec(
                    rel_dir=rel,
                    target="chignolin",
                    cv_x="d_asp3n_gly7o",
                    cv_y="d_asp3n_thr8o",
                    native_cv=chig_native,
                    axis_bounds=chig_axis,
                    reference_fes=chig_ref if chig_ref.is_file() else None,
                ),
            )
        elif rel.startswith("tps_fes/ubiquitin"):
            specs.append(
                RunSpec(
                    rel_dir=rel,
                    target="ubiquitin",
                    cv_x="rg",
                    cv_y="rmsd",
                    native_cv=ubiq_native,
                    axis_bounds=None,
                    reference_fes=ubiq_ref if ubiq_ref.is_file() else None,
                ),
            )
        elif rel.startswith("hero/mek1_fzc_7xlp"):
            specs.append(
                RunSpec(
                    rel_dir=rel,
                    target="mek1_fzc_7xlp",
                    cv_x=hero_cvs[0],
                    cv_y=hero_cvs[1],
                    native_cv=None,
                    axis_bounds=None,
                    reference_fes=None,
                ),
            )
    return sorted(specs, key=lambda s: s.rel_dir)


def _has_opes_state(run_dir: Path) -> bool:
    for name in ("KERNELS", "STATE", "opes_state.dat"):
        path = run_dir / name
        if path.is_file() and path.stat().st_size > 0:
            return True
    return False


def _cv_names_from_ensemble(run_dir: Path, spec: RunSpec) -> tuple[str, str]:
    ens = run_dir / "tps_terminal_ensemble.npz"
    if ens.is_file():
        try:
            data = np.load(ens)
            if "cv_names" in data.files:
                names = [str(x) for x in np.asarray(data["cv_names"]).tolist()]
                if len(names) >= 2:
                    return names[0], names[1]
        except Exception:
            pass
    return spec.cv_x, spec.cv_y


def _regen_one(spec: RunSpec, *, min_kernels: int, n_grid_points: int, skip_reweight: bool) -> dict[str, str]:
    run_dir = REPO / "outputs" / spec.rel_dir
    cv_x, cv_y = _cv_names_from_ensemble(run_dir, spec)
    status: dict[str, str] = {"kernel": "pending", "reweight": "pending"}

    kwargs: dict = {
        "target_name": spec.target,
        "cv_x": cv_x,
        "cv_y": cv_y,
        "cv_names": (cv_x, cv_y),
        "min_kernels": min_kernels,
        "n_grid_points": n_grid_points,
        "native_cv": spec.native_cv,
        "reference_fes": spec.reference_fes,
        "write_plots": True,
    }
    if spec.axis_bounds is not None:
        kwargs["axis_x_bounds"] = spec.axis_bounds
        kwargs["axis_y_bounds"] = spec.axis_bounds

    try:
        kernel = postprocess_opes_kernel_fes_from_dir(run_dir, **kwargs)
        finite = kernel.fes_2d_kbt[np.isfinite(kernel.fes_2d_kbt)]
        min_f = float(finite.min()) if finite.size else float("nan")
        status["kernel"] = f"ok n_kernels={kernel.n_kernels} min(F/kBT)={min_f:.3f}"
    except Exception as exc:
        status["kernel"] = f"FAIL: {exc}"
        logger.exception("Kernel FES failed for %s", spec.rel_dir)

    if skip_reweight:
        status["reweight"] = "skipped"
        return status

    rw_kwargs = {
        "target_name": spec.target,
        "cv_x": cv_x,
        "cv_y": cv_y,
        "cv_names": (cv_x, cv_y),
        "native_cv": spec.native_cv,
        "reference_fes": spec.reference_fes,
        "write_plots": True,
    }
    if spec.axis_bounds is not None:
        axis = np.linspace(spec.axis_bounds[0], spec.axis_bounds[1], n_grid_points)
        rw_kwargs["axis_x"] = axis
        rw_kwargs["axis_y"] = axis

    try:
        reweight = postprocess_opes_reweight_fes_from_dir(run_dir, **rw_kwargs)
        finite = reweight.fes_2d_kbt[np.isfinite(reweight.fes_2d_kbt)]
        min_f = float(finite.min()) if finite.size else float("nan")
        status["reweight"] = f"ok n_samples={reweight.n_kernels} min(F/kBT)={min_f:.3f}"
    except Exception as exc:
        status["reweight"] = f"FAIL: {exc}"
        logger.warning("Sample reweight FES failed for %s: %s", spec.rel_dir, exc)

    return status


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        help="Restrict to output subpaths (glob), e.g. hero/mek1_fzc_7xlp/opes_metad_60k",
    )
    parser.add_argument("--min-kernels", type=int, default=1)
    parser.add_argument("--n-grid-points", type=int, default=80)
    parser.add_argument("--skip-reweight", action="store_true")
    parser.add_argument("--list", action="store_true", help="List discovered runs and exit")
    return parser


def main(argv: list[str] | None = None) -> None:
    configure_runtime_defaults()
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    specs = _default_specs()
    if args.only:
        patterns = args.only
        specs = [s for s in specs if any(fnmatch(s.rel_dir, p) for p in patterns)]

    if args.list:
        for spec in specs:
            print(spec.rel_dir)
        return

    logger.info("Regenerating FES for %d local GPU run(s)", len(specs))
    ok_kernel = ok_reweight = fail = 0
    for spec in specs:
        logger.info("=== %s ===", spec.rel_dir)
        status = _regen_one(
            spec,
            min_kernels=int(args.min_kernels),
            n_grid_points=int(args.n_grid_points),
            skip_reweight=bool(args.skip_reweight),
        )
        logger.info("  kernel:   %s", status["kernel"])
        logger.info("  reweight: %s", status["reweight"])
        if status["kernel"].startswith("ok"):
            ok_kernel += 1
        else:
            fail += 1
        if status["reweight"].startswith("ok"):
            ok_reweight += 1

    logger.info(
        "Done: kernel ok=%d reweight ok=%d kernel fail=%d (of %d runs)",
        ok_kernel,
        ok_reweight,
        fail,
        len(specs),
    )


if __name__ == "__main__":
    main()
