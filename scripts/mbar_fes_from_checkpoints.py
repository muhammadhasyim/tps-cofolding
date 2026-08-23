#!/usr/bin/env python3
"""Rebuild a pooled free-energy surface with MBAR, after the run has finished.

The sampler archives everything the estimator needs -- four path statistics per
sample, the resolved rung ladder, and a bias snapshot per epoch -- so the
estimator itself can be re-run at will. That matters because the epoch
partition is an analysis choice, not a sampling one. Grouping snapshots more
coarsely trades resolution of the bias history for samples per state, and the
right trade-off is not knowable while the run is going.

``--epoch-group 0`` collapses every snapshot into one state per rung, which is
the freeze-then-static reading and the right choice when deposition was
stopped. Larger values group that many consecutive snapshots per state.

Example::

    pixi run python scripts/mbar_fes_from_checkpoints.py \\
        outputs/focused_paper_prod/boltz2/chignolin/score_pt \\
        --epoch-group 4 --cv-index 0

Read :mod:`tps_cofolding.evaluation.tps.mbar_states` for the estimator and
:mod:`tps_cofolding.evaluation.tps.bias_epochs` for when epoch states are
valid at all.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from tps_cofolding.evaluation.tps.bias_epochs import (
    adiabaticity_report,
    assign_sample_epochs,
    discover_bias_epochs,
    epoch_bias_kbt_fn,
)
from tps_cofolding.evaluation.tps.oneopes_fes import (
    filter_replica_samples,
    write_pooled_reweight_fes,
)

logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_NAME = "all_replicas_mbar_fes.json"
_STEP_RE = re.compile(r"step_0*(\d+)")


def _newest_cv_dump(run_dir: Path) -> tuple[int, Path]:
    """Locate the most advanced generation's pooled CV dump."""
    checkpoint_root = Path(run_dir) / "checkpoints"
    candidates: list[tuple[int, Path]] = []
    if checkpoint_root.is_dir():
        for child in checkpoint_root.iterdir():
            match = _STEP_RE.search(child.name)
            dump = child / "all_replicas_cv_dump.json"
            if match and child.is_dir() and dump.is_file():
                candidates.append((int(match.group(1)), dump))
    if not candidates:
        raise FileNotFoundError(
            f"no all_replicas_cv_dump.json under {checkpoint_root}",
        )
    return max(candidates, key=lambda item: item[0])


def _grouped_epochs(labels: np.ndarray, group: int) -> np.ndarray:
    """Merge consecutive epochs ``group`` at a time; ``0`` merges them all."""
    if int(group) <= 0:
        return np.zeros_like(labels)
    if int(group) == 1:
        return labels
    return labels // int(group)


def rebuild_mbar_fes(
    run_dir: Path | str,
    *,
    out_path: Path | str | None = None,
    cv_index: int = 0,
    kbt: float = 1.0,
    sigma: float = 0.2,
    grid_min: float = -3.14,
    grid_max: float = 3.14,
    n_bins: int = 100,
    burnin_fraction: float = 0.1,
    period: float | None = None,
    epoch_group: int = 1,
    replica_ladder: Sequence[dict[str, Any]] | None = None,
    max_replica: int | None = None,
) -> dict[str, Any]:
    """Solve MBAR over a finished run's samples and write the surface.

    Parameters
    ----------
    run_dir :
        Run root, the directory holding ``checkpoints/`` and ``bias_epochs/``.
    epoch_group :
        Archived snapshots per MBAR state. ``1`` keeps them separate, ``0``
        collapses them into a single static bias per rung.
    replica_ladder :
        Overrides the ladder recorded in the dump. Supply this only when
        reanalysing a run that predates the recorded ladder and the resolved
        ``(gamma, c)`` is known from elsewhere.
    max_replica :
        If set, keep only samples with ``replica_idx <= max_replica`` and
        truncate ``replica_ladder`` to the same cold-window prefix (the
        qlegal / path-penalty pooling used in class-ladder QC).

    Returns
    -------
    dict
        The FES payload, with ``source_mc_step`` and ``source_dump`` naming the
        generation it came from.

    Raises
    ------
    FileNotFoundError
        If no pooled CV dump exists under ``run_dir``.
    ValueError
        If neither the dump nor the caller supplies a resolved ladder.
    """
    root = Path(run_dir)
    mc_step, dump_path = _newest_cv_dump(root)
    dump = json.loads(dump_path.read_text())
    rows = filter_replica_samples(dump.get("samples", []))
    if not rows:
        raise ValueError(f"{dump_path} holds no samples")

    ladder = replica_ladder if replica_ladder is not None else dump.get("replica_ladder")
    if not ladder:
        raise ValueError(
            f"{dump_path} has no replica_ladder; the resolved (gamma, c) per rung "
            "cannot be inferred from the tempering mode alone, so pass one "
            "explicitly rather than let the estimator guess",
        )
    if max_replica is not None:
        mr = int(max_replica)
        rows = [row for row in rows if int(row.replica_idx) <= mr]
        ladder = list(ladder[: mr + 1])
        if not rows:
            raise ValueError(
                f"max_replica={mr} removed all samples from {dump_path}",
            )

    epochs = discover_bias_epochs(root)
    epoch_kwargs: dict[str, Any] = {}
    if len(epochs) > 1:
        labels = _grouped_epochs(assign_sample_epochs(rows, epochs), epoch_group)
        by_group: dict[int, int] = {}
        for label, epoch in zip(_grouped_epochs(
            np.asarray([e.index for e in epochs]), epoch_group,
        ), epochs):
            by_group.setdefault(int(label), epoch.index)
        base = epoch_bias_kbt_fn(epochs)

        def bias_kbt(group: int, cv: np.ndarray) -> np.ndarray:
            # A group is represented by its earliest snapshot; grouping is only
            # sound when the members were close, which adiabaticity reports.
            return base(by_group[int(group)], cv)

        epoch_kwargs = {
            "sample_epochs": labels,
            "bias_kbt_fn": bias_kbt,
            "adiabaticity": adiabaticity_report(rows, epochs),
        }

    summary = write_pooled_reweight_fes(
        rows,
        out_path=Path(out_path) if out_path is not None else root / DEFAULT_OUTPUT_NAME,
        cv_index=int(cv_index),
        kbt=float(kbt),
        sigma=float(sigma),
        grid_min=float(grid_min),
        grid_max=float(grid_max),
        n_bins=int(n_bins),
        burnin_fraction=float(burnin_fraction),
        period=period,
        tempering_mode=dump.get("tempering_mode"),
        estimator="mbar",
        replica_ladder=ladder,
        **epoch_kwargs,
    )
    if summary is None:
        raise ValueError(f"{dump_path} produced no usable samples")
    summary["source_mc_step"] = int(mc_step)
    summary["source_dump"] = str(dump_path)
    if max_replica is not None:
        summary["max_replica"] = int(max_replica)
        summary["n_replicas_used"] = len(ladder)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", help="run root holding checkpoints/ and bias_epochs/")
    parser.add_argument("--out", default=None, help=f"output JSON (default {DEFAULT_OUTPUT_NAME})")
    parser.add_argument("--cv-index", type=int, default=0)
    parser.add_argument("--kbt", type=float, default=1.0)
    parser.add_argument("--sigma", type=float, default=0.2)
    parser.add_argument("--grid-min", type=float, default=-3.14)
    parser.add_argument("--grid-max", type=float, default=3.14)
    parser.add_argument("--n-bins", type=int, default=100)
    parser.add_argument("--burnin-fraction", type=float, default=0.1)
    parser.add_argument("--period", type=float, default=None)
    parser.add_argument(
        "--epoch-group",
        type=int,
        default=1,
        help="archived snapshots per MBAR state; 0 collapses them all",
    )
    parser.add_argument(
        "--max-replica",
        type=int,
        default=None,
        help="pool only replicas 0..N (qlegal cold-window MBAR)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    try:
        summary = rebuild_mbar_fes(
            args.run_dir,
            out_path=args.out,
            cv_index=args.cv_index,
            kbt=args.kbt,
            sigma=args.sigma,
            grid_min=args.grid_min,
            grid_max=args.grid_max,
            n_bins=args.n_bins,
            burnin_fraction=args.burnin_fraction,
            period=args.period,
            epoch_group=args.epoch_group,
            max_replica=args.max_replica,
        )
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    logger.info(
        "MBAR FES from mc_step=%s: %d states, ESS/n=%.3f, min adjacent overlap=%.3f",
        summary.get("source_mc_step"),
        int(summary.get("mbar_n_states", 0)),
        float(summary.get("mbar_ess_over_n", float("nan"))),
        float(summary.get("mbar_overlap_min", float("nan"))),
    )
    adiabaticity = summary.get("adiabaticity")
    if adiabaticity is not None and not adiabaticity.get("adiabatic_ok", True):
        logger.warning(
            "bias epochs are not adiabatic (epsilon_max=%.2f kT > %.2f): the "
            "epoch states are not stationary, so read this surface with care",
            float(adiabaticity.get("epsilon_max", float("nan"))),
            float(adiabaticity.get("threshold", float("nan"))),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
