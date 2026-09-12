#!/usr/bin/env python
"""Test the ablation matrix's unbiased arm against an independent reference draw.

The unbiased arm (``bias.method: none``) regenerates every walker's path from
step 0 each round, so its samples are meant to be independent draws from the
model at ``gamma = 1``. An arm that is still subtly biased -- a residual drift
shift, a stale acceptance term, a tempering ramp that never reaches one --
produces samples and artifacts that look exactly as healthy. The only check that
separates the two is whether the per-CV marginals agree with a draw taken
through a completely separate code path.

This script performs that comparison. It reads no model and runs no rollout: it
consumes a finished arm run and a finished reference draw, so it costs nothing on
a GPU and can be run against a campaign already on disk.

The arm side comes out of the run's own checkpoint. ``all_replicas_cv_dump.json``
is not usable here because the unbiased arm is single-rung, and that writer
declines to pool one replica; the per-sample CV rows survive only in
``state.pt``. The CV column names come from the ``replica0_cv_dump.json``
sidecar, which every arm writes.

The reference side is whatever the corresponding standalone sampler produced:

* Boltz targets: ``scripts/sample_boltz_iid_cvs.py`` writes ``cv_samples.npy``
  alongside an ``iid_cv_summary.json`` naming its columns, so pointing
  ``--reference`` at that directory needs no further argument. Its columns are
  the *bias* CVs, which are a prefix of the arm's dump CVs; any dump CV the
  reference does not carry is reported as uncovered rather than quietly dropped.
* ConforNet / OF3p targets: ``scripts/sample_confornet_transfer_ladder_of3p.py``
  writes a bare ``rmsd_by_state.npy``, so name its columns explicitly with
  ``--reference-names rmsd_to_state1,rmsd_to_state2``.

Columns are matched by name, never by position, because the two writers order
their CVs independently.

Statistics -- the two-sample Kolmogorov-Smirnov test, the Holm family-wise
correction across marginals, and the detectable-shift power figure -- live in
:mod:`tps_cofolding.evaluation.tps.iid_validation`.

Examples
--------
Boltz::

    pixi run python scripts/check_iid_arm_unbiased.py \
        --arm outputs/ablation_5x11/chignolin/iid \
        --reference outputs/iid_cvs/chignolin

ConforNet::

    pixi run -e of3p python scripts/check_iid_arm_unbiased.py \
        --arm outputs/ablation_5x11/confornets_PF0708/iid \
        --reference outputs/transfer_ladder/PF0708/rmsd_by_state.npy \
        --reference-names rmsd_to_state1,rmsd_to_state2

Exit status is 0 when every compared marginal agrees at the family-wise level
and 1 when any is rejected.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tps_cofolding.evaluation.tps.iid_validation import (
    DEFAULT_ALPHA,
    DistributionalVerdict,
    compare_marginals,
)

logger = logging.getLogger("check_iid_arm_unbiased")

#: Pointer file written beside the ``step_*`` directories naming the newest one.
CHECKPOINT_POINTER = "LATEST"

#: Per-sample CV lists in the checkpoint payload, most complete first. The
#: pooled list carries every rung; ``replica0_samples`` is the single-rung
#: fallback. For the unbiased arm the two coincide.
ARM_SAMPLE_KEYS = ("all_replica_samples", "replica0_samples")

#: Sidecars carrying ``stored_cv_names``, cheapest first. The all-replica dump
#: runs to hundreds of megabytes on a long run and holds the same names, so it
#: is only parsed when the small one is missing.
CV_NAME_SIDECARS = ("replica0_cv_dump.json", "all_replicas_cv_dump.json")

#: Tolerance on ``replica_score_scale`` when asserting the arm is untempered.
#: The value is written as a float from a YAML literal of exactly 1.0, so this
#: only absorbs round-trip noise.
UNTEMPERED_TOLERANCE = 1.0e-9


@dataclass(frozen=True)
class NamedSamples:
    """A sample matrix with one CV name per column.

    Parameters
    ----------
    names
        CV names in column order.
    values
        Shape ``(n_samples, len(names))``, float64. Units are each CV's own
        (angstrom for RMSD-like CVs, dimensionless for contact counts).
    """

    names: tuple[str, ...]
    values: np.ndarray


def resolve_checkpoint_step_dir(run_dir: Path) -> Path:
    """Return the checkpoint step directory to read from ``run_dir``.

    Prefers the ``LATEST`` pointer the run maintains. Falling back to the
    highest-numbered ``step_*`` directory is safe because the step number is
    zero-padded, so lexicographic and numeric order agree.

    Raises
    ------
    FileNotFoundError
        No ``checkpoints`` tree, or no step directory inside it.
    """
    checkpoints = Path(run_dir) / "checkpoints"
    pointer = checkpoints / CHECKPOINT_POINTER
    if pointer.is_file():
        named = checkpoints / pointer.read_text(encoding="utf-8").strip()
        if named.is_dir():
            return named
        logger.warning("%s names %s, which is absent; scanning instead", pointer, named.name)
    steps = sorted(path for path in checkpoints.glob("step_*") if path.is_dir())
    if not steps:
        raise FileNotFoundError(
            f"no checkpoint step directory under {checkpoints}; the arm must have "
            "run with study.checkpoint.enabled true and completed one interval",
        )
    return steps[-1]


def read_stored_cv_names(step_dir: Path) -> tuple[str, ...]:
    """Read the stored CV column names from a checkpoint's dump sidecar.

    These are the names of the columns in each sample's ``cv`` vector: the bias
    CVs, then any extra dump CVs, then aux CVs.
    """
    for name in CV_NAME_SIDECARS:
        path = Path(step_dir) / name
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        stored = payload.get("stored_cv_names")
        if stored:
            return tuple(str(value) for value in stored)
        logger.warning("%s has no stored_cv_names", path)
    raise FileNotFoundError(
        f"none of {list(CV_NAME_SIDECARS)} under {step_dir} supplied "
        "stored_cv_names; without column names the arm's CVs cannot be matched "
        "to the reference sampler's",
    )


def _score_scales(rows: list[dict[str, Any]]) -> np.ndarray:
    """Per-sample ``gamma``. An absent key means None upstream, i.e. gamma = 1."""
    return np.asarray(
        [float(row.get("replica_score_scale", 1.0)) for row in rows],
        dtype=np.float64,
    )


def read_arm_samples(
    run_dir: Path,
    *,
    require_untempered: bool = True,
) -> NamedSamples:
    """Read per-sample dump CVs from the unbiased arm's newest checkpoint.

    Parameters
    ----------
    run_dir
        The arm's output directory, the one holding ``checkpoints/``.
    require_untempered
        Refuse samples whose ``replica_score_scale`` is not 1. Comparing a
        tempered rung against an untempered reference draw would fail for a
        reason that has nothing to do with the arm's correctness, so the default
        is to stop rather than produce that result.

    Returns
    -------
    NamedSamples
        Every stored sample; no burn-in is discarded. A genuinely IID arm has no
        transient to discard, and trimming one would hide the failure this test
        exists to catch.

    Raises
    ------
    ValueError
        The checkpoint holds no samples, the CV width disagrees with the stored
        names, or the arm is tempered while ``require_untempered`` is set.
    """
    step_dir = resolve_checkpoint_step_dir(Path(run_dir))
    names = read_stored_cv_names(step_dir)
    state_path = step_dir / "rank_000" / "state.pt"
    if not state_path.is_file():
        raise FileNotFoundError(f"no checkpoint payload at {state_path}")
    payload = torch.load(state_path, map_location="cpu", weights_only=False)

    rows: list[dict[str, Any]] = []
    for key in ARM_SAMPLE_KEYS:
        candidate = payload.get(key) or []
        if candidate:
            rows = list(candidate)
            logger.info("read %d sample(s) from %s in %s", len(rows), key, state_path)
            break
    if not rows:
        raise ValueError(
            f"{state_path} holds no samples under any of {list(ARM_SAMPLE_KEYS)}; "
            "the arm needs study.collect_replica0_interval set and at least one "
            "completed round",
        )

    if require_untempered:
        scales = _score_scales(rows)
        off = np.abs(scales - 1.0) > UNTEMPERED_TOLERANCE
        if off.any():
            raise ValueError(
                f"{int(off.sum())} of {off.size} arm sample(s) carry "
                f"replica_score_scale != 1 (seen {sorted(set(scales[off].tolist()))}); "
                "the unbiased arm must be untempered for this comparison to mean "
                "anything. Pass --allow-tempered only to inspect a tempered run.",
            )

    values = np.asarray([[float(v) for v in row["cv"]] for row in rows], dtype=np.float64)
    if values.shape[1] != len(names):
        raise ValueError(
            f"{state_path} stores {values.shape[1]} CV column(s) but "
            f"{step_dir.name} names {len(names)}: {list(names)}",
        )
    return NamedSamples(names=names, values=values)


def read_reference_samples(
    path: Path,
    *,
    reference_names: tuple[str, ...] | None = None,
) -> NamedSamples:
    """Read the independent reference draw.

    Parameters
    ----------
    path
        Either a ``sample_boltz_iid_cvs.py`` output directory (holding
        ``cv_samples.npy`` and ``iid_cv_summary.json``) or a ``.npy`` file.
    reference_names
        Column names. Required for a bare ``.npy``; overrides the summary's
        names when both are present.

    Raises
    ------
    ValueError
        Names are neither supplied nor discoverable, or their count disagrees
        with the array width.
    """
    path = Path(path)
    if path.is_dir():
        array_path = path / "cv_samples.npy"
        summary_path = path / "iid_cv_summary.json"
        if reference_names is None and summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            named = summary.get("cv_names")
            if named:
                reference_names = tuple(str(value) for value in named)
    else:
        array_path = path
    if not array_path.is_file():
        raise FileNotFoundError(f"no reference samples at {array_path}")
    values = np.asarray(np.load(array_path), dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    if reference_names is None:
        raise ValueError(
            f"{array_path} carries no column names; pass --reference-names with "
            f"{values.shape[1]} comma-separated CV name(s) in column order",
        )
    if len(reference_names) != values.shape[1]:
        raise ValueError(
            f"{array_path} has {values.shape[1]} column(s) but "
            f"{len(reference_names)} name(s) were given: {list(reference_names)}",
        )
    return NamedSamples(names=tuple(reference_names), values=values)


def align_on_common_names(
    arm: NamedSamples,
    reference: NamedSamples,
) -> tuple[tuple[str, ...], np.ndarray, np.ndarray]:
    """Reorder both sample matrices onto the reference's CV names.

    The reference is the narrower side -- the Boltz sampler evaluates only the
    bias CVs, while the arm stores every dump CV -- so the comparison runs over
    the reference's names and the arm's extra columns are reported separately by
    the caller.

    Returns
    -------
    tuple
        ``(names, arm_columns, reference_columns)``, the two arrays sharing
        column order.

    Raises
    ------
    ValueError
        The reference names a CV the arm never stored, which means the two runs
        were not configured against the same campaign.
    """
    arm_index = {name: column for column, name in enumerate(arm.names)}
    missing = [name for name in reference.names if name not in arm_index]
    if missing:
        raise ValueError(
            f"reference CV(s) {missing} are absent from the arm's stored CVs "
            f"{list(arm.names)}; the two runs are not on the same campaign",
        )
    columns = [arm_index[name] for name in reference.names]
    return reference.names, arm.values[:, columns], reference.values


def verdict_payload(
    verdict: DistributionalVerdict,
    *,
    compared_cv_names: tuple[str, ...],
    uncovered_cv_names: tuple[str, ...],
    arm_dir: str,
    reference: str,
) -> dict[str, Any]:
    """JSON-safe report, including what the comparison could *not* see."""
    return {
        "agrees": bool(verdict.agrees),
        "alpha": float(verdict.alpha),
        "arm": str(arm_dir),
        "reference": str(reference),
        "compared_cv_names": list(compared_cv_names),
        "uncovered_cv_names": list(uncovered_cv_names),
        "failing_cv_names": list(verdict.failing_names),
        "worst_detectable_shift": float(verdict.worst_detectable_shift),
        "comparisons": [
            {
                "name": comparison.name,
                "n_arm": comparison.n_arm,
                "n_reference": comparison.n_reference,
                "statistic": comparison.statistic,
                "p_value": comparison.p_value,
                "critical_statistic": comparison.critical_statistic,
                "detectable_shift": comparison.detectable_shift,
                "rejected": bool(is_rejected),
            }
            for comparison, is_rejected in zip(verdict.comparisons, verdict.rejected)
        ],
    }


def print_report(payload: dict[str, Any]) -> None:
    """Print one row per marginal plus the family-wise verdict."""
    header = f"{'cv':<24}{'D':>10}{'D_crit':>10}{'p':>12}{'verdict':>10}"
    print(header)
    print("-" * len(header))
    for row in payload["comparisons"]:
        print(
            f"{row['name']:<24}{row['statistic']:>10.4f}"
            f"{row['critical_statistic']:>10.4f}{row['p_value']:>12.3e}"
            f"{'REJECT' if row['rejected'] else 'agree':>10}",
        )
    first = payload["comparisons"][0]
    print(
        f"\nn_arm={first['n_arm']} n_reference={first['n_reference']} "
        f"alpha={payload['alpha']:.3f} (Holm across {len(payload['comparisons'])} marginals)",
    )
    print(
        "smallest resolvable mean shift: "
        f"{payload['worst_detectable_shift']:.3f} sigma",
    )
    if payload["uncovered_cv_names"]:
        print(
            "NOT TESTED (reference sampler does not evaluate these): "
            + ", ".join(payload["uncovered_cv_names"]),
        )
    print("VERDICT: " + ("marginals agree" if payload["agrees"] else "BIAS DETECTED"))
    if not payload["agrees"]:
        print("rejected: " + ", ".join(payload["failing_cv_names"]))


def _parse_names(raw: str | None) -> tuple[str, ...] | None:
    if raw is None:
        return None
    names = tuple(part.strip() for part in raw.split(",") if part.strip())
    if not names:
        raise ValueError("--reference-names was empty")
    return names


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--arm",
        required=True,
        type=Path,
        help="Unbiased-arm output directory (the one holding checkpoints/)",
    )
    parser.add_argument(
        "--reference",
        required=True,
        type=Path,
        help="Reference sampler output directory, or a .npy of reference CVs",
    )
    parser.add_argument(
        "--reference-names",
        default=None,
        help="Comma-separated CV names for the reference columns "
        "(required for a bare .npy, e.g. rmsd_to_state1,rmsd_to_state2)",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=DEFAULT_ALPHA,
        help=f"Family-wise significance level (default: {DEFAULT_ALPHA})",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Write the JSON report here (default: <arm>/iid_validation.json)",
    )
    parser.add_argument(
        "--allow-tempered",
        action="store_true",
        help="Do not refuse arm samples with replica_score_scale != 1 "
        "(diagnostic only; such a comparison does not test unbiasedness)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)

    arm = read_arm_samples(args.arm, require_untempered=not args.allow_tempered)
    reference = read_reference_samples(
        args.reference,
        reference_names=_parse_names(args.reference_names),
    )
    names, arm_columns, reference_columns = align_on_common_names(arm, reference)
    uncovered = tuple(name for name in arm.names if name not in set(names))
    if uncovered:
        logger.warning(
            "the reference draw does not evaluate %s, so those marginals are untested",
            list(uncovered),
        )

    verdict = compare_marginals(
        arm_columns,
        reference_columns,
        cv_names=names,
        alpha=float(args.alpha),
    )
    payload = verdict_payload(
        verdict,
        compared_cv_names=names,
        uncovered_cv_names=uncovered,
        arm_dir=str(args.arm),
        reference=str(args.reference),
    )
    report = args.report or (Path(args.arm) / "iid_validation.json")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print_report(payload)
    logger.info("wrote %s", report)
    return 0 if verdict.agrees else 1


if __name__ == "__main__":
    sys.exit(main())
