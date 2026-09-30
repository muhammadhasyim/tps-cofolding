#!/usr/bin/env python
"""Does a thermal ladder swap as its cost predicts, and leave the base rung alone?

Reads the latest checkpoint of a validation cell
(``scripts/generate_thermal_ladder_campaigns.py``): an unbiased ladder that
redraws every walker each round and exchanges neighbours. Two checks
(:mod:`tps_cofolding.evaluation.tps.thermal_ladder_validation`):

* every pair of neighbouring rungs accepts swaps at a rate inside
  ``[0.15, 0.85]`` and within 0.1 of ``erfc(sqrt(KL / 2))``, with ``KL`` from
  the rungs' shifts and the path quadratic the run itself recorded;
* with ``--reference``, the collective variables of the base rung are
  distributed as those of a cell that ran no ladder (a pilot cell or the iid
  arm of the same target).

Writes ``<cell>/thermometry/validation.json``.

Example
-------
::

    pixi run python scripts/thermal_ladder_validation_report.py \\
        outputs/thermal_ladder/oneopes_chignolin_thermal_validation \\
        --reference outputs/tempering_pilot/oneopes_chignolin_pilot_drift_floor0p3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from tps_cofolding.evaluation.tps.thermal_ladder_validation import (  # noqa: E402
    base_rung_agreement,
    gate_swap_acceptance,
    pair_swap_statistics,
    predicted_swap_acceptance,
    rung_noise_dof,
    rung_quadratics,
)

OUT_SUBDIR = "thermometry"


def find_checkpoint(cell: Path, name: str | None) -> Path:
    root = cell / "checkpoints"
    if name is not None:
        if not (root / name).is_dir():
            raise FileNotFoundError(f"no checkpoint {name!r} under {root}")
        return root / name
    found = sorted(p for p in root.glob("step_*") if any(p.glob("rank_*/state.pt")))
    if not found:
        raise FileNotFoundError(f"no checkpoint with a rank_*/state.pt under {root}")
    return found[-1]


def load_state(checkpoint: Path) -> dict[str, Any]:
    """Run state of a checkpoint; shards of several ranks are concatenated."""
    merged: dict[str, Any] = {}
    for shard in sorted(checkpoint.glob("rank_*/state.pt")):
        state = torch.load(shard, map_location="cpu", weights_only=True)
        for key in ("replicas", "event_stats", "replica0_samples", "all_replica_samples"):
            merged.setdefault(key, []).extend(state.get(key) or [])
        merged.setdefault("replica_ladder", state.get("replica_ladder"))
    return merged


def cv_names(checkpoint: Path, n_columns: int) -> list[str]:
    dump = checkpoint / "replica0_cv_dump.json"
    if dump.is_file():
        names = json.loads(dump.read_text()).get("stored_cv_names") or []
        if len(names) >= n_columns:
            return [str(name) for name in names[:n_columns]]
    return [f"cv{i}" for i in range(n_columns)]


def base_samples(state: dict[str, Any]) -> np.ndarray:
    rows = [sample["cv"] for sample in state.get("replica0_samples") or []]
    return np.asarray(rows, dtype=float).reshape(len(rows), -1)


def validation_report(cell: Path, reference: Path | None, checkpoint: str | None) -> dict[str, Any]:
    ckpt = find_checkpoint(cell, checkpoint)
    state = load_state(ckpt)
    ladder = state.get("replica_ladder")
    if not ladder:
        raise ValueError(f"{ckpt} records no replica ladder")
    slot_rungs = [int(rep["group_idx"]) for rep in state["replicas"]]
    measured = pair_swap_statistics(state["event_stats"], slot_rungs=slot_rungs)
    predicted = predicted_swap_acceptance(
        ladder, rung_quadratics(state["all_replica_samples"]),
        noise_dof=rung_noise_dof(state["all_replica_samples"]),
    )
    swaps = gate_swap_acceptance(measured, predicted)
    pairs = [
        {
            "rungs": list(pair),
            **measured.get(pair, {"attempts": 0}),
            "kl": predicted[pair]["kl"],
            "predicted_acceptance": predicted[pair]["acceptance"],
        }
        for pair in sorted(predicted)
    ]
    report: dict[str, Any] = {
        "cell": str(cell),
        "checkpoint": ckpt.name,
        "n_rungs": len(ladder),
        "ladder": ladder,
        "pairs": pairs,
        "swaps": {**swaps, "out_of_band": [list(p) for p in swaps["out_of_band"]],
                  "off_prediction": [list(p) for p in swaps["off_prediction"]]},
        "base_rung": None,
    }
    if reference is not None:
        ref_ckpt = find_checkpoint(reference, None)
        ours = base_samples(state)
        theirs = base_samples(load_state(ref_ckpt))
        n_columns = min(ours.shape[1], theirs.shape[1]) if ours.size and theirs.size else 0
        report["base_rung"] = {
            "reference": str(reference),
            **base_rung_agreement(
                ours[:, :n_columns], theirs[:, :n_columns], names=cv_names(ckpt, n_columns),
            ),
        }
    checks = [swaps["passed"]] + (
        [report["base_rung"]["passed"]] if report["base_rung"] is not None else []
    )
    report["passed"] = None if any(c is None for c in checks) else all(checks)
    return report


def print_report(report: dict[str, Any]) -> None:
    print(f"{report['cell']}  ({report['checkpoint']}, {report['n_rungs']} rungs)")
    print(f"{'rungs':>10}{'attempts':>10}{'accepted':>10}{'predicted':>11}{'KL':>8}")
    for pair in report["pairs"]:
        accepted = pair.get("mean_acceptance")
        shown = "-" if accepted is None else f"{accepted:.3f}"
        print(
            f"{str(tuple(pair['rungs'])):>10}{pair['attempts']:>10}{shown:>10}"
            f"{pair['predicted_acceptance']:>11.3f}{pair['kl']:>8.2f}",
        )
    print(f"swaps: {report['swaps']['passed']} ({report['swaps']['detail']})")
    base = report["base_rung"]
    if base is not None:
        for row in base["cvs"]:
            print(
                f"  {row['cv']}: KS p = {row['p_value']:.3g}, variance ratio "
                f"{row['variance_ratio']:.3f} (p = {row['scale_p_value']:.3g})",
            )
        print(f"base rung against {base['reference']}: {base['passed']}")
    print(f"passed: {report['passed']}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("cell", type=Path, help="output directory of the validation cell")
    ap.add_argument("--reference", type=Path, default=None, help="cell that ran no ladder")
    ap.add_argument("--checkpoint", default=None, help="checkpoint name; default latest")
    args = ap.parse_args(argv)
    report = validation_report(args.cell, args.reference, args.checkpoint)
    out = args.cell / OUT_SUBDIR
    out.mkdir(parents=True, exist_ok=True)
    (out / "validation.json").write_text(json.dumps(report, indent=1) + "\n")
    print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
