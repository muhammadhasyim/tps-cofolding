#!/usr/bin/env python3
"""Phase-4 ESS gate for the variance-tempering (FDT) showcase cells.

Reads the pooled reweight FES each ``sp_nt_*`` cell writes at checkpoint time
and reports whether the planned ladder is still delivering usable weights.

Variance tempering costs ``~ n_churn * D * (c-1)^2`` nats per rung, extensive in
the system size, so a ladder planned at one atom count can still degenerate on
real paths. When it does, the fix is a *smaller* per-rung KL budget, never a
wider spacing: cost grows quadratically in the rung offset.

Usage (from repo root)::

    python scripts/check_noise_showcase_ess.py
    python scripts/check_noise_showcase_ess.py --root outputs/showcase_noise_prod --json
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

SHOWCASE_MODELS: tuple[str, ...] = ("boltz2", "confornet_phi")
SHOWCASE_TARGETS: tuple[str, ...] = ("chignolin", "cryptic", "1a9u", "kinase", "mek1")

DEFAULT_NOISE_ROOT = Path("outputs/showcase_noise_prod")

#: Rounds before pooled weights say anything about the ladder. Matches the
#: prod checkpoint interval, so the first verdict lands on the first dump.
MIN_ROUNDS_FOR_VERDICT = 2000

#: Below this the pooled estimate is dominated by a handful of paths.
ESS_FAIL = 0.02

#: Between FAIL and WARN the ladder still works but has little headroom.
ESS_WARN = 0.10

#: Per-rung KL budget to regenerate with when a ladder degenerates.
RETUNE_TARGET_KL = 0.5

_STEP_RE = re.compile(r"step_0*(\d+)")

#: Pooled files written by ``pooled_fes_filename``; replica-0 output is not a
#: pooled estimate and is deliberately excluded.
_POOLED_GLOB = "all_replicas_*_reweight_fes.json"


@dataclass(frozen=True)
class CellEss:
    """Pooled-weight health for one model/target showcase cell."""

    model: str
    target: str
    step: int
    ess_over_n_pooled: float | None
    ess_over_n_pooled_raw: float | None
    n_pooled: int | None
    verdict: str


def classify_ess(*, step: int, ess_over_n: float | None) -> str:
    """Verdict for one cell: no_data, too_early, degenerate, marginal, or ok."""
    if ess_over_n is None:
        return "no_data"
    if int(step) < MIN_ROUNDS_FOR_VERDICT:
        return "too_early"
    if float(ess_over_n) < ESS_FAIL:
        return "degenerate"
    if float(ess_over_n) < ESS_WARN:
        return "marginal"
    return "ok"


def _step_of(path: Path) -> int:
    match = _STEP_RE.search(path.name)
    return int(match.group(1)) if match else 0


def latest_pooled_fes(cell: Path) -> Path | None:
    """Newest pooled reweight-FES JSON under ``cell/checkpoints/step_*/``."""
    checkpoints = Path(cell) / "checkpoints"
    if not checkpoints.is_dir():
        return None
    found = sorted(
        checkpoints.glob(f"step_*/{_POOLED_GLOB}"),
        key=lambda p: _step_of(p.parent),
    )
    return found[-1] if found else None


def read_cell_ess(cell: Path, *, model: str, target: str) -> CellEss:
    """Pooled ESS for one cell, tolerant of a cell that has not run yet."""
    path = latest_pooled_fes(cell)
    if path is None:
        return CellEss(model, target, 0, None, None, None, "no_data")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return CellEss(model, target, _step_of(path.parent), None, None, None, "no_data")

    def _opt_float(key: str) -> float | None:
        value = data.get(key)
        return None if value is None else float(value)

    step = _step_of(path.parent)
    pooled = _opt_float("ess_over_n_pooled")
    n_pooled = data.get("n_pooled")
    return CellEss(
        model=model,
        target=target,
        step=step,
        ess_over_n_pooled=pooled,
        ess_over_n_pooled_raw=_opt_float("ess_over_n_pooled_raw"),
        n_pooled=None if n_pooled is None else int(n_pooled),
        verdict=classify_ess(step=step, ess_over_n=pooled),
    )


def scan_noise_cells(root: Path) -> list[CellEss]:
    """Pooled ESS for every showcase cell under ``root``, present or not."""
    return [
        read_cell_ess(Path(root) / model / target / "opes_pt", model=model, target=target)
        for model in SHOWCASE_MODELS
        for target in SHOWCASE_TARGETS
    ]


def retune_command(cells: list[CellEss]) -> str | None:
    """Regeneration command when any ladder has degenerated, else None.

    Marginal cells deliberately do not trigger this: regenerating the YAMLs
    changes the ladder under in-flight sampling, which is only worth doing once
    the weights are genuinely unusable.
    """
    if not any(cell.verdict == "degenerate" for cell in cells):
        return None
    return (
        "replan noise_scale = sqrt(tau) with "
        f"plan_tempering_ladder(..., target_kl={RETUNE_TARGET_KL})"
    )


def format_report(cells: list[CellEss]) -> str:
    """Human-readable per-cell table plus any recommendation."""
    lines = [
        f"{'cell':<28} {'step':>8} {'ess/n':>9} {'raw':>9} {'n':>7}  verdict",
        "-" * 78,
    ]
    for cell in cells:
        name = f"{cell.model}/{cell.target}"
        ess = "-" if cell.ess_over_n_pooled is None else f"{cell.ess_over_n_pooled:.4f}"
        raw = (
            "-"
            if cell.ess_over_n_pooled_raw is None
            else f"{cell.ess_over_n_pooled_raw:.2e}"
        )
        n_pooled = "-" if cell.n_pooled is None else str(cell.n_pooled)
        lines.append(
            f"{name:<28} {cell.step:>8} {ess:>9} {raw:>9} {n_pooled:>7}  {cell.verdict}",
        )
    counts: dict[str, int] = {}
    for cell in cells:
        counts[cell.verdict] = counts.get(cell.verdict, 0) + 1
    lines.append("")
    lines.append("summary: " + "  ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    command = retune_command(cells)
    if command is not None:
        lines.append("")
        lines.append("ladder degenerated; regenerate at a tighter per-rung budget:")
        lines.append(f"  {command}")
        lines.append("do NOT widen the spacing: rung cost grows as (c-1)^2.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_NOISE_ROOT)
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = parser.parse_args(argv)

    cells = scan_noise_cells(args.root)
    if args.json:
        print(
            json.dumps(
                {
                    "root": str(args.root),
                    "cells": [asdict(c) for c in cells],
                    "retune_command": retune_command(cells),
                },
                indent=2,
            ),
        )
    else:
        print(format_report(cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
