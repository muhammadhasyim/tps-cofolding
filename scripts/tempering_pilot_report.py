#!/usr/bin/env python
"""Gate table and decision of the tempering pilot.

Reads, for every cell of the pilot matrix found under ``ROOT/<cell name>``,

* ``thermometry/shell.json``, ``structure.json`` and ``model.json`` from
  ``scripts/tempering_thermometer.py``, and
* ``posthoc_cvs/amaro_boltzmann_report.json`` from
  ``scripts/amaro_boltzmann_report.py``,

holds them against the gates of
:mod:`tps_cofolding.evaluation.tps.tempering_pilot`, and writes
``ROOT/pilot_report.json``. Only ``shell.json`` is required; a gate whose
report is missing leaves the cell incomplete, which blocks the decision.

The legacy control (the all-modes drift cell written as ``preset: score``)
samples the same law as its thermal twin, so the two have to read the same
virial temperature on every rung.

Example
-------
::

    pixi run python scripts/tempering_pilot_report.py outputs/tempering_pilot
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
for entry in (REPO / "src", REPO / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import generate_tempering_pilot_campaigns as pilot  # noqa: E402

from tps_cofolding.evaluation.tps.tempering_pilot import (  # noqa: E402
    BETA_MIN,
    GATES,
    decide,
    evaluate_cell,
)

CONTROL_TOLERANCE = 0.05


def _read(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text()) if path.is_file() else None


def cell_reports(cell: Path) -> dict[str, dict[str, Any] | None]:
    return {
        "shell": _read(cell / "thermometry" / "shell.json"),
        "structure": _read(cell / "thermometry" / "structure.json"),
        "model": _read(cell / "thermometry" / "model.json"),
        "amaro": _read(cell / "posthoc_cvs" / "amaro_boltzmann_report.json"),
    }


def evaluate_matrix(root: Path, *, beta_min: float) -> list[dict[str, Any]]:
    cells: list[dict[str, Any]] = []
    for target in pilot.TARGETS:
        for direction in pilot.DIRECTIONS:
            for floor in pilot.FLOORS:
                name = pilot.cell_name(target, direction, floor)
                row: dict[str, Any] = {
                    "name": name, "target": target, "direction": direction, "floor": floor,
                }
                reports = cell_reports(root / name)
                if reports["shell"] is None:
                    cells.append({**row, "status": "not run", "passed": False})
                    continue
                result = evaluate_cell(
                    reports["shell"],
                    reports["structure"],
                    reports["model"],
                    reports["amaro"],
                    beta_min=beta_min,
                )
                if (result["direction"], result["floor"]) != (direction, floor):
                    raise ValueError(
                        f"{root / name} ran direction {result['direction']!r} at floor "
                        f"{result['floor']:g}; its name says {direction!r} at {floor:g}",
                    )
                cells.append({**row, "status": "evaluated", **result})
    return cells


def control_against_twin(root: Path, target: str = "chignolin") -> dict[str, Any] | None:
    """Largest relative difference in virial temperature between control and twin."""
    control = _read(root / pilot.control_name(target) / "thermometry" / "shell.json")
    twin = _read(root / pilot.cell_name(target, "drift", 0.0) / "thermometry" / "shell.json")
    if control is None or twin is None:
        return None
    by_shift = {round(float(r["shift"]), 6): r for r in twin["rungs"]}
    worst, where = 0.0, "no rung"
    for rung in control["rungs"]:
        partner = by_shift.get(round(float(rung["shift"]), 6))
        if partner is None:
            raise ValueError(
                f"control rung with shift {float(rung['shift']):g} has no twin rung",
            )
        off = abs(float(rung["virial_temperature"]) / float(partner["virial_temperature"]) - 1.0)
        if off >= worst:
            worst, where = off, f"shift {float(rung['shift']):g}"
    return {
        "target": target,
        "passed": worst <= CONTROL_TOLERANCE,
        "value": worst,
        "bound": CONTROL_TOLERANCE,
        "detail": f"virial temperature, control over twin, worst at {where}",
    }


def _mark(gate: dict[str, Any]) -> str:
    if gate["value"] is None:
        return "  n/a  "
    if gate["passed"] is None:
        # Read, and either not judged or waiting for a report.
        flag = "--" if not gate.get("judged", True) else "?"
    else:
        flag = "ok" if gate["passed"] else "FAIL"
    return f"{gate['value']:.2f} {flag}".rjust(9)


def print_table(cells: list[dict[str, Any]], control: dict[str, Any] | None, verdict: dict) -> None:
    header = (
        f"{'cell':<48}" + "".join(f"{name:>10}" for name in GATES)
        + f"{'rungs':>7}{'T keep':>8}"
    )
    print(header)
    for cell in cells:
        if cell["status"] != "evaluated":
            print(f"{cell['name']:<48}  not run")
            continue
        marks = "".join(f"{_mark(cell['gates'][name]):>10}" for name in GATES)
        rungs = "-" if cell["implied_rungs"] is None else str(cell["implied_rungs"])
        keep = "-" if cell["t_keep"] is None else f"{cell['t_keep']:.2f}"
        print(f"{cell['name']:<48}{marks}{rungs:>7}{keep:>8}")
    for cell in cells:
        for name in cell.get("failed", []) + cell.get("incomplete", []):
            print(f"  {cell['name']} {name}: {cell['gates'][name]['detail']}")
    if control is not None:
        flag = "ok" if control["passed"] else "FAIL"
        print(f"legacy control ({control['target']}): {control['value']:.3f} {flag}; {control['detail']}")
    floors = ", ".join(
        f"{direction}: " + ("none" if floor is None else f"floor {floor:g}")
        for direction, floor in verdict["floor"].items()
    )
    print(f"smallest passing floor on {', '.join(verdict['targets'])} -> {floors}")
    print(f"decision: {verdict['direction']} ({verdict['reason']})")
    print("ok / FAIL: judged; ?: read, a report is missing; --: read, not judged; n/a: not read")
    print(
        "rungs: ladder rungs the cell's own tilt needs to its hot end; "
        "T keep: hottest T / T0 that holds lDDT within 0.05 of the base rung",
    )
    if verdict["targets_not_run"]:
        print(f"provisional: no cell was run on {', '.join(verdict['targets_not_run'])}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("root", type=Path, help="directory holding one output directory per cell")
    ap.add_argument(
        "--beta-min", type=float, default=BETA_MIN,
        help="hottest temperature factor the gates judge",
    )
    args = ap.parse_args(argv)
    cells = evaluate_matrix(args.root, beta_min=args.beta_min)
    evaluated = [cell for cell in cells if cell["status"] == "evaluated"]
    if not evaluated:
        print(f"no pilot cell with thermometry/shell.json under {args.root}", file=sys.stderr)
        return 1
    verdict = decide(evaluated)
    # The floor has to hold on every target, so a target with no cell leaves
    # the decision provisional.
    verdict["targets_not_run"] = sorted(set(pilot.TARGETS) - set(verdict["targets"]))
    control = control_against_twin(args.root)
    report = {
        "root": str(args.root),
        "beta_min": float(args.beta_min),
        "cells": cells,
        "control": control,
        "decision": verdict,
    }
    (args.root / "pilot_report.json").write_text(json.dumps(report, indent=1) + "\n")
    print_table(cells, control, verdict)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
