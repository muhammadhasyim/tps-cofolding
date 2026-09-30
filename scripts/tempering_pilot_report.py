#!/usr/bin/env python
"""Gate table and decision of the tempering pilot.

Reads, for every cell of the pilot found under ``ROOT/<cell name>``,

* ``thermometry/shell.json``, ``structure.json`` and ``model.json`` from
  ``scripts/tempering_thermometer.py``, and
* ``posthoc_cvs/amaro_boltzmann_report.json`` from
  ``scripts/amaro_boltzmann_report.py``,

holds them against the gates of
:mod:`tps_cofolding.evaluation.tps.tempering_pilot`, and writes
``ROOT/pilot_report.json``. Only ``shell.json`` is required; a gate whose
report is missing leaves the cell incomplete, which blocks the decision.

Which cells exist comes from, in order,

1. ``ROOT/pilot_manifest.json``, written by
   ``scripts/generate_tempering_pilot_campaigns.py``: one record per Algorithm 18
   cell with its ``target``, ``knob`` (noise / tilt), ``direction``
   (prefix_velocity / pre_noise_score, ``null`` for the noise knob), ``gate``
   (g0 / g3) and ``yaml``; the cell's output directory is ``ROOT/<name>``,
   ``name`` being the record's ``name`` or the stem of its ``yaml``;
2. the directories of ``ROOT`` named
   ``oneopes_<slug>_pilot_af3_<knob>_<nodir|pv|pns>_<g0|g3>[_<level>]``;
3. the floor x direction matrix of the reverse-SDE pilot
   (``oneopes_<slug>_pilot_<drift|bandpass>_floor<x>`` and its legacy control).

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
import re
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from tps_cofolding.evaluation.tps.tempering_pilot import (  # noqa: E402
    AF3_DIRECTION_TAGS,
    BETA_MIN,
    GATES,
    decide,
    evaluate_cell,
)

CONTROL_TOLERANCE = 0.05
MANIFEST = "pilot_manifest.json"
#: Reverse-SDE pilot matrix, for roots written before the Algorithm 18 pilot.
LEGACY_TARGETS = ("chignolin", "mek1_fzc")
LEGACY_DIRECTIONS = ("drift", "bandpass")
LEGACY_FLOORS = (0.0, 0.1, 0.3, 1.0)
AF3_NAME = re.compile(
    r"^oneopes_(?P<slug>.+)_pilot_af3_(?P<knob>noise|tilt)_(?P<tag>nodir|pv|pns)"
    r"_(?P<gate>g0|g3)(?:_(?P<level>.+))?$",
)
LEGACY_NAME = re.compile(r"^oneopes_(?P<slug>.+)_pilot_(?P<direction>drift|bandpass)_floor(?P<floor>.+)$")


def _read(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text()) if path.is_file() else None


def cell_reports(cell: Path) -> dict[str, dict[str, Any] | None]:
    return {
        "shell": _read(cell / "thermometry" / "shell.json"),
        "structure": _read(cell / "thermometry" / "structure.json"),
        "model": _read(cell / "thermometry" / "model.json"),
        "amaro": _read(cell / "posthoc_cvs" / "amaro_boltzmann_report.json"),
    }


def _direction(value: Any) -> str | None:
    """Long name of a tilt direction from a manifest value or a name tag; ``None`` for noise."""
    if value is None or str(value) == "nodir":
        return None
    return AF3_DIRECTION_TAGS.get(str(value), str(value))


def _record_name(record: dict[str, Any]) -> str:
    if record.get("name"):
        return str(record["name"])
    return Path(str(record["yaml"])).stem


def _manifest_records(manifest: Any) -> list[dict[str, Any]]:
    """Cell records of a manifest: ``{"cells": [...]}``, a bare list or a ``name -> record`` map."""
    cells = manifest.get("cells", manifest) if isinstance(manifest, dict) else manifest
    if isinstance(cells, dict):
        return [{"name": name, **record} for name, record in cells.items()]
    return [dict(record) for record in cells]


def af3_cells_from_manifest(manifest: Any) -> list[dict[str, Any]]:
    cells = []
    for record in _manifest_records(manifest):
        name = _record_name(record)
        cells.append(
            {
                **record,
                "name": name,
                "target": str(record.get("target") or record.get("slug")),
                "knob": str(record["knob"]),
                "direction": _direction(record.get("direction")),
                "gate": str(record["gate"]),
            },
        )
    return cells


def af3_cells_from_names(root: Path) -> list[dict[str, Any]]:
    cells = []
    for path in sorted(p for p in root.iterdir() if p.is_dir()):
        match = AF3_NAME.match(path.name)
        if match is None:
            continue
        cells.append(
            {
                "name": path.name,
                "target": match["slug"],
                "knob": match["knob"],
                "direction": _direction(match["tag"]),
                "gate": match["gate"],
                "level": match["level"],
            },
        )
    return cells


def _floor_tag(floor: float) -> str:
    return f"{floor:g}".replace(".", "p")


def legacy_name(target: str, direction: str, floor: float) -> str:
    return f"oneopes_{target}_pilot_{direction}_floor{_floor_tag(floor)}"


def legacy_control_name(target: str) -> str:
    return f"oneopes_{target}_pilot_legacy_control"


def legacy_cells() -> list[dict[str, Any]]:
    return [
        {
            "name": legacy_name(target, direction, floor),
            "target": target,
            "direction": direction,
            "floor": floor,
        }
        for target in LEGACY_TARGETS
        for direction in LEGACY_DIRECTIONS
        for floor in LEGACY_FLOORS
    ]


def pilot_cells(root: Path) -> tuple[str, list[dict[str, Any]]]:
    """``(kind, cells)`` of a pilot root; ``kind`` is ``"af3"`` or ``"legacy"``."""
    manifest = _read(root / MANIFEST)
    if manifest is not None:
        return "af3", af3_cells_from_manifest(manifest)
    scanned = af3_cells_from_names(root) if root.is_dir() else []
    if scanned:
        return "af3", scanned
    return "legacy", legacy_cells()


def _check_af3_cell(path: Path, row: dict[str, Any], result: dict[str, Any]) -> None:
    """The cell must have been run as its manifest record says."""
    ran = result.get("knob")
    if ran not in (None, "mixed") and ran != row["knob"]:
        raise ValueError(f"{path} ran the {ran!r} knob; its record says {row['knob']!r}")
    if row["knob"] == "tilt" and row["direction"] is not None:
        if _direction(result.get("direction")) != row["direction"]:
            raise ValueError(
                f"{path} ran direction {result.get('direction')!r}; "
                f"its record says {row['direction']!r}",
            )


def evaluate_matrix(root: Path, *, beta_min: float) -> list[dict[str, Any]]:
    kind, records = pilot_cells(root)
    cells: list[dict[str, Any]] = []
    for row in records:
        reports = cell_reports(root / row["name"])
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
        if kind == "af3":
            _check_af3_cell(root / row["name"], row, result)
            # The record names the cell (direction, gate); the report says how it did.
            cells.append({**result, **row, "status": "evaluated"})
            continue
        if (result["direction"], result["floor"]) != (row["direction"], row["floor"]):
            raise ValueError(
                f"{root / row['name']} ran direction {result['direction']!r} at floor "
                f"{result['floor']:g}; its name says {row['direction']!r} at {row['floor']:g}",
            )
        cells.append({**row, "status": "evaluated", **result})
    return cells


def control_against_twin(root: Path, target: str = "chignolin") -> dict[str, Any] | None:
    """Largest relative difference in virial temperature between control and twin."""
    control = _read(root / legacy_control_name(target) / "thermometry" / "shell.json")
    twin = _read(root / legacy_name(target, "drift", 0.0) / "thermometry" / "shell.json")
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
    width = max([len(cell["name"]) for cell in cells] + [46]) + 2
    header = (
        f"{'cell':<{width}}" + "".join(f"{name:>10}" for name in GATES)
        + f"{'rungs':>7}{'T keep':>8}"
    )
    print(header)
    for cell in cells:
        if cell["status"] != "evaluated":
            print(f"{cell['name']:<{width}}  not run")
            continue
        marks = "".join(f"{_mark(cell['gates'][name]):>10}" for name in GATES)
        rungs = "-" if cell["implied_rungs"] is None else str(cell["implied_rungs"])
        keep = "-" if cell["t_keep"] is None else f"{cell['t_keep']:.2f}"
        print(f"{cell['name']:<{width}}{marks}{rungs:>7}{keep:>8}")
    for cell in cells:
        for name in cell.get("failed", []) + cell.get("incomplete", []):
            print(f"  {cell['name']} {name}: {cell['gates'][name]['detail']}")
    if control is not None:
        flag = "ok" if control["passed"] else "FAIL"
        print(f"legacy control ({control['target']}): {control['value']:.3f} {flag}; {control['detail']}")
    if "floor" in verdict:
        floors = ", ".join(
            f"{direction}: " + ("none" if floor is None else f"floor {floor:g}")
            for direction, floor in verdict["floor"].items()
        )
        print(f"smallest passing floor on {', '.join(verdict['targets'])} -> {floors}")
        print(f"decision: {verdict['direction']} ({verdict['reason']})")
    else:
        passing = ", ".join(
            f"{p['knob']}/{p['direction'] or 'nodir'}/{p['gate']}" for p in verdict["passing"]
        ) or "none"
        print(f"passing on {', '.join(verdict['targets'])}: {passing}")
        print(
            f"decision: knob {verdict['knob']}, direction {verdict['direction']}, "
            f"gate {verdict['gate']} ({verdict['reason']})",
        )
    print("ok / FAIL: judged; ?: read, a report is missing; --: read, not judged; n/a: not read")
    print(
        "rungs: ladder rungs the cell's own knob needs to its hot end; "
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
    kind, records = pilot_cells(args.root)
    cells = evaluate_matrix(args.root, beta_min=args.beta_min)
    evaluated = [cell for cell in cells if cell["status"] == "evaluated"]
    if not evaluated:
        print(f"no pilot cell with thermometry/shell.json under {args.root}", file=sys.stderr)
        return 1
    verdict = decide(evaluated)
    # The decision has to hold on every target, so a target with no cell leaves
    # it provisional.
    every_target = {str(record["target"]) for record in records}
    verdict["targets_not_run"] = sorted(every_target - set(verdict["targets"]))
    control = control_against_twin(args.root) if kind == "legacy" else None
    report = {
        "root": str(args.root),
        "sampler": "af3" if kind == "af3" else "reverse_sde",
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
