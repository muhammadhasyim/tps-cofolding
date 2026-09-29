"""Pass criteria of the tempering pilot.

A pilot cell is an unbiased ladder with no exchange, run at one noise floor
``sigma_lo`` and one tilt direction. Its reports are reduced to six gates:

====  ===============================================  ======================
gate  quantity                                         passes when
====  ===============================================  ======================
G0    applied drift shift against the configured one   within 3 standard errors
G1    base rung virial and Stein ratio                 within 5% of 1
P1    noise-shell and virial temperature per band      within 10% of theory
P2    temperature of modes softer than the floor       within 10% of theory
P3    stiff geometry, hottest rung over the base rung  below 1.2, with a floor on
P4    lDDT to the base medoid, drop from the base      at most 0.05
====  ===============================================  ======================

P5, the ladder cost, is reported and not judged. The decision is the
smallest floor that passes every gate on every target; the band-pass
direction replaces the drift direction if it also passes and needs at most
half the rungs on every target.

The gates judge rungs with temperature factors in ``[beta_min, 1.25]``. A
cell whose hottest judged rung melts fails P4 at any floor; ``t_keep``, the
hottest temperature that still holds the fold, is reported with every cell
so the gates can be rerun on the ladder that is actually of use.

The functions read the JSON written by ``scripts/tempering_thermometer.py``
(``shell.json``, ``structure.json``, ``model.json``) and by
``scripts/amaro_boltzmann_report.py``. A gate whose report is missing is
*not measured* (``passed is None``), which leaves the cell incomplete rather
than passed. G1 and P2 ask for the model's own thermometer: without
``model.json`` they can fail on what was measured, and cannot pass.

P3 is judged only with a floor on. Without one every mode is heated, bonds
and angles included, so their ratio is ``1 / beta`` by design; it is reported
and does not count.

What the gates can and cannot show. G0 checks that a rung was drawn with its
shift, which is bookkeeping: a sampler whose weights do not describe it still
passes. Evidence that the weights are exact comes from the reweighting
identity and from the base rung of a ladder with exchange
(:mod:`tps_cofolding.evaluation.tps.thermal_ladder_validation`).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from statistics import median
from typing import Any

from tps_cofolding.evaluation.tps.stochastic_heun_ladder import choose_t_max_from_melting
from tps_cofolding.evaluation.tps.tempering_theory import floor_gate_temperature

__all__ = [
    "BETA_MAX",
    "BETA_MIN",
    "GATES",
    "Gate",
    "decide",
    "evaluate_cell",
    "fold_kept_up_to",
    "gate_applied_shift",
    "gate_base_reads_one",
    "gate_fold",
    "gate_noise_temperature",
    "gate_soft_mode_temperature",
    "gate_stiff_geometry",
]

#: Rungs judged: temperature factors in ``[BETA_MIN, BETA_MAX]``.
BETA_MIN = 0.6
BETA_MAX = 1.25
GATES = ("G0", "G1", "P1", "P2", "P3", "P4")
#: Noise levels above this are the sampler's start-up, not yet at temperature.
START_UP_SIGMA = 300.0
#: A band is well below the floor when it ends at or under ``floor / 3``.
BELOW_FLOOR = 1.0 / 3.0
#: A mode is softer than the floor when its variance is at least ten floors squared.
SOFT_MODE = 10.0
#: A Stein probe reads heated modes when it sits at three floors or more.
STEIN_PROBE = 3.0
DIRECTION_RUNG_RATIO = 2.0


@dataclass(frozen=True)
class Gate:
    """Outcome of one gate.

    Attributes
    ----------
    name :
        ``G0`` .. ``P4``.
    passed :
        ``None`` when the gate could not be measured.
    value, bound :
        Worst reading and the bound it is held against, in the gate's units.
    detail :
        Where the worst reading was taken, and on what evidence.
    judged :
        ``False`` for a gate that is reported and does not count toward the
        cell's verdict.
    """

    name: str
    passed: bool | None
    value: float | None
    bound: float | None
    detail: str
    judged: bool = True


def _not_measured(name: str, bound: float, why: str) -> Gate:
    return Gate(name, None, None, bound, why)


def _is_base(row: Mapping[str, Any]) -> bool:
    return abs(float(row["beta_scale"]) - 1.0) < 1e-9


def _judged(rows: Iterable[Mapping[str, Any]], beta_min: float) -> list[Mapping[str, Any]]:
    """Tempered rungs with a temperature factor in the judged range."""
    return [
        row for row in rows
        if not _is_base(row) and beta_min - 1e-9 <= float(row["beta_scale"]) <= BETA_MAX + 1e-9
    ]


def _floor(shell: Mapping[str, Any]) -> float:
    gate = shell.get("tempering_gate") or {}
    return float(gate.get("sigma_off_below") or 0.0)


def _direction(shell: Mapping[str, Any]) -> str:
    return str(shell.get("tempering_direction") or "drift")


def _worst(readings: Sequence[tuple[float, str]]) -> tuple[float, str]:
    return max(readings, key=lambda item: item[0])


def _needs_model(
    name: str,
    value: float,
    tolerance: float,
    detail: str,
    *,
    has_model: bool,
) -> Gate:
    """Verdict of a gate that asks for the model's own thermometer.

    What was measured can fail the gate on its own. It cannot pass it: without
    a Stein ratio the gate stays not measured.
    """
    if value > tolerance:
        return Gate(name, False, value, tolerance, detail)
    if not has_model:
        return Gate(
            name, None, value, tolerance,
            f"{detail}; no Stein ratio, model.json is missing",
        )
    return Gate(name, True, value, tolerance, detail)


def gate_applied_shift(shell: Mapping[str, Any]) -> Gate:
    """G0: every rung was drawn with the shift it was configured with."""
    readings = [
        (
            abs(float(row["applied_shift"]) - float(row["shift"]))
            / float(row["applied_shift_stderr"]),
            f"beta {float(row['beta_scale']):g}",
        )
        for row in shell["rungs"]
        if row.get("applied_shift") is not None and float(row.get("applied_shift_stderr") or 0) > 0
    ]
    if not readings:
        return _not_measured("G0", 3.0, "no tempered rung carries an applied shift")
    value, where = _worst(readings)
    return Gate("G0", value <= 3.0, value, 3.0, f"standard errors off, at {where}")


def gate_base_reads_one(
    shell: Mapping[str, Any],
    model: Mapping[str, Any] | None,
    *,
    tolerance: float = 0.05,
) -> Gate:
    """G1: the untempered rung reads temperature 1 on its own thermometers."""
    readings: list[tuple[float, str]] = []
    for row in shell["rungs"]:
        if _is_base(row) and row.get("virial_temperature") is not None:
            readings.append((abs(float(row["virial_temperature"]) - 1.0), "virial"))
    if not readings:
        return _not_measured("G1", tolerance, "no base rung virial")
    stein = False
    for row in (model or {}).get("rungs", []):
        if not _is_base(row):
            continue
        for probe in row["probes"]:
            if probe.get("stein_ratio") is None:
                continue
            stein = True
            readings.append(
                (
                    abs(float(probe["stein_ratio"]) - 1.0),
                    f"Stein ratio at sigma {float(probe['sigma_probe']):g}",
                ),
            )
    value, where = _worst(readings)
    return _needs_model("G1", value, tolerance, f"worst: {where}", has_model=stein)


def _band_label(band: Sequence[float | None]) -> str:
    high = "inf" if band[0] is None else f"{float(band[0]):g}"
    return f"sigma ({high}, {float(band[1]):g}]"


def gate_noise_temperature(
    shell: Mapping[str, Any],
    *,
    tolerance: float = 0.10,
    beta_min: float = BETA_MIN,
) -> Gate:
    """P1: the noised state is at the temperature the theory gives.

    The shell report carries, band by band, the harmonic theory of a
    noise-dominated mode on the cell's own schedule, gate and direction. In
    the continuum that is ``1 / beta`` inside the band and 1 well below the
    floor for the drift direction, and 1 everywhere for the band-pass
    direction; on a finite schedule it also carries the warm-up. The shell
    ratio is held against it in every band.

    The virial averages every mode, so it is held against that theory only
    where every mode is at the same temperature: inside the band, along the
    drift direction. Below the floor the modes softer than the floor keep
    their heat by design, and along the band-pass direction the resolved
    modes are heated while the shell is not.

    Bands between a third of the floor and the floor are not judged: modes
    about as soft as the floor keep part of their heat there, by an amount
    that depends on the spectrum. Nor is the start-up above sigma 300.
    """
    floor, direction = _floor(shell), _direction(shell)
    kinds = ("shell",) if direction == "bandpass" else ("shell", "virial")
    readings: list[tuple[float, str]] = []
    rows = _judged(shell["rungs"], beta_min)
    if any(f"theory_{kind}_by_band" not in row for row in rows for kind in kinds):
        return _not_measured(
            "P1", tolerance, "shell.json has no theory rows; rerun the shell subcommand",
        )
    for row in rows:
        for idx, band in enumerate(shell["sigma_bands"]):
            high, low = band[0], float(band[1])
            if high is None or float(high) > START_UP_SIGMA:
                continue
            if low < floor and float(high) > BELOW_FLOOR * floor:
                continue
            for kind in kinds:
                if kind == "virial" and low < floor:
                    continue
                measured = row[f"{kind}_by_band"][idx]
                target = row[f"theory_{kind}_by_band"][idx]
                if measured is None or target is None:
                    continue
                if not (math.isfinite(float(measured)) and float(target) > 0.0):
                    continue
                readings.append(
                    (
                        abs(float(measured) / float(target) - 1.0),
                        f"{kind}, beta {float(row['beta_scale']):g}, {_band_label(band)}",
                    ),
                )
    if not readings:
        return _not_measured("P1", tolerance, "no judged rung has a band reading")
    value, where = _worst(readings)
    return Gate("P1", value <= tolerance, value, tolerance, f"worst: {where}")


def gate_soft_mode_temperature(
    shell: Mapping[str, Any],
    structure: Mapping[str, Any] | None,
    model: Mapping[str, Any] | None,
    *,
    tolerance: float = 0.10,
    beta_min: float = BETA_MIN,
) -> Gate:
    """P2: modes softer than the floor are at ``1 / beta``.

    Structure: the median, over base-rung modes of variance at least ten
    floors squared, of the measured variance ratio over the floor law.
    Model: the Stein ratio at probes of three floors or more against
    ``1 + (1 / beta - 1) purity``. Heating rungs only.
    """
    floor, direction = _floor(shell), _direction(shell)
    readings: list[tuple[float, str]] = []
    for row in _judged((structure or {}).get("rungs", []), beta_min):
        beta = float(row["beta_scale"])
        if beta > 1.0:
            continue
        ratios = [
            float(measured) / floor_gate_temperature(beta, float(a), floor, direction=direction)
            for a, measured in zip(row["softness"], row["variance_ratio"], strict=True)
            if float(a) >= SOFT_MODE * floor * floor and math.isfinite(float(measured))
        ]
        if ratios:
            readings.append(
                (abs(median(ratios) - 1.0), f"mode variance, beta {beta:g}, {len(ratios)} modes"),
            )
    if not readings:
        return _not_measured("P2", tolerance, "no structure report with modes softer than the floor")
    stein = False
    for row in _judged((model or {}).get("rungs", []), beta_min):
        beta = float(row["beta_scale"])
        if beta > 1.0:
            continue
        for probe in row["probes"]:
            if probe.get("stein_ratio") is None or probe.get("purity") is None:
                continue
            if float(probe["sigma_probe"]) < STEIN_PROBE * floor:
                continue
            stein = True
            expected = 1.0 + (1.0 / beta - 1.0) * float(probe["purity"])
            readings.append(
                (
                    abs(float(probe["stein_ratio"]) / expected - 1.0),
                    f"Stein ratio, beta {beta:g}, sigma {float(probe['sigma_probe']):g}",
                ),
            )
    value, where = _worst(readings)
    return _needs_model("P2", value, tolerance, f"worst: {where}", has_model=stein)


def _latest_by_beta(amaro: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    sources = {
        name: rec for name, rec in (amaro.get("sources") or {}).items()
        if name.startswith("step_") and rec.get("by_beta")
    }
    if not sources:
        return []
    return list(sources[max(sources)]["by_beta"])


def gate_stiff_geometry(
    shell: Mapping[str, Any],
    structure: Mapping[str, Any] | None,
    amaro: Mapping[str, Any] | None,
    *,
    bound: float = 1.2,
    beta_min: float = BETA_MIN,
) -> Gate:
    """P3: covalent geometry of the hottest judged rung stays near the base rung's.

    Read from the AMARO configurational temperature ratio of the latest
    snapshot. Without an AMARO report, from the variance of bond and 1-3
    distances over the base rung's, which is the same question asked of the
    structures alone.
    """
    judged = _floor(shell) > 0.0

    def _verdict(value: float, detail: str) -> Gate:
        if not judged:
            return Gate(
                "P3", None, value, bound,
                f"{detail}; reported only, every mode is heated without a floor",
                judged=False,
            )
        return Gate("P3", value < bound, value, bound, detail)

    bands = [
        band for band in _latest_by_beta(amaro or {})
        if band.get("t_conf_ratio") is not None
        and beta_min - 1e-9 <= float(band["beta_mean"]) < 1.0 - 1e-9
    ]
    if bands:
        hottest = min(bands, key=lambda band: float(band["beta_mean"]))
        return _verdict(
            float(hottest["t_conf_ratio"]),
            f"AMARO T_conf ratio, beta {float(hottest['beta_mean']):g}",
        )
    rows = [
        row for row in _judged((structure or {}).get("rungs", []), beta_min)
        if float(row["beta_scale"]) < 1.0 and row.get("bond_variance_ratio") is not None
    ]
    if not rows:
        return Gate(
            "P3", None, None, bound, "no AMARO report and no structure report", judged=judged,
        )
    hottest = min(rows, key=lambda row: float(row["beta_scale"]))
    readings = [
        (float(hottest[key]), f"{label} variance ratio")
        for key, label in (("bond_variance_ratio", "bond"), ("angle_variance_ratio", "1-3"))
        if hottest.get(key) is not None and math.isfinite(float(hottest[key]))
    ]
    if not readings:
        return Gate(
            "P3", None, None, bound,
            "no AMARO report and no bonded pair in the structures", judged=judged,
        )
    value, where = _worst(readings)
    return _verdict(
        value,
        f"{where}, beta {float(hottest['beta_scale']):g} (no AMARO report; bond and 1-3 "
        "distances instead)",
    )


def gate_fold(
    structure: Mapping[str, Any] | None,
    *,
    bound: float = 0.05,
    beta_min: float = BETA_MIN,
) -> Gate:
    """P4: hot rungs keep the fold of the base rung's medoid."""
    readings = [
        (float(row["lddt_drop"]), f"beta {float(row['beta_scale']):g}")
        for row in _judged((structure or {}).get("rungs", []), beta_min)
        if row.get("lddt_drop") is not None and math.isfinite(float(row["lddt_drop"]))
    ]
    if not readings:
        return _not_measured("P4", bound, "no structure report")
    value, where = _worst(readings)
    return Gate("P4", value <= bound, value, bound, f"lDDT drop, worst at {where}")


def fold_kept_up_to(
    structure: Mapping[str, Any] | None,
    *,
    bound: float = 0.05,
) -> float | None:
    """Hottest temperature, over the model's own, that keeps lDDT within ``bound``.

    1 when the first heated rung already melts, ``None`` without a report.
    """
    rows = [
        row for row in (structure or {}).get("rungs", [])
        if row.get("lddt_drop") is not None and math.isfinite(float(row["lddt_drop"]))
    ]
    if not rows:
        return None
    try:
        return choose_t_max_from_melting(rows, max_drop=bound)
    except ValueError:
        return 1.0


def evaluate_cell(
    shell: Mapping[str, Any],
    structure: Mapping[str, Any] | None = None,
    model: Mapping[str, Any] | None = None,
    amaro: Mapping[str, Any] | None = None,
    *,
    beta_min: float = BETA_MIN,
) -> dict[str, Any]:
    """Every gate of one cell, and the ladder cost it implies."""
    gates = [
        gate_applied_shift(shell),
        gate_base_reads_one(shell, model),
        gate_noise_temperature(shell, beta_min=beta_min),
        gate_soft_mode_temperature(shell, structure, model, beta_min=beta_min),
        gate_stiff_geometry(shell, structure, amaro, beta_min=beta_min),
        gate_fold(structure, beta_min=beta_min),
    ]
    implied = shell.get("implied_rungs") or {}
    return {
        "direction": _direction(shell),
        "floor": _floor(shell),
        "gates": {gate.name: asdict(gate) for gate in gates},
        "failed": [gate.name for gate in gates if gate.judged and gate.passed is False],
        "incomplete": [gate.name for gate in gates if gate.judged and gate.passed is None],
        "not_judged": [gate.name for gate in gates if not gate.judged],
        "passed": all(gate.passed is True for gate in gates if gate.judged),
        "t_keep": fold_kept_up_to(structure),
        "implied_rungs": implied.get("cell_tilt"),
        "path_quadratic": implied.get("cell_tilt_quadratic"),
        "beta_hot": implied.get("beta_hot"),
        "target_kl": implied.get("target_kl"),
    }


def _smallest_passing_floor(
    cells: Sequence[Mapping[str, Any]],
    direction: str,
    targets: Sequence[str],
) -> float | None:
    floors = sorted({float(c["floor"]) for c in cells if c["direction"] == direction})
    for floor in floors:
        passing = {
            str(c["target"]) for c in cells
            if c["direction"] == direction and float(c["floor"]) == floor and c["passed"]
        }
        if passing >= set(targets):
            return floor
    return None


def decide(cells: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Noise floor and tilt direction the pilot supports.

    Parameters
    ----------
    cells :
        One mapping per evaluated cell with ``target``, ``direction``,
        ``floor``, ``passed`` and ``implied_rungs``.

    Returns
    -------
    dict
        ``floor`` per direction (``None`` if no floor passes on every
        target), the chosen ``direction`` (``None`` if neither has one), the
        drift-over-band-pass ``rung_ratio`` per target, and the ``reason``.
    """
    targets = sorted({str(c["target"]) for c in cells})
    floor = {
        direction: _smallest_passing_floor(cells, direction, targets)
        for direction in ("drift", "bandpass")
    }
    verdict: dict[str, Any] = {
        "targets": targets, "floor": floor, "direction": None, "rung_ratio": None,
    }
    if floor["drift"] is None and floor["bandpass"] is None:
        verdict["reason"] = "no floor passes every gate on every target"
        return verdict
    if floor["bandpass"] is None:
        verdict.update(direction="drift", reason="only the drift direction passes")
        return verdict
    if floor["drift"] is None:
        verdict.update(direction="bandpass", reason="only the band-pass direction passes")
        return verdict

    def _rungs(direction: str, target: str) -> float | None:
        for c in cells:
            if (
                c["direction"] == direction
                and str(c["target"]) == target
                and float(c["floor"]) == floor[direction]
            ):
                return None if c.get("implied_rungs") is None else float(c["implied_rungs"])
        return None

    ratio: dict[str, float | None] = {}
    for target in targets:
        drift, bandpass = _rungs("drift", target), _rungs("bandpass", target)
        ratio[target] = None if drift is None or not bandpass else drift / bandpass
    verdict["rung_ratio"] = ratio
    if all(r is not None and r >= DIRECTION_RUNG_RATIO for r in ratio.values()):
        verdict.update(
            direction="bandpass",
            reason="band-pass passes and needs at most half the rungs on every target",
        )
    else:
        verdict.update(
            direction="drift",
            reason="band-pass does not cut the ladder 2x on every target; it costs a "
            "third denoiser call per step",
        )
    return verdict
