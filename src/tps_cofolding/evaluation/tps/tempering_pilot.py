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

Algorithm 18
------------
A report with ``sampler == "af3"`` is judged by the same six gates, read on the
relative thermometers of an Algorithm 18 cell (rung over the native sampler),
and the reverse-SDE rules above do not apply to it:

====  =================================================================================
G0    noise knob: ``|c_read - c_target| <= 3 SE``; tilt knob: applied shift audit;
      base rung: ``c_read`` within 3 SE of 1
G1    base rung reads ``c = 1`` within 3 SE in every band (its shell and virial ratios
      are 1 by construction and are not judged); no model needed
P1    measured shell and virial ratio per band within 10% of the af3 recursion, in
      bands where the theory is finite and with at least three noisy steps
P2    variance ratio of each mode against its own ``T_rel`` from the recursion (median
      over modes, within 10%); Stein ratio over the base rung's against the target
P3    bond and 1-3 variance ratio below 1.2, judged in *every* cell (no floor to exempt)
P4    lDDT drop at most 0.05
P5    reported: rungs to the target per knob, ``p5 = {af3_noise, af3_tilt}``
====  =================================================================================

The rungs judged are the same range as above, ``T_rel`` in ``[1 / BETA_MIN, 1 / 1.25]``
of the rung's own target. :func:`decide` picks, among the cells that pass on every
target, the simplest ``(knob, direction, gate)`` unless a costlier one cuts the
ladder ``DIRECTION_RUNG_RATIO`` times on every target.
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
    "decide_af3",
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
#: A band is read on Algorithm 18 only with this many noisy steps in it.
MIN_NOISY_STEPS = 3
#: A base-rung mode narrower than this (A^2) is below what the coordinates
#: resolve (std under ~0.2 A; bf16 inference leaves ~0.05 A of noise on a
#: 10 A coordinate): its variance ratio is noise over noise, not a temperature.
AF3_RESOLVED_MODE = 0.05
#: A Stein probe is judged only with this many samples; fewer are reported.
STEIN_MIN_SAMPLES = 200
#: Cell-name tags of a tilt direction, and the direction they stand for.
AF3_DIRECTION_TAGS = {
    "pv": "prefix_velocity",
    "prefix_velocity": "prefix_velocity",
    "pns": "pre_noise_score",
    "pre_noise_score": "pre_noise_score",
}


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


def _is_af3(shell: Mapping[str, Any]) -> bool:
    return shell.get("sampler") == "af3"


def _is_base(row: Mapping[str, Any]) -> bool:
    if row.get("knob") is not None:
        return row["knob"] == "base"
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


def _af3_applied(shell: Mapping[str, Any]) -> list[tuple[float, str]]:
    """Standard errors off, per rung, of what an Algorithm 18 rung was drawn with."""
    readings: list[tuple[float, str]] = []
    for row in shell["rungs"]:
        knob = row.get("knob")
        beta = f"beta {float(row['beta_scale']):g}"
        if knob in ("base", "noise"):
            read, stderr = row.get("noise_scale_read"), row.get("noise_scale_read_stderr")
            if read is None or not stderr or float(stderr) <= 0.0:
                continue
            target = 1.0 if knob == "base" else float(row["noise_scale_target"])
            label = "base noise scale" if knob == "base" else f"noise scale, {beta}"
            readings.append((abs(float(read) - target) / float(stderr), label))
        elif row.get("applied_shift") is not None and float(row.get("applied_shift_stderr") or 0) > 0:
            readings.append(
                (
                    abs(float(row["applied_shift"]) - float(row["shift"]))
                    / float(row["applied_shift_stderr"]),
                    f"applied shift, {beta}",
                ),
            )
    return readings


def gate_applied_shift(shell: Mapping[str, Any]) -> Gate:
    """G0: every rung was drawn with the shift (and noise scale) it was configured with.

    Algorithm 18: a noise rung reads back its ``c`` from the recorded ``(E, D, Q)``,
    a tilt rung its shift, and the base rung must read ``c = 1``.
    """
    if _is_af3(shell):
        af3 = _af3_applied(shell)
        if not af3:
            return _not_measured("G0", 3.0, "no rung carries a noise scale or shift reading")
        value, where = _worst(af3)
        return Gate("G0", value <= 3.0, value, 3.0, f"standard errors off, at {where}")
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
    """G1: the untempered rung reads temperature 1 on its own thermometers.

    Algorithm 18: the base rung reads the noise scale 1 in every band (3 SE); its
    shell and virial ratios are 1 by construction, and the model is not asked.
    """
    if _is_af3(shell):
        return _af3_base_reads_one(shell)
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


def _af3_base_reads_one(shell: Mapping[str, Any], *, bound: float = 3.0) -> Gate:
    readings: list[tuple[float, str]] = []
    for row in shell["rungs"]:
        if not _is_base(row):
            continue
        by_band = row.get("noise_scale_by_band") or {}
        stderr_by_band = row.get("noise_scale_stderr_by_band") or {}
        for label, value in by_band.items():
            stderr = stderr_by_band.get(label)
            if value is None or not stderr or float(stderr) <= 0.0:
                continue
            readings.append((abs(float(value) - 1.0) / float(stderr), f"sigma band {label}"))
    if not readings:
        return _not_measured("G1", bound, "no base rung noise scale by band")
    value, where = _worst(readings)
    return Gate("G1", value <= bound, value, bound, f"standard errors off, worst: {where}")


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

    Algorithm 18: the ratios over the base rung are held against the af3
    recursion in every band where the theory is finite and at least three noisy
    steps fall (the shell of the first step is not defined, and the deterministic
    tail carries no noise to read).
    """
    if _is_af3(shell):
        return _af3_noise_bands(shell, tolerance, beta_min)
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


def _af3_noise_bands(shell: Mapping[str, Any], tolerance: float, beta_min: float) -> Gate:
    kinds = ("shell", "virial")
    rows = _judged(shell["rungs"], beta_min)
    if any(
        f"theory_{kind}_by_band" not in row or f"{kind}_ratio_by_band" not in row
        for row in rows for kind in kinds
    ):
        return _not_measured(
            "P1", tolerance, "shell.json has no theory rows; rerun the shell subcommand",
        )
    labels = list(
        shell.get("sigma_band_labels")
        or [f"{'inf' if b[0] is None else format(float(b[0]), 'g')}-{float(b[1]):g}"
            for b in shell["sigma_bands"]],
    )
    steps = shell.get("noisy_steps_by_band")
    readings: list[tuple[float, str]] = []
    for row in rows:
        for idx, label in enumerate(labels):
            if steps is not None and int(steps[idx]) < MIN_NOISY_STEPS:
                continue
            for kind in kinds:
                measured = row[f"{kind}_ratio_by_band"].get(label)
                target = row[f"theory_{kind}_by_band"][idx]
                if measured is None or target is None:
                    continue
                if not (math.isfinite(float(measured)) and math.isfinite(float(target))):
                    continue
                if float(target) <= 0.0:
                    continue
                readings.append(
                    (
                        abs(float(measured) / float(target) - 1.0),
                        f"{kind}, beta {float(row['beta_scale']):g}, sigma band {label}",
                    ),
                )
    if not readings:
        return _not_measured("P1", tolerance, "no judged rung has a band reading")
    value, where = _worst(readings)
    return Gate("P1", value <= tolerance, value, tolerance, f"worst: {where}")


def _af3_soft_modes(
    structure: Mapping[str, Any] | None,
    model: Mapping[str, Any] | None,
    tolerance: float,
    beta_min: float,
) -> Gate:
    readings: list[tuple[float, str]] = []
    for row in _judged((structure or {}).get("rungs", []), beta_min):
        beta = float(row["beta_scale"])
        if beta > 1.0 or row.get("theory_temperature") is None:
            continue
        softness = row.get("softness") or [float("inf")] * len(row["variance_ratio"])
        ratios = [
            float(measured) / float(expected)
            for expected, measured, a in zip(
                row["theory_temperature"], row["variance_ratio"], softness, strict=True,
            )
            if math.isfinite(float(measured)) and math.isfinite(float(expected))
            and float(expected) > 0.0 and float(a) >= AF3_RESOLVED_MODE
        ]
        if ratios:
            readings.append(
                (
                    abs(median(ratios) - 1.0),
                    f"mode variance, beta {beta:g}, {len(ratios)} resolved modes",
                ),
            )
    if not readings:
        return _not_measured(
            "P2", tolerance, "no structure report with the af3 temperature of a resolved mode",
        )
    stein = False
    sparse = 0
    model_rows = list((model or {}).get("rungs", []))
    base = next((row for row in model_rows if _is_base(row)), None)
    base_by_sigma = {
        float(probe["sigma_probe"]): float(probe["stein_ratio"])
        for probe in (base or {}).get("probes", [])
        if probe.get("stein_ratio") is not None
    }
    for row in _judged(model_rows, beta_min):
        if float(row["beta_scale"]) > 1.0 or row.get("target_temperature") is None:
            continue
        target = float(row["target_temperature"])
        for probe in row["probes"]:
            sigma = float(probe["sigma_probe"])
            if probe.get("stein_ratio") is None or probe.get("purity") is None:
                continue
            if not base_by_sigma.get(sigma):
                continue
            n_samples = probe.get("n_samples")
            if n_samples is not None and int(n_samples) < STEIN_MIN_SAMPLES:
                sparse += 1
                continue
            stein = True
            # Every mode of the noise knob is at ``1 / beta``; a tilt rung heats the
            # modes the probe resolves and leaves the rest, so its reading is a mixture.
            expected = (
                target if row.get("knob") == "noise"
                else 1.0 + (target - 1.0) * float(probe["purity"])
            )
            measured = float(probe["stein_ratio"]) / base_by_sigma[sigma]
            readings.append(
                (
                    abs(measured / expected - 1.0),
                    f"Stein ratio over the base, beta {float(row['beta_scale']):g}, "
                    f"sigma {sigma:g}",
                ),
            )
    value, where = _worst(readings)
    if sparse and not stein:
        # The structures carry the model's per-mode temperature on this
        # sampler; a Stein probe with too few samples is reported, not judged.
        return Gate(
            "P2", value <= tolerance, value, tolerance,
            f"worst: {where}; {sparse} Stein probe(s) with fewer than "
            f"{STEIN_MIN_SAMPLES} samples reported only",
        )
    return _needs_model("P2", value, tolerance, f"worst: {where}", has_model=stein)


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

    Algorithm 18: every measured mode is held against its own relative
    temperature from the recursion (``theory_temperature``, computed at the
    mode's softness), and the Stein ratio, over the base rung's at the same
    probe, against the rung's target (a mixture by purity on the tilt knob).
    """
    if _is_af3(shell):
        return _af3_soft_modes(structure, model, tolerance, beta_min)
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
    # A floor is what exempts the reverse-SDE cell; Algorithm 18 heats no mode
    # without the deterministic tail, so every cell is held to the bound.
    judged = _is_af3(shell) or _floor(shell) > 0.0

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
    af3_fields: dict[str, Any] = {}
    cell_rungs = implied.get("cell_tilt")
    if _is_af3(shell):
        p5 = {"af3_noise": implied.get("af3_noise"), "af3_tilt": implied.get("af3_tilt")}
        af3_fields = {"sampler": "af3", "knob": shell.get("knob"), "p5": p5}
        cell_rungs = p5["af3_tilt"] if shell.get("knob") == "tilt" else p5["af3_noise"]
    return {
        **af3_fields,
        "direction": _direction(shell),
        "floor": _floor(shell),
        "gates": {gate.name: asdict(gate) for gate in gates},
        "failed": [gate.name for gate in gates if gate.judged and gate.passed is False],
        "incomplete": [gate.name for gate in gates if gate.judged and gate.passed is None],
        "not_judged": [gate.name for gate in gates if not gate.judged],
        "passed": all(gate.passed is True for gate in gates if gate.judged),
        "t_keep": fold_kept_up_to(structure),
        "implied_rungs": cell_rungs,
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
        Cells that carry a ``knob`` are Algorithm 18 cells and go to
        :func:`decide_af3`.
    """
    if any("knob" in c for c in cells):
        return decide_af3(cells)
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


def _af3_direction(value: Any) -> str | None:
    """Long name of a cell's tilt direction; ``None`` for the noise knob's ``nodir``."""
    if value is None or str(value) == "nodir":
        return None
    return AF3_DIRECTION_TAGS.get(str(value), str(value))


def _af3_config(cell: Mapping[str, Any]) -> tuple[str, str | None, str]:
    return str(cell["knob"]), _af3_direction(cell.get("direction")), str(cell["gate"])


def _af3_simplicity(config: tuple[str, str | None, str]) -> tuple[int, int, int]:
    """Cheapest first: the noise knob, then no extra denoiser call, then no gate."""
    knob, direction, gate = config
    return (
        0 if knob == "noise" else 1,
        1 if direction == "pre_noise_score" else 0,
        0 if gate == "g0" else 1,
    )


def decide_af3(cells: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Knob, tilt direction and gate the Algorithm 18 pilot supports.

    A configuration ``(knob, direction, gate)`` is a candidate when its cell
    passes on every target. The simplest candidate (noise knob before tilt,
    prefix velocity before the pre-noise score, no gate before a gate) is kept
    unless a costlier one needs at most ``1 / DIRECTION_RUNG_RATIO`` of its
    rungs on every target, which is what pays for the extra work.

    Parameters
    ----------
    cells :
        One mapping per evaluated cell with ``target``, ``knob``, ``direction``
        (``None``, ``nodir`` or a direction / its ``pv`` ``pns`` tag), ``gate``,
        ``passed`` and ``implied_rungs``.

    Returns
    -------
    dict
        ``knob``, ``direction``, ``gate`` of the choice (``None`` when nothing
        passes), ``passing`` (every candidate, simplest first), ``rung_ratio``
        (simplest candidate's rungs over the choice's, per target) and ``reason``.
    """
    targets = sorted({str(c["target"]) for c in cells})
    by_config: dict[tuple[str, str | None, str], dict[str, Mapping[str, Any]]] = {}
    for cell in cells:
        by_config.setdefault(_af3_config(cell), {})[str(cell["target"])] = cell
    candidates = sorted(
        (
            config for config, per_target in by_config.items()
            if set(per_target) >= set(targets) and all(per_target[t]["passed"] for t in targets)
        ),
        key=_af3_simplicity,
    )
    verdict: dict[str, Any] = {
        "targets": targets,
        "knob": None,
        "direction": None,
        "gate": None,
        "passing": [
            {"knob": k, "direction": d, "gate": g} for k, d, g in candidates
        ],
        "rung_ratio": None,
    }
    if not candidates:
        verdict["reason"] = "no cell passes every gate on every target"
        return verdict

    def _rungs(config: tuple[str, str | None, str], target: str) -> float | None:
        raw = by_config[config][target].get("implied_rungs")
        return None if raw is None else float(raw)

    def _ratio(worse: tuple[str, str | None, str], better: tuple[str, str | None, str]):
        out: dict[str, float | None] = {}
        for target in targets:
            a, b = _rungs(worse, target), _rungs(better, target)
            out[target] = None if a is None or not b else a / b
        return out

    chosen = candidates[0]
    replaced = False
    for challenger in candidates[1:]:
        ratio = _ratio(chosen, challenger)
        if all(r is not None and r >= DIRECTION_RUNG_RATIO for r in ratio.values()):
            chosen, replaced = challenger, True
    verdict.update(knob=chosen[0], direction=chosen[1], gate=chosen[2])
    verdict["rung_ratio"] = _ratio(candidates[0], chosen)
    if len(candidates) == 1:
        verdict["reason"] = "only one configuration passes on every target"
    elif replaced:
        verdict["reason"] = (
            "cuts the ladder 2x or more on every target over the simplest passing "
            "configuration"
        )
    else:
        verdict["reason"] = (
            "simplest passing configuration; no other cuts the ladder 2x on every target"
        )
    return verdict
