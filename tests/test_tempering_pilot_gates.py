"""Pass criteria of the tempering pilot, read from the thermometer reports.

The reports here are written by hand in the layout
``scripts/tempering_thermometer.py`` and ``scripts/amaro_boltzmann_report.py``
produce, so each gate is tested on a cell that should pass and on cells that
fail it for one reason.
"""

from __future__ import annotations

import copy
import math

import pytest

from tps_cofolding.evaluation.tps.tempering_pilot import (
    decide,
    evaluate_cell,
    gate_applied_shift,
    gate_base_reads_one,
    gate_fold,
    gate_noise_temperature,
    gate_soft_mode_temperature,
    gate_stiff_geometry,
)
from tps_cofolding.evaluation.tps.tempering_theory import (
    bandpass_amplitude,
    floor_gate_temperature,
    thermal_drift_shift,
)

SIGMA_BANDS = [
    [None, 300.0], [300.0, 50.0], [50.0, 10.0], [10.0, 3.0], [3.0, 1.0],
    [1.0, 0.3], [0.3, 0.1], [0.1, 0.03], [0.03, 0.0],
]
BETAS = (1.0, 0.8, 0.6)
SOFTNESS = (25.0, 9.0, 4.0, 1.0, 0.25, 0.04)


def _band_profile(beta: float, floor: float, direction: str) -> list[float]:
    """Harmonic theory of a noise-dominated mode in each sigma band.

    The start-up band is still warming up, which the theory knows about.
    """
    out = []
    for hi, lo in SIGMA_BANDS:
        hot = 1.0 if direction == "bandpass" or lo < floor else 1.0 / beta
        out.append(0.5 * (1.0 + hot) if hi is None else hot)
    return out


def _shell(floor: float = 0.3, direction: str = "drift") -> dict:
    rows = []
    for beta in BETAS:
        shift = (
            -bandpass_amplitude(beta) if direction == "bandpass" else thermal_drift_shift(beta)
        )
        row = {
            "beta_scale": beta,
            "shift": shift,
            "n_paths": 28,
            "target_temperature": 1.0 / beta,
            "virial_temperature": 1.0 / beta,
            "shell_temperature": 1.0 if direction == "bandpass" else 1.0 / beta,
            "virial_by_band": _band_profile(beta, floor, direction),
            "shell_by_band": _band_profile(beta, floor, direction),
            "theory_virial_by_band": _band_profile(beta, floor, direction),
            "theory_shell_by_band": _band_profile(beta, floor, direction),
            "path_quadratic": 4000.0,
        }
        if beta != 1.0:
            row["applied_shift"] = shift + 0.001
            row["applied_shift_stderr"] = 0.003
        rows.append(row)
    return {
        "tempering_direction": direction,
        "tempering_gate": {"kind": "band", "sigma_off_below": floor},
        "sigma_bands": SIGMA_BANDS,
        "rungs": rows,
        "implied_rungs": {
            "beta_hot": 0.7, "target_kl": 1.0, "cell_tilt": 8, "cell_tilt_quadratic": 4000.0,
        },
    }


def _structure(floor: float = 0.3, direction: str = "drift") -> dict:
    rows = []
    for beta in BETAS[1:]:
        rows.append(
            {
                "beta_scale": beta,
                "softness": list(SOFTNESS),
                "variance_ratio": [
                    floor_gate_temperature(beta, a, floor, direction=direction)
                    for a in SOFTNESS
                ],
                "lddt_to_base_medoid": 0.95,
                "lddt_drop": 0.02,
                "bond_variance_ratio": 1.03,
                "angle_variance_ratio": 1.05,
            },
        )
    return {"base": {"lddt_to_medoid": 0.97}, "rungs": rows}


def _model(floor: float = 0.3) -> dict:
    rows = []
    for beta in BETAS:
        probes = []
        for sigma in (0.3, 1.0, 3.0, 10.0):
            purity = 0.8
            probes.append(
                {
                    "sigma_probe": sigma,
                    "purity": purity,
                    "stein_ratio": 1.0 + (1.0 / beta - 1.0) * purity,
                },
            )
        rows.append({"beta_scale": beta, "probes": probes})
    return {"rungs": rows}


def _amaro(ratios: tuple[float, ...] = (1.0, 1.05, 1.12)) -> dict:
    bands = [
        {"label": "beta=1", "beta_mean": 1.0, "t_conf_ratio": ratios[0]},
        {"label": "beta=0.800-0.800", "beta_mean": 0.8, "t_conf_ratio": ratios[1]},
        {"label": "beta=0.600-0.600", "beta_mean": 0.6, "t_conf_ratio": ratios[2]},
    ]
    return {"sources": {"step_000000000004": {"by_beta": bands}}}


def _hot(report: dict, beta: float = 0.6) -> dict:
    return next(r for r in report["rungs"] if abs(r["beta_scale"] - beta) < 1e-9)


# --- G0 ----------------------------------------------------------------------


def test_applied_shift_passes_within_three_standard_errors() -> None:
    gate = gate_applied_shift(_shell())
    assert gate.passed is True
    assert gate.value == pytest.approx(1.0 / 3.0)
    assert gate.bound == 3.0


def test_applied_shift_fails_when_a_rung_was_drawn_with_another_shift() -> None:
    shell = _shell()
    _hot(shell)["applied_shift"] += 0.02
    gate = gate_applied_shift(shell)
    assert gate.passed is False
    assert "0.6" in gate.detail


def test_applied_shift_is_not_measured_without_tempered_rungs() -> None:
    shell = _shell()
    shell["rungs"] = shell["rungs"][:1]
    assert gate_applied_shift(shell).passed is None


# --- G1 ----------------------------------------------------------------------


def test_base_rung_reads_one_on_both_thermometers() -> None:
    gate = gate_base_reads_one(_shell(), _model())
    assert gate.passed is True
    assert gate.value == pytest.approx(0.0, abs=1e-12)


def test_base_rung_fails_when_the_virial_is_off() -> None:
    shell = _shell()
    shell["rungs"][0]["virial_temperature"] = 1.08
    gate = gate_base_reads_one(shell, _model())
    assert gate.passed is False
    assert gate.value == pytest.approx(0.08)


def test_base_rung_fails_when_the_stein_ratio_is_off() -> None:
    model = _model()
    model["rungs"][0]["probes"][2]["stein_ratio"] = 0.93
    gate = gate_base_reads_one(_shell(), model)
    assert gate.passed is False
    assert "stein" in gate.detail.lower()


def test_base_rung_is_not_measured_without_the_model_report() -> None:
    """The virial is one of the two thermometers the gate asks for."""
    gate = gate_base_reads_one(_shell(), None)
    assert gate.passed is None
    assert gate.value == pytest.approx(0.0, abs=1e-12)
    assert "model.json" in gate.detail


def test_base_rung_fails_on_the_virial_even_without_the_model_report() -> None:
    shell = _shell()
    shell["rungs"][0]["virial_temperature"] = 1.08
    assert gate_base_reads_one(shell, None).passed is False


# --- P1 ----------------------------------------------------------------------


@pytest.mark.parametrize("direction", ["drift", "bandpass"])
@pytest.mark.parametrize("floor", [0.0, 0.3, 1.0])
def test_noise_temperature_passes_on_the_ideal_profile(direction, floor) -> None:
    gate = gate_noise_temperature(_shell(floor, direction))
    assert gate.passed is True
    assert gate.value == pytest.approx(0.0, abs=1e-12)


def test_noise_temperature_fails_when_the_shell_collapses_inside_the_band() -> None:
    shell = _shell(0.0)
    # The off-distribution signature of large systems: shell ratio 0.4 at low noise.
    _hot(shell)["shell_by_band"][-2] = 0.4 * (1.0 / 0.6)
    gate = gate_noise_temperature(shell)
    assert gate.passed is False
    assert gate.value == pytest.approx(0.6)
    assert "0.1" in gate.detail and "0.03" in gate.detail


def test_noise_temperature_fails_when_the_shell_stays_hot_well_below_the_floor() -> None:
    shell = _shell(0.3)
    _hot(shell)["shell_by_band"][-1] = 1.3
    gate = gate_noise_temperature(shell)
    assert gate.passed is False
    assert gate.value == pytest.approx(0.3)


def test_the_virial_below_the_floor_may_carry_the_heat_of_soft_modes() -> None:
    """Modes softer than the floor keep their heat by design, and the virial
    averages every mode: at beta 0.6 with a fifth of the modes soft it reads
    13% above a stiff mode's theory."""
    shell = _shell(0.3)
    _hot(shell)["virial_by_band"][-1] = 1.135
    _hot(shell)["virial_by_band"][-2] = 1.135
    assert gate_noise_temperature(shell).passed is True
    # Inside the band the virial is still judged.
    _hot(shell)["virial_by_band"][3] = 1.135
    assert gate_noise_temperature(shell).passed is False


def test_noise_temperature_does_not_judge_the_bands_next_to_the_floor() -> None:
    shell = _shell(0.3)
    # (0.3, 0.1] is where the shell relaxes; any reading is allowed there.
    _hot(shell)["shell_by_band"][6] = 1.35
    _hot(shell)["virial_by_band"][6] = 1.35
    assert gate_noise_temperature(shell).passed is True


def test_noise_temperature_ignores_the_start_up_band_and_empty_bands() -> None:
    shell = _shell(0.0)
    for row in shell["rungs"]:
        row["shell_by_band"][0] = 3.0
        row["virial_by_band"][0] = 3.0
        row["shell_by_band"][-1] = None
        row["virial_by_band"][-1] = None
        row["theory_shell_by_band"][-2] = None
    assert gate_noise_temperature(shell).passed is True


def test_noise_temperature_is_held_against_the_theory_on_the_cells_schedule() -> None:
    """A coarse schedule warms up slowly; the theory row carries that, the
    continuum value 1 / beta does not."""
    shell = _shell(0.0)
    hot = _hot(shell)
    for key in ("virial_by_band", "shell_by_band", "theory_virial_by_band", "theory_shell_by_band"):
        hot[key][1] = 1.23
    assert gate_noise_temperature(shell).passed is True
    hot["theory_shell_by_band"][1] = 1.0 / 0.6
    gate = gate_noise_temperature(shell)
    assert gate.passed is False
    assert gate.value == pytest.approx(1.0 - 1.23 * 0.6)


def test_noise_temperature_is_not_measured_without_the_theory_rows() -> None:
    shell = _shell(0.0)
    for row in shell["rungs"]:
        row.pop("theory_shell_by_band")
        row.pop("theory_virial_by_band")
    gate = gate_noise_temperature(shell)
    assert gate.passed is None
    assert "shell subcommand" in gate.detail


def test_a_bandpass_rung_may_carry_heat_in_its_virial() -> None:
    # Resolved modes are heated and the virial averages them in; only the
    # noise shell has to stay nominal.
    shell = _shell(0.3, "bandpass")
    _hot(shell)["virial_by_band"][4] = 1.3
    assert gate_noise_temperature(shell).passed is True


def test_bandpass_noise_shell_must_stay_nominal() -> None:
    shell = _shell(0.3, "bandpass")
    _hot(shell)["shell_by_band"][3] = 1.2
    gate = gate_noise_temperature(shell)
    assert gate.passed is False
    assert gate.value == pytest.approx(0.2)


def test_rungs_hotter_than_the_judged_range_are_left_out() -> None:
    shell = _shell(0.0)
    extra = copy.deepcopy(_hot(shell))
    extra["beta_scale"] = 0.5
    extra["shell_by_band"] = [0.2] * len(SIGMA_BANDS)
    shell["rungs"].append(extra)
    assert gate_noise_temperature(shell).passed is True
    assert gate_noise_temperature(shell, beta_min=0.5).passed is False


# --- P2 ----------------------------------------------------------------------


@pytest.mark.parametrize("direction", ["drift", "bandpass"])
@pytest.mark.parametrize("floor", [0.0, 0.3])
def test_soft_modes_pass_on_the_floor_law(direction, floor) -> None:
    gate = gate_soft_mode_temperature(
        _shell(floor, direction), _structure(floor, direction), _model(floor),
    )
    assert gate.passed is True
    assert gate.value == pytest.approx(0.0, abs=1e-9)


def test_soft_modes_fail_when_they_stay_cold() -> None:
    structure = _structure(0.3)
    _hot(structure)["variance_ratio"] = [1.0] * len(SOFTNESS)
    gate = gate_soft_mode_temperature(_shell(0.3), structure, _model(0.3))
    assert gate.passed is False
    assert gate.value == pytest.approx(1.0 - 1.0 / (1.0 / 0.6), rel=0.05)


def test_soft_modes_are_the_ones_softer_than_the_floor() -> None:
    # With a floor of 1, only modes of variance >= 10 are judged; the stiffer
    # ones may read anything.
    structure = _structure(1.0)
    ratios = _hot(structure)["variance_ratio"]
    _hot(structure)["variance_ratio"] = ratios[:1] + [5.0] * (len(SOFTNESS) - 1)
    assert gate_soft_mode_temperature(_shell(1.0), structure, _model(1.0)).passed is True


def test_soft_modes_are_not_measured_when_no_mode_is_soft_enough() -> None:
    structure = _structure(3.0)
    gate = gate_soft_mode_temperature(_shell(3.0), structure, None)
    assert gate.passed is None


def test_soft_modes_fail_on_the_stein_ratio() -> None:
    model = _model(0.3)
    _hot(model)["probes"][-1]["stein_ratio"] = 1.0
    gate = gate_soft_mode_temperature(_shell(0.3), _structure(0.3), model)
    assert gate.passed is False
    assert "stein" in gate.detail.lower()


def test_stein_probes_below_three_floors_are_left_out() -> None:
    model = _model(0.3)
    # sigma_probe = 0.3 sits at the floor: modes it resolves are half heated.
    _hot(model)["probes"][0]["stein_ratio"] = 1.0
    assert gate_soft_mode_temperature(_shell(0.3), _structure(0.3), model).passed is True


def test_soft_modes_are_not_measured_without_the_model_report() -> None:
    """Mode variances are read from structures; the gate also asks for the
    model's own thermometer."""
    gate = gate_soft_mode_temperature(_shell(0.3), _structure(0.3), None)
    assert gate.passed is None
    assert "model.json" in gate.detail


def test_soft_modes_fail_on_the_structures_even_without_the_model_report() -> None:
    structure = _structure(0.3)
    _hot(structure)["variance_ratio"] = [1.0] * len(SOFTNESS)
    assert gate_soft_mode_temperature(_shell(0.3), structure, None).passed is False


# --- P3 ----------------------------------------------------------------------


def test_stiff_geometry_passes_on_the_amaro_ratio() -> None:
    gate = gate_stiff_geometry(_shell(), _structure(), _amaro())
    assert gate.passed is True
    assert gate.value == pytest.approx(1.12)
    assert gate.bound == 1.2


def test_stiff_geometry_fails_on_a_strained_hot_rung() -> None:
    gate = gate_stiff_geometry(_shell(), _structure(), _amaro((1.0, 1.3, 4.5)))
    assert gate.passed is False
    assert gate.value == pytest.approx(4.5)


def test_stiff_geometry_reads_the_latest_snapshot() -> None:
    amaro = _amaro()
    amaro["sources"]["step_000000000002"] = {
        "by_beta": [{"label": "beta=0.600-0.600", "beta_mean": 0.6, "t_conf_ratio": 9.0}],
    }
    amaro["sources"]["terminal_ensemble"] = {"all": {}}
    assert gate_stiff_geometry(_shell(), _structure(), amaro).passed is True


def test_stiff_geometry_falls_back_to_bond_and_angle_variance() -> None:
    gate = gate_stiff_geometry(_shell(), _structure(), None)
    assert gate.passed is True
    assert gate.value == pytest.approx(1.05)
    assert "bond" in gate.detail

    structure = _structure()
    _hot(structure)["bond_variance_ratio"] = 1.6
    gate = gate_stiff_geometry(_shell(), structure, None)
    assert gate.passed is False
    assert gate.value == pytest.approx(1.6)


def test_stiff_geometry_is_not_measured_without_either_report() -> None:
    gate = gate_stiff_geometry(_shell(), None, None)
    assert gate.passed is None and gate.judged is True


def test_stiff_geometry_is_reported_but_not_judged_without_a_floor() -> None:
    """All-modes heating heats bonds to 1 / beta by design; holding it to 1.2
    would rule the option out before the pilot ran."""
    gate = gate_stiff_geometry(_shell(0.0), _structure(0.0), _amaro((1.0, 1.3, 1.7)))
    assert gate.judged is False
    assert gate.passed is None
    assert gate.value == pytest.approx(1.7)
    cell = evaluate_cell(_shell(0.0), _structure(0.0), _model(0.0), _amaro((1.0, 1.3, 1.7)))
    assert cell["passed"] is True
    assert cell["incomplete"] == [] and cell["failed"] == []
    assert cell["not_judged"] == ["P3"]


# --- P4 ----------------------------------------------------------------------


def test_fold_is_kept_when_lddt_drops_by_at_most_the_bound() -> None:
    gate = gate_fold(_structure())
    assert gate.passed is True
    assert gate.value == pytest.approx(0.02)
    assert gate.bound == 0.05


def test_fold_is_lost_when_a_hot_rung_melts() -> None:
    structure = _structure()
    _hot(structure)["lddt_drop"] = 0.21
    gate = gate_fold(structure)
    assert gate.passed is False
    assert gate.value == pytest.approx(0.21)


def test_fold_is_not_measured_without_a_structure_report() -> None:
    assert gate_fold(None).passed is None


# --- cell and decision -------------------------------------------------------


def test_a_cell_passes_when_every_gate_does() -> None:
    cell = evaluate_cell(_shell(), _structure(), _model(), _amaro())
    assert cell["passed"] is True
    assert cell["direction"] == "drift"
    assert cell["floor"] == 0.3
    assert set(cell["gates"]) == {"G0", "G1", "P1", "P2", "P3", "P4"}
    assert cell["implied_rungs"] == 8
    assert cell["path_quadratic"] == 4000.0


def test_a_cell_with_an_unmeasured_gate_is_incomplete_not_passed() -> None:
    cell = evaluate_cell(_shell(), None, None, None)
    assert cell["passed"] is False
    assert cell["incomplete"] == ["G1", "P2", "P3", "P4"]
    assert cell["failed"] == []
    assert cell["not_judged"] == []


def _cell(target: str, direction: str, floor: float, passed: bool, rungs: int) -> dict:
    return {
        "target": target, "direction": direction, "floor": floor,
        "passed": passed, "implied_rungs": rungs,
    }


def test_decision_is_the_smallest_floor_that_passes_on_every_target() -> None:
    cells = [
        _cell("chignolin", "drift", 0.0, True, 40),
        _cell("mek1_fzc", "drift", 0.0, False, 60),
        _cell("chignolin", "drift", 0.1, True, 30),
        _cell("mek1_fzc", "drift", 0.1, False, 50),
        _cell("chignolin", "drift", 0.3, True, 20),
        _cell("mek1_fzc", "drift", 0.3, True, 40),
        _cell("chignolin", "drift", 1.0, True, 10),
        _cell("mek1_fzc", "drift", 1.0, True, 30),
    ]
    verdict = decide(cells)
    assert verdict["floor"] == {"drift": 0.3, "bandpass": None}
    assert verdict["direction"] == "drift"
    assert verdict["targets"] == ["chignolin", "mek1_fzc"]


def test_bandpass_is_adopted_when_it_halves_the_ladder_on_every_target() -> None:
    cells = [
        _cell("chignolin", "drift", 0.3, True, 20),
        _cell("mek1_fzc", "drift", 0.3, True, 40),
        _cell("chignolin", "bandpass", 0.3, True, 10),
        _cell("mek1_fzc", "bandpass", 0.3, True, 12),
    ]
    verdict = decide(cells)
    assert verdict["direction"] == "bandpass"
    assert verdict["rung_ratio"] == {"chignolin": 2.0, "mek1_fzc": pytest.approx(40 / 12)}

    cells[2] = _cell("chignolin", "bandpass", 0.3, True, 14)
    verdict = decide(cells)
    assert verdict["direction"] == "drift"
    assert "2x" in verdict["reason"]


def test_bandpass_alone_passing_is_adopted() -> None:
    cells = [
        _cell("chignolin", "drift", 0.3, False, 20),
        _cell("chignolin", "bandpass", 0.3, True, 10),
    ]
    verdict = decide(cells)
    assert verdict["floor"] == {"drift": None, "bandpass": 0.3}
    assert verdict["direction"] == "bandpass"


def test_no_decision_when_nothing_passes_or_a_target_is_missing() -> None:
    assert decide([_cell("chignolin", "drift", 0.3, False, 20)])["direction"] is None
    cells = [
        _cell("chignolin", "drift", 0.3, True, 20),
        _cell("mek1_fzc", "drift", 1.0, True, 20),
        _cell("chignolin", "drift", 1.0, True, 20),
    ]
    # Floor 0.3 was not run on mek1, so it cannot be the decision.
    assert decide(cells)["floor"]["drift"] == 1.0


def test_stiff_geometry_is_not_measured_when_the_structures_have_no_bonds() -> None:
    structure = _structure()
    for row in structure["rungs"]:
        row["bond_variance_ratio"] = float("nan")
        row["angle_variance_ratio"] = float("nan")
    assert gate_stiff_geometry(_shell(), structure, None).passed is None


def test_a_cell_reports_how_hot_it_keeps_its_fold() -> None:
    """P4 fails a cell whose hottest judged rung melts; the ladder top that
    would still hold is what to rerun the gates with."""
    structure = _structure()
    assert evaluate_cell(_shell(), structure)["t_keep"] == pytest.approx(1.0 / 0.6)
    _hot(structure)["lddt_drop"] = 0.3
    cell = evaluate_cell(_shell(), structure)
    assert cell["gates"]["P4"]["passed"] is False
    assert cell["t_keep"] == pytest.approx(1.0 / 0.8)
    for row in structure["rungs"]:
        row["lddt_drop"] = 0.3
    assert evaluate_cell(_shell(), structure)["t_keep"] == 1.0
    assert evaluate_cell(_shell(), None)["t_keep"] is None


# =============================================================================
# Algorithm 18 (af3): the noise knob and the tilt knob, one relative temperature
# =============================================================================

AF3_LABELS = [
    "inf-300", "300-50", "50-10", "10-3", "3-1", "1-0.3", "0.3-0.1", "0.1-0.03", "0.03-0",
]
#: Noisy steps per band: the schedule stops injecting noise below sigma ~ 1.
AF3_STEPS = [0, 11, 13, 8, 5, 0, 0, 0, 0]
AF3_TILT_TEMPERATURES = (1.0, 1.15, 1.3)
AF3_SE = 0.004


def _by_label(values: list) -> dict:
    return dict(zip(AF3_LABELS, values))


def _af3_profile(temperature: float) -> list:
    """Relative shell of a rung: the first band is still settling, empty bands are ``None``."""
    settled = [None, 0.5 * (1.0 + temperature), temperature, temperature, temperature]
    return settled + [None] * 4


def _af3_row(knob: str, temperature: float, *, shift: float = 0.0) -> dict:
    beta = 1.0 / temperature
    c = 1.0 / math.sqrt(beta) if knob == "noise" else 1.0
    profile = _af3_profile(temperature)
    row = {
        "sampler": "af3",
        "knob": knob,
        "beta_scale": beta,
        "shift": shift,
        "n_paths": 40,
        "target_temperature": temperature,
        "noise_scale_target": c,
        "noise_scale_read": c + 0.001,
        "noise_scale_read_stderr": AF3_SE,
        "noise_scale_by_band": _by_label([None if v is None else c for v in profile]),
        "noise_scale_stderr_by_band": _by_label([None if v is None else 0.01 for v in profile]),
        "shell_ratio_by_band": _by_label(profile),
        "virial_ratio_by_band": _by_label(profile),
        "theory_shell_by_band": list(profile),
        "theory_virial_by_band": list(profile),
        "theory_soft_mode_temperature": temperature,
        "theory_stiff_mode_temperature": temperature,
        "path_quadratic": 4000.0,
    }
    if knob == "tilt":
        row["applied_shift"] = shift + 0.001
        row["applied_shift_stderr"] = 0.003
    return row


def _af3_shell(knob: str = "noise", gate_floor: float | None = None) -> dict:
    temperatures = (1.0, 1.0 / 0.8, 1.0 / 0.6) if knob == "noise" else AF3_TILT_TEMPERATURES
    rows = [_af3_row("base", 1.0)]
    rows[0].update(shift=0.0, noise_scale_read=1.0005)
    rows[0].pop("applied_shift", None)
    for temperature in temperatures[1:]:
        rows.append(_af3_row(knob, temperature, shift=-0.1 * (temperature - 1.0) / 0.15))
    return {
        "sampler": "af3",
        "knob": knob,
        "kernel_integrator": "af3",
        "tempering_direction": "prefix_velocity",
        "tempering_gate": (
            None if gate_floor is None
            else {"kind": "band", "sigma_off_below": gate_floor}
        ),
        "sigma_bands": SIGMA_BANDS,
        "sigma_band_labels": AF3_LABELS,
        "noisy_steps_by_band": list(AF3_STEPS),
        "rungs": rows,
        "implied_rungs": {"af3_noise": 30, "af3_tilt": 6, "cell_tilt": None},
    }


def _af3_structure(temperatures=(1.0 / 0.8, 1.0 / 0.6)) -> dict:
    rows = []
    for temperature in temperatures:
        rows.append(
            {
                "sampler": "af3",
                "knob": "noise",
                "beta_scale": 1.0 / temperature,
                "target_temperature": temperature,
                "softness": list(SOFTNESS),
                "variance_ratio": [temperature] * len(SOFTNESS),
                "theory_temperature": [temperature] * len(SOFTNESS),
                "lddt_drop": 0.02,
                "bond_variance_ratio": 1.03,
                "angle_variance_ratio": 1.05,
            },
        )
    return {"base": {"lddt_to_medoid": 0.97}, "rungs": rows}


def _af3_model(temperatures=(1.0, 1.0 / 0.8, 1.0 / 0.6), knob="noise", native=0.6) -> dict:
    """Stein ratios: the base reads the native temperature, a rung reads it times ``T_rel``."""
    rows = []
    for temperature in temperatures:
        probes = []
        for sigma in (0.3, 1.0, 3.0):
            purity = 0.8
            expected = temperature if knob == "noise" else 1.0 + (temperature - 1.0) * purity
            probes.append(
                {"sigma_probe": sigma, "purity": purity, "stein_ratio": native * expected},
            )
        rows.append(
            {
                "sampler": "af3",
                "knob": "base" if temperature == 1.0 else knob,
                "beta_scale": 1.0 / temperature,
                "target_temperature": temperature,
                "probes": probes,
            },
        )
    return {"rungs": rows}


def _af3_hot(report: dict, temperature: float = 1.0 / 0.6) -> dict:
    return next(r for r in report["rungs"] if abs(r["target_temperature"] - temperature) < 1e-9)


# --- G0 on af3 ---------------------------------------------------------------


@pytest.mark.parametrize("knob", ["noise", "tilt"])
def test_af3_g0_passes_when_every_rung_was_drawn_as_configured(knob) -> None:
    gate = gate_applied_shift(_af3_shell(knob))
    assert gate.passed is True
    assert gate.bound == 3.0
    assert 0.0 < gate.value < 1.0


def test_af3_g0_fails_when_a_noise_rung_reads_another_scale() -> None:
    shell = _af3_shell("noise")
    _af3_hot(shell)["noise_scale_read"] += 0.05
    gate = gate_applied_shift(shell)
    assert gate.passed is False
    assert gate.value == pytest.approx((0.05 + 0.001) / AF3_SE)
    assert "noise scale" in gate.detail


def test_af3_g0_fails_when_the_base_does_not_read_one() -> None:
    shell = _af3_shell("noise")
    shell["rungs"][0]["noise_scale_read"] = 1.03
    gate = gate_applied_shift(shell)
    assert gate.passed is False
    assert "base" in gate.detail


def test_af3_g0_fails_when_a_tilt_rung_was_drawn_with_another_shift() -> None:
    shell = _af3_shell("tilt")
    _af3_hot(shell, 1.3)["applied_shift"] += 0.05
    gate = gate_applied_shift(shell)
    assert gate.passed is False
    assert "shift" in gate.detail


def test_af3_g0_is_not_measured_without_any_reading() -> None:
    shell = _af3_shell("noise")
    for row in shell["rungs"]:
        row.pop("noise_scale_read")
        row.pop("noise_scale_read_stderr")
    assert gate_applied_shift(shell).passed is None


# --- G1 on af3 ---------------------------------------------------------------


def test_af3_g1_passes_when_the_base_reads_one_in_every_band_and_needs_no_model() -> None:
    gate = gate_base_reads_one(_af3_shell("noise"), None)
    assert gate.passed is True
    assert gate.bound == 3.0
    # The shell and the virial of the base are one by construction: not judged.
    shell = _af3_shell("noise")
    shell["rungs"][0]["virial_ratio_by_band"] = _by_label([9.0] * 9)
    assert gate_base_reads_one(shell, None).passed is True


def test_af3_g1_fails_when_one_band_of_the_base_is_off() -> None:
    shell = _af3_shell("noise")
    shell["rungs"][0]["noise_scale_by_band"]["10-3"] = 1.05
    gate = gate_base_reads_one(shell, None)
    assert gate.passed is False
    assert gate.value == pytest.approx(5.0)
    assert "10-3" in gate.detail


def test_af3_g1_is_not_measured_without_a_base_reading() -> None:
    shell = _af3_shell("noise")
    shell["rungs"][0].pop("noise_scale_by_band")
    assert gate_base_reads_one(shell, None).passed is None


# --- P1 on af3 ---------------------------------------------------------------


@pytest.mark.parametrize("knob", ["noise", "tilt"])
def test_af3_p1_passes_on_the_recursion_profile(knob) -> None:
    gate = gate_noise_temperature(_af3_shell(knob))
    assert gate.passed is True
    assert gate.value == pytest.approx(0.0, abs=1e-12)


def test_af3_p1_fails_when_the_shell_ratio_leaves_the_recursion() -> None:
    shell = _af3_shell("noise")
    _af3_hot(shell)["shell_ratio_by_band"]["10-3"] *= 1.2
    gate = gate_noise_temperature(shell)
    assert gate.passed is False
    assert gate.value == pytest.approx(0.2)
    assert "shell" in gate.detail and "10-3" in gate.detail


def test_af3_p1_judges_the_virial_ratio_too() -> None:
    shell = _af3_shell("noise")
    _af3_hot(shell)["virial_ratio_by_band"]["3-1"] *= 0.8
    gate = gate_noise_temperature(shell)
    assert gate.passed is False
    assert "virial" in gate.detail


def test_af3_p1_drops_bands_with_fewer_than_three_noisy_steps() -> None:
    shell = _af3_shell("noise")
    shell["noisy_steps_by_band"][4] = 2
    _af3_hot(shell)["shell_ratio_by_band"]["3-1"] *= 1.5
    assert gate_noise_temperature(shell).passed is True
    shell["noisy_steps_by_band"][4] = 3
    assert gate_noise_temperature(shell).passed is False


def test_af3_p1_leaves_out_bands_where_the_theory_is_not_finite() -> None:
    shell = _af3_shell("noise")
    hot = _af3_hot(shell)
    hot["shell_ratio_by_band"]["50-10"] *= 2.0
    hot["theory_shell_by_band"][2] = None
    assert gate_noise_temperature(shell).passed is True


def test_af3_p1_is_not_measured_without_theory_rows_or_judged_rungs() -> None:
    shell = _af3_shell("noise")
    for row in shell["rungs"]:
        row.pop("theory_shell_by_band")
    gate = gate_noise_temperature(shell)
    assert gate.passed is None and "shell subcommand" in gate.detail
    shell = _af3_shell("noise")
    shell["rungs"] = shell["rungs"][:1]
    assert gate_noise_temperature(shell).passed is None


def test_af3_p1_does_not_judge_rungs_hotter_than_the_target() -> None:
    shell = _af3_shell("noise")
    extra = copy.deepcopy(_af3_hot(shell))
    extra.update(beta_scale=0.5, target_temperature=2.0)
    extra["shell_ratio_by_band"] = _by_label([None, 1.0, 1.0, 1.0, 1.0] + [None] * 4)
    shell["rungs"].append(extra)
    assert gate_noise_temperature(shell).passed is True
    assert gate_noise_temperature(shell, beta_min=0.5).passed is False


# --- P2 on af3 ---------------------------------------------------------------


def test_af3_p2_passes_on_the_per_mode_recursion_temperature() -> None:
    gate = gate_soft_mode_temperature(_af3_shell(), _af3_structure(), _af3_model())
    assert gate.passed is True
    assert gate.value == pytest.approx(0.0, abs=1e-9)


def test_af3_p2_reads_a_mode_dependent_target() -> None:
    """A tilt rung is not at one temperature: soft modes read hotter than stiff ones."""
    structure = _af3_structure()
    for row in structure["rungs"]:
        theory = [1.0 + 0.3 * a / (a + 1.0) for a in SOFTNESS]
        row["theory_temperature"] = theory
        row["variance_ratio"] = list(theory)
    assert gate_soft_mode_temperature(
        _af3_shell("tilt"), structure, _af3_model(knob="tilt"),
    ).passed is True
    _af3_hot(structure)["variance_ratio"] = [1.0] * len(SOFTNESS)
    assert gate_soft_mode_temperature(_af3_shell("tilt"), structure, None).passed is False


def test_af3_p2_fails_when_the_modes_stay_cold() -> None:
    structure = _af3_structure()
    _af3_hot(structure)["variance_ratio"] = [1.0] * len(SOFTNESS)
    gate = gate_soft_mode_temperature(_af3_shell(), structure, _af3_model())
    assert gate.passed is False
    assert gate.value == pytest.approx(1.0 - 0.6, rel=0.02)


def test_af3_p2_fails_on_the_stein_ratio_over_the_base() -> None:
    model = _af3_model()
    _af3_hot(model)["probes"][-1]["stein_ratio"] *= 0.7
    gate = gate_soft_mode_temperature(_af3_shell(), _af3_structure(), model)
    assert gate.passed is False
    assert "stein" in gate.detail.lower()


def test_af3_p2_is_not_measured_without_the_model_or_the_structure() -> None:
    gate = gate_soft_mode_temperature(_af3_shell(), _af3_structure(), None)
    assert gate.passed is None and "model.json" in gate.detail
    assert gate_soft_mode_temperature(_af3_shell(), None, _af3_model()).passed is None
    structure = _af3_structure()
    for row in structure["rungs"]:
        row.pop("theory_temperature")
    assert gate_soft_mode_temperature(_af3_shell(), structure, _af3_model()).passed is None


def test_af3_p2_ignores_modes_below_the_coordinate_resolution() -> None:
    """A base-rung mode narrower than the coordinates resolve carries no temperature.

    The chignolin pilot's structures hold ~35 PCA modes of variance 1e-4..1e-2 A^2
    (std below 0.1 A, the bf16 coordinate noise); their 'ratios' read 10-400 and
    had the all-mode median fail every cell while the resolved modes sat on 1/beta.
    """
    structure = _af3_structure()
    for row in structure["rungs"]:
        temperature = row["target_temperature"]
        row["softness"] = list(SOFTNESS) + [3e-4, 2.4e-4, 2e-4, 1e-3, 5e-3, 2e-2, 4e-2]
        row["theory_temperature"] = [temperature] * len(row["softness"])
        row["variance_ratio"] = [temperature] * len(SOFTNESS) + [46.0, 46.4, 39.9, 20.0, 9.0, 3.9, 2.5]
    gate = gate_soft_mode_temperature(_af3_shell(), structure, _af3_model())
    assert gate.passed is True
    assert gate.value == pytest.approx(0.0, abs=1e-9)
    assert "resolved" in gate.detail


def test_af3_p2_does_not_judge_stein_probes_with_too_few_samples() -> None:
    """Twenty-odd samples cannot read a Stein ratio; the structures decide, the probe is reported."""
    model = _af3_model()
    for row in model["rungs"]:
        for probe in row["probes"]:
            probe["n_samples"] = 24
    _af3_hot(model)["probes"][-1]["stein_ratio"] *= 0.1  # would read 90% off
    gate = gate_soft_mode_temperature(_af3_shell(), _af3_structure(), model)
    assert gate.passed is True
    assert "stein" in gate.detail.lower() and "samples" in gate.detail.lower()
    # Enough samples: the same probe fails the gate as before.
    for row in model["rungs"]:
        for probe in row["probes"]:
            probe["n_samples"] = 400
    assert gate_soft_mode_temperature(_af3_shell(), _af3_structure(), model).passed is False


# --- P3 on af3 ---------------------------------------------------------------


def test_af3_p3_is_judged_in_every_cell_even_without_a_gate() -> None:
    shell = _af3_shell("noise", gate_floor=None)
    gate = gate_stiff_geometry(shell, _af3_structure(), None)
    assert gate.judged is True
    assert gate.passed is True
    assert gate.value == pytest.approx(1.05)
    assert "reported only" not in gate.detail


def test_af3_p3_fails_on_strained_bonds_with_no_gate() -> None:
    structure = _af3_structure()
    _af3_hot(structure)["bond_variance_ratio"] = 1.6
    gate = gate_stiff_geometry(_af3_shell("noise"), structure, None)
    assert gate.passed is False and gate.judged is True
    assert gate.value == pytest.approx(1.6)


def test_af3_p3_is_not_measured_without_a_structure_report() -> None:
    gate = gate_stiff_geometry(_af3_shell("noise"), None, None)
    assert gate.passed is None and gate.judged is True


# --- P4 and the cell ---------------------------------------------------------


def test_af3_p4_is_the_lddt_drop_of_the_judged_rungs() -> None:
    structure = _af3_structure()
    assert gate_fold(structure).passed is True
    _af3_hot(structure)["lddt_drop"] = 0.2
    assert gate_fold(structure).passed is False


def test_an_af3_noise_cell_passes_when_every_gate_does() -> None:
    cell = evaluate_cell(_af3_shell("noise"), _af3_structure(), _af3_model())
    assert cell["passed"] is True, cell["failed"] + cell["incomplete"]
    assert cell["sampler"] == "af3" and cell["knob"] == "noise"
    assert cell["not_judged"] == []
    assert set(cell["gates"]) == {"G0", "G1", "P1", "P2", "P3", "P4"}
    # P5 is reported, per knob; the cell's own ladder is the one it ran.
    assert cell["p5"] == {"af3_noise": 30, "af3_tilt": 6}
    assert cell["implied_rungs"] == 30


def test_an_af3_tilt_cell_reports_the_tilt_ladder_as_its_cost() -> None:
    structure = _af3_structure(AF3_TILT_TEMPERATURES[1:])
    cell = evaluate_cell(_af3_shell("tilt"), structure, _af3_model(AF3_TILT_TEMPERATURES, "tilt"))
    assert cell["passed"] is True, cell["failed"] + cell["incomplete"]
    assert cell["knob"] == "tilt"
    assert cell["implied_rungs"] == 6


def test_an_af3_cell_without_model_or_structure_is_incomplete() -> None:
    cell = evaluate_cell(_af3_shell("noise"), None, None)
    assert cell["passed"] is False
    # G1 is answered by the base rung's noise scale alone.
    assert cell["incomplete"] == ["P2", "P3", "P4"]
    assert cell["failed"] == []


def test_the_reverse_sde_reports_are_still_judged_the_old_way_next_to_af3() -> None:
    shell = _shell()
    assert "sampler" not in shell
    cell = evaluate_cell(shell, _structure(), _model(), _amaro())
    assert cell["passed"] is True and "p5" not in cell


# --- decision on af3 ---------------------------------------------------------


def _af3_decision_cell(
    target: str, knob: str, direction, gate: str, passed: bool, rungs: int | None,
) -> dict:
    return {
        "target": target, "knob": knob, "direction": direction, "gate": gate,
        "passed": passed, "implied_rungs": rungs,
    }


PV, PNS = "prefix_velocity", "pre_noise_score"


def test_af3_decision_takes_the_simplest_passing_cell_unless_another_halves_the_ladder() -> None:
    cells = [
        _af3_decision_cell("chignolin", "noise", None, "g0", True, 40),
        _af3_decision_cell("mek1_fzc", "noise", None, "g0", True, 60),
        _af3_decision_cell("chignolin", "tilt", PV, "g0", True, 30),
        _af3_decision_cell("mek1_fzc", "tilt", PV, "g0", True, 50),
    ]
    verdict = decide(cells)
    assert (verdict["knob"], verdict["direction"], verdict["gate"]) == ("noise", None, "g0")
    assert verdict["targets"] == ["chignolin", "mek1_fzc"]
    assert "2x" in verdict["reason"]

    cells[2] = _af3_decision_cell("chignolin", "tilt", PV, "g0", True, 20)
    cells[3] = _af3_decision_cell("mek1_fzc", "tilt", PV, "g0", True, 30)
    verdict = decide(cells)
    assert (verdict["knob"], verdict["direction"], verdict["gate"]) == ("tilt", PV, "g0")
    assert verdict["rung_ratio"] == {"chignolin": 2.0, "mek1_fzc": 2.0}


def test_af3_decision_needs_a_configuration_that_passes_on_every_target() -> None:
    cells = [
        _af3_decision_cell("chignolin", "noise", None, "g0", True, 40),
        _af3_decision_cell("mek1_fzc", "noise", None, "g0", False, 60),
        _af3_decision_cell("chignolin", "tilt", PNS, "g3", True, 10),
        _af3_decision_cell("mek1_fzc", "tilt", PNS, "g3", True, 10),
        _af3_decision_cell("chignolin", "tilt", PV, "g0", True, 12),
    ]
    verdict = decide(cells)
    assert (verdict["knob"], verdict["direction"], verdict["gate"]) == ("tilt", PNS, "g3")
    assert verdict["passing"] == [{"knob": "tilt", "direction": PNS, "gate": "g3"}]
    # tilt/pv/g0 was not run on mek1, so it cannot be the decision.


def test_af3_decision_prefers_the_cheaper_direction_and_the_ungated_cell_on_a_tie() -> None:
    cells = []
    for target in ("chignolin", "mek1_fzc"):
        cells += [
            _af3_decision_cell(target, "tilt", PNS, "g0", True, 10),
            _af3_decision_cell(target, "tilt", PV, "g3", True, 12),
            _af3_decision_cell(target, "tilt", PV, "g0", True, 12),
        ]
    verdict = decide(cells)
    assert (verdict["knob"], verdict["direction"], verdict["gate"]) == ("tilt", PV, "g0")


def test_af3_decision_is_none_when_nothing_passes() -> None:
    verdict = decide([_af3_decision_cell("chignolin", "noise", None, "g0", False, 40)])
    assert verdict["knob"] is None and verdict["direction"] is None and verdict["gate"] is None
    assert "no cell" in verdict["reason"]


def test_af3_decision_accepts_the_short_direction_tags_of_the_cell_names() -> None:
    cells = [
        _af3_decision_cell("chignolin", "tilt", "pv", "g0", True, 10),
        _af3_decision_cell("chignolin", "tilt", "pns", "g0", True, 4),
        _af3_decision_cell("chignolin", "noise", "nodir", "g0", False, 40),
    ]
    verdict = decide(cells)
    assert verdict["direction"] == PNS
    assert verdict["rung_ratio"] == {"chignolin": 2.5}
