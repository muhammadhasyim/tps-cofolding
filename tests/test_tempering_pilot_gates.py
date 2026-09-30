"""Pass criteria of the tempering pilot, read from the thermometer reports.

The reports here are written by hand in the layout
``scripts/tempering_thermometer.py`` and ``scripts/amaro_boltzmann_report.py``
produce, so each gate is tested on a cell that should pass and on cells that
fail it for one reason.
"""

from __future__ import annotations

import copy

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
