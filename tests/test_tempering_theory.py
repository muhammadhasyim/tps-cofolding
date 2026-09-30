"""Harmonic theory of tempered reverse-SDE samplers.

A mode of data variance ``a`` under drift multiplier ``kappa = 1 + s`` and
noise scale ``c`` ends at temperature ``T = c^2 / (2 kappa - 1)``. The thermal
parametrization ``s = (c^2 beta - 1) / 2`` therefore gives ``T = 1 / beta``.
"""

from __future__ import annotations

import math

import pytest

from tps_cofolding.evaluation.tps.tempering_theory import (
    bandpass_amplitude,
    bandpass_temperature,
    beta_from_drift_multiplier,
    continuum_temperature,
    floor_gate_temperature,
    harmonic_mode_temperature,
    karras_sigma_schedule,
    predicted_path_quadratic,
    thermal_drift_multiplier,
    thermal_drift_shift,
)

MODE_VARIANCES = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)


@pytest.fixture(scope="module")
def boltz2_sigmas() -> tuple[float, ...]:
    return karras_sigma_schedule(
        200, sigma_max=160.0, sigma_min=1e-4, sigma_data=16.0, rho=7.0,
    )


def _gate_off_below(sigmas: tuple[float, ...], sigma_lo: float) -> list[float]:
    return [1.0 if s >= sigma_lo else 0.0 for s in sigmas[:-1]]


def test_karras_schedule_matches_boltz2_ladder(boltz2_sigmas) -> None:
    assert len(boltz2_sigmas) == 201
    assert boltz2_sigmas[0] == pytest.approx(2560.0)
    assert boltz2_sigmas[1] == pytest.approx(2482.669887672007)
    assert boltz2_sigmas[-2] == pytest.approx(0.0016)
    assert boltz2_sigmas[-1] == 0.0


def test_thermal_shift_is_half_the_legacy_shift() -> None:
    beta, c = 0.7, 1.1
    legacy = c * c * beta - 1.0
    assert thermal_drift_shift(beta, c) == pytest.approx(0.5 * legacy)
    assert thermal_drift_shift(0.7) == pytest.approx(-0.15)


def test_thermal_multiplier_reproduces_the_shift_through_the_legacy_formula() -> None:
    """The sampler computes ``s = c^2 gamma - 1`` from the internal gamma."""
    for beta in (1.25, 1.0, 0.7, 0.4):
        for c in (1.0, 1.1, 1.3):
            gamma_internal = thermal_drift_multiplier(beta, c)
            assert c * c * gamma_internal - 1.0 == pytest.approx(
                thermal_drift_shift(beta, c),
            )


def test_beta_roundtrips_through_the_internal_multiplier() -> None:
    for beta in (1.25, 0.9, 0.5):
        for c in (1.0, 1.2):
            assert beta_from_drift_multiplier(
                thermal_drift_multiplier(beta, c), c,
            ) == pytest.approx(beta)
    # Legacy rung 0.85 at c = 1 is the thermal rung 0.70.
    assert beta_from_drift_multiplier(0.85) == pytest.approx(0.70)


def test_noise_preset_sits_on_the_thermal_line() -> None:
    """``c^2 = 1 / beta`` needs no drift shift at all."""
    beta = 0.8
    c = 1.0 / math.sqrt(beta)
    assert thermal_drift_shift(beta, c) == pytest.approx(0.0, abs=1e-15)
    assert continuum_temperature(0.0, c) == pytest.approx(1.0 / beta)


def test_continuum_temperature_laws() -> None:
    gamma = 0.85
    assert continuum_temperature(gamma - 1.0) == pytest.approx(1.0 / (2 * gamma - 1))
    for c in (1.0, 1.1, 1.3):
        assert continuum_temperature(
            thermal_drift_shift(0.7, c), c,
        ) == pytest.approx(1.0 / 0.7)


@pytest.mark.parametrize("beta", [1.25, 0.9, 0.7, 0.5])
def test_heun_thermal_rung_heats_every_mode_to_one_over_beta(
    boltz2_sigmas, beta: float,
) -> None:
    for a in MODE_VARIANCES:
        result = harmonic_mode_temperature(
            boltz2_sigmas, a, shift=thermal_drift_shift(beta),
        )
        assert result.temperature == pytest.approx(1.0 / beta, rel=6e-3)


def test_heun_thermal_rung_at_scaled_noise_still_reads_one_over_beta(
    boltz2_sigmas,
) -> None:
    beta = 0.7
    for c in (1.1, 1.195):
        result = harmonic_mode_temperature(
            boltz2_sigmas, 1.0, shift=thermal_drift_shift(beta, c), noise_scale=c,
        )
        assert result.temperature == pytest.approx(1.0 / beta, rel=6e-3)


def test_legacy_shift_reads_one_over_two_gamma_minus_one(boltz2_sigmas) -> None:
    gamma = 0.85
    for a in MODE_VARIANCES:
        result = harmonic_mode_temperature(boltz2_sigmas, a, shift=gamma - 1.0)
        assert result.temperature == pytest.approx(1.0 / (2 * gamma - 1), rel=6e-3)


def test_corrector_placement_overheats_stiff_modes(boltz2_sigmas) -> None:
    """Tilting after the predictor makes temperature depend on stiffness."""
    shift = 0.85 - 1.0
    stiff = harmonic_mode_temperature(
        boltz2_sigmas, 1e-3, shift=shift, placement="legacy_corrector",
    ).temperature
    soft = harmonic_mode_temperature(
        boltz2_sigmas, 100.0, shift=shift, placement="legacy_corrector",
    ).temperature
    exact = harmonic_mode_temperature(boltz2_sigmas, 1e-3, shift=shift).temperature
    assert stiff > soft + 0.03
    assert stiff > exact + 0.04


def test_floor_gate_is_a_high_pass_filter_in_softness(boltz2_sigmas) -> None:
    beta, sigma_lo = 0.7, 0.3
    gate = _gate_off_below(boltz2_sigmas, sigma_lo)
    for a in MODE_VARIANCES:
        result = harmonic_mode_temperature(
            boltz2_sigmas, a, shift=thermal_drift_shift(beta), gate=gate,
        )
        expected = floor_gate_temperature(beta, a, sigma_lo)
        assert result.temperature == pytest.approx(expected, abs=0.02)
    assert floor_gate_temperature(beta, 1e-4, sigma_lo) == pytest.approx(1.0, abs=1e-3)
    assert floor_gate_temperature(beta, 1e4, sigma_lo) == pytest.approx(
        1.0 / beta, abs=1e-3,
    )


def test_drift_tilt_heats_the_noise_shell_and_the_floor_cools_it_again(
    boltz2_sigmas,
) -> None:
    beta, sigma_lo = 0.7, 0.3
    result = harmonic_mode_temperature(
        boltz2_sigmas,
        1e-4,
        shift=thermal_drift_shift(beta),
        gate=_gate_off_below(boltz2_sigmas, sigma_lo),
    )
    shell = result.shell_temperature
    above = [t for s, t in zip(boltz2_sigmas, shell) if 1.0 <= s <= 100.0]
    below = [t for s, t in zip(boltz2_sigmas, shell) if s <= 0.03]
    assert min(above) > 1.35
    assert max(abs(t - 1.0) for t in below) < 0.03


def test_bandpass_amplitude_solves_its_calibration_equation() -> None:
    for beta in (1.25, 0.9, 0.7, 0.5):
        theta = bandpass_amplitude(beta)
        assert math.expm1(2.0 * theta) / (2.0 * theta) == pytest.approx(1.0 / beta)
    assert bandpass_amplitude(1.0) == 0.0
    assert bandpass_amplitude(0.7) == pytest.approx(0.3377, abs=5e-4)


def test_bandpass_temperature_is_the_inverse_of_the_amplitude() -> None:
    assert bandpass_temperature(0.0) == 1.0
    for beta in (1.25, 0.9, 0.7, 0.5):
        assert bandpass_temperature(bandpass_amplitude(beta)) == pytest.approx(1.0 / beta)
    # Small amplitudes must not lose digits to 0 / 0.
    assert bandpass_temperature(1e-9) == pytest.approx(1.0 + 1e-9, abs=1e-12)


@pytest.mark.parametrize("beta", [0.9, 0.7, 0.5])
def test_bandpass_heats_modes_uniformly_and_leaves_the_shell_nominal(
    boltz2_sigmas, beta: float,
) -> None:
    shift = -bandpass_amplitude(beta)
    for a in MODE_VARIANCES:
        result = harmonic_mode_temperature(
            boltz2_sigmas, a, shift=shift, direction="bandpass",
        )
        assert result.temperature == pytest.approx(1.0 / beta, rel=1e-2)
    stiff = harmonic_mode_temperature(
        boltz2_sigmas, 1e-4, shift=shift, direction="bandpass",
    )
    interior = [
        t for s, t in zip(boltz2_sigmas, stiff.shell_temperature) if s >= 0.1
    ]
    assert max(abs(t - 1.0) for t in interior) < 0.03


def test_bandpass_with_a_floor_leaves_stiff_modes_cold(boltz2_sigmas) -> None:
    beta, sigma_lo = 0.7, 0.3
    gate = _gate_off_below(boltz2_sigmas, sigma_lo)
    shift = -bandpass_amplitude(beta)
    for a in MODE_VARIANCES:
        result = harmonic_mode_temperature(
            boltz2_sigmas, a, shift=shift, gate=gate, direction="bandpass",
        )
        expected = floor_gate_temperature(beta, a, sigma_lo, direction="bandpass")
        assert result.temperature == pytest.approx(expected, abs=0.04)
    assert harmonic_mode_temperature(
        boltz2_sigmas, 1e-3, shift=shift, gate=gate, direction="bandpass",
    ).temperature == pytest.approx(1.0, abs=1e-3)


def test_path_quadratic_is_logarithmic_for_drift_and_half_for_bandpass(
    boltz2_sigmas,
) -> None:
    tau_max = boltz2_sigmas[0] ** 2
    for a in (1e-2, 1.0, 100.0):
        drift = predicted_path_quadratic([a], boltz2_sigmas)
        assert drift == pytest.approx(math.log(tau_max / a), rel=2e-2)
        band = predicted_path_quadratic([a], boltz2_sigmas, direction="bandpass")
        assert band == pytest.approx(0.5, abs=0.03)
    modes = [1e-2, 1.0, 100.0]
    assert predicted_path_quadratic(modes, boltz2_sigmas) == pytest.approx(
        sum(predicted_path_quadratic([a], boltz2_sigmas) for a in modes),
    )


def test_euler_kernel_follows_the_same_law_within_its_discretization(
    boltz2_sigmas,
) -> None:
    beta = 0.7
    for a in MODE_VARIANCES:
        result = harmonic_mode_temperature(
            boltz2_sigmas, a, shift=thermal_drift_shift(beta), integrator="euler",
        )
        assert result.temperature == pytest.approx(1.0 / beta, rel=3e-2)


def test_untempered_rung_has_unit_temperature_and_rejects_bad_input(
    boltz2_sigmas,
) -> None:
    result = harmonic_mode_temperature(boltz2_sigmas, 1.0, shift=0.0)
    assert result.temperature == pytest.approx(1.0)
    assert result.terminal_variance == pytest.approx(1.0, rel=2e-3)
    with pytest.raises(ValueError, match="gate"):
        harmonic_mode_temperature(boltz2_sigmas, 1.0, shift=0.0, gate=[1.0, 1.0])
    with pytest.raises(ValueError, match="mode_variance"):
        harmonic_mode_temperature(boltz2_sigmas, 0.0, shift=0.0)
    with pytest.raises(ValueError, match="direction"):
        harmonic_mode_temperature(boltz2_sigmas, 1.0, shift=0.0, direction="x")
    with pytest.raises(ValueError, match="beta"):
        thermal_drift_shift(0.0)
