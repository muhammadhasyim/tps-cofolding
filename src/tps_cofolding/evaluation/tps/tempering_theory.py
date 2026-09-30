"""Harmonic theory of tempered reverse-SDE samplers.

In the variance clock ``tau = sigma^2`` the ``lambda = 1`` reverse SDE is
``dx = s dtau + dW``. Half of that drift is transport (the probability-flow
ODE); the other half is a Langevin thermostat paired with unit noise. For a
mode of data variance ``a`` the model score is ``s = -x / (a + tau)``, and
under drift multiplier ``kappa = 1 + shift`` and noise scale ``c`` its
variance obeys

.. math::

    \\frac{dV}{d\\tau} = \\frac{2 \\kappa V}{a + \\tau} - c^2
    \\quad\\Rightarrow\\quad V = T (a + \\tau), \\qquad
    T = \\frac{c^2}{2 \\kappa - 1} ,

independent of ``a``. The legacy score preset (``shift = c^2 gamma - 1``)
therefore reads ``T = 1 / (2 gamma - 1)`` at ``c = 1``. Scaling only the
thermostat half, ``shift = (c^2 beta - 1) / 2``, reads ``T = 1 / beta`` for
every ``c``; ``c^2 = 1 / beta`` is the existing noise preset.

Everything here is closed form or an exact linear recursion on a sigma
ladder. Nothing calls a model, so the same functions price ladders, overlay
theory on measured thermometers, and pin the samplers in tests.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "HarmonicModeResult",
    "TILT_DIRECTIONS",
    "TILT_PLACEMENTS",
    "bandpass_amplitude",
    "bandpass_temperature",
    "beta_from_drift_multiplier",
    "continuum_temperature",
    "floor_gate_temperature",
    "harmonic_mode_temperature",
    "karras_sigma_schedule",
    "predicted_path_quadratic",
    "thermal_drift_multiplier",
    "thermal_drift_shift",
]

TILT_DIRECTIONS = frozenset({"drift", "bandpass"})
TILT_PLACEMENTS = frozenset({"innovation", "legacy_corrector"})
_INTEGRATORS = frozenset({"stochastic_heun", "euler"})


def _check_beta_c(beta: float, noise_scale: float) -> tuple[float, float]:
    b, c = float(beta), float(noise_scale)
    if not math.isfinite(b) or b <= 0.0:
        raise ValueError(f"beta must be finite and positive; got {beta}")
    if not math.isfinite(c) or c <= 0.0:
        raise ValueError(f"noise_scale must be finite and positive; got {noise_scale}")
    return b, c


def thermal_drift_shift(beta: float, noise_scale: float = 1.0) -> float:
    """Drift shift ``(c^2 beta - 1) / 2`` of the thermal rung ``T = 1 / beta``."""
    b, c = _check_beta_c(beta, noise_scale)
    return 0.5 * (c * c * b - 1.0)


def thermal_drift_multiplier(beta: float, noise_scale: float = 1.0) -> float:
    """Internal ``score_scale`` that realises the thermal rung.

    The samplers and weights compute their shift as ``c^2 gamma - 1``, so the
    thermal shift is obtained by handing them ``gamma = (1 + c^2 beta) / (2 c^2)``.
    """
    b, c = _check_beta_c(beta, noise_scale)
    return (1.0 + c * c * b) / (2.0 * c * c)


def beta_from_drift_multiplier(score_scale: float, noise_scale: float = 1.0) -> float:
    """Inverse of :func:`thermal_drift_multiplier`; relabels a legacy rung."""
    c = float(noise_scale)
    if not math.isfinite(c) or c <= 0.0:
        raise ValueError(f"noise_scale must be finite and positive; got {noise_scale}")
    return (2.0 * c * c * float(score_scale) - 1.0) / (c * c)


def continuum_temperature(shift: float, noise_scale: float = 1.0) -> float:
    """``T = c^2 / (1 + 2 shift)`` for an ungated drift tilt."""
    c = float(noise_scale)
    denom = 1.0 + 2.0 * float(shift)
    if denom <= 0.0:
        raise ValueError(
            f"shift={shift} removes the whole thermostat drift; temperature diverges",
        )
    return c * c / denom


def bandpass_temperature(theta: float) -> float:
    """Temperature factor ``(e^{2 theta} - 1) / (2 theta)`` of a resolved mode.

    Inverse of :func:`bandpass_amplitude`: a mode softer than every gated
    noise level ends at this multiple of its untempered variance.
    """
    x = 2.0 * float(theta)
    if abs(x) < 1e-6:
        return 1.0 + 0.5 * x + x * x / 6.0
    return math.expm1(x) / x


def bandpass_amplitude(beta: float) -> float:
    """Amplitude ``theta`` with ``(e^{2 theta} - 1) / (2 theta) = 1 / beta``.

    The band-pass tilt is applied with shift ``-theta``. Positive ``theta``
    heats, negative cools.
    """
    b, _ = _check_beta_c(beta, 1.0)
    target = 1.0 / b
    if target == 1.0:
        return 0.0

    def residual(theta: float) -> float:
        return math.expm1(2.0 * theta) / (2.0 * theta) - target

    low, high = (0.0, 1.0) if target > 1.0 else (-1.0, 0.0)
    if target > 1.0:
        while residual(high) < 0.0:
            high *= 2.0
        low = 1e-12
    else:
        while residual(low) > 0.0:
            low *= 2.0
        high = -1e-12
    for _ in range(200):
        mid = 0.5 * (low + high)
        if residual(mid) < 0.0:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def floor_gate_temperature(
    beta: float,
    mode_variance: float,
    sigma_lo: float,
    *,
    direction: str = "drift",
) -> float:
    """Terminal temperature of a mode when the tilt is off below ``sigma_lo``.

    With ``w = a / (a + sigma_lo^2)`` the drift direction gives
    ``1 + (1 / beta - 1) w`` and the band-pass direction gives
    ``1 + w (F(w) - 1)``, ``F(w) = (e^{2 theta w} - 1) / (2 theta w)``.
    Modes softer than the floor read ``1 / beta``; stiffer ones stay at 1.
    """
    b, _ = _check_beta_c(beta, 1.0)
    a = float(mode_variance)
    if a <= 0.0:
        raise ValueError(f"mode_variance must be positive; got {mode_variance}")
    if direction not in TILT_DIRECTIONS:
        raise ValueError(f"direction must be one of {sorted(TILT_DIRECTIONS)}; got {direction!r}")
    w = a / (a + float(sigma_lo) ** 2)
    if direction == "drift":
        return 1.0 + (1.0 / b - 1.0) * w
    theta = bandpass_amplitude(b)
    if theta == 0.0:
        return 1.0
    arg = 2.0 * theta * w
    return 1.0 + w * (math.expm1(arg) / arg - 1.0)


def karras_sigma_schedule(
    n_steps: int,
    *,
    sigma_max: float,
    sigma_min: float,
    sigma_data: float,
    rho: float,
) -> tuple[float, ...]:
    """EDM sigma ladder with the trailing zero, in coordinate units."""
    n = int(n_steps)
    if n < 2:
        raise ValueError(f"n_steps must be >= 2; got {n_steps}")
    inv_rho = 1.0 / float(rho)
    top = float(sigma_max) ** inv_rho
    bottom = float(sigma_min) ** inv_rho
    ladder = [
        (top + i / (n - 1) * (bottom - top)) ** float(rho) * float(sigma_data)
        for i in range(n)
    ]
    return (*ladder, 0.0)


@dataclass(frozen=True)
class HarmonicModeResult:
    """One harmonic mode carried through a tempered sampler.

    Attributes
    ----------
    temperature :
        Terminal variance over the untempered sampler's terminal variance.
    terminal_variance, base_terminal_variance :
        The two variances, in squared coordinate units.
    path_quadratic :
        Rung-mean ``sum_k |d_k|^2 / q_k`` for this mode; dimensionless.
    shell_temperature :
        ``V_k / (a + sigma_k^2)`` at the start of each step.
    """

    temperature: float
    terminal_variance: float
    base_terminal_variance: float
    path_quadratic: float
    shell_temperature: tuple[float, ...]


def _resolve_gate(gate: Sequence[float] | None, n_steps: int) -> list[float]:
    if gate is None:
        return [1.0] * n_steps
    values = [float(g) for g in gate]
    if len(values) != n_steps:
        raise ValueError(
            f"gate has {len(values)} entries but the schedule has {n_steps} steps",
        )
    return values


def _carry_mode(
    sigmas: Sequence[float],
    a: float,
    *,
    shift: float,
    noise_scale: float,
    gate: Sequence[float],
    direction: str,
    placement: str,
    integrator: str,
) -> tuple[float, float, tuple[float, ...]]:
    variance = float(sigmas[0]) ** 2
    quadratic = 0.0
    shell: list[float] = []
    n_steps = len(sigmas) - 1
    for k in range(n_steps):
        sig, sig_next = float(sigmas[k]), float(sigmas[k + 1])
        q = sig * sig - sig_next * sig_next
        last = sig_next <= 0.0 or k >= n_steps - 1
        signal_now = a / (a + sig * sig)
        if direction == "bandpass":
            # D(x, 0) is not available from a network, so the final step is untilted.
            d_coef = 0.0 if last else gate[k] * (signal_now - a / (a + sig_next * sig_next))
        elif integrator == "euler":
            d_coef = -gate[k] * q / (a + sig * sig)
        else:
            d_coef = gate[k] * (sig_next - sig) * 2.0 * sig / (a + sig * sig)
        tilt = float(shift) * d_coef
        shell.append(variance / (a + sig * sig))
        quadratic += d_coef * d_coef * variance / q

        if integrator == "euler":
            drift = 1.0 - q / (a + sig * sig) + tilt
            noise = noise_scale
        else:
            h = sig_next - sig
            alpha = 2.0 * sig / (a + sig * sig)
            if last:
                drift = 1.0 + h * alpha + tilt
                noise = noise_scale
            else:
                alpha_next = 2.0 * sig_next / (a + sig_next * sig_next)
                noise = noise_scale * (1.0 + 0.5 * h * alpha_next)
                predictor = 1.0 + h * alpha
                if placement == "innovation":
                    predictor += tilt
                drift = 1.0 + 0.5 * h * alpha + tilt + 0.5 * h * alpha_next * predictor
        variance = drift * drift * variance + noise * noise * q
    return variance, quadratic, tuple(shell)


def harmonic_mode_temperature(
    sigmas: Sequence[float],
    mode_variance: float,
    *,
    shift: float,
    noise_scale: float = 1.0,
    gate: Sequence[float] | None = None,
    direction: str = "drift",
    placement: str = "innovation",
    integrator: str = "stochastic_heun",
) -> HarmonicModeResult:
    """Exact variance recursion of one Gaussian mode through a tempered sampler.

    Parameters
    ----------
    sigmas :
        Sigma ladder, ``n + 1`` entries for ``n`` steps, ending at 0.
    mode_variance :
        Data variance ``a`` of the mode; squared coordinate units.
    shift :
        Drift-shift multiplier ``s`` applied to the tilt direction. Negative
        values heat. Use :func:`thermal_drift_shift` for the drift direction
        and ``-bandpass_amplitude(beta)`` for the band-pass direction.
    noise_scale :
        Rung noise scale ``c``.
    gate :
        Per-step gate ``c_k`` in ``[0, 1]``; ``None`` tilts every step.
    direction :
        ``"drift"`` tilts along the predictor drift ``h v0``; ``"bandpass"``
        along ``D(x, sigma_k) - D(x, sigma_{k+1})``.
    placement :
        ``"innovation"`` passes the tilt through the Heun predictor;
        ``"legacy_corrector"`` adds it after the predictor.
    integrator :
        ``"stochastic_heun"`` (sigma clock) or ``"euler"`` (variance clock).
    """
    a = float(mode_variance)
    if not math.isfinite(a) or a <= 0.0:
        raise ValueError(f"mode_variance must be finite and positive; got {mode_variance}")
    if direction not in TILT_DIRECTIONS:
        raise ValueError(f"direction must be one of {sorted(TILT_DIRECTIONS)}; got {direction!r}")
    if placement not in TILT_PLACEMENTS:
        raise ValueError(f"placement must be one of {sorted(TILT_PLACEMENTS)}; got {placement!r}")
    if integrator not in _INTEGRATORS:
        raise ValueError(f"integrator must be one of {sorted(_INTEGRATORS)}; got {integrator!r}")
    n_steps = len(sigmas) - 1
    if n_steps < 1:
        raise ValueError("schedule needs at least two sigmas")
    gate_values = _resolve_gate(gate, n_steps)

    common = {
        "gate": gate_values,
        "direction": direction,
        "placement": placement,
        "integrator": integrator,
    }
    variance, quadratic, shell = _carry_mode(
        sigmas, a, shift=float(shift), noise_scale=float(noise_scale), **common,
    )
    base, _, _ = _carry_mode(sigmas, a, shift=0.0, noise_scale=1.0, **common)
    return HarmonicModeResult(
        temperature=variance / base,
        terminal_variance=variance,
        base_terminal_variance=base,
        path_quadratic=quadratic,
        shell_temperature=shell,
    )


def predicted_path_quadratic(
    mode_variances: Sequence[float],
    sigmas: Sequence[float],
    *,
    gate: Sequence[float] | None = None,
    direction: str = "drift",
    integrator: str = "stochastic_heun",
) -> float:
    """Base-rung ``Q = sum_k |d_k|^2 / q_k`` summed over harmonic modes.

    The drift direction costs about ``log(tau_max / a)`` per mode; the
    band-pass direction about one half per mode the schedule resolves.
    """
    return sum(
        harmonic_mode_temperature(
            sigmas, a, shift=0.0, gate=gate, direction=direction, integrator=integrator,
        ).path_quadratic
        for a in mode_variances
    )
