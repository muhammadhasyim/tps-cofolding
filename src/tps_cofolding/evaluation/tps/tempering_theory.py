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

Algorithm 18 (``integrator="af3"``) is the same story with a different map.
Step ``k`` raises the noise to ``t_hat_k = sigma_k (1 + gamma_k)``, injects
``eps_k ~ N(s d_k, c^2 tau_k^2)`` with ``tau_k^2 = lambda^2 (t_hat_k^2 - sigma_k^2)``
(zero below ``gamma_min``), and takes one Euler step with step scale ``eta``.
For a mode of variance ``a`` that is ``x_{k+1} = m_k (x_k + eps_k)`` with
``m_k = 1 - eta (t_hat_k - sigma_{k+1}) t_hat_k / (a + t_hat_k^2)``, and the
prefix-only directions are linear in ``x_k``: ``d_k = d_coef_k x_k``. The
variance recursion ``V_hat = (1 + s d_coef)^2 V + c^2 tau^2``,
``V' = m^2 V_hat`` is exact. The deterministic tail is one contraction shared
by every rung, so the temperature is *relative*, ``T = V_n(rung) / V_n(base)``;
the native sampler is itself cold and mode dependent, and its own
``V_n(base) / a`` is reported as ``native_temperature``.

Everything here is closed form or an exact linear recursion on a sigma
ladder. Nothing calls a model, so the same functions price ladders, overlay
theory on measured thermometers, and pin the samplers in tests.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from tps_cofolding.backends.af3.params import AF3Params, af3_schedule

__all__ = [
    "AF3_DIRECTIONS",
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
AF3_DIRECTIONS = frozenset({"prefix_velocity", "pre_noise_score"})
_REVERSE_SDE_INTEGRATORS = frozenset({"stochastic_heun", "euler"})
_INTEGRATORS = _REVERSE_SDE_INTEGRATORS | {"af3"}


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
        ``V_k / (a + sigma_k^2)`` at the start of each step. For Algorithm 18
        this is the rung's shell over the base rung's, ``V_k / V_k(base)``.
    native_temperature :
        Algorithm 18 only: ``V_n(base) / a``, the temperature of the native
        sampler itself (``temperature`` is then relative to it). ``None`` for
        the reverse-SDE integrators.

    For Algorithm 18 ``path_quadratic`` is the base rung's
    ``sum_k d_coef_k^2 V_k / tau_k^2`` over the noisy steps.
    """

    temperature: float
    terminal_variance: float
    base_terminal_variance: float
    path_quadratic: float
    shell_temperature: tuple[float, ...]
    native_temperature: float | None = None


def _resolve_gate(gate: Sequence[float] | None, n_steps: int) -> list[float]:
    if gate is None:
        return [1.0] * n_steps
    values = [float(g) for g in gate]
    if len(values) != n_steps:
        raise ValueError(
            f"gate has {len(values)} entries but the schedule has {n_steps} steps",
        )
    return values


def _resolve_af3_gate(gate: Any, sigmas: Sequence[float]) -> list[float]:
    """Per-step gate at ``sigma_k``: ``None``, a per-step sequence or ``.value(sigma)``."""
    n_steps = len(sigmas) - 1
    if gate is not None and hasattr(gate, "value"):
        return [float(gate.value(float(sig))) for sig in sigmas[:n_steps]]
    return _resolve_gate(gate, n_steps)


def _carry_af3_mode(
    schedule: Sequence[Any],
    sigma_0: float,
    a: float,
    *,
    shift: float,
    noise_scale: float,
    gate: Sequence[float],
    direction: str,
    eta: float,
    base: Sequence[float] | None = None,
) -> tuple[list[float], float]:
    """Variances ``V_0 .. V_n`` of one mode through Algorithm 18, and ``Q``.

    ``Q = sum_k d_coef_k^2 V_k / tau_k^2`` uses the ``V_k`` passed as ``base``
    (the base rung's), else this run's own.
    """
    variance = float(sigma_0) ** 2
    variances = [variance]
    quadratic = 0.0
    prev_coef_den = 0.0  # (a + t_hat_{k-1}^2) m_{k-1}
    for k, step in enumerate(schedule):
        t_hat, sig, sig_next = float(step.t_hat), float(step.sigma_tm), float(step.sigma_t)
        tau2 = float(step.noise_var)
        m = 1.0 - eta * (t_hat - sig_next) * t_hat / (a + t_hat * t_hat)
        if tau2 > 0.0:
            if direction == "pre_noise_score":
                d_coef = -gate[k] * tau2 / (a + sig * sig)
            elif k == 0:
                d_coef = 0.0
            else:
                d_coef = -gate[k] * tau2 / prev_coef_den
            v_base = variance if base is None else base[k]
            quadratic += d_coef * d_coef * v_base / tau2
            v_hat = (1.0 + shift * d_coef) ** 2 * variance + noise_scale * noise_scale * tau2
        else:
            v_hat = variance
        variance = m * m * v_hat
        variances.append(variance)
        prev_coef_den = (a + t_hat * t_hat) * m
    return variances, quadratic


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


def _check_direction(direction: str, integrator: str, params: AF3Params | None) -> None:
    if integrator not in _INTEGRATORS:
        raise ValueError(f"integrator must be one of {sorted(_INTEGRATORS)}; got {integrator!r}")
    if integrator == "af3":
        if direction not in AF3_DIRECTIONS:
            raise ValueError(
                f"integrator 'af3' takes direction in {sorted(AF3_DIRECTIONS)}; got {direction!r}",
            )
        return
    if params is not None:
        raise ValueError("params (Algorithm 18 hyperparameters) only apply to integrator='af3'")
    if direction in AF3_DIRECTIONS:
        raise ValueError(
            f"direction {direction!r} is an Algorithm 18 direction; "
            f"use integrator='af3' (integrator {integrator!r} takes {sorted(TILT_DIRECTIONS)})",
        )
    if direction not in TILT_DIRECTIONS:
        raise ValueError(f"direction must be one of {sorted(TILT_DIRECTIONS)}; got {direction!r}")


def _af3_mode_temperature(
    sigmas: Sequence[float],
    a: float,
    *,
    shift: float,
    noise_scale: float,
    gate: Any,
    direction: str,
    params: AF3Params,
) -> HarmonicModeResult:
    if len(sigmas) < 2:
        raise ValueError("schedule needs at least two sigmas")
    schedule = af3_schedule(params, sigmas)
    gate_values = _resolve_af3_gate(gate, sigmas)
    common = {"gate": gate_values, "direction": direction, "eta": float(params.eta)}
    base_v, quadratic = _carry_af3_mode(
        schedule, sigmas[0], a, shift=0.0, noise_scale=1.0, **common,
    )
    rung_v, _ = _carry_af3_mode(
        schedule, sigmas[0], a, shift=shift, noise_scale=noise_scale, base=base_v, **common,
    )
    return HarmonicModeResult(
        temperature=rung_v[-1] / base_v[-1],
        terminal_variance=rung_v[-1],
        base_terminal_variance=base_v[-1],
        path_quadratic=quadratic,
        shell_temperature=tuple(r / b for r, b in zip(rung_v[:-1], base_v[:-1])),
        native_temperature=base_v[-1] / a,
    )


def harmonic_mode_temperature(
    sigmas: Sequence[float],
    mode_variance: float,
    *,
    shift: float,
    noise_scale: float = 1.0,
    gate: Sequence[float] | Any | None = None,
    direction: str = "drift",
    placement: str = "innovation",
    integrator: str = "stochastic_heun",
    params: AF3Params | None = None,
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
        Algorithm 18 also takes an object with ``value(sigma)`` (a
        ``TemperingGate``), read at ``sigma_k``.
    direction :
        ``"drift"`` tilts along the predictor drift ``h v0``; ``"bandpass"``
        along ``D(x, sigma_k) - D(x, sigma_{k+1})``. With ``integrator="af3"``
        the directions are ``"prefix_velocity"`` and ``"pre_noise_score"``.
    placement :
        ``"innovation"`` passes the tilt through the Heun predictor;
        ``"legacy_corrector"`` adds it after the predictor.
    integrator :
        ``"stochastic_heun"`` (sigma clock), ``"euler"`` (variance clock) or
        ``"af3"`` (Algorithm 18; ``temperature`` is then relative to the native
        sampler, see :class:`HarmonicModeResult`).
    params :
        Algorithm 18 hyperparameters (default Boltz-2); only with ``"af3"``.
    """
    a = float(mode_variance)
    if not math.isfinite(a) or a <= 0.0:
        raise ValueError(f"mode_variance must be finite and positive; got {mode_variance}")
    _check_direction(direction, integrator, params)
    if integrator == "af3":
        return _af3_mode_temperature(
            sigmas, a, shift=float(shift), noise_scale=float(noise_scale),
            gate=gate, direction=direction, params=params or AF3Params(),
        )
    if placement not in TILT_PLACEMENTS:
        raise ValueError(f"placement must be one of {sorted(TILT_PLACEMENTS)}; got {placement!r}")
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
    gate: Sequence[float] | Any | None = None,
    direction: str = "drift",
    integrator: str = "stochastic_heun",
    params: AF3Params | None = None,
) -> float:
    """Base-rung ``Q = sum_k |d_k|^2 / q_k`` summed over harmonic modes.

    The drift direction costs about ``log(tau_max / a)`` per mode; the
    band-pass direction about one half per mode the schedule resolves.
    """
    return sum(
        harmonic_mode_temperature(
            sigmas, a, shift=0.0, gate=gate, direction=direction,
            integrator=integrator, params=params,
        ).path_quadratic
        for a in mode_variances
    )
