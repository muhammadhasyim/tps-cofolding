"""The noise levels at which score tempering acts: schedule fraction, gate, window."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


__all__ = [
    "resolve_tempering_window",
    "tempering_schedule_c",
    "validate_tempering_bound",
]


def tempering_schedule_c(
    sigma: float,
    *,
    sigma_max: float,
    sigma_min: float,
    power: float = 2.0,
) -> float:
    """Ramp tempering off at high noise: c(sigma_max)=0, c(sigma_min)=1."""
    if sigma_max <= sigma_min:
        return 1.0
    if sigma <= sigma_min:
        return 1.0
    if sigma >= sigma_max:
        return 0.0
    log_ratio = (math.log(sigma_max) - math.log(max(sigma, 1e-12))) / (
        math.log(sigma_max) - math.log(max(sigma_min, 1e-12))
    )
    return float(max(0.0, min(1.0, log_ratio**power)))


GATE_LEGACY_RAMP = "legacy_ramp"
GATE_BAND = "band"
TEMPERING_GATE_KINDS = frozenset({GATE_LEGACY_RAMP, GATE_BAND})


@dataclass(frozen=True)
class TemperingGate:
    """Where along the noise schedule a replica applies its tilt.

    ``legacy_ramp`` is :func:`tempering_schedule_c`: 0 at the top of the ramp
    window, 1 at the bottom, so the tilt is strongest at the lowest noise.

    ``band`` is 1 for ``sigma_off_below <= sigma <= sigma_off_above`` and
    exactly 0 outside. A mode's temperature is set while ``sigma^2`` is
    comparable to its variance, so a floor heats modes softer than
    ``sigma_off_below`` and leaves stiffer ones, covalent geometry among them,
    at the base temperature. ``taper_log_width`` replaces each hard edge by a
    smoothstep over that many units of ``ln sigma`` inside the band.

    The gate depends on ``sigma`` alone, so it never affects the exactness of
    the path weights.

    Parameters
    ----------
    kind :
        ``"legacy_ramp"`` or ``"band"``.
    sigma_off_below, sigma_off_above :
        Band edges in sigma units; ``None`` means no limit on that side.
    taper_log_width :
        Smoothstep width in ``ln sigma``; 0 gives hard edges.
    """

    kind: str = GATE_LEGACY_RAMP
    sigma_off_below: float | None = None
    sigma_off_above: float | None = None
    taper_log_width: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in TEMPERING_GATE_KINDS:
            raise ValueError(
                f"tempering gate kind must be one of {sorted(TEMPERING_GATE_KINDS)}; "
                f"got {self.kind!r}",
            )
        lo, hi = self.sigma_off_below, self.sigma_off_above
        width = float(self.taper_log_width)
        if self.kind == GATE_LEGACY_RAMP:
            if lo is not None or hi is not None or width != 0.0:
                raise ValueError(
                    "a legacy_ramp gate takes no band edges; its window is "
                    "adjoint_sde.sigma_max / tempering_sigma_min",
                )
            return
        if lo is not None and (not math.isfinite(float(lo)) or float(lo) < 0.0):
            raise ValueError(f"sigma_off_below must be finite and >= 0; got {lo!r}")
        if hi is not None and (not math.isfinite(float(hi)) or float(hi) <= 0.0):
            raise ValueError(f"sigma_off_above must be finite and positive; got {hi!r}")
        if lo is not None and hi is not None and float(hi) <= float(lo):
            raise ValueError(
                f"sigma_off_above ({hi}) must exceed sigma_off_below ({lo})",
            )
        if not math.isfinite(width) or width < 0.0:
            raise ValueError(f"taper_log_width must be finite and >= 0; got {width!r}")

    def value(self, sigma: float) -> float:
        """Gate at ``sigma`` for a ``band`` gate, in ``[0, 1]``."""
        if self.kind != GATE_BAND:
            raise ValueError(
                "a legacy_ramp gate needs the ramp window; use tempering_gate_value",
            )
        s = float(sigma)
        lo = 0.0 if self.sigma_off_below is None else float(self.sigma_off_below)
        hi = math.inf if self.sigma_off_above is None else float(self.sigma_off_above)
        if s < lo or s > hi:
            return 0.0
        width = float(self.taper_log_width)
        if width <= 0.0 or s <= 0.0:
            return 1.0
        gate = 1.0
        if lo > 0.0:
            gate *= _smoothstep((math.log(s) - math.log(lo)) / width)
        if math.isfinite(hi):
            gate *= _smoothstep((math.log(hi) - math.log(s)) / width)
        return gate

    def canonical_dict(self) -> dict[str, Any]:
        """JSON record for manifests and checkpoint compatibility."""
        return {
            "kind": self.kind,
            "sigma_off_below": (
                None if self.sigma_off_below is None else float(self.sigma_off_below)
            ),
            "sigma_off_above": (
                None if self.sigma_off_above is None else float(self.sigma_off_above)
            ),
            "taper_log_width": float(self.taper_log_width),
        }


def _smoothstep(t: float) -> float:
    x = min(1.0, max(0.0, float(t)))
    return x * x * (3.0 - 2.0 * x)


def tempering_gate_value(
    sigma: float,
    *,
    gate: TemperingGate | None,
    sigma_max: float,
    sigma_min: float,
    power: float,
) -> float:
    """Gate at ``sigma``: the configured band, else the legacy ramp."""
    if gate is not None and gate.kind == GATE_BAND:
        return gate.value(sigma)
    return tempering_schedule_c(
        sigma, sigma_max=sigma_max, sigma_min=sigma_min, power=power,
    )


def validate_tempering_bound(name: str, value: float | None) -> float | None:
    """Reject a ramp bound that is not a usable sigma. ``None`` means "native"."""
    if value is None:
        return None
    if not math.isfinite(float(value)) or float(value) <= 0.0:
        raise ValueError(
            f"{name} must be finite and positive; got {value!r}. The ramp bound "
            "is a sigma, and sigma is strictly positive on a VE schedule; use "
            "None to keep the native bound.",
        )
    return float(value)


def resolve_tempering_window(
    native_sigma_max: float,
    native_sigma_min: float,
    *,
    sigma_tempering_max: float | None = None,
    sigma_tempering_min: float | None = None,
) -> tuple[float, float]:
    """Clamp a configured ramp window into the schedule the sampler will walk.

    :func:`tempering_schedule_c` interpolates ``c`` from 0 at ``sigma_max`` to 1
    at ``sigma_min``, so the pair fixes both where tempering switches on and
    where it reaches full strength. The two overrides do different jobs and one
    is not a substitute for the other:

    ``sigma_tempering_max`` (ceiling)
        Below the schedule top, every sigma above it gets ``c = 0`` exactly.
        This is the high-noise safety lever. It *lowers* average ``c``.
    ``sigma_tempering_min`` (floor)
        Above the schedule bottom, every sigma below it gets ``c = 1`` exactly,
        so full tempering starts earlier along the trajectory. This *raises*
        average ``c`` without forcing a shallow ``power``, which is what lets a
        long-sigma-range backend temper the bulk of its path while still rolling
        off steeply where ``h`` is enormous.

    Neither override may widen the window past the native schedule: extrapolating
    the ramp outside the sigmas actually visited would put ``c`` off the ``[0, 1]``
    interpolation entirely.

    Parameters
    ----------
    native_sigma_max, native_sigma_min :
        Top and bottom of the sampler's own effective sigma ladder.
    sigma_tempering_max, sigma_tempering_min :
        Optional overrides, in sigma units. ``None`` keeps the native bound.

    Returns
    -------
    tuple of float
        ``(sigma_max, sigma_min)`` to hand to :func:`tempering_schedule_c`.

    Raises
    ------
    ValueError
        If an override is non-finite or non-positive, or if the resolved window
        collapses (``sigma_max <= sigma_min``).
    """
    top = float(native_sigma_max)
    bottom = float(native_sigma_min)
    ceiling = validate_tempering_bound("sigma_tempering_max", sigma_tempering_max)
    floor = validate_tempering_bound("sigma_tempering_min", sigma_tempering_min)
    if ceiling is not None:
        top = min(top, ceiling)
    if floor is not None:
        bottom = max(bottom, floor)
    if top <= bottom:
        raise ValueError(
            f"tempering window collapsed: sigma_max={top} <= sigma_min={bottom} "
            f"(native [{native_sigma_min}, {native_sigma_max}], overrides "
            f"max={sigma_tempering_max!r} min={sigma_tempering_min!r}). The ramp "
            "needs a non-empty sigma range to interpolate c over.",
        )
    return top, bottom
