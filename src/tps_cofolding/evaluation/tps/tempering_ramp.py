"""Price a score-tempering ramp against a measured path geometry.

The ramp ``c(sigma)`` gates how much of the score-tempering drift shift a rung
actually applies, and it enters a rung's cost only through the single summed
statistic

.. math::

    Q = \\sum_k c_k^2 G_k , \\qquad G_k = h_k \\lVert s_k \\rVert^2 ,

because the recorded per-step statistic is ``Q_k = (d_k \\cdot d_k)/h_k`` with
``d_k = c_k h_k s_k``. The geometry ``G_k`` carries no ramp dependence, and at
``gamma = 1`` the drift shift ``(\\gamma - 1) c h s`` vanishes identically, so a
single ``gamma = 1`` rollout fixes every ``G_k`` for the base law. One rollout
therefore prices *every* candidate ramp profile, with no further sampling.

That matters because the ramp exponent was tuned on a backend spanning 3.44
log-sigma units. Over a 12.7 log-unit schedule the same exponent leaves ``c``
near zero for the first half of the trajectory, which drives ``Q`` down, which
drives the adjacent-rung divergence ``0.5 (\\Delta\\gamma)^2 Q`` down, until every
neighbour swap is accepted for free and the rungs have stopped being distinct
laws.

References
----------
Kong, *A note on importance sampling using standardized weights*, Univ. of
Chicago Tech. Report 348 (1992);
Predescu, Predescu & Ciobanu, *J. Chem. Phys.* **120**, 4119 (2004) (Gaussian
swap-acceptance relation for a tempered ladder).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from tps_cofolding.backends.boltz.reverse_sde_sampler import (
    GATE_BAND,
    TemperingGate,
    resolve_tempering_window,
    tempering_schedule_c,
)
from tps_cofolding.evaluation.tps.tempering_ladder import adjacent_score_rung_kl

__all__ = [
    "USABLE_ACCEPTANCE_BAND",
    "BandGateProfile",
    "LadderDiagnostics",
    "RampCoverage",
    "RampProfile",
    "effective_step_count",
    "is_usable_acceptance",
    "ladder_diagnostics",
    "quadratic_for_ramp",
    "ramp_coverage",
    "swap_acceptance_from_kl",
]

#: Neighbour-swap acceptance band a ladder has to sit in to be doing any work.
#: Via ``acceptance = erfc(sqrt(KL/2))`` this is ``KL`` between 0.036 and 2.08
#: nats, bracketing the one-nat-per-rung target from
#: :mod:`~tps_cofolding.evaluation.tps.tempering_ladder`. Above the upper edge the
#: rungs are too close to be distinct laws and exchange buys nothing; below the
#: lower edge no configuration ever crosses between them.
USABLE_ACCEPTANCE_BAND = (0.15, 0.85)


def is_usable_acceptance(acceptance: float) -> bool:
    """Whether a swap acceptance sits inside :data:`USABLE_ACCEPTANCE_BAND`."""
    low, high = USABLE_ACCEPTANCE_BAND
    return low <= float(acceptance) <= high


@dataclass(frozen=True)
class RampProfile:
    """A per-campaign tempering ramp shape.

    Parameters
    ----------
    power :
        Ramp exponent. Larger values push ``c`` toward 0 over more of the
        schedule; ``0`` saturates the whole interior at ``c = 1``, which is how
        a rollout is made to record the bare geometry ``G_k``.
    sigma_max :
        Ceiling in sigma units, or ``None`` for the schedule top. ``c`` is
        exactly 0 at and above it.
    sigma_min :
        Floor in sigma units, or ``None`` for the schedule bottom. ``c`` is
        exactly 1 at and below it.
    """

    power: float = 2.0
    sigma_max: float | None = None
    sigma_min: float | None = None

    def window(self, sigmas: Sequence[float]) -> tuple[float, float]:
        """Resolve ``(sigma_max, sigma_min)`` against a schedule's own bounds."""
        positive = [float(s) for s in sigmas if float(s) > 0.0]
        if not positive:
            raise ValueError("schedule has no positive sigmas to ramp over")
        return resolve_tempering_window(
            positive[0],
            positive[-1],
            sigma_tempering_max=self.sigma_max,
            sigma_tempering_min=self.sigma_min,
        )

    def values(self, sigmas: Sequence[float]) -> list[float]:
        """``c`` at each transition's *starting* sigma.

        A schedule of ``n + 1`` sigmas has ``n`` transitions, and step ``k``
        integrates from ``sigmas[k]``, so the returned list has one entry per
        transition and excludes the final (possibly zero) sigma.
        """
        top, bottom = self.window(sigmas)
        return [
            tempering_schedule_c(
                float(sigma), sigma_max=top, sigma_min=bottom, power=float(self.power),
            )
            for sigma in sigmas[:-1]
        ]


@dataclass(frozen=True)
class BandGateProfile:
    """A band gate, priced the same way as a :class:`RampProfile`.

    Parameters match :class:`~tps_cofolding.backends.boltz.reverse_sde_sampler.TemperingGate`
    with ``kind="band"``; :func:`quadratic_for_ramp` takes either profile.
    """

    sigma_off_below: float | None = None
    sigma_off_above: float | None = None
    taper_log_width: float = 0.0

    @property
    def gate(self) -> TemperingGate:
        return TemperingGate(
            kind=GATE_BAND,
            sigma_off_below=self.sigma_off_below,
            sigma_off_above=self.sigma_off_above,
            taper_log_width=self.taper_log_width,
        )

    def values(self, sigmas: Sequence[float]) -> list[float]:
        """Gate at each transition's *starting* sigma."""
        gate = self.gate
        return [gate.value(float(sigma)) for sigma in sigmas[:-1]]


@dataclass(frozen=True)
class RampCoverage:
    """How much of a trajectory a ramp actually tempers.

    ``fraction_above_tenth`` is the operative number for the "effective ``c`` is
    non-negligible over the bulk" requirement: a ramp that only wakes up over
    the last handful of steps leaves the rungs indistinguishable everywhere else.
    """

    mean_c: float
    median_c: float
    fraction_above_tenth: float
    fraction_above_half: float
    first_step_above_tenth: int | None


def ramp_coverage(sigmas: Sequence[float], profile: RampProfile) -> RampCoverage:
    """Summarize a ramp's reach over one schedule.

    Parameters
    ----------
    sigmas :
        Schedule sigma ladder, ``n + 1`` entries for ``n`` transitions.
    profile :
        Ramp shape to evaluate.

    Returns
    -------
    RampCoverage
        Dimensionless summary statistics of ``c`` over the transitions.
    """
    values = profile.values(sigmas)
    if not values:
        raise ValueError("schedule has no transitions to summarize")
    ordered = sorted(values)
    midpoint = len(ordered) // 2
    median = (
        ordered[midpoint]
        if len(ordered) % 2
        else 0.5 * (ordered[midpoint - 1] + ordered[midpoint])
    )
    above_tenth = [i for i, v in enumerate(values) if v >= 0.1]
    return RampCoverage(
        mean_c=sum(values) / len(values),
        median_c=median,
        fraction_above_tenth=len(above_tenth) / len(values),
        fraction_above_half=sum(1 for v in values if v >= 0.5) / len(values),
        first_step_above_tenth=above_tenth[0] if above_tenth else None,
    )


def quadratic_for_ramp(
    step_geometry: Sequence[float],
    sigmas: Sequence[float],
    profile: RampProfile | BandGateProfile,
) -> float:
    """``Q = sum_k c_k^2 G_k`` for one ramp against a measured geometry.

    Parameters
    ----------
    step_geometry :
        Per-transition ``G_k = h_k |s_k|^2``, dimensionless, one entry per
        transition. Obtained from a ``gamma = 1`` rollout whose recorded
        ``step_score_quadratic`` was taken under ``power=0`` so that ``c_k = 1``.
    sigmas :
        The same schedule the geometry was measured on.
    profile :
        Candidate ramp shape.

    Returns
    -------
    float
        Summed drift-quadratic statistic, dimensionless. Feeds
        :func:`~tps_cofolding.evaluation.tps.tempering_ladder.adjacent_score_rung_kl`.
    """
    ramp = profile.values(sigmas)
    if len(step_geometry) != len(ramp):
        raise ValueError(
            f"step_geometry has {len(step_geometry)} entries but the schedule has "
            f"{len(ramp)} transitions; the geometry must come from the same "
            "schedule the ramp is evaluated on",
        )
    total = 0.0
    for value, geometry in zip(ramp, step_geometry):
        if geometry < 0.0:
            raise ValueError(f"step_geometry must be non-negative; got {geometry}")
        total += value * value * float(geometry)
    return total


def effective_step_count(step_contributions: Sequence[float]) -> float:
    """Participation ratio ``(sum q)^2 / sum q^2`` over per-step contributions.

    The closed-form acceptance below rests on ``L ~ N((g-1)Q, Q)``, which holds
    because ``L`` is a sum of many comparable per-step terms. A ramp compressed
    into a near-step function concentrates ``Q`` into a handful of steps, and
    that central-limit argument -- along with the log-normal ESS estimate --
    weakens accordingly. This counts how many steps are effectively carrying the
    statistic, so an over-compressed profile is visible rather than assumed away.

    Parameters
    ----------
    step_contributions :
        Per-step ``q_k = c_k^2 G_k``, non-negative and dimensionless.

    Returns
    -------
    float
        Effective step count between 0 and ``len(step_contributions)``. Equals
        the full length when every step contributes equally.
    """
    total = 0.0
    total_square = 0.0
    for value in step_contributions:
        contribution = float(value)
        if contribution < 0.0:
            raise ValueError(
                f"step contributions must be non-negative; got {contribution}",
            )
        total += contribution
        total_square += contribution * contribution
    if total_square == 0.0:
        return 0.0
    return total * total / total_square


def swap_acceptance_from_kl(kl: float) -> float:
    """Mean neighbour-swap acceptance for a score rung pair at divergence ``kl``.

    The swap term of ``replica_exchange._tempering_swap_log_path`` reduces, for
    two fixed-variance rungs sharing a ``Q``, to ``delta = Delta_gamma (L_j - L_i)``.
    Under rung ``g`` the linear statistic is exactly ``L ~ N((g-1)Q, Q)``, so
    ``delta ~ N(-sigma^2/2, sigma^2)`` with ``sigma^2 = 4 kl``, and

    ``E[min(1, e^delta)] = 2 Phi(-sigma/2) = 2 Phi(-sqrt(kl))``.

    At ``kl = 1`` this is 0.317, which is why a one-nat ladder sits in a workable
    band.

    Parameters
    ----------
    kl :
        Adjacent-rung divergence in nats. Must be non-negative.

    Returns
    -------
    float
        Acceptance probability in ``[0, 1]``.
    """
    value = float(kl)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"kl must be finite and non-negative; got {kl!r}")
    if value == 0.0:
        return 1.0
    return math.erfc(math.sqrt(value / 2.0))


@dataclass(frozen=True)
class LadderDiagnostics:
    """Per-rung cost and acceptance of a linear score ladder."""

    n_rungs: int
    gamma_hot: float
    delta_gamma: float
    per_rung_kl: float
    swap_acceptance: float


def ladder_diagnostics(
    *,
    quadratic: float,
    n_rungs: int,
    gamma_hot: float,
) -> LadderDiagnostics:
    """Cost of an equally spaced ``gamma`` ladder from 1 down to ``gamma_hot``.

    Equal-KL spacing is equal-``Delta_gamma`` spacing at fixed ``Q``, so a linear
    ladder is the right shape and the only question is whether its spacing lands
    the per-rung divergence in a usable band.

    Parameters
    ----------
    quadratic :
        Summed ``Q`` from :func:`quadratic_for_ramp`, dimensionless.
    n_rungs :
        Ladder length including the untempered rung. ``1`` means no neighbours.
    gamma_hot :
        Score scale at the hot end, in ``(0, 1]``. Non-positive would reverse the
        drift rather than weaken it.

    Returns
    -------
    LadderDiagnostics
    """
    if quadratic < 0.0:
        raise ValueError(f"quadratic must be non-negative; got {quadratic}")
    rungs = int(n_rungs)
    if rungs < 1:
        raise ValueError(f"n_rungs must be at least 1; got {n_rungs}")
    hot = float(gamma_hot)
    if not math.isfinite(hot) or not (0.0 < hot <= 1.0):
        raise ValueError(f"gamma_hot must lie in (0, 1]; got {gamma_hot!r}")
    if rungs == 1:
        return LadderDiagnostics(
            n_rungs=1,
            gamma_hot=hot,
            delta_gamma=0.0,
            per_rung_kl=0.0,
            swap_acceptance=1.0,
        )
    delta_gamma = (1.0 - hot) / float(rungs - 1)
    per_rung_kl = adjacent_score_rung_kl(1.0, 1.0 - delta_gamma, float(quadratic))
    return LadderDiagnostics(
        n_rungs=rungs,
        gamma_hot=hot,
        delta_gamma=delta_gamma,
        per_rung_kl=per_rung_kl,
        swap_acceptance=swap_acceptance_from_kl(per_rung_kl),
    )
