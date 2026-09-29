"""Cost of a joint ``(gamma, c)`` tempering rung, and how far apart rungs may sit.

Variance tempering is far more expensive per rung than mean-shift tempering,
because every degree of freedom pays. Writing the tempered churn law as
``eta_k ~ N(s d_k, c^2 h_k I)`` against the base ``N(0, h_k I)``, with
``s = c^2 gamma - 1``, the exact per-step Kullback--Leibler divergence is

.. math::

    \\mathrm{KL}_k = \\tfrac{1}{2} D_k (c^2 - 1 - 2 \\log c)
                   + \\tfrac{1}{2} s^2 Q_k

with ``D_k = 3 n_real`` and ``Q_k = (d_k \\cdot d_k) / h_k``. The variance term
is *extensive in the system size*: expanding at ``c = 1 + epsilon`` gives
``c^2 - 1 - 2 log c = 2 epsilon^2 + O(epsilon^3)``, so

.. math::

    \\mathrm{KL} \\approx n_\\text{churn} D (c - 1)^2 ,

and a ladder that wants ``KL ~ 1`` per rung needs
``c - 1 <~ (n_\\text{churn} D)^{-1/2}``. For ``D = 3000`` and 50 churn steps
that is ``c - 1 <~ 0.003``, i.e. ``tau - 1 <~ 0.006``. Ladders drawn by hand at
"a percent or two" are therefore off by an order of magnitude, which is what
:func:`plan_tempering_ladder` exists to prevent.

The reweighting cost follows the same two statistics. Under the tempered law the
path log-weight is

.. math::

    \\log W = D \\log c - \\tfrac{1}{2} s^2 Q - s c\\, u
              + \\tfrac{1}{2}(1 - c^2) \\lVert Z \\rVert^2 ,
    \\qquad u = (d \\cdot Z)/\\sqrt{h} \\sim \\mathcal{N}(0, Q),

whose mean is ``-KL`` and whose variance is ``s^2 c^2 Q + \\tfrac{1}{2} D (1 - c^2)^2``
exactly. Treating the weights as log-normal then gives the usual
``ESS/n = exp(-Var log W)``.

Temperature ladders
-------------------
A thermal rung is written by its temperature factor ``beta``
(``T = T0 / beta``) and drawn with the drift shift ``s(beta)``:
``(c^2 beta - 1) / 2`` along the drift direction, ``-theta(beta)`` along the
band-pass direction. Neighbours cost ``0.5 (ds)^2 Q``, and ``Q`` itself grows
as the rungs heat, so rungs of equal cost are equally spaced in the length

.. math::

    L(\\beta) = \\int_\\beta^1 \\sqrt{Q(\\beta') / 2}\\;
               \\left|\\frac{ds}{d\\beta'}\\right| d\\beta' ,

with adjacent KL equal to ``(Delta L)^2``. :func:`plan_temperature_ladder`
integrates it, from a measured table of ``Q(beta)`` or from the base-rung
``Q`` and the harmonic growth law of the direction.

References
----------
Kullback & Leibler, *Ann. Math. Statist.* **22**, 79 (1951);
Kong, *A note on importance sampling using standardized weights*, Univ. of
Chicago Tech. Report 348 (1992) (the log-normal ESS estimate).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Sequence

from tps_cofolding.evaluation.tps.tempering_theory import (
    TILT_DIRECTIONS,
    bandpass_amplitude,
    thermal_drift_shift,
)
from tps_cofolding.physics.tilt import drift_shift_scale

if TYPE_CHECKING:
    from tps_cofolding.evaluation.tps.kernel import TPSPath

__all__ = [
    "adjacent_rung_kl",
    "adjacent_score_rung_kl",
    "adjacent_temperature_rung_kl",
    "effective_sample_fraction",
    "estimate_log_weight_variance",
    "estimate_tempering_kl",
    "n_rungs_for_score_span",
    "plan_score_ladder",
    "plan_temperature_ladder",
    "plan_tempering_ladder",
    "quantize_ladder_taus",
    "score_rung_delta_gamma",
    "temperature_ladder_quadratic",
    "tempering_kl",
]

#: Points of the grid the ladder length is integrated on.
_LENGTH_GRID = 2001


def _variance_kl_per_dof(noise_scale: float) -> float:
    """``0.5 (c^2 - 1 - 2 log c)``: the KL a single degree of freedom pays.

    Non-negative, zero only at ``c = 1``, and quadratic in ``c - 1`` nearby.
    """
    c = float(noise_scale)
    if not math.isfinite(c) or c <= 0.0:
        raise ValueError(f"noise_scale must be finite and positive; got {noise_scale}")
    return 0.5 * (c * c - 1.0 - 2.0 * math.log(c))


def tempering_kl(
    dof: float,
    score_quadratic: float = 0.0,
    *,
    score_scale: float = 1.0,
    noise_scale: float = 1.0,
) -> float:
    """``KL(tempered || base)`` from summed statistics ``D`` and ``Q``.

    Parameters
    ----------
    dof :
        Summed degrees of freedom ``sum_k D_k`` (dimensionless).
    score_quadratic :
        Summed ``sum_k Q_k = sum_k (d_k . d_k) / h_k`` (dimensionless).
    score_scale, noise_scale :
        ``gamma`` and ``c``; see
        :func:`tps_cofolding.physics.tilt.drift_shift_scale`.

    Returns
    -------
    float
        Divergence in nats. Zero at ``gamma = c = 1``.
    """
    if dof < 0.0:
        raise ValueError(f"dof must be non-negative; got {dof}")
    if score_quadratic < 0.0:
        raise ValueError(f"score_quadratic must be non-negative; got {score_quadratic}")
    shift = drift_shift_scale(score_scale=score_scale, noise_scale=noise_scale)
    return float(dof) * _variance_kl_per_dof(noise_scale) + 0.5 * shift * shift * float(
        score_quadratic,
    )


def _path_statistics(
    path: "TPSPath",
    *,
    noise_scale: float,
    shift: float,
) -> tuple[float, float]:
    """Summed ``(D, Q)`` for a stored path, with the same demands as rescoring."""
    dof = 0.0
    if abs(noise_scale - 1.0) > 1e-15:
        if path.step_noise_dof is None:
            raise RuntimeError(
                f"tempering cost at noise_scale={noise_scale} requires per-step "
                "step_noise_dof; got None (path predates joint tempering stats)",
            )
        dof = float(path.step_noise_dof.sum().item())
    quadratic = 0.0
    if abs(shift) > 1e-15:
        if path.step_score_quadratic is None:
            raise RuntimeError(
                f"tempering cost at drift shift s={shift} requires per-step "
                "step_score_quadratic; got None",
            )
        quadratic = float(path.step_score_quadratic.sum().item())
    return dof, quadratic


def estimate_tempering_kl(
    path: "TPSPath",
    *,
    score_scale: float = 1.0,
    noise_scale: float = 1.0,
) -> float:
    """``KL(tempered || base)`` for one stored path, in nats.

    This is exactly ``-E[log W]`` under the tempered law, so it is the mean
    reweighting cost a rung at ``(gamma, c)`` pays relative to the base model.
    """
    shift = drift_shift_scale(score_scale=score_scale, noise_scale=noise_scale)
    dof, quadratic = _path_statistics(path, noise_scale=noise_scale, shift=shift)
    return tempering_kl(
        dof, quadratic, score_scale=score_scale, noise_scale=noise_scale,
    )


def estimate_log_weight_variance(
    path: "TPSPath",
    *,
    score_scale: float = 1.0,
    noise_scale: float = 1.0,
) -> float:
    """``Var[log W]`` under the tempered law: ``s^2 c^2 Q + 0.5 D (1 - c^2)^2``.

    Exact, not an approximation: ``log W`` is an affine function of one Gaussian
    and one chi-squared variate whose variances are ``Q`` and ``2 D``.
    """
    c = float(noise_scale)
    shift = drift_shift_scale(score_scale=score_scale, noise_scale=c)
    dof, quadratic = _path_statistics(path, noise_scale=c, shift=shift)
    variance_term = 0.5 * dof * (1.0 - c * c) ** 2
    drift_term = shift * shift * c * c * quadratic
    return variance_term + drift_term


def effective_sample_fraction(log_weight_variance: float) -> float:
    """``ESS/n = exp(-Var log W)`` under a log-normal weight approximation.

    Accurate while the weights are close to log-normal, which is the regime a
    usable ladder has to stay in anyway; it decays fast enough to be a blunt but
    honest warning outside it.
    """
    if log_weight_variance < 0.0:
        raise ValueError(
            f"log-weight variance must be non-negative; got {log_weight_variance}",
        )
    return math.exp(-float(log_weight_variance))


def adjacent_rung_kl(
    tau_lo: float,
    tau_hi: float,
    *,
    n_churn: int,
    dof: float,
) -> float:
    """KL between two pure-temperature rungs, in nats.

    Exchange acceptance is set by the divergence between neighbouring rung laws,
    not by either rung's divergence from the base model, so a long ladder is
    limited by its *spacing*. With ``c_i = sqrt(tau_i)`` the two laws differ only
    by the variance ratio ``r^2 = tau_hi / tau_lo``.
    """
    if tau_lo <= 0.0 or tau_hi <= 0.0:
        raise ValueError(f"temperature scales must be positive; got {tau_lo}, {tau_hi}")
    if n_churn <= 0:
        raise ValueError(f"n_churn must be positive; got {n_churn}")
    if dof <= 0.0:
        raise ValueError(f"dof must be positive; got {dof}")
    ratio = math.sqrt(float(tau_hi) / float(tau_lo))
    return int(n_churn) * float(dof) * _variance_kl_per_dof(ratio)


def _ratio_at_kl(target_kl: float, total_dof: float) -> float:
    """Solve ``total_dof * 0.5 (r^2 - 1 - 2 log r) = target_kl`` for ``r > 1``.

    Newton from the small-``epsilon`` seed ``r = 1 + sqrt(target_kl/total_dof)``;
    the objective is convex and increasing on ``r > 1``, so this converges in a
    handful of iterations for any ladder anyone would actually run.
    """
    ratio = 1.0 + math.sqrt(target_kl / total_dof)
    for _ in range(64):
        value = total_dof * _variance_kl_per_dof(ratio) - target_kl
        derivative = total_dof * (ratio - 1.0 / ratio)
        if derivative <= 0.0:
            break
        step = value / derivative
        ratio -= step
        if ratio <= 1.0:
            # Overshot into the ``r < 1`` branch; halve back toward the seed.
            ratio = 1.0 + 0.5 * math.sqrt(target_kl / total_dof)
            continue
        if abs(step) < 1e-14 * ratio:
            break
    return ratio


def plan_tempering_ladder(
    *,
    n_churn: int,
    dof: float,
    target_kl: float = 1.0,
    n_rungs: int = 4,
) -> tuple[float, ...]:
    """Geometric ``temperature_scale`` ladder at a fixed per-rung KL.

    Parameters
    ----------
    n_churn :
        Number of stochastic (churn) steps per path. Only these steps inject
        noise, so only these pay the variance cost.
    dof :
        Degrees of freedom per churn step, ``D = 3 n_real``.
    target_kl :
        Divergence budget between *neighbouring* rungs, in nats. Around 1 nat
        keeps exchange acceptance in a workable range; smaller buys acceptance
        at the cost of needing more rungs to span the same temperature range.
    n_rungs :
        Ladder length including the base rung.

    Returns
    -------
    tuple of float
        ``tau`` values for a ``preset: noise`` ladder with
        ``noise_scale = sqrt(tau)``, starting at exactly ``1.0`` and
        increasing geometrically.

    Examples
    --------
    >>> ladder = plan_tempering_ladder(n_churn=50, dof=3000.0, target_kl=1.0, n_rungs=3)
    >>> [round(t, 4) for t in ladder]
    [1.0, 1.0052, 1.0104]
    """
    if n_churn <= 0:
        raise ValueError(f"n_churn must be positive; got {n_churn}")
    if dof <= 0.0:
        raise ValueError(f"dof must be positive; got {dof}")
    if not math.isfinite(target_kl) or target_kl <= 0.0:
        raise ValueError(f"target_kl must be finite and positive; got {target_kl}")
    if n_rungs < 1:
        raise ValueError(f"n_rungs must be at least 1; got {n_rungs}")
    ratio = _ratio_at_kl(float(target_kl), int(n_churn) * float(dof))
    tau_ratio = ratio * ratio
    return tuple(tau_ratio**i for i in range(int(n_rungs)))


def quantize_ladder_taus(
    taus: tuple[float, ...],
    *,
    n_churn: int,
    dof: float,
    max_kl: float,
    ndigits: int = 6,
) -> tuple[float, ...]:
    """Round ladder ``tau`` values without breaking the adjacent-rung KL budget."""
    if not taus:
        return ()
    step = 10.0 ** (-ndigits)
    out = [round(float(taus[0]), ndigits)]
    for tau in taus[1:]:
        hi = round(float(tau), ndigits)
        lo = out[-1]
        while hi > lo and adjacent_rung_kl(lo, hi, n_churn=n_churn, dof=dof) > max_kl:
            hi = round(hi - step, ndigits)
        if hi <= lo:
            raise ValueError(
                f"cannot quantize ladder rung {tau} under max_kl={max_kl} "
                f"at n_churn={n_churn}, dof={dof}",
            )
        out.append(hi)
    return tuple(out)


def adjacent_score_rung_kl(
    gamma_lo: float,
    gamma_hi: float,
    quadratic: float,
) -> float:
    """KL between two fixed-variance score-tempering rungs, in nats.

    At ``c = 1`` the two kernels share the same Gaussian variance and differ
    only by the mean shift ``(gamma_lo - gamma_hi) d``. The divergence is therefore

    ``0.5 (gamma_lo - gamma_hi)^2 Q``

    with ``Q = sum_k (d_k · d_k) / h_k`` the stored path statistic. This is
    the quantity that sets neighbour swap acceptance on a score ladder; it
    is *not* extensive in the atom count the way the variance-tempering KL
    is, but ``Q`` on MEK1 is still ``O(10^5)``, so a hand-drawn ``Δγ ~ 0.01``
    is already several nats.
    """
    if quadratic < 0.0:
        raise ValueError(f"quadratic must be non-negative; got {quadratic}")
    delta = float(gamma_lo) - float(gamma_hi)
    return 0.5 * delta * delta * float(quadratic)


def score_rung_delta_gamma(*, quadratic: float, target_kl: float) -> float:
    """``Δγ = sqrt(2 target_kl / Q)`` so adjacent KL equals ``target_kl``."""
    if quadratic <= 0.0:
        raise ValueError(f"quadratic must be positive; got {quadratic}")
    if not math.isfinite(target_kl) or target_kl <= 0.0:
        raise ValueError(f"target_kl must be finite and positive; got {target_kl}")
    return math.sqrt(2.0 * float(target_kl) / float(quadratic))


def n_rungs_for_score_span(
    *,
    gamma_hot: float,
    quadratic: float,
    target_kl: float = 1.0,
) -> int:
    """Fewest rungs on ``[γ_hot, 1]`` with adjacent KL at most ``target_kl``."""
    hot = float(gamma_hot)
    if not (0.0 < hot <= 1.0):
        raise ValueError(f"gamma_hot must be in (0, 1]; got {hot}")
    span = 1.0 - hot
    if span <= 0.0:
        return 1
    delta = score_rung_delta_gamma(quadratic=quadratic, target_kl=target_kl)
    return 1 + math.ceil(span / delta - 1e-12)


def plan_score_ladder(
    *,
    quadratic: float,
    target_kl: float = 1.0,
    n_rungs: int | None = None,
    gamma_hot: float | None = None,
) -> tuple[float, ...]:
    """Linear ``γ`` ladder from 1.0 down to a hot end.

    Provide ``gamma_hot`` to size the rung count from the KL budget, or
    ``n_rungs`` to push the hot end as far as that many rungs allow, or
    both to space a prescribed span with a prescribed count (adjacent KL
    is then ``0.5 ((1 - gamma_hot) / (n - 1))^2 Q`` and may exceed
    ``target_kl``).

    A constant-``Q`` budget makes equal-KL the same as equal-``Δγ``, so
    the returned ladder is linear in ``γ``. Use a conservative (hot-end)
    ``Q`` if the live statistic grows as the rungs heat up.
    """
    if n_rungs is None and gamma_hot is None:
        raise ValueError("provide n_rungs, gamma_hot, or both")
    if n_rungs is not None and int(n_rungs) < 2:
        raise ValueError(f"n_rungs must be >= 2; got {n_rungs}")
    if gamma_hot is not None:
        hot = float(gamma_hot)
        if not (0.0 < hot <= 1.0):
            raise ValueError(f"gamma_hot must be in (0, 1]; got {hot}")
    if n_rungs is None:
        n_rungs = n_rungs_for_score_span(
            gamma_hot=float(gamma_hot),
            quadratic=quadratic,
            target_kl=target_kl,
        )
    if gamma_hot is None:
        delta = score_rung_delta_gamma(quadratic=quadratic, target_kl=target_kl)
        gamma_hot = max(1.0 - (int(n_rungs) - 1) * delta, 1e-6)
    n = int(n_rungs)
    hot = float(gamma_hot)
    if abs(hot - 1.0) < 1e-15:
        return tuple(1.0 for _ in range(n))
    return tuple(
        1.0 - (1.0 - hot) * i / float(n - 1)
        for i in range(n)
    )


def path_penalty_kl_from_r0(
    *,
    gamma: float,
    quadratic: float,
    gamma_r0: float = 1.0,
) -> float:
    """Path-tempering KL from r0 (``gamma_r0``) to rung ``gamma``: ``0.5 (Δγ)² Q``."""
    return adjacent_score_rung_kl(float(gamma_r0), float(gamma), float(quadratic))


def max_replica_for_path_penalty(
    gammas: Sequence[float],
    *,
    quadratic: float,
    max_penalty_kl: float = 2.0,
) -> int:
    """Largest replica index whose r0→r_k path penalty is at most ``max_penalty_kl`` nats.

    On dense class-ladder cells this is typically r0–r1 (neighbour-scale pooling).
    Wider cuts (r0–r4, all-58) exceed any reweightable MBAR budget and starve ESS/n.
    """
    if not gammas:
        return 0
    g0 = float(gammas[0])
    budget = float(max_penalty_kl)
    best = 0
    for k, gk in enumerate(gammas):
        if adjacent_score_rung_kl(g0, float(gk), float(quadratic)) <= budget + 1e-9:
            best = int(k)
        else:
            break
    return best


def _check_direction(direction: str, noise_scale: float) -> None:
    if direction not in TILT_DIRECTIONS:
        raise ValueError(
            f"direction must be one of {sorted(TILT_DIRECTIONS)}; got {direction!r}",
        )
    if not math.isfinite(noise_scale) or noise_scale <= 0.0:
        raise ValueError(f"noise_scale must be finite and positive; got {noise_scale}")
    if direction == "bandpass" and abs(float(noise_scale) - 1.0) > 1e-12:
        raise ValueError(
            f"the band-pass direction is calibrated at noise_scale 1; got {noise_scale}",
        )


def _thermal_shift(beta: float, direction: str, noise_scale: float) -> float:
    if direction == "bandpass":
        return -bandpass_amplitude(beta)
    return thermal_drift_shift(beta, noise_scale)


def _quadratic_table(
    quadratic: float | Sequence[tuple[float, float]],
) -> list[tuple[float, float]] | None:
    """Measured ``(beta, Q)`` pairs sorted by ``beta``; ``None`` for a number."""
    if isinstance(quadratic, (int, float)):
        if not math.isfinite(float(quadratic)) or float(quadratic) <= 0.0:
            raise ValueError(f"quadratic must be finite and positive; got {quadratic}")
        return None
    table = sorted((float(beta), float(q)) for beta, q in quadratic)
    if len(table) < 2:
        raise ValueError("a measured quadratic table needs at least two (beta, Q) pairs")
    for beta, q in table:
        if beta <= 0.0 or not math.isfinite(q) or q <= 0.0:
            raise ValueError(
                f"measured quadratic must be positive at positive beta; got Q({beta}) = {q}",
            )
    return table


def temperature_ladder_quadratic(
    beta: float,
    quadratic: float | Sequence[tuple[float, float]],
    *,
    direction: str = "drift",
) -> float:
    """Path quadratic ``Q`` of a rung at temperature factor ``beta``.

    Parameters
    ----------
    beta :
        Temperature factor of the rung, ``T = T0 / beta``.
    quadratic :
        Either ``(beta, Q)`` pairs measured on a ladder, interpolated
        linearly in ``beta``, or the base-rung ``Q`` alone. A lone number
        grows by the harmonic law of the direction: the drift direction is
        the noised state itself, hotter by ``1 / beta``, so
        ``Q = Q1 / beta``; the band-pass direction sees a mode while it is
        being heated, ``Q = Q1 (1 / beta - 1) / theta(beta)``.
    direction :
        ``"drift"`` or ``"bandpass"``; only used for a lone number.
    """
    b = float(beta)
    if b <= 0.0:
        raise ValueError(f"beta must be positive; got {beta}")
    table = _quadratic_table(quadratic)
    if table is None:
        base = float(quadratic)  # type: ignore[arg-type]
        if direction == "bandpass":
            theta = bandpass_amplitude(b)
            return base if abs(theta) < 1e-9 else base * (1.0 / b - 1.0) / theta
        return base / b
    if not (table[0][0] - 1e-12 <= b <= table[-1][0] + 1e-12):
        raise ValueError(
            f"beta {b:g} is outside the measured range "
            f"[{table[0][0]:g}, {table[-1][0]:g}]",
        )
    for (b_lo, q_lo), (b_hi, q_hi) in zip(table, table[1:], strict=False):
        if b <= b_hi:
            if b_hi == b_lo:
                return q_hi
            weight = (b - b_lo) / (b_hi - b_lo)
            return q_lo + min(max(weight, 0.0), 1.0) * (q_hi - q_lo)
    return table[-1][1]


def adjacent_temperature_rung_kl(
    beta_cold: float,
    beta_hot: float,
    quadratic: float | Sequence[tuple[float, float]],
    *,
    direction: str = "drift",
    noise_scale: float = 1.0,
) -> float:
    """KL between two thermal rungs, in nats, averaged over its two orders.

    ``0.5 (s_cold - s_hot)^2 Q`` with ``Q`` the mean of the two rungs' own:
    each order of the divergence is taken under one of the two laws.
    """
    _check_direction(direction, float(noise_scale))
    delta = _thermal_shift(float(beta_cold), direction, float(noise_scale)) - _thermal_shift(
        float(beta_hot), direction, float(noise_scale),
    )
    mean_q = 0.5 * (
        temperature_ladder_quadratic(beta_cold, quadratic, direction=direction)
        + temperature_ladder_quadratic(beta_hot, quadratic, direction=direction)
    )
    return 0.5 * delta * delta * mean_q


def plan_temperature_ladder(
    *,
    t_max: float,
    quadratic: float | Sequence[tuple[float, float]],
    target_kl: float = 1.0,
    n_rungs: int | None = None,
    direction: str = "drift",
    noise_scale: float = 1.0,
) -> tuple[float, ...]:
    """Temperature factors from 1 to ``1 / t_max`` with neighbours of equal cost.

    Parameters
    ----------
    t_max :
        Temperature of the last rung over the model's own, ``T_max / T0``.
        Above 1 the ladder heats; below 1 it cools.
    quadratic :
        Path quadratic ``Q`` of the tilt direction the ladder runs, gate
        included: the base-rung value, or measured ``(beta, Q)`` pairs that
        reach ``1 / t_max``. See :func:`temperature_ladder_quadratic`.
    target_kl :
        Adjacent KL in nats; sets the rung count unless ``n_rungs`` is given.
    n_rungs :
        Rung count to spread the span over instead.
    direction, noise_scale :
        Tilt direction and the rungs' common noise scale ``c``.

    Returns
    -------
    tuple of float
        ``beta_scale`` of each rung, the base rung first.
    """
    if not math.isfinite(t_max) or t_max <= 0.0:
        raise ValueError(f"t_max must be finite and positive; got {t_max}")
    if not math.isfinite(target_kl) or target_kl <= 0.0:
        raise ValueError(f"target_kl must be finite and positive; got {target_kl}")
    if n_rungs is not None and int(n_rungs) < 2:
        raise ValueError(f"n_rungs must be >= 2; got {n_rungs}")
    _check_direction(direction, float(noise_scale))
    table = _quadratic_table(quadratic)
    beta_end = 1.0 / float(t_max)
    if abs(beta_end - 1.0) < 1e-12:
        return (1.0,)
    if table is not None and not (
        table[0][0] - 1e-12 <= min(1.0, beta_end) and max(1.0, beta_end) <= table[-1][0] + 1e-12
    ):
        raise ValueError(
            f"the measured quadratic covers beta in [{table[0][0]:g}, {table[-1][0]:g}] "
            f"and does not reach both 1 and 1 / t_max = {beta_end:g}",
        )

    betas = [
        1.0 + (beta_end - 1.0) * i / float(_LENGTH_GRID - 1) for i in range(_LENGTH_GRID)
    ]
    shifts = [_thermal_shift(b, direction, float(noise_scale)) for b in betas]
    costs = [temperature_ladder_quadratic(b, quadratic, direction=direction) for b in betas]
    length = [0.0]
    for k in range(_LENGTH_GRID - 1):
        mean_q = 0.5 * (costs[k] + costs[k + 1])
        length.append(length[-1] + math.sqrt(0.5 * mean_q) * abs(shifts[k + 1] - shifts[k]))
    total = length[-1]
    n = (
        int(n_rungs)
        if n_rungs is not None
        else 1 + max(1, math.ceil(total / math.sqrt(float(target_kl)) - 1e-9))
    )

    ladder = [1.0]
    k = 0
    for i in range(1, n - 1):
        wanted = total * i / float(n - 1)
        while length[k + 1] < wanted:
            k += 1
        span = length[k + 1] - length[k]
        weight = 0.0 if span <= 0.0 else (wanted - length[k]) / span
        ladder.append(betas[k] + weight * (betas[k + 1] - betas[k]))
    ladder.append(beta_end)
    return tuple(ladder)
