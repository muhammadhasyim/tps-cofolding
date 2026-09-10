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

References
----------
Kullback & Leibler, *Ann. Math. Statist.* **22**, 79 (1951);
Kong, *A note on importance sampling using standardized weights*, Univ. of
Chicago Tech. Report 348 (1992) (the log-normal ESS estimate).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Sequence

from tps_cofolding.physics.tilt import drift_shift_scale

if TYPE_CHECKING:
    from tps_cofolding.evaluation.tps.kernel import TPSPath

__all__ = [
    "adjacent_rung_kl",
    "adjacent_score_rung_kl",
    "effective_sample_fraction",
    "estimate_log_weight_variance",
    "estimate_tempering_kl",
    "n_rungs_for_score_span",
    "plan_score_ladder",
    "plan_tempering_ladder",
    "quantize_ladder_taus",
    "score_rung_delta_gamma",
    "tempering_kl",
]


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
