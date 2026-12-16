"""Analytical scaling laws of support coverage C_bar(t) and landscape error eps^2(t).

Paper: Eq. (23) [eq:main-coverage-law], Eq. (24) [eq:main-error-iid].

Throughout, a cell runs ``N_w`` walkers for ``t`` rounds and holds ``N = N_w t`` samples; bin ``b`` of the support
``S`` has the model probability ``p_b`` and the landscape value ``F_b = -ln p_b``.

**Coverage of independent generation.** A bin is visited by ``N`` independent draws with probability
``1 - exp(-N p_b)``, so the expected coverage is

    ``C(N) = (1 / |S|) sum_b [1 - exp(-N p_b)]``

with no free parameter (:func:`coverage_law`). Its local exponent is exactly

    ``d ln C / d ln N = sum_b N p_b exp(-N p_b) / sum_b [1 - exp(-N p_b)]``

(:func:`coverage_law_exponent`), and on a landscape harmonic about its minimum in ``d_s`` collective variables
about ``d_s / [2 ln(N p_0)]`` with ``p_0`` the probability of the most populated bin
(:func:`harmonic_coverage_exponent`).

**Coverage under a converged bias.** A converged well-tempered bias with bias factor ``gamma`` and barrier
``beta dE`` samples bin ``b`` of height ``dF_b = F_b - F_0`` with probability

    ``q_b ~ exp(-dF_b / gamma)``  below ``dF_b = beta dE / (1 - 1/gamma)``,  ``q_b ~ exp(-dF_b + beta dE)``  above

(:func:`biased_density`). The coverage law with ``q_b`` in place of ``p_b`` holds for independent draws from the
converged bias and is a ceiling for walkers that start in the dominant basin (:func:`ceiling`). Writing the
measured coverage as the ceiling times the share of it the walkers have reached splits the local exponent into a
stationary part and a catch-up part (:func:`exponent_parts`).

**Kinetic law.** Under a flattening bias the height ``u`` of a walker above the minimum diffuses with a
coefficient ``D_u`` that does not depend on the height, so the filled height grows as
``<u> = (4 D_u t / pi)^(1/2)`` (:func:`diffusive_height`) and the coverage of a harmonic basin as
``(D_u t)^(d_s / 4)`` (:func:`kinetic_exponent`).

**Error.** The variance of ``F_b`` estimated from the occupation of bin ``b`` by a stationary walk is
``(2 E[tau_b] + 1 - 1/pi_b) / N``, with ``tau_b`` the first-passage time to the bin from a stationary start and
``pi_b`` the stationary probability of the bin. Averaged over the domain,

    ``eps^2(N) = A_2 / N + eps_ref^2``,   ``A_2 = <2 E[tau_b] + 1 - 1/pi_b>``

(:func:`occupation_variance`, :func:`error_law`, :func:`error_law_exponent`, :func:`fit_error_floor`).
Independent draws have ``A_2 = <1/p_b> - 1``. Memory lengthens the first-passage time by the memory time

    ``T_mem = sum_{k >= 1} [prod_i (1 - C_{i,k}^2)^(-1/2) - 1]``

of collective variables with autocorrelation ``C_{i,k}`` at lag ``k`` (:func:`return_ratio_gaussian`,
:func:`sum_over_lags`). For the height itself the mean first-passage time to a level follows from its stationary
density (:func:`height_passage_time`, :func:`height_passage_closed_form`), and for a small bin from the local
statistics of the steps (:func:`narrow_capture`).

**Fits.** Local exponents are least-squares slopes of ``ln y`` against ``ln x`` over a window
(:func:`power_law_slope`, :func:`local_exponents`); the guides drawn through the medians over targets have a fixed
exponent and a fitted prefactor (:func:`fit_prefactor`).
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from itertools import combinations

from tps_cofolding.analysis.accuracy import TargetScores, quartiles
from tps_cofolding.analysis.coverage import distinct_cells
from tps_cofolding.analysis.settings import ScalingSettings, WalkSettings

__all__ = [
    "EULER",
    "ExponentParts",
    "biased_density",
    "ceiling",
    "chord",
    "coverage_law",
    "coverage_law_exponent",
    "coverage_law_report",
    "count_exponents",
    "diffusive_height",
    "effective_draws",
    "error_law",
    "error_law_exponent",
    "exponent_parts",
    "fit_error_floor",
    "fit_prefactor",
    "harmonic_coverage_exponent",
    "height_passage_closed_form",
    "height_passage_time",
    "interpolate_at",
    "kinetic_exponent",
    "local_exponents",
    "local_slope",
    "narrow_capture",
    "occupation_variance",
    "ou_memory_time",
    "power_law_slope",
    "relaxation_rounds",
    "return_ratio_gaussian",
    "stationary_law_report",
    "sum_over_lags",
]

#: Euler's constant, to the digits the analysis uses.
EULER = 0.5772156649


def _floats(values: Sequence[float | None]) -> np.ndarray:
    return np.array([np.nan if v is None else v for v in values], dtype=float)


# ------------------------------------------------------------------------------------------------ fits
def power_law_slope(
    x: np.ndarray,
    y: np.ndarray,
    low: float,
    high: float = np.inf,
    min_points: int = 3,
) -> tuple[float, float, int] | None:
    """Least-squares slope of ``ln y`` against ``ln x`` over the points with ``low <= x <= high`` and ``y > 0``.

    Returns the slope, its standard error and the number of points, or ``None`` with fewer than ``min_points``.
    """
    ok = np.isfinite(x) & np.isfinite(y) & (x >= low) & (x <= high) & (y > 0)
    if ok.sum() < min_points:
        return None
    lx, ly = np.log(x[ok]), np.log(y[ok])
    a = np.vstack([lx, np.ones_like(lx)]).T
    coef, resid, *_ = np.linalg.lstsq(a, ly, rcond=None)
    n = int(ok.sum())
    s2 = float(resid[0]) / (n - 2) if resid.size and n > 2 else 0.0
    se = float(np.sqrt(s2 / ((lx - lx.mean()) ** 2).sum()))
    return float(coef[0]), se, n


def local_exponents(
    scores: Mapping[str, TargetScores],
    methods: Sequence[str],
    *,
    narrow: Sequence[str] = (),
    reference_method: str | None = None,
    settings: ScalingSettings = ScalingSettings(),
) -> dict[str, Any]:
    """Local exponents of the coverage and error curves of every cell, and their medians over targets.

    Parameters
    ----------
    scores :
        The scores of every target (:func:`~tps_cofolding.analysis.accuracy.score_target`).
    methods :
        The methods tabulated, in order.
    narrow :
        Targets whose domain holds so few bins that their error reaches the floor of the reference early; the
        medians of the error exponent are given with and without them, and the windows of the error leave them
        out.

    Returns
    -------
    dict
        ``cells[target][method]``: ``cov_exp`` and ``err_exp`` as ``(slope, standard error, points)`` over
        ``x >= x_min`` (``None`` with too few points), the squared correlation of ``ln C`` with ``ln x`` and with
        ``ln ln x``, and the last coverage and compute; ``medians`` over targets per method, for the coverage
        (``cov_exp``), the error (``err_exp``) and the error without the narrow targets (``err_exp_broad``);
        ``window_sensitivity`` of the medians for each of ``settings.windows``. A method without a fitted cell
        has ``None`` in place of its medians.
    """
    x_min = settings.x_min
    targets = list(scores)
    res: dict[str, Any] = {"x_min": x_min, "cells": {}, "medians": {}, "window_sensitivity": {}}
    for t, d in scores.items():
        res["cells"][t] = {}
        for m in methods:
            c = d.cells.get(m)
            if not c:
                continue
            x, cov, err = _floats(c.x), _floats(c.coverage), _floats(c.error)
            ok = np.isfinite(x) & (x >= x_min) & (cov > 0)

            def r2(v: np.ndarray) -> float:
                return float(np.corrcoef(v, np.log(cov[ok]))[0, 1] ** 2) if ok.sum() > 2 else float("nan")

            res["cells"][t][m] = {
                "cov_exp": power_law_slope(x, cov, x_min, min_points=settings.min_points),
                "err_exp": power_law_slope(x, err, x_min, min_points=settings.min_points),
                "r2_power": r2(np.log(x[ok])), "r2_loglog": r2(np.log(np.log(x[ok]))),
                "cov_end": float(cov[ok][-1]) if ok.any() else None,
                "x_end": float(x[ok][-1]) if ok.any() else None,
            }
    broad = tuple(t for t in targets if t not in narrow)
    for key, which in (("cov_exp", targets), ("err_exp", targets), ("err_exp_broad", broad)):
        k = "err_exp" if key.startswith("err") else key
        res["medians"][key] = {}
        for m in methods:
            values = [res["cells"][t][m][k][0] for t in which
                      if t in res["cells"] and m in res["cells"][t] and res["cells"][t][m][k]]
            res["medians"][key][m] = quartiles(values) if values else None
    for key, which in (("coverage", targets), ("error", broad)):
        res["window_sensitivity"][key] = {}
        for label, low, high in settings.windows:
            row = {}
            for m in methods:
                v = []
                for t in which:
                    c = scores[t].cells.get(m) if t in scores else None
                    if not c:
                        continue
                    x, y = _floats(c.x), _floats(getattr(c, key))
                    x_end = float(np.nanmax(x))
                    s = power_law_slope(x, y, low if low is not None else x_end / 10,
                                        high if high is not None else x_end, settings.min_points)
                    if s:
                        v.append(s[0])
                row[m] = quartiles(v) if v else None
            res["window_sensitivity"][key][label] = row
    return res


def fit_prefactor(grid: np.ndarray, curves: np.ndarray, exponent: float, window: tuple[float, float]) -> dict[str, float]:
    """The prefactor ``a`` of ``y = a x^exponent`` by least squares in ``ln y`` over several curves on one grid.

    ``curves`` is ``(curves, grid)``; only the grid points inside ``window`` where every curve is finite and
    positive are used. Also returns the exponent a free fit would give.
    """
    xs = grid[(grid >= window[0]) & (grid <= window[1])]
    ys = np.array([np.interp(np.log(xs), np.log(grid), c) for c in curves])
    keep = np.isfinite(ys).all(0) & (ys > 0).all(0)
    lx = np.tile(np.log(xs[keep]), ys.shape[0])
    ly = np.log(ys[:, keep]).ravel()
    return {"exponent": float(exponent), "prefactor": float(np.exp(np.mean(ly - exponent * lx))),
            "free_exponent": float(np.polyfit(lx, ly, 1)[0])}


def interpolate_at(xq: float, x: np.ndarray, y: np.ndarray) -> float:
    """``y`` at ``xq`` by linear interpolation in ``ln x`` over the finite values (``nan`` with fewer than two)."""
    ok = np.isfinite(y) & (x > 0)
    return float(np.interp(np.log(xq), np.log(x[ok]), y[ok])) if ok.sum() > 1 else float("nan")


def local_slope(lx: np.ndarray, ly: np.ndarray) -> np.ndarray:
    """Slope ``d ly / d lx`` on an irregular grid by central differences, one-sided at the two ends; ``nan`` where
    ``ly`` is."""
    s = np.full_like(ly, np.nan)
    n = len(lx)
    for i in range(n):
        a, b = (0, 1) if i == 0 else ((i - 1, i) if i == n - 1 else (i - 1, i + 1))
        s[i] = (ly[b] - ly[a]) / (lx[b] - lx[a])
    return s


def chord(lx: np.ndarray, ly: np.ndarray, mask: np.ndarray, min_points: int = 3) -> float:
    """Least-squares slope of ``ly`` against ``lx`` over the points of ``mask`` (``nan`` with too few)."""
    mask = mask & np.isfinite(ly)
    if mask.sum() < min_points:
        return float("nan")
    a = np.vstack([lx[mask], np.ones(int(mask.sum()))]).T
    return float(np.linalg.lstsq(a, ly[mask], rcond=None)[0][0])


# ------------------------------------------------------------------------------------------------ coverage laws
def coverage_law(n_draws: Sequence[float], p: np.ndarray) -> np.ndarray:
    """Parameter-free i.i.d. coverage law ``C_bar(N) = (1 / |S|) sum_{b in S} [1 - exp(-N p_b)]``.

    Paper: Eq. (23) [eq:main-coverage-law].
    """
    return np.array([float(np.mean(1.0 - np.exp(-n * p))) for n in n_draws])


def coverage_law_exponent(n_draws: Sequence[float], p: np.ndarray) -> np.ndarray:
    """The exact local exponent of the coverage law, ``mean_b [N p_b exp(-N p_b)] / mean_b [1 - exp(-N p_b)]``:
    the expected share of the visited bins that hold a single sample."""
    return np.array([np.mean(n * p * np.exp(-n * p)) / np.mean(1.0 - np.exp(-n * p)) for n in n_draws])


def harmonic_coverage_exponent(n_draws: float, p_max: float, dimensions: int = 2) -> float:
    """Local exponent of the coverage law on a landscape harmonic about its minimum in ``dimensions`` collective
    variables, ``d_s / [2 ln(N p_0)]``, with ``p_0`` the probability of the most populated bin."""
    return float(dimensions / (2.0 * math.log(n_draws * p_max)))


def biased_density(landscape: np.ndarray, biasfactor: float, barrier: float) -> np.ndarray:
    """Probability of each bin under a converged well-tempered bias, normalised over the bins given.

    ``landscape`` holds ``F_b``; with ``dF_b`` its height above the lowest bin, the density is
    ``exp(-dF_b / biasfactor)`` where the bias is not saturated and ``exp(-dF_b + barrier)`` beyond
    ``dF_b = barrier / (1 - 1 / biasfactor)``. ``barrier`` is ``beta dE``.
    """
    f = landscape - landscape.min()
    f_sat = barrier / (1.0 - 1.0 / biasfactor)
    logq = np.where(f < f_sat, -f / biasfactor, -(f - barrier))
    q = np.exp(logq - logq.max())
    return q / q.sum()


def ceiling(n_draws: Sequence[float], q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The stationary coverage of a converged bias and its exact local exponent (:func:`coverage_law`,
    :func:`coverage_law_exponent` with the biased density)."""
    c = np.array([np.mean(1.0 - np.exp(-n * q)) for n in n_draws])
    eps = np.array([np.mean(n * q * np.exp(-n * q)) for n in n_draws]) / c
    return c, eps


def effective_draws(coverage: np.ndarray, q: np.ndarray) -> np.ndarray:
    """The number of stationary draws that would give each measured coverage, by bisection in ``ln N`` between
    ``exp(-5)`` and ``exp(25)``; ``nan`` where the coverage is zero or beyond the reach of the law."""
    out = np.full_like(coverage, np.nan)
    for i, cv in enumerate(coverage):
        if not cv > 0:
            continue

        def f(ln_n: float) -> float:
            return float(np.mean(1.0 - np.exp(-np.exp(ln_n) * q))) - cv

        lo, hi = -5.0, 25.0
        if f(hi) < 0:
            continue
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
        out[i] = np.exp(0.5 * (lo + hi))
    return out


def coverage_law_report(
    rounds: Sequence[float],
    measured: Sequence[float | None],
    p: np.ndarray,
    walkers: int,
    *,
    own: np.ndarray | None = None,
    settings: ScalingSettings = ScalingSettings(),
) -> dict[str, Any]:
    """The coverage law of independent generation against a measured curve. Nothing is fitted.

    Parameters
    ----------
    rounds, measured :
        The measured coverage of the independent draws at each round.
    p :
        Probability of every support bin under the pooled landscape, as a share of the whole pooled mass (the
        support's total is below one).
    walkers :
        Draws per round.
    own :
        The same bins under the cell's own landscape (optional): where the two predictions differ, the pooled
        tails, which the biased cells set, differ from what independent generation found there.
    """
    rounds = np.array(rounds, dtype=float)
    cov = _floats(measured)
    n = walkers * rounds
    pred = coverage_law(n, p)
    # the law's own local exponent along the curve: d ln C / d ln N on a fine grid
    fine = np.geomspace(n[0], n[-1], 60)
    expo = np.gradient(np.log(coverage_law(fine, p)), np.log(fine))
    ok = cov > 0
    ratio = pred[ok] / cov[ok]
    out = {
        "support": int(p.size), "walkers": int(walkers), "rounds": rounds.tolist(), "N": n.tolist(),
        "measured": cov.tolist(), "predicted": pred.tolist(),
        "ratio_pred_over_meas": {"median": float(np.median(ratio)), "min": float(ratio.min()),
                                 "max": float(ratio.max())},
        "law_exponent_at_x30_to_end": [float(expo[np.searchsorted(fine, walkers * settings.x_min)]), float(expo[-1])],
        "support_mass_share": float(p.sum()),
    }
    if own is not None:
        out["predicted_own_landscape"] = coverage_law(n, own).tolist()
    return out


def stationary_law_report(
    rounds: Sequence[float],
    measured: Sequence[float | None],
    landscape: np.ndarray,
    p: np.ndarray,
    walkers: int,
    barrier: float,
    settings: ScalingSettings = ScalingSettings(),
) -> dict[str, Any]:
    """The stationary coverage law of a converged bias against the measured coverage of a biased cell.

    ``landscape`` and ``p`` hold the pooled landscape and the pooled probability on the support bins, ``walkers``
    the draws per round of the replica that explores, ``barrier`` the barrier ``beta dE`` of the bias.
    """
    rounds = np.array(rounds, dtype=float)
    cov = _floats(measured)
    q = biased_density(landscape, settings.biasfactor, barrier)
    n = walkers * rounds
    pred = coverage_law(n, q)
    same_draws = coverage_law(n, p)  # independent draws of the same number, for the gain the bias adds
    ok = cov > 0
    ratio = cov[ok] / pred[ok]
    reached = rounds[ok][np.argmax(ratio >= settings.reach)] if (ratio >= settings.reach).any() else None
    return {
        "walkers": int(walkers), "gamma": settings.biasfactor, "beta_dE": barrier, "rounds": rounds.tolist(),
        "N": n.tolist(), "measured": cov.tolist(), "law_biased": pred.tolist(), "law_iid_same_N": same_draws.tolist(),
        "meas_over_law": {"first": float(ratio[0]), "end": float(ratio[-1]), "min": float(ratio.min())},
        "rounds_to_reach_90pct_of_law": None if reached is None else float(reached),
    }


@dataclass(frozen=True)
class ExponentParts:
    """The local coverage exponent of a biased cell split into the exponent of its stationary ceiling and the
    rate at which the walkers close in on the ceiling.

    Every array has one entry per scoring round. ``measured`` is the coverage, ``ceiling`` the stationary law at
    the same number of draws, ``share`` their ratio; ``eps_measured`` is the local exponent of the coverage,
    ``eps_ceiling`` that of the ceiling (exact), ``eps_flat`` the same for a flat density, ``u / (exp(u) - 1)``
    with ``u`` the draws per support bin, and ``eps_catchup`` the local exponent of the share. ``chord`` holds the
    least-squares slopes over the fit window, and ``at`` the parts read at fixed compute.
    """

    walkers: int
    barrier: float
    x_per_round: float
    rounds: np.ndarray
    x: np.ndarray
    n_draws: np.ndarray
    u: np.ndarray
    measured: np.ndarray
    ceiling: np.ndarray
    share: np.ndarray
    eps_measured: np.ndarray
    eps_ceiling: np.ndarray
    eps_flat: np.ndarray
    eps_catchup: np.ndarray
    effective_draws: np.ndarray
    chord: dict[str, float]
    at: dict[str, dict[str, float]]

    def as_dict(self) -> dict[str, Any]:
        """Plain form, with the key names of the stored file (``rho`` is the share, ``eta`` the effective draws
        over the draws)."""
        return {
            "walkers": self.walkers, "beta_dE": self.barrier, "x_per_round": self.x_per_round,
            "rounds": self.rounds.tolist(), "x": self.x.tolist(), "N": self.n_draws.tolist(), "u": self.u.tolist(),
            "measured": self.measured.tolist(), "ceiling": self.ceiling.tolist(), "rho": self.share.tolist(),
            "eps_measured": self.eps_measured.tolist(), "eps_ceiling": self.eps_ceiling.tolist(),
            "eps_flat": self.eps_flat.tolist(), "eps_catchup": self.eps_catchup.tolist(),
            "N_eff": self.effective_draws.tolist(), "eta": (self.effective_draws / self.n_draws).tolist(),
            "chord": self.chord, "at": self.at,
        }


def exponent_parts(
    rounds: Sequence[float],
    x: Sequence[float | None],
    measured: Sequence[float | None],
    landscape: np.ndarray,
    walkers: int,
    barrier: float,
    settings: ScalingSettings = ScalingSettings(),
) -> ExponentParts:
    """The two parts of the local coverage exponent of a biased cell.

    With ``C(x) = rho(x) C_ceil(N)``, ``d ln C / d ln x = d ln C_ceil / d ln N + d ln rho / d ln x``: the first
    part depends on the draws alone and is computed without a free parameter, the second is read off the data.
    ``landscape`` holds the pooled landscape on the support bins.
    """
    rounds_, x_, cov = np.array(rounds, float), _floats(x), _floats(measured)
    n_support = int(landscape.size)
    q = biased_density(landscape, settings.biasfactor, barrier)
    n = walkers * rounds_
    u = n / n_support
    ceil, eps_ceil = ceiling(n, q)
    with np.errstate(over="ignore"):
        eps_flat = u / np.expm1(u)
    lx = np.log(x_)
    lc = np.log(np.where(cov > 0, cov, np.nan))
    share = cov / ceil
    lshare = np.log(np.where(share > 0, share, np.nan))
    n_eff = effective_draws(cov, q)
    eps_meas, eps_share = local_slope(lx, lc), local_slope(lx, lshare)
    fit = (x_ >= settings.x_min) & np.isfinite(lc)
    return ExponentParts(
        walkers=int(walkers), barrier=float(barrier), x_per_round=float(x_[-1] / rounds_[-1]), rounds=rounds_,
        x=x_, n_draws=n, u=u, measured=cov, ceiling=ceil, share=share, eps_measured=eps_meas,
        eps_ceiling=eps_ceil, eps_flat=eps_flat, eps_catchup=eps_share, effective_draws=n_eff,
        chord={"measured": chord(lx, lc, fit), "ceiling": chord(lx, np.log(ceil), fit),
               "catchup": chord(lx, lshare, fit), "n": int(fit.sum())},
        at={f"{xq:g}": {k: interpolate_at(xq, x_, v) for k, v in (
            ("measured", eps_meas), ("ceiling", eps_ceil), ("flat", eps_flat), ("catchup", eps_share),
            ("rho", share), ("u", u))} for xq in settings.marks},
    )


# ------------------------------------------------------------------------------------------------ kinetic law
def diffusive_height(rounds: np.ndarray, diffusion: float = 0.3) -> np.ndarray:
    """Mean height ``(4 D_u t / pi)^(1/2)`` after ``t`` rounds of a walker that starts at the minimum and whose
    height diffuses freely above it."""
    return np.sqrt(4 * diffusion * np.asarray(rounds, dtype=float) / np.pi)


def kinetic_exponent(dimensions: int = 2) -> float:
    """Exponent ``d_s / 4`` of the coverage of a harmonic basin whose filled height spreads diffusively."""
    return dimensions / 4


def relaxation_rounds(biasfactor: float, diffusion: float) -> float:
    """Rounds over which a collective variable relaxes under the bias, ``2 gamma^2 / D_u``."""
    return 2 * biasfactor ** 2 / diffusion


def _window_slope(x: np.ndarray, y: np.ndarray, low: float, high: float) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    sel = (x >= low) & (x <= high) & np.isfinite(y) & (y > 0)
    return float(np.polyfit(np.log(x[sel]), np.log(y[sel]), 1)[0]) if sel.sum() > 2 else float("nan")


def count_exponents(
    round: np.ndarray,
    columns: Mapping[str, np.ndarray],
    spreads: Mapping[str, float],
    settings: WalkSettings = WalkSettings(),
) -> dict[str, Any]:
    """Distinct cells visited over rounds, counted in every sub-space of three collective variables, and the
    exponents of the counts.

    Parameters
    ----------
    round :
        Round of every sample.
    columns :
        The values of three collective variables under the names ``b1``, ``b2`` (the two the bias acts on) and
        ``u`` (one it does not act on).
    spreads :
        The standard deviation of each of them under independent generation. Every axis is cut into cells of the
        same number of standard deviations, so that counts in different dimensions can be compared.

    Returns
    -------
    dict
        Per cell side ``h`` (key ``h=<h>``): for every sub-space (``b1``, ``b1+b2``, ``b1+b2+u`` and so on) the
        count ``n`` at each of the counting rounds and its exponent ``exp`` over each window of rounds; the same
        for the ratio of the count in three dimensions to that in the two biased ones (``m=3D/2D``); and the
        number of samples per visited cell in three dimensions.
    """
    last, points = settings.count_rounds
    rounds = np.unique(np.round(np.geomspace(1, last, points)).astype(int))
    step = np.asarray(round).astype(np.int64)
    names = ("b1", "b2", "u")
    res: dict[str, Any] = {}
    for h in settings.count_widths:
        cell = {k: np.floor(np.asarray(columns[k]) / (h * spreads[k])).astype(np.int64) for k in names}
        r: dict[str, Any] = {}
        for dim in (1, 2, 3):
            for space in combinations(names, dim):
                n = distinct_cells(step, [cell[k] for k in space], rounds)
                r["+".join(space)] = {"n": n.tolist(),
                                      "exp": [_window_slope(rounds, n, *w) for w in settings.count_windows]}
        n2, n3 = np.array(r["b1+b2"]["n"], float), np.array(r["b1+b2+u"]["n"], float)
        ratio = n3 / np.maximum(n2, 1)
        r["m=3D/2D"] = {"n": ratio.tolist(), "exp": [_window_slope(rounds, ratio, *w) for w in settings.count_windows]}
        r["samples_per_3D_cell"] = float(len(step) / n3[-1])
        res[f"h={h}"] = r
    return res


# ------------------------------------------------------------------------------------------------ error law
def occupation_variance(mean_first_passage: np.ndarray | float, pi: np.ndarray | float) -> np.ndarray | float:
    """Scaled occupation variance ``2 E[tau_b] + 1 - 1 / pi_b`` entering ``A_2`` (Paper Eq. 24)."""
    return 2 * mean_first_passage + 1 - 1 / pi


def error_law(a2: float, n_draws: np.ndarray | float, floor: float = 0.0) -> np.ndarray | float:
    """Asymptotic landscape error law ``eps(N) = (A_2 / N + eps_ref^2)^{1/2}`` (Paper Eq. 24)."""
    return np.sqrt(a2 / np.asarray(n_draws, dtype=float) + floor ** 2)


def error_law_exponent(a2: float, n_draws: np.ndarray | float, floor: float) -> np.ndarray | float:
    """Local exponent of the error law, ``-(1/2) A_2 / (A_2 + N eps_ref^2)``: ``-1/2`` while the counting noise
    dominates, zero at the floor of the reference."""
    n = np.asarray(n_draws, dtype=float)
    return -0.5 * a2 / (a2 + n * floor ** 2)


def fit_error_floor(n_draws: Sequence[float], error: Sequence[float]) -> tuple[float, float]:
    """``(A_2, eps_ref)`` of the error law fitted to measured errors by non-negative least squares on
    ``eps^2 = A_2 / N + eps_ref^2`` with relative weights ``1 / eps^2``."""
    from scipy.optimize import nnls

    n = np.array(n_draws, float)
    e = np.array(error)
    w = 1 / e ** 2
    sol, _ = nnls(np.c_[1 / n, np.ones(len(n))] * w[:, None], e ** 2 * w)
    return float(sol[0]), float(np.sqrt(sol[1]))


def return_ratio_gaussian(autocorrelation: np.ndarray) -> np.ndarray:
    """Probability of being in a small bin again ``k`` rounds after a visit, relative to its stationary
    probability, for Gaussian collective variables: ``prod_i (1 - C_{i,k}^2)^(-1/2)``.

    ``autocorrelation`` is ``(lags, components)`` for the whitened components.
    """
    c = np.asarray(autocorrelation, dtype=float)
    return 1 / np.sqrt(np.clip(np.prod(1 - c ** 2, axis=1), 1e-9, None))


def sum_over_lags(lags: np.ndarray, values: np.ndarray) -> float:
    """Sum over every whole lag from 1 to the last of ``lags`` of a function sampled at ``lags``, by linear
    interpolation in ``ln k``."""
    k = np.arange(1, lags[-1] + 1)
    return float(np.interp(np.log(k), np.log(lags), values).sum())


def ou_memory_time(relaxation: float) -> float:
    """Memory time of two Gaussian collective variables with one exponential autocorrelation of relaxation time
    ``tau_c``: ``(tau_c / 2) [ln(tau_c / 2) + gamma_E]``."""
    return float(relaxation / 2 * (np.log(relaxation / 2) + EULER))


def height_passage_time(density: np.ndarray, width: float, level: float, diffusion: float) -> float:
    """Mean first-passage time of the height to ``level`` from a stationary start, by quadrature.

    For a height that diffuses with a constant coefficient ``D_u`` in a stationary density ``pi``,

        ``E[tau] = (1 / D_u) [int_0^a Pi^2 / pi du + int_a^inf (1 - Pi)^2 / pi du]``,

    with ``Pi`` the cumulative distribution. ``density`` is a histogram of heights on bins of ``width`` from zero.
    """
    cumulative = np.cumsum(density) * width
    cumulative = cumulative / cumulative[-1]
    pi = density / (density.sum() * width)
    grid = (np.arange(len(pi)) + 0.5) * width
    ok = pi > 0
    below, above = ok & (grid < level), ok & (grid >= level)
    return float(((cumulative[below] ** 2 / pi[below]).sum()
                  + ((1 - cumulative[above]) ** 2 / pi[above]).sum()) * width / diffusion)


def height_passage_closed_form(level: float, biasfactor: float, diffusion: float) -> float:
    """The same time for the exponential density ``exp(-u / gamma) / gamma`` of two collective variables:
    ``(gamma^2 / D_u) (exp(a / gamma) - 2 a / gamma)``."""
    return float(biasfactor ** 2 / diffusion * (np.exp(level / biasfactor) - 2 * level / biasfactor))


def narrow_capture(
    area: float,
    diffusion: np.ndarray | float,
    acceptance: np.ndarray | float,
    pi: np.ndarray | float,
) -> tuple[np.ndarray | float, np.ndarray | float]:
    """Mean first-passage time to a small bin and its occupation variance from the local statistics of the steps.

    A walker that sits in a bin of area ``A`` has either not moved yet or has diffused with the local coefficient
    ``D``, returning with probability ``A / (4 pi D k)`` after ``k`` rounds until that falls to ``pi_b``:

        ``E[tau_b] = Z / pi_b``,  ``Z = 1 / alpha + c max(ln(c / pi_b) + gamma_E - 1, 0)``,  ``c = A / (4 pi D)``,

    with ``alpha`` the share of rounds in which the walker moves. Returns ``E[tau_b]`` and ``(2 Z - 1) / pi_b + 1``.
    """
    c = area / (4 * np.pi * diffusion)
    lam = np.log(np.maximum(c / pi, 1.0001)) + EULER - 1
    z = 1 / acceptance + c * np.maximum(lam, 0.0)
    return z / pi, (2 * z - 1) / pi + 1
