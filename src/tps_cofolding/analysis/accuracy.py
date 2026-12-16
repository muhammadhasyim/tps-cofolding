"""Exploitation metrics: leave-one-out reference landscape error eps(t) and Pareto trade-offs.

Paper: Eq. (22) [eq:main-coverage], Eq. (24) [eq:main-error-iid].

No exact landscape of the model is known for a real target, so a cell is scored against the other cells of its
target. On the scoring grid of :mod:`tps_cofolding.analysis.coverage`:

*reference* of cell ``m``
    the smoothed densities of all *other* cells at their last rounds, pooled bin by bin with each cell's smoothed
    effective samples as weights, and normalised; ``F_ref = -ln p_ref``. A bin is *resolved* when it lies in the
    support, the reference is positive there and the other cells hold at least ``min_reference`` effective samples
    in it, summed.

*domain* ``Omega`` of cell ``m``
    the resolved bins that every cell of the target, ``m`` included, holds with at least ``min_cell`` effective
    samples at its last round. It is fixed over the rounds of a cell. The condition on the cells is the same for
    every method; the resolved bins depend on which cell is left out of the reference, so the domains of two
    cells of one target can differ by the bins that only one of the references resolves.

*error* at round ``t``
    with ``F_t = -ln p_t`` from the smoothed density of the samples kept at round ``t`` and ``Omega_t`` the bins of
    the domain where the cell holds an estimate,

        ``eps(t)^2 = (1 / |Omega|) sum_{b in Omega} min{(F_t(b) - F_ref(b) - c_t)^2, cap^2}``,

    where ``c_t`` is the mean of ``F_t - F_ref`` over ``Omega_t`` and a bin of the domain without an estimate
    counts ``cap``.

:func:`score_target` returns the coverage and the error of every cell of a target at its scoring rounds
(:class:`TargetScores`). :func:`value_at` and :func:`curve_on_grid` read a curve at a given compute,
:func:`band_over_targets` takes medians and quartiles over targets, and :func:`trade_off` places the methods on
the plane of coverage and error at one compute with the front of the methods that no other method beats on both
(:func:`pareto_front`).

A second, older view follows the chances of the basins of a basin map instead of the whole landscape
(:func:`basin_convergence`): ``-ln(p_k / p_1)`` of every basin against rounds with a band from a bootstrap over
blocks of rounds, the effective number of independent samples behind each chance, and the compute after which an
estimate stays within a tolerance of a reference (:func:`convergence_time`).
"""
from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from tps_cofolding.analysis.coverage import (
    NEVER,
    CellHistory,
    coverage_curve,
    pool_by_bin,
    pooled_landscape,
    smooth_density,
    support,
)
from tps_cofolding.analysis.populations import block_bootstrap_chances, weighted_populations
from tps_cofolding.analysis.settings import ComparisonSettings, ConvergenceSettings
from tps_cofolding.analysis.weights import burnin_mask

__all__ = [
    "BasinConvergence",
    "CellScores",
    "TargetScores",
    "TradeOff",
    "band_over_targets",
    "basin_convergence",
    "convergence_time",
    "curve_on_grid",
    "domain_of",
    "map_bins",
    "pareto_front",
    "quartiles",
    "score_target",
    "trade_off",
    "value_at",
]


def _or_none(v: float | None) -> float | None:
    return None if v is None or not math.isfinite(v) else float(v)


# ------------------------------------------------------------------------------------------------ scores
@dataclass(frozen=True)
class CellScores:
    """Coverage and error of one cell at its scoring rounds.

    Attributes
    ----------
    rounds :
        The rounds scored.
    x :
        Compute at each of them, in equivalent rounds of independent generation (``None`` where unknown).
    coverage :
        Share of the support visited.
    error :
        Error of the landscape on the domain (``None`` where fewer than three bins of it hold an estimate).
    reference :
        The cells pooled into its reference.
    n_resolved, n_domain :
        Bins its reference resolves, and bins of its domain.
    last_round :
        The last round scored.
    estimator :
        The estimator of its weights.
    """

    rounds: list[int]
    x: list[float | None]
    coverage: list[float]
    error: list[float | None]
    reference: list[str]
    n_resolved: int
    n_domain: int
    last_round: int
    estimator: str

    def as_dict(self) -> dict[str, Any]:
        """Plain form, with the key names of the stored score files (``r_end`` is the last round)."""
        return {"rounds": self.rounds, "x": self.x, "coverage": self.coverage, "error": self.error,
                "reference": self.reference, "n_resolved": self.n_resolved, "n_domain": self.n_domain,
                "r_end": self.last_round, "estimator": self.estimator}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> CellScores:
        return cls(rounds=list(d["rounds"]), x=list(d["x"]), coverage=list(d["coverage"]), error=list(d["error"]),
                   reference=list(d["reference"]), n_resolved=int(d["n_resolved"]), n_domain=int(d["n_domain"]),
                   last_round=int(d["r_end"]), estimator=str(d["estimator"]))


@dataclass(frozen=True)
class TargetScores:
    """The scores of the cells of one target.

    Attributes
    ----------
    target :
        Its name.
    threshold :
        Height of the support above the minimum of the pooled landscape.
    n_support :
        Bins of the support.
    n_core :
        Support bins that every cell holds with ``min_cell`` effective samples at its last round.
    unit :
        Compute of one equivalent round, in the unit of the cells' compute (``nan`` when unknown).
    cells :
        The scores by method.
    """

    target: str
    threshold: float
    n_support: int
    n_core: int
    unit: float
    cells: dict[str, CellScores] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """Plain form, with the key names of the stored score files (``iid_round_gpu_h`` is the unit)."""
        return {"target": self.target, "threshold": self.threshold, "n_support": self.n_support,
                "n_core": self.n_core, "iid_round_gpu_h": self.unit,
                "cells": {m: c.as_dict() for m, c in self.cells.items()}}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> TargetScores:
        return cls(target=str(d["target"]), threshold=float(d["threshold"]), n_support=int(d["n_support"]),
                   n_core=int(d["n_core"]), unit=float(d["iid_round_gpu_h"]),
                   cells={m: CellScores.from_dict(c) for m, c in d["cells"].items()})


def domain_of(
    cells: Mapping[str, CellHistory],
    method: str,
    settings: ComparisonSettings = ComparisonSettings(),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The domain of ``method`` among the cells of a target.

    Returns ``(domain, support, reference, resolved)`` on the flattened grid: the boolean domain, the boolean
    support of the target, the normalised reference density of the cell, and the bins its reference resolves.
    """
    n = settings.n_bins
    bin_ess = {m: c.bin_ess for m, c in cells.items()}
    pooled, landscape = pooled_landscape(cells)
    in_support = support(pooled, landscape, settings.threshold)
    core = in_support.copy()
    for m in cells:
        core &= bin_ess[m] >= settings.min_cell
    others = [k for k in cells if k != method]
    ref = pool_by_bin(
        {k: cells[k].density for k in others},
        {k: smooth_density(bin_ess[k].reshape(n, n), settings.sigma, normalise=False).ravel() for k in others},
    )
    n_ref = sum(bin_ess[k] for k in others)  # effective reference samples per bin
    ref = ref / ref.sum()
    resolved = in_support & (ref > 0) & (n_ref >= settings.min_reference)
    return core & resolved, in_support, ref, resolved


def score_target(
    target: str,
    cells: Mapping[str, CellHistory],
    unit: float = float("nan"),
    settings: ComparisonSettings = ComparisonSettings(),
) -> TargetScores:
    """Compute support coverage ``C(t)`` and domain landscape error ``eps(t)`` for every cell of ``target``.

    Paper: Eq. (22) [eq:main-coverage], Eq. (24) [eq:main-error-iid].

    Parameters
    ----------
    target :
        Name recorded with the scores.
    cells :
        The histories of the cells by method (:func:`~tps_cofolding.analysis.coverage.cell_history`), all on the
        same grid. Their order is the order in which they are pooled.
    unit :
        Compute of one round of the target's independent generation, in the unit of ``CellHistory.compute``; the
        compute of every cell is divided by it. ``nan`` leaves the compute unknown.
    """
    bin_ess = {m: c.bin_ess for m, c in cells.items()}
    pooled, landscape = pooled_landscape(cells)
    in_support = support(pooled, landscape, settings.threshold)
    core = in_support.copy()
    for m in cells:
        core &= bin_ess[m] >= settings.min_cell
    out = TargetScores(target=target, threshold=settings.threshold, n_support=int(in_support.sum()),
                       n_core=int(core.sum()), unit=float(unit))
    cap = settings.cap
    for m, c in cells.items():
        domain, _, ref, resolved = domain_of(cells, m, settings)
        with np.errstate(divide="ignore"):
            f_ref = -np.log(ref)
        coverage = coverage_curve(c.first, in_support, c.rounds)
        error: list[float | None] = []
        for h in c.densities:
            with np.errstate(divide="ignore", invalid="ignore"):
                fx = -np.log(h)
            # the cell's estimate wherever it has one on the domain; a bin with no estimate yet counts at the cap
            seen = domain & np.isfinite(fx)
            if not np.isfinite(h).any() or not domain.any() or seen.sum() < settings.min_estimated:
                error.append(None)
                continue
            q = ref[domain] if settings.weighted else np.ones(int(domain.sum()))
            s = seen[domain]
            with np.errstate(invalid="ignore"):
                dev = (fx - f_ref)[domain]
            dev = np.where(s, dev - np.average(dev[s], weights=q[s]), cap)
            error.append(float(np.sqrt(np.average(np.minimum(dev ** 2, cap ** 2), weights=q))))
        if c.compute is not None and math.isfinite(unit):
            x = [_or_none(v) for v in (np.asarray(c.compute) / unit).tolist()]
        else:
            x = [None] * len(c.rounds)
        out.cells[m] = CellScores(
            rounds=[int(r) for r in c.rounds], x=x, coverage=coverage, error=error,
            reference=[k for k in cells if k != m], n_resolved=int(resolved.sum()), n_domain=int(domain.sum()),
            last_round=int(c.last_round), estimator=str(c.estimator),
        )
    return out


# ------------------------------------------------------------------------------------------------ reading curves
def _floats(values: Sequence[float | None]) -> np.ndarray:
    return np.array([np.nan if v is None else v for v in values], dtype=float)


def value_at(x: Sequence[float | None], y: Sequence[float | None], x0: float) -> float | None:
    """A curve read at compute ``x0`` by linear interpolation in ``x``; ``None`` outside the compute it has run or
    with fewer than two points."""
    xs, ys = _floats(x), _floats(y)
    ok = np.isfinite(xs) & np.isfinite(ys)
    if ok.sum() < 2 or x0 < xs[ok].min() or x0 > xs[ok].max():
        return None
    return float(np.interp(x0, xs[ok], ys[ok]))


def curve_on_grid(
    x: Sequence[float | None],
    y: Sequence[float | None],
    grid: np.ndarray,
    *,
    log: bool = False,
) -> np.ndarray:
    """A curve on a compute grid, interpolated in ``ln x`` (and in ``ln y`` when ``log``); ``nan`` outside the
    compute it has run."""
    pts = [(a, b) for a, b in zip(x, y) if a is not None and b is not None and a > 0]
    pts = [(a, b) for a, b in pts if not log or b > 0]
    if len(pts) < 2:
        return np.full(len(grid), np.nan)
    lx = np.log(np.array([a for a, _ in pts]))
    v = np.array([b for _, b in pts])
    v = np.log(v) if log else v
    out = np.interp(np.log(grid), lx, v, left=np.nan, right=np.nan)
    return np.exp(out) if log else out


def band_over_targets(curves: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Lower quartile, median and upper quartile over targets of curves on one grid, and where they are defined.

    ``curves`` is ``(targets, grid)``. The last array is true where every target has run that far; the first
    three ignore missing values and are ``nan`` where no target has a value.
    """
    ok = np.isfinite(curves).all(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # columns without any value
        q1, med, q3 = (np.nanpercentile(curves, q, axis=0) for q in (25, 50, 75))
    return q1, med, q3, ok


def quartiles(values: Sequence[float]) -> dict[str, Any]:
    """Median and quartiles of a list of values, with the values."""
    return {"median": float(np.median(values)), "q1": float(np.percentile(values, 25)),
            "q3": float(np.percentile(values, 75)), "n": len(values), "values": [float(a) for a in values]}


def pareto_front(points: Mapping[str, tuple[float, float]]) -> list[str]:
    """The methods no other method beats on both scores.

    ``points`` maps a method to ``(coverage, error)``; more coverage and less error are better. A method is left
    out when another one has at least its coverage and at most its error and differs from it. The front comes in
    the order of ``points``.
    """
    front = sorted((p for m, p in points.items()
                    if not any(q[0] >= p[0] and q[1] <= p[1] and q != p for k, q in points.items() if k != m)),
                   key=lambda p: p[0])
    return [m for m in points if points[m] in front]


@dataclass(frozen=True)
class TradeOff:
    """Coverage against error of the methods at one compute.

    Attributes
    ----------
    x0 :
        The compute, in equivalent rounds of independent generation.
    points :
        Per method, ``(n_targets, 2)``: coverage and error of each of its targets that has run that far.
    medians, lower, upper :
        Per method, the median and the quartiles of the two scores over its targets.
    front :
        The methods on the front of the medians (:func:`pareto_front`).
    """

    x0: float
    points: dict[str, np.ndarray]
    medians: dict[str, tuple[float, float]]
    lower: dict[str, tuple[float, float]]
    upper: dict[str, tuple[float, float]]
    front: list[str]

    def as_dict(self) -> dict[str, Any]:
        return {
            "x0": self.x0, "front": self.front,
            "medians": {m: {"coverage": self.medians[m][0], "error": self.medians[m][1],
                            "coverage_quartiles": [self.lower[m][0], self.upper[m][0]],
                            "error_quartiles": [self.lower[m][1], self.upper[m][1]],
                            "n": int(len(self.points[m])), "points": self.points[m].tolist()}
                        for m in self.medians},
        }


def trade_off(
    scores: Mapping[str, TargetScores],
    methods: Sequence[str],
    x0: float,
    *,
    log_error: bool = False,
) -> TradeOff:
    """Every cell at compute ``x0``, the medians of each method over targets, and the front of the medians.

    A target counts for a method when its two curves reach ``x0`` and its error there is positive. With
    ``log_error`` the median error is the median of ``log10`` of the errors (which differs from the logarithm of
    the median for an even number of targets) and ``points`` and ``medians`` hold ``log10`` errors.
    """
    points: dict[str, np.ndarray] = {}
    for m in methods:
        rows = []
        for s in scores.values():
            c = s.cells.get(m)
            if c is None:
                continue
            cv, er = value_at(c.x, c.coverage, x0), value_at(c.x, c.error, x0)
            if cv is not None and er is not None and er > 0:
                rows.append((cv, np.log10(er) if log_error else er))
        if rows:
            points[m] = np.array(rows)
    medians = {m: (float(np.median(p[:, 0])), float(np.median(p[:, 1]))) for m, p in points.items()}
    lower = {m: tuple(float(v) for v in np.percentile(p, 25, axis=0)) for m, p in points.items()}
    upper = {m: tuple(float(v) for v in np.percentile(p, 75, axis=0)) for m, p in points.items()}
    return TradeOff(x0=float(x0), points=points, medians=medians, lower=lower, upper=upper,
                    front=pareto_front(medians))


# ------------------------------------------------------------------------------------------------ basins
@dataclass(frozen=True)
class BasinConvergence:
    """The chances of the basins of a basin map over the rounds of one cell.

    Basins are numbered from 1; basin 1 is the reference of the differences.

    Attributes
    ----------
    rounds :
        The rounds at which the cell is replayed.
    coverage :
        Share of the in-basin bins of the map visited up to each round (all samples, no burn-in).
    basins_found :
        Number of basins visited up to each round.
    first_basin_round :
        Round of the first sample in each basin (``None`` where there is none).
    difference, lower, upper :
        Per basin ``k >= 2``: ``-ln(p_k / p_1)`` at each round and the two ends of its bootstrap band (``None``
        where a chance is zero, too few samples are kept, or fewer than half the replicates give a value).
    chance, chance_variance :
        Chance of every basin at the last round and its bootstrap variance.
    n_basin_samples, n_samples :
        Kept samples in each basin and in all at the last round.
    n_effective :
        ``p (1 - p) / Var(p)`` per basin: the number of independent samples that would give the same error
        (``None`` where the basin is too thinly sampled to say).
    ess_fraction :
        Kish effective sample size of the kept samples at the last round, as a fraction of their number.
    """

    rounds: list[int]
    coverage: list[float]
    basins_found: list[int]
    first_basin_round: list[int | None]
    difference: dict[int, list[float | None]]
    lower: dict[int, list[float | None]]
    upper: dict[int, list[float | None]]
    chance: list[float]
    chance_variance: list[float]
    n_basin_samples: list[int]
    n_samples: int
    n_effective: list[float | None]
    ess_fraction: float

    def as_dict(self) -> dict[str, Any]:
        """Plain form, with the key names of the stored convergence files."""
        return {
            "round_now": self.rounds[-1], "rounds": self.rounds, "coverage": self.coverage,
            "basins_found": self.basins_found, "first_basin_round": self.first_basin_round,
            "dF": {str(k): v for k, v in self.difference.items()},
            "dF_lo": {str(k): v for k, v in self.lower.items()},
            "dF_hi": {str(k): v for k, v in self.upper.items()},
            "p_now": self.chance, "p_var": self.chance_variance, "n_basin_samples": self.n_basin_samples,
            "n_samples": self.n_samples, "n_eff": self.n_effective, "ess_over_n": self.ess_fraction,
        }


def map_bins(xy: np.ndarray, x_edges: np.ndarray, y_edges: np.ndarray) -> np.ndarray:
    """Flat bin ``i * n_y + j`` of every sample on a basin map, ``-1`` off the map or where a coordinate is not
    finite. A sample lies in bin ``i`` of x when ``x_edges[i] < x <= x_edges[i + 1]``, the convention of
    :func:`~tps_cofolding.analysis.populations.labels_of_samples`."""
    xy = np.asarray(xy)
    n0, n1 = len(x_edges) - 1, len(y_edges) - 1
    i = np.searchsorted(x_edges, xy[:, 0]) - 1
    j = np.searchsorted(y_edges, xy[:, 1]) - 1
    ok = (i >= 0) & (i < n0) & (j >= 0) & (j < n1) & np.isfinite(xy[:, 0]) & np.isfinite(xy[:, 1])
    flat = np.full(len(xy), -1)
    flat[ok] = i[ok] * n1 + j[ok]
    return flat


def basin_convergence(
    labels: np.ndarray,
    flat: np.ndarray,
    round: np.ndarray,
    replica: np.ndarray,
    usable: np.ndarray,
    log_weights_of: Callable[[np.ndarray], np.ndarray],
    burnin_fraction: float,
    bin_labels: np.ndarray,
    n_basins: int,
    settings: ConvergenceSettings = ConvergenceSettings(),
) -> BasinConvergence:
    """Replay one cell to what it would have reported at earlier rounds, on a basin map.

    Parameters
    ----------
    labels, flat :
        Basin (0: none) and bin of the map (``-1``: off the map) of every stored sample
        (:func:`~tps_cofolding.analysis.populations.labels_of_samples`).
    round, replica :
        Round and replica of every sample.
    usable :
        True for the samples that carry a weight.
    log_weights_of :
        ``log_weights_of(mask)`` returns ``ln w`` of the selected samples, solved for that selection.
    burnin_fraction :
        Fraction of every replica's samples dropped at each round.
    bin_labels :
        Basin of every bin of the map, flattened as ``flat`` indexes it.
    n_basins :
        Number of basins.
    """
    def weights(mask: np.ndarray) -> np.ndarray:
        lw = np.asarray(log_weights_of(mask), dtype=float)
        return np.exp(lw - lw.max())

    s = settings
    r_now = int(round.max())
    rounds = np.unique(np.linspace(max(1, r_now // s.n_points), r_now, s.n_points).astype(int))
    # exploration: the first round each in-basin bin and each basin was reached (all samples, no burn-in)
    in_basin = np.flatnonzero(np.asarray(bin_labels).reshape(-1) > 0)
    first_bin = np.full(np.asarray(bin_labels).size, NEVER)
    ok = flat >= 0
    np.minimum.at(first_bin, flat[ok], round[ok])
    first_basin = [int(round[labels == k].min()) if (labels == k).any() else None for k in range(1, n_basins + 1)]
    coverage = [float((first_bin[in_basin] <= r).mean()) for r in rounds]
    found = [int(sum(1 for f in first_basin if f is not None and f <= r)) for r in rounds]
    diff: dict[int, list[float | None]] = {k: [] for k in range(2, n_basins + 1)}
    lo: dict[int, list[float | None]] = {k: [] for k in range(2, n_basins + 1)}
    hi: dict[int, list[float | None]] = {k: [] for k in range(2, n_basins + 1)}
    for r in rounds:
        m = burnin_mask(round, replica, burnin_fraction, last_round=int(r)) & usable
        if m.sum() < s.min_samples:
            for k in diff:
                diff[k].append(None), lo[k].append(None), hi[k].append(None)
            continue
        w = weights(m)
        p = weighted_populations(w, labels[m], n_basins)
        bs = block_bootstrap_chances(w, labels[m], round[m], n_basins, int(r), n_blocks=s.n_blocks, n_boot=s.n_boot)
        for k in diff:
            if p[0] > 0 and p[k - 1] > 0:
                diff[k].append(float(-math.log(p[k - 1] / p[0])))
                with np.errstate(divide="ignore", invalid="ignore"):
                    b = -np.log(bs[:, k - 1] / bs[:, 0])
                b = b[np.isfinite(b)]
                q = np.quantile(b, list(s.band)) if b.size > s.n_boot // 2 else [np.nan, np.nan]
                lo[k].append(_or_none(q[0])), hi[k].append(_or_none(q[1]))
            else:
                diff[k].append(None), lo[k].append(None), hi[k].append(None)
    # effective independent samples behind each chance at the last round
    m = burnin_mask(round, replica, burnin_fraction, last_round=r_now) & usable
    w = weights(m)
    p_now = weighted_populations(w, labels[m], n_basins) / w.sum()
    var = np.nanvar(block_bootstrap_chances(w, labels[m], round[m], n_basins, s.final_seed, n_blocks=s.n_blocks,
                                            n_boot=s.n_boot), axis=0)
    n_basin = [int((labels[m] == k).sum()) for k in range(1, n_basins + 1)]
    # a basin needs samples and a weight: with a handful of samples, or a chance near 0 or 1, the bootstrap
    # variance is close to zero and says nothing
    n_eff = [float(p * (1 - p) / v) if v > 0 and min(p, 1 - p) > s.min_chance and nk >= s.min_basin_samples else None
             for p, v, nk in zip(p_now, var, n_basin)]
    return BasinConvergence(
        rounds=rounds.tolist(), coverage=coverage, basins_found=found, first_basin_round=first_basin,
        difference=diff, lower=lo, upper=hi, chance=p_now.tolist(), chance_variance=[float(v) for v in var],
        n_basin_samples=n_basin, n_samples=int(m.sum()), n_effective=n_eff,
        ess_fraction=float(w.sum() ** 2 / (w @ w) / w.size),
    )


def convergence_time(
    compute: Sequence[float],
    series: Sequence[float | None],
    reference: float,
    tolerance: float = 0.5,
) -> float | None:
    """The compute after which an estimate stays within ``tolerance`` of ``reference`` (``None`` if it does not
    end there)."""
    good = [v is not None and abs(v - reference) <= tolerance for v in series]
    if not good or not good[-1]:
        return None
    i = len(good) - 1
    while i > 0 and good[i - 1]:
        i -= 1
    return float(compute[i])
