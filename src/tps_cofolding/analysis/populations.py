"""Chances of states and of regions: the probability that one generated structure falls in a region of the plane.

For a region ``R`` of the plane of collective variables ``s``,

    ``p(R) = int_R exp(-F(s)) ds / int exp(-F(s)) ds``,

since ``exp(-F)`` is proportional to the density of the model. Three estimates are used.

**Counting independent draws** (:func:`count_chance`, :func:`basin_chances`). Independent draws carry equal
weights, so the mean of the indicator of ``R`` over the ``n`` draws estimates ``p(R)`` without bias,
``p = n_R / n``, with the binomial counting error

    ``sigma_p = sqrt(p (1 - p) / n) <= 1 / (2 sqrt n)``.

When no draw falls in the region, ``3 / n`` bounds ``p`` from above at 95 % (the rule of three). Two kinds of region
occur: the *basin* of a state (the bins that drain to it, :func:`~tps_cofolding.analysis.states.watershed`;
:func:`labels_of_samples` puts every draw in its bin) and an explicit *cut* on some coordinate (any boolean mask;
:func:`interval`).

**Summing the landscape** (:func:`basin_mass`). Where there are no independent draws the integral runs over the
bins of the region on a surface, ``p(R) = sum_{b in R} exp(-F_b) / sum_b exp(-F_b)``. This estimate inherits the
reweighting error of the biased cells.

**Reweighted samples of a biased cell** (:func:`weighted_chance`, :func:`block_bootstrap_chances`). The share of the
weight in the region, ``p = sum_{n in R} w_n / sum_n w_n``, with the Kish effective sample size of the samples in
the region; its error is taken from a bootstrap over blocks of consecutive rounds, which carries the correlation
of the samples along the run.
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

__all__ = [
    "Chance",
    "WeightedChance",
    "basin_chances",
    "basin_mass",
    "block_bootstrap_chances",
    "count_chance",
    "interval",
    "labels_of_samples",
    "weighted_chance",
    "weighted_populations",
]


@dataclass(frozen=True)
class Chance:
    """A chance estimated by counting independent draws.

    Attributes
    ----------
    n_in, n :
        Draws in the region and draws in all.
    p :
        ``n_in / n``.
    sigma :
        Binomial counting error ``sqrt(p (1 - p) / n)``.
    upper_95 :
        ``3 / n`` when no draw is in the region (one-sided 95 % bound), else ``None``.
    """

    n_in: int
    n: int
    p: float
    sigma: float
    upper_95: float | None

    @property
    def minus_ln_p(self) -> float:
        """``-ln p``; ``inf`` when no draw is in the region."""
        return -math.log(self.p) if self.p > 0 else math.inf

    @property
    def minus_ln_odds(self) -> float | None:
        """``-ln(p / (1 - p))``, the height of the region against everything else; ``None`` at ``p`` of 0 or 1."""
        return -math.log(self.p / (1 - self.p)) if 0 < self.p < 1 else None


def count_chance(n_in: int, n: int) -> Chance:
    """The chance of a region that holds ``n_in`` of ``n`` independent draws, with its counting error."""
    n_in, n = int(n_in), int(n)
    p = n_in / n
    return Chance(n_in=n_in, n=n, p=p, sigma=math.sqrt(p * (1 - p) / n), upper_95=(3.0 / n) if n_in == 0 else None)


def interval(values: np.ndarray, low: float = -np.inf, high: float = np.inf) -> np.ndarray:
    """Mask of the samples with ``low <= value < high``: an explicit cut on one coordinate."""
    v = np.asarray(values)
    return (v >= low) & (v < high)


def labels_of_samples(
    xy: np.ndarray,
    labels: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    *,
    outside: str = "nearest",
) -> np.ndarray:
    """Basin label of every sample: the label of the bin it falls in.

    ``labels[i, j]`` belongs to bin ``i`` of x and ``j`` of y; a sample lies in bin ``i`` when
    ``x_edges[i] < x <= x_edges[i + 1]``. With ``outside="nearest"`` a sample beyond the grid takes the label of
    the nearest edge bin; with ``outside="none"`` it gets zero, as does a sample with a coordinate that is not
    finite.
    """
    xy = np.asarray(xy)
    n0, n1 = labels.shape
    i = np.searchsorted(x_edges, xy[:, 0]) - 1
    j = np.searchsorted(y_edges, xy[:, 1]) - 1
    if outside == "nearest":
        return labels[np.clip(i, 0, n0 - 1), np.clip(j, 0, n1 - 1)]
    if outside != "none":
        raise ValueError(f"outside must be 'nearest' or 'none'; got {outside!r}")
    ok = (i >= 0) & (i < n0) & (j >= 0) & (j < n1) & np.isfinite(xy[:, 0]) & np.isfinite(xy[:, 1])
    out = np.zeros(len(xy), dtype=int)
    out[ok] = labels[i[ok], j[ok]]
    return out


def basin_chances(
    xy: np.ndarray,
    labels: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    ids: Iterable[int],
) -> dict[int, Chance]:
    """The chance of each basin ``id``: the share of the independent draws ``xy`` that fall in it."""
    lab = labels_of_samples(xy, labels, x_edges, y_edges)
    n = len(lab)
    return {int(k): count_chance(int((lab == k).sum()), n) for k in ids}


def basin_mass(
    F: np.ndarray,
    mask: np.ndarray,
    labels: np.ndarray,
    ids: Iterable[int],
    *,
    from_minimum: bool = False,
) -> dict[int, float]:
    """The share of ``exp(-F)`` over the bins of ``mask`` that lies in each basin ``id``.

    ``from_minimum`` measures ``F`` from its lowest value on the mask before the exponential. The share is the
    same up to rounding; both forms exist because stored documents were written with both (a layer's
    ``population_pooled`` without, the pooled surface's ``population_basin`` with).
    """
    if from_minimum:
        w = np.where(mask, np.exp(-(np.nan_to_num(F, nan=np.inf) - np.nanmin(np.where(mask, F, np.nan)))), 0.0)
        total = w.sum()
    else:
        w = np.where(mask, np.exp(-F), 0.0)
        total = max(w.sum(), 1e-300)
    return {int(k): float(w[labels == k].sum() / total) for k in ids}


@dataclass(frozen=True)
class WeightedChance:
    """A chance estimated from the reweighted samples of a biased cell.

    Attributes
    ----------
    p :
        Share of the weight in the region.
    n_in :
        Samples in the region.
    ess :
        Kish effective sample size ``(sum w)^2 / sum w^2`` of the samples in the region.
    """

    p: float
    n_in: int
    ess: float


def weighted_chance(inside: np.ndarray, weights: np.ndarray) -> WeightedChance:
    """The share of the weight carried by the samples marked ``inside``."""
    w = np.asarray(weights, dtype=float)
    m = np.asarray(inside, dtype=bool)
    ww = w[m]
    return WeightedChance(p=float(ww.sum() / w.sum()), n_in=int(m.sum()),
                          ess=float(ww.sum() ** 2 / (ww ** 2).sum()) if m.any() else 0.0)


def weighted_populations(weights: np.ndarray, labels: np.ndarray, n_basins: int) -> np.ndarray:
    """Summed weight of the samples in each of the basins ``1 .. n_basins`` (not normalised)."""
    return np.array([weights[labels == k].sum() for k in range(1, n_basins + 1)])


def block_bootstrap_chances(
    weights: np.ndarray,
    labels: np.ndarray,
    round: np.ndarray,
    n_basins: int,
    seed: int,
    *,
    n_blocks: int = 20,
    n_boot: int = 300,
) -> np.ndarray:
    """Bootstrap replicates of the chances of the basins ``1 .. n_basins`` of a biased cell: ``(n_boot, n_basins)``.

    The samples are cut into ``n_blocks`` stretches of consecutive rounds holding equal numbers of samples;
    every replicate draws ``n_blocks`` whole blocks with replacement and takes the share of the weight in each
    basin (``nan`` where the drawn blocks carry no weight). The spread over replicates is the error of the
    chances.
    """
    edges = np.quantile(round, np.linspace(0, 1, n_blocks + 1))
    blk = np.clip(np.searchsorted(edges, round, side="right") - 1, 0, n_blocks - 1)
    per = np.stack([np.bincount(blk, weights=weights * (labels == k), minlength=n_blocks) for k in range(1, n_basins + 1)], 1)
    tot = np.bincount(blk, weights=weights, minlength=n_blocks)
    pick = np.random.default_rng(seed).integers(0, n_blocks, size=(n_boot, n_blocks))
    num, den = per[pick].sum(1), tot[pick].sum(1)[:, None]
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
