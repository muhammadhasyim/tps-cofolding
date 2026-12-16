"""Exploration metrics: support coverage C(t) and bin visit histories across rounds.

Paper: Eq. (22) [eq:main-coverage].

The cells of a target are scored on one grid of ``n_bins`` by ``n_bins`` cells laid over a fixed extent of the
plane of two collective variables (:func:`grid_index`). For a cell ``m`` with weighted samples, bin ``b`` holds

    ``c_m(b) = sum_{i in b} w_i``   and   ``n_m(b) = (sum_{i in b} w_i)^2 / sum_{i in b} w_i^2``,

its weighted count and its effective number of samples (:func:`bin_statistics`). The pooled density of the target
weights the normalised count of every cell by its effective samples in the bin,

    ``p(b) = sum_m n_m(b) c_m(b) / C_m  /  sum_m n_m(b)``,   ``C_m = sum_b c_m(b)``,

so that a region is anchored by the cells that sampled it (:func:`pool_by_bin`, :func:`pooled_landscape`). The
*support* ``S`` holds the bins whose pooled landscape ``F = -ln(p / p_max)`` lies within a threshold of its minimum
(:func:`support`).

The *coverage* of a cell after ``t`` rounds is the share of the support it has visited,

    ``C(t) = |{b in S : n_b(t) >= 1}| / |S|``,

with ``n_b(t)`` the number of its samples in bin ``b`` up to round ``t``. A visit needs no weight, so every stored
sample counts, burn-in included (:func:`first_visits`, :func:`coverage_curve`). The curve is evaluated at rounds
spaced geometrically (:func:`scoring_rounds`).

:func:`cell_history` collects, for one cell, everything the two scores need: the round of the first visit to every
bin and, at each scoring round, the smoothed density and the effective samples per bin of the samples kept after
the burn-in of that round, with the weights solved again for that selection. A :class:`CellHistory` is what
:func:`tps_cofolding.analysis.accuracy.score_target` reads.

Two further counts describe the growth of the visited region: the *filled height* ``L = nu^{-1}(C)``, the level up
to which the visited bins would fill the support (:func:`filled_height`), and the number of distinct cells visited
in a space of any number of collective variables (:func:`distinct_cells`).
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

from tps_cofolding.analysis.settings import ComparisonSettings
from tps_cofolding.analysis.weights import burnin_mask

__all__ = [
    "NEVER",
    "CellHistory",
    "bin_statistics",
    "cell_history",
    "cloud_radius",
    "coverage_curve",
    "distinct_cells",
    "filled_height",
    "first_visits",
    "grid_index",
    "pool_by_bin",
    "pooled_landscape",
    "scoring_rounds",
    "smooth_density",
    "support",
]

#: the round of first visit of a bin that was never visited
NEVER = int(np.iinfo(np.int64).max)


# ------------------------------------------------------------------------------------------------ the grid
def grid_index(
    x: np.ndarray,
    y: np.ndarray,
    x_range: Sequence[float],
    y_range: Sequence[float],
    n_bins: int = 120,
) -> np.ndarray:
    """Flat index ``ix * n_bins + iy`` of the grid cell of every sample, ``-1`` off the grid.

    Each axis is cut into ``n_bins`` equal cells between the two ends of its range; a sample on a cell's lower edge
    belongs to that cell, and one on the upper end of the range is off the grid, as is a value that is not finite.
    """
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    finite = np.isfinite(x) & np.isfinite(y)
    fx = np.floor((np.where(finite, x, 0.0) - x_range[0]) / (x_range[1] - x_range[0]) * n_bins).astype(int)
    fy = np.floor((np.where(finite, y, 0.0) - y_range[0]) / (y_range[1] - y_range[0]) * n_bins).astype(int)
    inside = (fx >= 0) & (fx < n_bins) & (fy >= 0) & (fy < n_bins) & finite
    return np.where(inside, fx * n_bins + fy, -1)


def smooth_density(h: np.ndarray, sigma: float = 1.5, *, normalise: bool = True) -> np.ndarray:
    """A histogram on the square grid smoothed by a Gaussian of ``sigma`` bins (nothing beyond the grid's edge),
    scaled to a sum of one unless ``normalise`` is false or it is empty."""
    s = gaussian_filter(h, sigma, mode="constant")
    return s / s.sum() if normalise and s.sum() > 0 else s


def bin_statistics(
    flat: np.ndarray,
    log_weights: np.ndarray,
    n_bins: int = 120,
    sigma: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Of a set of weighted samples: the smoothed density on the grid, the effective samples inside each bin, and
    the effective sample size of the whole set.

    ``flat`` holds the grid cell of every sample (:func:`grid_index`) and ``log_weights`` its ``ln w``. The density
    and the per-bin numbers come flattened, ``n_bins * n_bins`` long.
    """
    w = np.exp(log_weights - log_weights.max())
    on = flat >= 0
    c1 = np.bincount(flat[on], weights=w[on], minlength=n_bins * n_bins)
    c2 = np.bincount(flat[on], weights=w[on] ** 2, minlength=n_bins * n_bins)
    with np.errstate(divide="ignore", invalid="ignore"):
        bin_ess = np.where(c2 > 0, c1 ** 2 / c2, 0.0)
    density = smooth_density(c1.reshape(n_bins, n_bins), sigma).ravel()
    return density, bin_ess, float(w.sum() ** 2 / (w ** 2).sum())


def pool_by_bin(densities: Mapping[str, np.ndarray], weights: Mapping[str, np.ndarray]) -> np.ndarray:
    """The average of the cells' densities bin by bin, each weighted by ``weights`` of that cell in the bin (zero
    where no cell has weight). The cells are summed in the order of ``densities``."""
    num = sum(weights[k] * densities[k] for k in densities)
    den = sum(weights[k] for k in densities)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / den, 0.0)


def pooled_landscape(cells: Mapping[str, CellHistory]) -> tuple[np.ndarray, np.ndarray]:
    """The pooled density of a target and its landscape ``F = -ln(p / p_max)`` (infinite in empty bins).

    The density pools the cells' normalised histograms at their last rounds without smoothing (smoothing would
    spread it into bins nobody visited), each weighted bin by bin by the cell's effective samples there.
    """
    pooled = pool_by_bin({m: c.histogram for m, c in cells.items()}, {m: c.bin_ess for m, c in cells.items()})
    with np.errstate(divide="ignore"):
        return pooled, -np.log(pooled / pooled.max())


def support(pooled: np.ndarray, landscape: np.ndarray, threshold: float = 25.0) -> np.ndarray:
    """True for the bins of the support: visited, and within ``threshold`` of the minimum of the pooled landscape."""
    return (pooled > 0) & (landscape <= threshold)


# ------------------------------------------------------------------------------------------------ visits
def first_visits(flat: np.ndarray, round: np.ndarray, n_cells: int, *, last_round: int | None = None) -> np.ndarray:
    """The round at which each of ``n_cells`` grid cells was first visited (:data:`NEVER` where it never was).

    Every sample on the grid counts, whatever its weight; samples of rounds after ``last_round`` are left out.
    """
    first = np.full(n_cells, NEVER)
    ok = flat >= 0
    if last_round is not None:
        ok = ok & (round <= last_round)
    np.minimum.at(first, flat[ok], round[ok])
    return first


def scoring_rounds(last_round: int, n_points: int = 14, first_round: int = 3) -> np.ndarray:
    """Up to ``n_points`` rounds spaced geometrically from ``first_round`` to ``last_round`` (whole rounds, each
    once)."""
    return np.unique(np.geomspace(first_round, last_round, n_points).astype(int))


def coverage_curve(first: np.ndarray, support: np.ndarray, rounds: Sequence[int]) -> list[float]:
    """Support coverage ``C(t) = |{b in S : n_b(t) >= 1}| / |S|`` at each scoring round.

    Paper: Eq. (22) [eq:main-coverage].
    """
    return [float((first[support] <= r).mean()) for r in rounds]


def filled_height(landscape: np.ndarray, first: np.ndarray, rounds: Sequence[float]) -> list[float]:
    """The filled height ``L = nu^{-1}(C)`` at each of ``rounds``.

    ``landscape`` and ``first`` hold the pooled landscape and the rounds of first visit on the bins of the support.
    With ``n`` such bins sorted by height and ``C`` the coverage at a round, ``L`` is the height of bin number
    ``round(C n)`` from the bottom: the level up to which the visited bins would fill the support.
    """
    heights = np.sort(landscape)
    n = heights.size
    coverage = [((first > 0) & (first <= r)).sum() / n for r in rounds]
    return [float(heights[max(0, min(n - 1, int(round(c * n)) - 1))]) for c in coverage]


def cloud_radius(landscape: np.ndarray, in_support: np.ndarray, occupied: np.ndarray) -> float:
    """Distance in bins from the minimum of the pooled landscape to the farthest occupied bin of the support
    (``nan`` when none is occupied). The three arrays are square grids."""
    i0, j0 = np.unravel_index(np.argmin(np.where(in_support, landscape, np.inf)), landscape.shape)
    ii, jj = np.indices(landscape.shape)
    radius = np.hypot(ii - i0, jj - j0)
    both = occupied & in_support
    return float(radius[both].max()) if both.any() else float("nan")


def distinct_cells(round: np.ndarray, columns: Sequence[np.ndarray], rounds: np.ndarray) -> np.ndarray:
    """Number of distinct cells visited up to each of ``rounds``.

    ``columns`` holds one integer cell index per sample for every axis of the counting space, in any number of
    dimensions; ``rounds`` must be sorted.
    """
    key = np.zeros(len(round), dtype=np.int64)
    for c in columns:
        key = key * 100003 + (c - c.min())
    order = np.lexsort((round, key))
    k, s = key[order], round[order]
    first = s[np.r_[True, k[1:] != k[:-1]]]
    return np.searchsorted(np.sort(first), rounds, side="right")


# ------------------------------------------------------------------------------------------------ one cell
@dataclass(frozen=True)
class CellHistory:
    """What the scores of a cell are computed from, on the flattened scoring grid.

    Attributes
    ----------
    density :
        Smoothed, normalised density of the samples kept at the last round.
    bin_ess :
        Their effective number inside each bin.
    histogram :
        Their weighted histogram without smoothing, normalised to a sum of one.
    rounds :
        The rounds at which the cell is scored.
    first :
        Round of the first visit to every bin (:data:`NEVER` where there was none).
    densities, bin_ess_rounds :
        ``(len(rounds), n_cells)``: the smoothed density and the effective samples per bin of the samples kept at
        each scoring round, after the burn-in of that round. A round with too few kept samples has ``nan``
        densities and zero effective samples.
    last_round :
        The last round scored.
    estimator :
        The estimator of the weights.
    compute :
        Compute spent up to each scoring round, in the unit of the caller (``None`` when not known).
    """

    density: np.ndarray
    bin_ess: np.ndarray
    histogram: np.ndarray
    rounds: np.ndarray
    first: np.ndarray
    densities: np.ndarray
    bin_ess_rounds: np.ndarray
    last_round: int
    estimator: str
    compute: np.ndarray | None = None

    def to_arrays(self) -> dict[str, np.ndarray]:
        """The history as arrays, for one file per target."""
        out = {
            "density": self.density, "bin_ess": self.bin_ess, "histogram": self.histogram,
            "rounds": np.asarray(self.rounds), "first": self.first, "densities": self.densities,
            "bin_ess_rounds": self.bin_ess_rounds, "last_round": np.asarray(self.last_round),
            "estimator": np.asarray(self.estimator),
        }
        if self.compute is not None:
            out["compute"] = np.asarray(self.compute, dtype=np.float64)
        return out

    @classmethod
    def from_arrays(cls, arrays: Mapping[str, Any]) -> CellHistory:
        """The inverse of :meth:`to_arrays`."""
        return cls(
            density=np.asarray(arrays["density"]), bin_ess=np.asarray(arrays["bin_ess"]),
            histogram=np.asarray(arrays["histogram"]), rounds=np.asarray(arrays["rounds"]),
            first=np.asarray(arrays["first"]), densities=np.asarray(arrays["densities"]),
            bin_ess_rounds=np.asarray(arrays["bin_ess_rounds"]), last_round=int(arrays["last_round"]),
            estimator=str(arrays["estimator"]),
            compute=np.asarray(arrays["compute"]) if "compute" in arrays else None,
        )


def cell_history(
    flat: np.ndarray,
    round: np.ndarray,
    replica: np.ndarray,
    valid: np.ndarray,
    log_weights_of: Callable[[np.ndarray], np.ndarray],
    burnin_fraction: float,
    *,
    last_round: int | None = None,
    estimator: str = "snis",
    compute_of: Callable[[np.ndarray], np.ndarray] | None = None,
    settings: ComparisonSettings = ComparisonSettings(),
) -> CellHistory | None:
    """The history of one cell from its stored samples (all of them, burn-in included).

    Parameters
    ----------
    flat :
        Grid cell of every sample (:func:`grid_index`).
    round, replica :
        Round and replica of every sample.
    valid :
        True for the samples that carry a weight.
    log_weights_of :
        ``log_weights_of(mask)`` returns ``ln w`` of the samples selected by a boolean mask, in their stored
        order, with the weights solved for that selection.
    burnin_fraction :
        Fraction of every replica's samples dropped at each round scored
        (:func:`~tps_cofolding.analysis.weights.burnin_mask`).
    last_round :
        The last round scored (default: the last round present). A larger value is cut to the last round present.
    estimator :
        Name of the estimator behind ``log_weights_of``, recorded with the history.
    compute_of :
        ``compute_of(rounds)`` returns the compute spent up to each scoring round (optional).

    Returns
    -------
    CellHistory or None
        ``None`` when fewer than ``settings.min_samples`` samples are kept at the last round.
    """
    n = settings.n_bins
    r_end = int(round.max()) if last_round is None else min(int(round.max()), int(last_round))
    keep = burnin_mask(round, replica, burnin_fraction, last_round=r_end) & valid
    if keep.sum() < settings.min_samples:
        return None
    lw = np.asarray(log_weights_of(keep), dtype=float)
    density, bin_ess, _ = bin_statistics(flat[keep], lw, n, settings.sigma)
    w = np.exp(lw - lw.max())
    f = flat[keep]
    h = np.bincount(f[f >= 0], weights=w[f >= 0], minlength=n * n)
    rounds = scoring_rounds(r_end, settings.n_points, settings.first_round)
    first = first_visits(flat, round, n * n, last_round=r_end)
    densities = np.full((len(rounds), n * n), np.nan)
    ess_rounds = np.zeros((len(rounds), n * n))
    for i, r in enumerate(rounds):
        # the weights of the samples up to round r, after its own burn-in, solved again for that selection
        kr = burnin_mask(round, replica, burnin_fraction, last_round=int(r)) & valid
        if kr.sum() >= settings.min_samples:
            densities[i], ess_rounds[i], _ = bin_statistics(
                flat[kr], np.asarray(log_weights_of(kr), dtype=float), n, settings.sigma)
    return CellHistory(
        density=density, bin_ess=bin_ess, histogram=h / h.sum(), rounds=rounds, first=first, densities=densities,
        bin_ess_rounds=ess_rounds, last_round=r_end, estimator=estimator,
        compute=None if compute_of is None else np.asarray(compute_of(rounds), dtype=np.float64),
    )
