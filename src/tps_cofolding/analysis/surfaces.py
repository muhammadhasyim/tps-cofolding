"""Empirical 2D collective-variable model landscape F_theta(s) and block-bootstrap errors.

Paper: Eq. (3) [eq:main-cv-marginal].

With weights ``w_n`` towards the unbiased model (:mod:`tps_cofolding.analysis.weights`) the probability of a bin
``b`` of the plane is ``p_b = sum_{n in b} w_n / sum_n w_n`` and the landscape is

    ``F_b = -ln(p_b / p_max)``,

zero in the most probable bin and dimensionless. Nothing is smoothed: a bin's value comes from its own samples,
and a bin without samples has no value (``nan``).

The error of ``F`` is estimated by a bootstrap over blocks of samples (:func:`bootstrap_error`). Samples of a
biased run are correlated along the run, so the rounds are cut into ten consecutive blocks and whole blocks are
resampled; independent draws can instead be resampled one by one.

Axis ranges follow from the samples: where the weighted mass of a set of runs lies (:func:`mass_range`), or
where their samplers went (:func:`extent_range`).
"""
from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = [
    "Surface",
    "SurfaceError",
    "bin_edges",
    "bootstrap_error",
    "extent_range",
    "mass_range",
    "round_blocks",
    "surface",
    "weighted_quantile",
]

#: Blocks of rounds and bootstrap resamples of :func:`bootstrap_error`.
N_BLOCKS = 10
N_BOOT = 200


@dataclass(frozen=True)
class Surface:
    """A landscape on a grid of bins.

    Attributes
    ----------
    landscape :
        ``F[i, j] = -ln(p_ij / p_max)`` for bin ``i`` of x and ``j`` of y; ``nan`` in a bin without samples or
        above the cap.
    marginal_x :
        ``-ln(p_i / p_max)`` of the x marginal ``p_i = sum_j p_ij``; ``nan`` in an empty column.
    inside :
        Fraction of the total weight that falls on the grid.
    x_edges, y_edges :
        Bin edges.
    """

    landscape: np.ndarray
    marginal_x: np.ndarray
    inside: float
    x_edges: np.ndarray
    y_edges: np.ndarray


def surface(
    cv: np.ndarray,
    weights: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    cap: float = np.inf,
) -> Surface:
    """Empirical model landscape ``F_theta(s) = -ln(p_theta(s) / p_max)`` on 2D histogram bins.

    Paper: Eq. (3) [eq:main-cv-marginal].

    ``cv`` is ``(n, 2)`` (x and y of every sample) and ``weights`` their weights on any common scale. Bins
    without samples and bins with ``F > cap`` are ``nan``. The x marginal is not capped.
    """
    cv = np.asarray(cv, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    h, _, _ = np.histogram2d(cv[:, 0], cv[:, 1], bins=[x_edges, y_edges], weights=w)
    inside = float(h.sum() / w.sum())
    with np.errstate(divide="ignore"):
        f = -np.log(h / h.max())
    f[~np.isfinite(f) | (f > cap)] = np.nan
    hx = h.sum(1)
    with np.errstate(divide="ignore"):
        fx = -np.log(hx / hx.max())
    fx[~np.isfinite(fx)] = np.nan
    return Surface(landscape=f, marginal_x=fx, inside=inside, x_edges=np.asarray(x_edges),
                   y_edges=np.asarray(y_edges))


# ------------------------------------------------------------------------------------------- axis ranges
def weighted_quantile(x: np.ndarray, weights: np.ndarray, q: float) -> float:
    """The value below which a fraction ``q`` of the weight lies.

    The samples are sorted by ``x`` and the first one whose cumulative weight reaches ``q`` of the total is
    returned (no interpolation between samples).
    """
    x = np.asarray(x)
    order = np.argsort(x)
    cumulative = np.cumsum(np.asarray(weights)[order])
    idx = min(int(np.searchsorted(cumulative, q * cumulative[-1])), len(order) - 1)
    return float(x[order][idx])


def mass_range(
    cvs: Sequence[np.ndarray],
    weights: Sequence[np.ndarray],
    *,
    q: float = 0.002,
    pad: float = 0.08,
) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper end of both axes: where the weighted mass of a set of runs lies.

    Each run gives ``(n, 2)`` samples and their weights. Per axis the range runs from the smallest weighted
    ``q`` quantile to the largest weighted ``1 - q`` quantile over the runs, widened by ``pad`` of its width on
    either side. Returns ``(low, high)``, each of length two.
    """
    lo = np.array([min(weighted_quantile(c[:, k], w, q) for c, w in zip(cvs, weights)) for k in range(2)])
    hi = np.array([max(weighted_quantile(c[:, k], w, 1.0 - q) for c, w in zip(cvs, weights)) for k in range(2)])
    margin = pad * (hi - lo)
    return lo - margin, hi + margin


def extent_range(
    cvs: Sequence[np.ndarray],
    *,
    q: float = 0.0005,
    pad: float = 0.03,
) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper end of both axes: where the samplers of a set of runs went.

    The samples of all runs are pooled without weights; per axis the range runs from the ``q`` to the ``1 - q``
    quantile (so that a few stray samples do not set it), widened by ``pad`` of its width on either side.
    """
    pooled = np.concatenate([np.asarray(c) for c in cvs])
    lo, hi = np.quantile(pooled, q, axis=0), np.quantile(pooled, 1 - q, axis=0)
    margin = pad * (hi - lo)
    return lo - margin, hi + margin


def bin_edges(low: float, high: float, n_bins: int = 88) -> np.ndarray:
    """``n_bins + 1`` evenly spaced bin edges from ``low`` to ``high``."""
    return np.linspace(low, high, int(n_bins) + 1)


# ------------------------------------------------------------------------------------------------ errors
@dataclass(frozen=True)
class SurfaceError:
    """Bootstrap error of a landscape.

    Attributes
    ----------
    sigma :
        Standard deviation over the resamples of ``F_ij - F_ref``, ``ref`` being the most probable bin of the
        full estimate; ``nan`` where the bin is empty in more than half of the resamples.
    sigma_x :
        The same for the x marginal, against its own most probable bin.
    n_eff :
        Effective number of samples in each bin, ``(sum w)^2 / sum w^2`` over the bin's samples (zero in an
        empty bin).
    """

    sigma: np.ndarray
    sigma_x: np.ndarray
    n_eff: np.ndarray


def round_blocks(round: np.ndarray, n_blocks: int = N_BLOCKS) -> np.ndarray:
    """Block of each sample: ``n_blocks`` consecutive stretches of rounds holding equal numbers of samples.

    The block edges are the quantiles of the samples' rounds, so every sample of a round lands in one block.
    """
    step = np.asarray(round)
    edges = np.quantile(step, np.linspace(0, 1, int(n_blocks) + 1))
    return np.clip(np.searchsorted(edges, step, side="right") - 1, 0, int(n_blocks) - 1)


def _minus_log(h: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        f = -np.log(h)
    f[~np.isfinite(f)] = np.nan
    return f


def _spread(resampled: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():  # a bin that is empty in every resample has no spread: nan, without the warning
        warnings.simplefilter("ignore", category=RuntimeWarning)
        sigma = np.nanstd(resampled, axis=0)
    sigma[np.isfinite(resampled).mean(0) < 0.5] = np.nan
    return sigma


def bootstrap_error(
    cv: np.ndarray,
    weights: np.ndarray,
    blocks: np.ndarray | None,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    *,
    rng: np.random.Generator,
    n_boot: int = N_BOOT,
) -> SurfaceError:
    """Bootstrap error of the landscape of weighted samples on the given bins.

    ``blocks`` gives the block of every sample as an integer from zero (:func:`round_blocks` for a biased run:
    samples are correlated along the run, so whole stretches of rounds are resampled). Each of ``n_boot``
    resamples draws as many blocks as there are, with replacement, and sums their weighted histograms; ``F`` of
    the resample is taken against the reference bin, the most probable bin of the full estimate, so that the
    spread is that of a difference of ``F`` and the normalisation drops out. A resample in which the reference
    bin is empty contributes nothing. ``blocks=None`` resamples the samples one by one, for independent draws.
    """
    cv = np.asarray(cv, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    nx, ny = len(x_edges) - 1, len(y_edges) - 1
    w2, _, _ = np.histogram2d(cv[:, 0], cv[:, 1], bins=[x_edges, y_edges], weights=w * w)
    fs = np.full((int(n_boot), nx, ny), np.nan)
    fxs = np.full((int(n_boot), nx), np.nan)
    if blocks is None:
        full, _, _ = np.histogram2d(cv[:, 0], cv[:, 1], bins=[x_edges, y_edges], weights=w)
        ref = np.unravel_index(int(np.argmax(full)), full.shape)
        refx = int(np.argmax(full.sum(1)))
        n = w.shape[0]
        for k in range(int(n_boot)):
            count = np.bincount(rng.integers(0, n, size=n), minlength=n).astype(float)
            hs, _, _ = np.histogram2d(cv[:, 0], cv[:, 1], bins=[x_edges, y_edges], weights=w * count)
            f = _minus_log(hs)
            fs[k] = f - f[ref]
            fx = _minus_log(hs.sum(1))
            fxs[k] = fx - fx[refx]
    else:
        blk = np.asarray(blocks)
        n_blocks = int(blk.max()) + 1
        per_block = np.zeros((n_blocks, nx, ny))
        per_block_x = np.zeros((n_blocks, nx))
        for b in range(n_blocks):
            m = blk == b
            per_block[b], _, _ = np.histogram2d(cv[m, 0], cv[m, 1], bins=[x_edges, y_edges], weights=w[m])
            per_block_x[b], _ = np.histogram(cv[m, 0], bins=x_edges, weights=w[m])
        full = per_block.sum(0)
        ref = np.unravel_index(int(np.argmax(full)), full.shape)
        refx = int(np.argmax(per_block_x.sum(0)))
        picks = rng.integers(0, n_blocks, size=(int(n_boot), n_blocks))
        for k in range(int(n_boot)):
            count = np.bincount(picks[k], minlength=n_blocks).astype(float)
            f = _minus_log(np.tensordot(count, per_block, 1))
            fs[k] = f - f[ref]
            fx = _minus_log(np.tensordot(count, per_block_x, 1))
            fxs[k] = fx - fx[refx]
    with np.errstate(divide="ignore", invalid="ignore"):
        n_eff = np.where(w2 > 0, full * full / w2, 0.0)
    return SurfaceError(sigma=_spread(fs), sigma_x=_spread(fxs), n_eff=n_eff)
