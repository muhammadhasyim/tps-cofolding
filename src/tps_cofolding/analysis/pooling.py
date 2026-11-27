"""The pooled surface of several cells of one target, with its two layers, its uncertainty and its support.

Every cell of a target (one method each) estimates the same density ``p(x, y)`` of the model on the plane of two
collective variables. On one common grid, cell ``c`` gives

* its self-normalised weighted histogram smoothed by a Gaussian of ``sigma`` bins, ``p_c``, and
* the effective number of its samples under the kernel,

      ``n_c = (sum_i w_i k_i)^2 / sum_i w_i^2 k_i^2``,

  with the kernel ``k`` normalised to one at its centre (the sum of squares is the histogram of ``w^2`` smoothed
  with a kernel of width ``sigma / sqrt 2``), capped at the kernel-weighted number of samples ``sum_i k_i``.
  For equal weights on a smooth density the formula alone gives ``2 sum_i k_i``, so for independent draws the
  cap is what holds and ``n_c = sum_i k_i``; for a reweighted cell ``n_c`` is the smaller of the two.

The pooled landscape is the mean of the cells' log-densities weighted by these numbers,

    ``F = - sum_c n_c ln p_c / sum_c n_c``.

**Precedence of independent draws.** A biased cell can read ``F`` far too high in rare regions that independent
draws also reach. Wherever independent draws reach a bin (``n_iid >= iid_min``), a biased cell is pooled only if it
was tested there and passed: the independent draws hold at least ``iid_verify`` effective samples, the biased cell
at least ``method_ess``, and the two log-densities agree within ``iid_z`` standard errors (``1 / n`` being the
variance of a log-density) or within ``iid_delta``. Elsewhere the biased cells pool among themselves. The surface
therefore has two layers that are analysed separately, *supported by independent draws* and *biased only*; heights
in the second are not comparable with the first.

**Uncertainty.** The statistical error of ``F`` in a bin is the larger of ``1 / sqrt(sum_c n_c)`` and the standard
deviation over bootstrap surfaces (independent draws resampled one by one, biased cells in blocks of consecutive
rounds, which carries their autocorrelation). Half the range of the methods' own values is the method spread. A
bin is *supported* when it holds enough effective samples (or independent draws reach it), its combined
uncertainty stays below ``max_unc``, at least half of the bootstrap surfaces cover it and, with several cells, a
single biased method is not alone in seeing it. ``F`` is zero in the lowest supported bin.

The method label of independent generation is :data:`INDEPENDENT`.
"""
from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

from tps_cofolding.analysis.settings import PoolingSettings

__all__ = [
    "INDEPENDENT",
    "PlaneCell",
    "PooledSurface",
    "RawPooled",
    "bootstrap_surfaces",
    "core_extent",
    "full_extent",
    "plane_cell",
    "pooled_surface",
    "raw_pooled",
    "resample_cell",
]

#: Method label of the cell of independent draws from the model.
INDEPENDENT = "iid"


@dataclass(frozen=True)
class PlaneCell:
    """The samples of one cell on the plane, with weights back to the unbiased model.

    Attributes
    ----------
    method :
        Label of the method; :data:`INDEPENDENT` marks independent draws.
    xy :
        ``(n, 2)`` values of the two collective variables.
    w :
        Weights, normalised to ``sum w = 1``.
    round :
        Round of each sample (used to cut a biased cell into blocks for the bootstrap).
    ess :
        Kish effective sample size ``1 / sum w^2``.
    estimator :
        Whatever describes how the weights were obtained; copied into documents.
    cv_x, cv_y :
        Names of the two collective variables.
    """

    method: str
    xy: np.ndarray
    w: np.ndarray
    round: np.ndarray
    ess: float
    estimator: Any = None
    cv_x: str = "x"
    cv_y: str = "y"

    @property
    def n(self) -> int:
        """Number of samples."""
        return int(self.w.shape[0])

    @property
    def independent(self) -> bool:
        """Whether the samples are independent draws from the model."""
        return self.method == INDEPENDENT


def plane_cell(
    method: str,
    xy: np.ndarray,
    log_weights: np.ndarray,
    round: np.ndarray,
    *,
    estimator: Any = None,
    cv_x: str = "x",
    cv_y: str = "y",
) -> PlaneCell:
    """A :class:`PlaneCell` from log-weights; samples whose log-weight is not finite are dropped."""
    lw = np.asarray(log_weights)
    ok = np.isfinite(lw)
    w = np.exp(lw[ok] - lw[ok].max())
    xy = np.asarray(xy)[ok].astype(np.float64)
    return PlaneCell(method=method, xy=xy, w=w / w.sum(), round=np.asarray(round)[ok],
                     ess=float(1.0 / np.sum((w / w.sum()) ** 2)), estimator=estimator, cv_x=cv_x, cv_y=cv_y)


# ------------------------------------------------------------------------------------------------ extents
def full_extent(cells: Sequence[PlaneCell], settings: PoolingSettings = PoolingSettings()) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper end of both axes over everything the cells sampled.

    From the least ``extent_q`` to the greatest ``1 - extent_q`` (unweighted) quantile of any cell, widened by
    ``pad`` of the width on either side.
    """
    lo = np.min([np.quantile(c.xy, settings.extent_q, axis=0) for c in cells], axis=0)
    hi = np.max([np.quantile(c.xy, 1.0 - settings.extent_q, axis=0) for c in cells], axis=0)
    pad = settings.pad * (hi - lo)
    return lo - pad, hi + pad


def _weighted_quantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    o = np.argsort(x)
    return float(x[o][min(np.searchsorted(np.cumsum(w[o]), q * w.sum()), len(x) - 1)])


def core_extent(cells: Sequence[PlaneCell], settings: PoolingSettings = PoolingSettings()) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper end of both axes over the bulk of the weighted mass (the core view).

    From the least weighted ``core_q`` to the greatest weighted ``1 - core_q`` quantile of any cell, widened by
    ``core_pad``, so that narrow basins of the bulk get the full resolution of the grid. The view is at most
    ``core_zoom`` times finer than the full grid on each axis (it is grown symmetrically, within the full
    extent): a thinner view would cut a few thousand effective samples into bins too sparse to hold a connected
    surface.
    """
    q = settings.core_q
    lo = np.min([[_weighted_quantile(c.xy[:, k], c.w, q) for k in range(2)] for c in cells], axis=0)
    hi = np.max([[_weighted_quantile(c.xy[:, k], c.w, 1.0 - q) for k in range(2)] for c in cells], axis=0)
    pad = settings.core_pad * (hi - lo)
    lo, hi = lo - pad, hi + pad
    flo, fhi = full_extent(cells, settings)
    need = (fhi - flo) / settings.core_zoom
    grow = np.maximum(need - (hi - lo), 0.0) / 2
    lo, hi = np.maximum(lo - grow, flo), np.minimum(hi + grow, fhi)
    return lo, hi


# ---------------------------------------------------------------------------------------------- bootstrap
def resample_cell(cell: PlaneCell, rng: np.random.Generator, settings: PoolingSettings = PoolingSettings()) -> PlaneCell:
    """One bootstrap resample of a cell.

    Independent draws are drawn one by one with replacement. A biased cell is cut into ``n_blocks`` stretches of
    consecutive rounds holding equal numbers of samples (the block edges are quantiles of the rounds), and
    ``n_blocks`` whole blocks are drawn with replacement. The weights are normalised again.
    """
    n = len(cell.w)
    if cell.independent:
        idx = rng.integers(0, n, n)
    else:
        nb = settings.n_blocks
        edges = np.quantile(cell.round, np.linspace(0, 1, nb + 1))
        blk = np.clip(np.searchsorted(edges, cell.round, side="right") - 1, 0, nb - 1)
        members = [np.flatnonzero(blk == k) for k in range(nb)]
        idx = np.concatenate([members[k] for k in rng.integers(0, nb, nb)])
    w = cell.w[idx]
    return PlaneCell(method=cell.method, xy=cell.xy[idx], w=w / w.sum(), round=cell.round[idx], ess=cell.ess,
                     estimator=cell.estimator, cv_x=cell.cv_x, cv_y=cell.cv_y)


# ------------------------------------------------------------------------------------------------ surface
@dataclass
class RawPooled:
    """The pooled ``-ln p`` before the support rule and without a zero.

    Attributes
    ----------
    F :
        ``- sum_c n_c ln p_c / sum_c n_c`` per bin (``nan`` where no cell contributes).
    ess :
        ``sum_c n_c`` per bin, after the precedence rule.
    iid_ok :
        Bins that independent draws reach.
    n_meth :
        Number of cells holding at least ``method_ess`` effective samples in the bin.
    spread :
        Half the range of those cells' own ``-ln p`` (zero with fewer than two).
    xe, ye :
        Bin edges.
    lnp, ess_by_method :
        Per method, the log-density and the effective number of samples per bin (the latter set to zero where
        the precedence rule switched the cell off).
    excluded :
        Per biased method, the number of bins in which the precedence rule switched it off.
    """

    F: np.ndarray
    ess: np.ndarray
    iid_ok: np.ndarray
    n_meth: np.ndarray
    spread: np.ndarray
    xe: np.ndarray
    ye: np.ndarray
    lnp: dict[str, np.ndarray]
    ess_by_method: dict[str, np.ndarray]
    excluded: dict[str, float]


def raw_pooled(
    cells: Sequence[PlaneCell],
    extent: tuple[np.ndarray, np.ndarray],
    settings: PoolingSettings = PoolingSettings(),
) -> RawPooled:
    """Pooled ``-ln p`` of the cells on the grid spanned by ``extent = (low, high)``.

    Applies the kernel, the effective sample numbers and the precedence of independent draws described in the
    module docstring; no support rule and no zero.
    """
    lo, hi = extent
    nb, sigma = settings.n_bins, settings.sigma
    xe, ye = np.linspace(lo[0], hi[0], nb + 1), np.linspace(lo[1], hi[1], nb + 1)
    area = (xe[1] - xe[0]) * (ye[1] - ye[0])
    lnp: dict[str, np.ndarray] = {}
    ess_m: dict[str, np.ndarray] = {}
    for c in cells:
        # n_eff is scale free, so the weights are taken relative to the largest: reweighted weights span hundreds
        # of orders of magnitude, and w^2 of the normalised ones underflows where w does not
        wr = c.w / c.w.max()
        h, _, _ = np.histogram2d(c.xy[:, 0], c.xy[:, 1], bins=[xe, ye], weights=c.w)
        hr, _, _ = np.histogram2d(c.xy[:, 0], c.xy[:, 1], bins=[xe, ye], weights=wr)
        h2, _, _ = np.histogram2d(c.xy[:, 0], c.xy[:, 1], bins=[xe, ye], weights=wr ** 2)
        n, _, _ = np.histogram2d(c.xy[:, 0], c.xy[:, 1], bins=[xe, ye])
        hs = gaussian_filter(h, sigma, mode="constant")
        num = gaussian_filter(hr, sigma, mode="constant") * 2.0 * np.pi * sigma ** 2  # sum_i w_i k_i, k = 1 at the centre
        den = gaussian_filter(h2, sigma / np.sqrt(2.0), mode="constant") * np.pi * sigma ** 2  # sum_i w_i^2 k_i^2
        cnt = gaussian_filter(n, sigma, mode="constant") * 2.0 * np.pi * sigma ** 2  # sum_i k_i: n_eff cannot exceed it
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            ess = np.where(den > 1e-280, num ** 2 / den, 0.0)
            lnp[c.method] = np.where(hs > 0, np.log(hs / area), np.nan)
            ess_m[c.method] = np.clip(np.nan_to_num(ess, posinf=0.0), 0.0, cnt)
    excluded: dict[str, float] = {}
    has_iid = INDEPENDENT in lnp
    iid_ok = (ess_m[INDEPENDENT] >= settings.iid_min) if has_iid else np.zeros((nb, nb), dtype=bool)
    if has_iid:
        li, ei = lnp[INDEPENDENT], ess_m[INDEPENDENT]
        for m in lnp:
            if m == INDEPENDENT:
                continue
            lm, em = lnp[m], ess_m[m]
            tested = iid_ok & (ei >= settings.iid_verify) & (em >= settings.method_ess) & np.isfinite(lm) & np.isfinite(li)
            with np.errstate(divide="ignore", invalid="ignore"):
                dl = np.abs(lm - li)
                z = dl / np.sqrt(1.0 / np.maximum(em, 1e-12) + 1.0 / np.maximum(ei, 1e-12))
            passed = tested & ((z <= settings.iid_z) | (dl <= settings.iid_delta))
            drop = iid_ok & ~passed
            excluded[m] = float((drop & (em > 0)).sum())
            ess_m[m] = np.where(drop, 0.0, em)
    num, den = np.zeros((nb, nb)), np.zeros((nb, nb))
    for m in lnp:
        ok = np.isfinite(lnp[m]) & (ess_m[m] > 0)
        num[ok] += ess_m[m][ok] * lnp[m][ok]
        den[ok] += ess_m[m][ok]
    with np.errstate(divide="ignore", invalid="ignore"):
        F = -num / den
    stack = np.array([np.where(ess_m[m] >= settings.method_ess, -lnp[m], np.nan) for m in lnp])
    n_meth = np.sum(np.isfinite(stack), axis=0)
    with np.errstate(all="ignore"), warnings.catch_warnings():  # bins that no method holds: nan, without the warning
        warnings.simplefilter("ignore", category=RuntimeWarning)
        spread = np.where(n_meth >= 2, 0.5 * (np.nanmax(stack, axis=0) - np.nanmin(stack, axis=0)), 0.0)
    return RawPooled(F=F, ess=den, iid_ok=iid_ok, n_meth=n_meth, spread=spread, xe=xe, ye=ye, lnp=lnp,
                     ess_by_method=ess_m, excluded=excluded)


def _covered(raw: RawPooled, settings: PoolingSettings) -> np.ndarray:
    return ((raw.ess >= settings.min_ess) | raw.iid_ok) & np.isfinite(raw.F)


def bootstrap_surfaces(
    cells: Sequence[PlaneCell],
    extent: tuple[np.ndarray, np.ndarray],
    settings: PoolingSettings = PoolingSettings(),
) -> list[np.ndarray]:
    """``n_boot`` bootstrap copies of the raw pooled ``-ln p`` (no zero; ``nan`` where a copy has no support).

    One random stream, seeded with ``boot_seed``, serves all copies; within a copy the cells are resampled in
    the order given (:func:`resample_cell`), so a fixed seed and cell order reproduce the copies.
    """
    rng = np.random.default_rng(settings.boot_seed)
    out = []
    for _ in range(settings.n_boot):
        raw = raw_pooled([resample_cell(c, rng, settings) for c in cells], extent, settings)
        out.append(np.where(_covered(raw, settings), raw.F, np.nan))
    return out


@dataclass
class PooledSurface:
    """The analysed pooled surface.

    Attributes
    ----------
    F :
        The landscape, zero in the lowest supported bin, ``nan`` outside the support.
    ess :
        Pooled effective number of samples per bin.
    sup :
        The support mask.
    err :
        Statistical error of ``F`` (``nan`` outside the support).
    spread :
        Method spread (``nan`` outside the support).
    iid_ok :
        Bins that independent draws reach; ``sup & iid_ok`` is the layer supported by independent draws,
        ``sup & ~iid_ok`` the layer of biased cells only.
    xe, ye :
        Bin edges.
    per_method :
        Each method's own ``-ln p`` with the same zero, where it holds at least ``min_ess`` effective samples.
    excluded :
        Per biased method, the number of bins in which the precedence rule switched it off.
    dropped_uncertain :
        Fraction of the covered bins that the uncertainty rules removed.
    labels :
        Basin label of every bin (zero: none), filled in by the analysis of states.
    """

    F: np.ndarray
    ess: np.ndarray
    sup: np.ndarray
    err: np.ndarray
    spread: np.ndarray
    iid_ok: np.ndarray
    xe: np.ndarray
    ye: np.ndarray
    per_method: dict[str, np.ndarray]
    excluded: dict[str, float]
    dropped_uncertain: float = 0.0
    labels: np.ndarray | None = None

    def centre(self, u: Sequence[float]) -> list[float]:
        """Plane coordinates of a point given in bin coordinates (bin ``i`` has its centre at ``u = i``)."""
        dx, dy = self.xe[1] - self.xe[0], self.ye[1] - self.ye[0]
        return [float(self.xe[0] + (u[0] + 0.5) * dx), float(self.ye[0] + (u[1] + 0.5) * dy)]

    def bin_coordinates(self, xy: Sequence[float]) -> np.ndarray:
        """Bin coordinates of a point of the plane (the inverse of :meth:`centre`)."""
        dx, dy = self.xe[1] - self.xe[0], self.ye[1] - self.ye[0]
        return np.array([(xy[0] - self.xe[0]) / dx - 0.5, (xy[1] - self.ye[0]) / dy - 0.5])

    def to_arrays(self) -> dict[str, np.ndarray]:
        """The arrays of the stored surface file (``F``, ``ess``, ``err``, ``spread``, ``xe``, ``ye``,
        ``labels``, ``sup``, ``iid_ok`` and one ``F_<method>`` per method)."""
        labels = self.labels if self.labels is not None else np.zeros(self.F.shape, dtype=int)
        return {"F": self.F, "ess": self.ess, "err": self.err, "spread": self.spread, "xe": self.xe, "ye": self.ye,
                "labels": labels, "sup": self.sup, "iid_ok": self.iid_ok,
                **{f"F_{m}": v for m, v in self.per_method.items()}}

    @classmethod
    def from_arrays(cls, arrays: Any) -> PooledSurface:
        """A surface from the arrays of a stored surface file (the inverse of :meth:`to_arrays`)."""
        z = {k: np.asarray(arrays[k]) for k in arrays}
        return cls(F=z["F"], ess=z["ess"], sup=z["sup"].astype(bool), err=z["err"], spread=z["spread"],
                   iid_ok=z["iid_ok"].astype(bool), xe=z["xe"], ye=z["ye"],
                   per_method={k[2:]: v for k, v in z.items() if k.startswith("F_")}, excluded={},
                   labels=z.get("labels"))


def pooled_surface(
    cells: Sequence[PlaneCell],
    extent: tuple[np.ndarray, np.ndarray],
    replicas: Sequence[np.ndarray] | None = None,
    settings: PoolingSettings = PoolingSettings(),
) -> PooledSurface:
    """The analysed surface of the cells: raw pooled ``F``, error, support rule and zero.

    ``replicas`` are the bootstrap copies of :func:`bootstrap_surfaces` (none: the error is ``1 / sqrt(n_eff)``
    alone). Each copy is shifted to the zero of the full estimate (its lowest covered bin) before the spread over
    copies is taken.
    """
    raw = raw_pooled(cells, extent, settings)
    nb = settings.n_bins
    F0, ess = raw.F, raw.ess
    sup0 = _covered(raw, settings)
    ref = np.unravel_index(np.nanargmin(np.where(sup0, F0, np.nan)), F0.shape)
    err = 1.0 / np.sqrt(np.maximum(ess, 1e-12))
    cover = np.ones((nb, nb))
    if replicas:
        A = np.array([r - r[ref] for r in replicas])  # each copy with the same zero (the original deepest bin)
        cover = np.mean(np.isfinite(A), axis=0)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            sd = np.nanstd(A, axis=0)
        err = np.where(np.isfinite(sd) & (cover >= 0.5), np.maximum(err, sd), err)
    unc = np.hypot(err, raw.spread)
    sup = sup0 & (unc <= settings.max_unc) & (cover >= 0.5)
    if len(cells) > 1:
        sup &= (raw.n_meth >= 2) | raw.iid_ok
    shift = np.nanmin(np.where(sup, F0, np.nan))
    F = np.where(sup, F0 - shift, np.nan)
    per_method = {m: np.where(raw.ess_by_method[m] >= settings.min_ess, -raw.lnp[m] - shift, np.nan) for m in raw.lnp}
    return PooledSurface(F=F, ess=ess, sup=sup, err=np.where(sup, err, np.nan), spread=np.where(sup, raw.spread, np.nan),
                         iid_ok=raw.iid_ok, xe=raw.xe, ye=raw.ye, per_method=per_method, excluded=raw.excluded,
                         dropped_uncertain=float((sup0 & ~sup).sum() / max(sup0.sum(), 1)))
