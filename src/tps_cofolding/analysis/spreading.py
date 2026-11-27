"""The landscape along a score that takes discrete levels: every sample spread over one count.

A collective variable that contains a count moves in steps. The similarity score of a ligand pose to the training
poses is the product of a shape term and the *pocket coverage*, the fraction of the residues of the sample's
pocket (a heavy atom within a cutoff of the ligand) that a training pocket covers. One residue crossing the
cutoff changes the count by one and the score by a step, with the pose unchanged, and a histogram of the score
resolves the two levels as two minima with a rise between them.

The standard treatment of a quantized variable spreads each value uniformly over its own quantum (plus and minus
half a count; Sheppard's correction rests on the same picture). Each sample is therefore spread uniformly along
the score over one step, ``shape / n`` for a pocket of ``n`` residues, centred on its score, before the usual
smoothing. Two levels one step apart become plateaus that abut, with no dip between them whatever their weights;
levels farther apart keep their gap. No cutoff is moved and no score is recomputed.

``residue_ligand_distances``, ``coverage_steps``
    the step of every sample, from the coordinates of the ensemble and the pockets of the training poses;
``plain_surface``, ``spread_surface``
    the landscape of the weighted samples on a grid, without and with the spreading;
``spread_landscape``
    a stored landscape with the effect of the spreading added and nothing else, so that its support is kept;
``profile``, ``spread_profile``, ``profile_minima``
    the same along the score alone;
``persistent_minima``
    the minima of a grid that stand out, as a count of the states a surface shows.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import convolve1d, gaussian_filter, gaussian_filter1d, map_coordinates

from tps_cofolding.analysis.settings import SpreadingSettings

__all__ = [
    "SpreadLandscape",
    "box_kernel",
    "coverage_steps",
    "interpolate",
    "persistent_minima",
    "plain_surface",
    "profile",
    "profile_minima",
    "residue_ligand_distances",
    "spread_histogram",
    "spread_landscape",
    "spread_profile",
    "spread_surface",
]

#: structures handled at once when distances are computed
CHUNK = 1500


# ---------------------------------------------------------------------------------------------- the step of a sample
def residue_ligand_distances(coords: np.ndarray, residue: np.ndarray, *, chunk: int = CHUNK) -> tuple[np.ndarray, np.ndarray]:
    """Closest approach of every protein residue to the ligand, for every structure.

    ``coords`` is ``(n, atoms, 3)``; ``residue`` gives per atom the residue number of a protein atom, ``0`` for
    a ligand atom and a negative number for an atom that is neither (padding). Returns the distances
    ``(n, residues)`` in single precision and the residue numbers of the columns.
    """
    import torch

    lig = np.flatnonzero(residue == 0)
    prot = np.flatnonzero(residue > 0)
    rid = np.unique(residue[prot])
    slot = torch.as_tensor(np.searchsorted(rid, residue[prot]))
    dmin = np.empty((len(coords), len(rid)), dtype=np.float32)
    for a in range(0, len(coords), chunk):
        xb = torch.as_tensor(np.array(coords[a:a + chunk], dtype=np.float32))  # a copy: the source may be read-only
        d = torch.cdist(xb[:, prot], xb[:, lig]).amin(-1)
        out = torch.full((len(xb), len(rid)), 1e9)
        out.scatter_reduce_(1, slot.expand(len(xb), -1), d, reduce="amin")
        dmin[a:a + chunk] = out.numpy()
    return dmin, rid


def coverage_steps(
    dmin: np.ndarray,
    covered: np.ndarray,
    product: np.ndarray,
    reference: np.ndarray,
    settings: SpreadingSettings = SpreadingSettings(),
) -> dict[str, np.ndarray]:
    """The pocket coverage of every sample, recomputed, and the step of its score.

    Parameters
    ----------
    dmin :
        Closest approach of every residue to the ligand (:func:`residue_ligand_distances`).
    covered :
        ``(references, residues)``: which residues the pocket of each training pose covers.
    product :
        The stored score of every sample: the shape term of its nearest training pose times that pose's coverage.
    reference :
        The index of that training pose per sample (``nan`` where none; taken as the first).

    Returns
    -------
    dict
        ``q_hard`` the coverage of the sample's reference, ``q_hard_max`` the largest coverage over the
        references (the stored coverage column), ``n_hard`` the number of pocket residues, ``shape_ref`` the
        shape term (product over coverage), ``step`` the change of the score when one residue enters or leaves
        the pocket (``shape_ref / n_hard``), and per soft width ``w`` the coverage ``q_soft_<w>`` and score
        ``x_soft_<w>`` with the logistic membership ``1 / (1 + exp((d - cutoff) / w))`` in place of the cutoff.
    """
    d = dmin.astype(float)
    rows = np.arange(len(d))
    hard = d < settings.cutoff
    n = hard.sum(1)
    kref = np.where(np.isfinite(reference), reference, 0).astype(int)
    qk = np.zeros(len(d))
    q_max = np.zeros(len(d))
    for k in range(len(covered)):
        q = np.where(n > 0, (hard & covered[k]).sum(-1) / np.maximum(n, 1), 0.0)
        qk[kref == k] = q[kref == k]
        q_max = np.maximum(q_max, q)
    shape = np.where(qk > 0, product / np.where(qk > 0, qk, 1.0), np.nan)
    out = {"shape_ref": shape, "q_hard": qk, "q_hard_max": q_max, "n_hard": n.astype(float),
           "step": np.where(n > 0, shape / np.maximum(n, 1), np.nan)}
    for wd in settings.soft_widths:
        m = 1.0 / (1.0 + np.exp(np.clip((d - settings.cutoff) / wd, -60, 60)))
        total = np.maximum(m.sum(1), 1e-12)
        qs = np.zeros(len(d))
        for k in range(len(covered)):
            sel = kref == k
            if sel.any():
                qs[sel] = ((m * covered[k]).sum(-1) / total)[sel]
        out[f"q_soft_{wd}"] = qs[rows]
        out[f"x_soft_{wd}"] = shape * qs
    return out


# ------------------------------------------------------------------------------------------------------- surfaces
def _minus_log(h: np.ndarray) -> np.ndarray:
    f = np.full(h.shape, np.nan)
    f[h > 0] = -np.log(h[h > 0] / h.max())
    return f


def plain_surface(x, y, w, x_edges, y_edges, settings: SpreadingSettings = SpreadingSettings()) -> np.ndarray:
    """``-ln`` of the smoothed weighted histogram of the samples, zero at its maximum, ``nan`` where empty."""
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w > 0)
    h, _, _ = np.histogram2d(x[ok], y[ok], bins=(x_edges, y_edges), weights=w[ok])
    return _minus_log(gaussian_filter(h, settings.sigma, mode="constant"))


def box_kernel(width: float) -> np.ndarray:
    """A boxcar ``width`` bins wide on the grid of bins; the two end bins hold the part of the box that reaches
    them."""
    half = 0.5 * width
    j = np.arange(-int(np.ceil(half + 0.5)), int(np.ceil(half + 0.5)) + 1)
    k = np.clip(np.minimum(j + 0.5, half) - np.maximum(j - 0.5, -half), 0.0, None)
    return k / k.sum() if k.sum() > 0 else np.array([1.0])


def spread_histogram(h: np.ndarray, width: float, kernel: str, axis: int = 0) -> np.ndarray:
    """A histogram spread along ``axis``: uniformly over ``width`` bins (``"box"``) or by a Gaussian of
    ``width`` bins (``"gauss"``)."""
    if width <= 0:
        return h
    if kernel == "box":
        return convolve1d(h, box_kernel(width), axis=axis, mode="constant")
    return gaussian_filter1d(h, width, axis=axis, mode="constant")


def _widths(step: np.ndarray, bin_size: float, fraction: float) -> np.ndarray:
    """Width of the spreading of every sample in bins, to the nearest half bin."""
    return np.round(2.0 * fraction * step / bin_size) / 2.0


def spread_surface(x, y, w, step, x_edges, y_edges, settings: SpreadingSettings = SpreadingSettings()) -> np.ndarray:
    """As :func:`plain_surface`, with every sample first spread along ``x`` over ``fraction`` of its own
    ``step``. Samples without a step are left out."""
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w > 0) & np.isfinite(step)
    sb = _widths(step[ok], x_edges[1] - x_edges[0], settings.fraction)
    h = np.zeros((len(x_edges) - 1, len(y_edges) - 1))
    for s in np.unique(sb):
        m = sb == s
        hs, _, _ = np.histogram2d(x[ok][m], y[ok][m], bins=(x_edges, y_edges), weights=w[ok][m])
        h += spread_histogram(hs, s, settings.kernel)
    return _minus_log(gaussian_filter(h, settings.sigma, mode="constant"))


def profile(x, w, edges, settings: SpreadingSettings = SpreadingSettings()) -> np.ndarray:
    """``-ln`` of the smoothed weighted histogram along one variable."""
    ok = np.isfinite(x) & (w > 0)
    h, _ = np.histogram(x[ok], bins=edges, weights=w[ok])
    return _minus_log(gaussian_filter1d(h, settings.sigma, mode="constant"))


def spread_profile(x, w, step, edges, settings: SpreadingSettings = SpreadingSettings()) -> np.ndarray:
    """As :func:`profile`, with every sample first spread over ``fraction`` of its own ``step``."""
    ok = np.isfinite(x) & (w > 0) & np.isfinite(step)
    sb = _widths(step[ok], edges[1] - edges[0], settings.fraction)
    h = np.zeros(len(edges) - 1)
    for s in np.unique(sb):
        m = sb == s
        hs, _ = np.histogram(x[ok][m], bins=edges, weights=w[ok][m])
        h += spread_histogram(hs, s, settings.kernel)
    return _minus_log(gaussian_filter1d(h, settings.sigma, mode="constant"))


def profile_minima(f: np.ndarray, settings: SpreadingSettings = SpreadingSettings()) -> list[int]:
    """Indices of the local minima of a profile that stand at least ``prominence`` below the lower of their two
    flanking maxima."""
    g = np.where(np.isfinite(f), f, np.inf)
    out = []
    for i in range(1, len(g) - 1):
        if g[i] < g[i - 1] and g[i] <= g[i + 1] and np.isfinite(g[i]):
            left = g[:i][::-1]
            right = g[i + 1:]
            lmax = np.max(left[:np.argmax(left < g[i]) if np.any(left < g[i]) else len(left)], initial=g[i])
            rmax = np.max(right[:np.argmax(right < g[i]) if np.any(right < g[i]) else len(right)], initial=g[i])
            if min(lmax, rmax) - g[i] >= settings.prominence:
                out.append(i)
    return out


def persistent_minima(F: np.ndarray, settings: SpreadingSettings = SpreadingSettings()) -> list[tuple[int, int, float, float]]:
    """``(i, j, F, persistence)`` of the minima of a grid that stand out, lowest first.

    The persistence of a minimum is the level at which its basin joins a deeper one, measured from the minimum
    (eight-neighbour merge tree over the finite bins); it is infinite for the lowest. Kept are minima with a
    persistence of at least ``persistence`` that lie at or below ``persistence_below``.
    """
    idx = [(F[i, j], i, j) for i in range(F.shape[0]) for j in range(F.shape[1]) if np.isfinite(F[i, j])]
    idx.sort()
    parent: dict[tuple[int, int], tuple[int, int]] = {}
    low: dict[tuple[int, int], tuple[float, int, int]] = {}
    out: list[tuple[int, int, float, float]] = []

    def find(a: tuple[int, int]) -> tuple[int, int]:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for f, i, j in idx:
        parent[(i, j)] = (i, j)
        low[(i, j)] = (f, i, j)
        roots = {find((i + di, j + dj)) for di in (-1, 0, 1) for dj in (-1, 0, 1)
                 if (di or dj) and (i + di, j + dj) in parent and (i + di, j + dj) != (i, j)}
        roots.discard((i, j))
        if not roots:
            continue
        keep = min(roots, key=lambda r: low[r])
        for r in roots - {keep}:
            m = low[r]
            if f - m[0] >= settings.persistence and m[0] <= settings.persistence_below:
                out.append((m[1], m[2], float(m[0]), float(f - m[0])))
            parent[r] = keep
        parent[(i, j)] = keep
    root = find(next(iter(parent)))
    out.append((low[root][1], low[root][2], float(low[root][0]), float("inf")))
    return sorted(out, key=lambda q: q[2])


# ---------------------------------------------------------------------------------- a stored landscape, spread
def interpolate(G: np.ndarray, x_edges: np.ndarray, y_edges: np.ndarray, xy: Sequence[Sequence[float]]) -> np.ndarray:
    """A grid at points of the plane by cubic interpolation between bin centres; bins without a value take the
    largest value of the grid."""
    xc, yc = 0.5 * (x_edges[1:] + x_edges[:-1]), 0.5 * (y_edges[1:] + y_edges[:-1])
    p = np.atleast_2d(xy)
    fi = (p[:, 0] - xc[0]) / (xc[1] - xc[0])
    fj = (p[:, 1] - yc[0]) / (yc[1] - yc[0])
    return map_coordinates(np.where(np.isfinite(G), G, np.nanmax(G)), [fi, fj], order=3, mode="nearest")


@dataclass
class SpreadLandscape:
    """A stored landscape with the spreading applied.

    Attributes
    ----------
    F :
        The new landscape: the stored one plus ``delta``, zero at its minimum, capped at the largest stored
        value.
    delta :
        Spread minus plain surface where both have a value, zero elsewhere.
    shift :
        The minimum of the stored landscape plus ``delta``: what is subtracted to put the zero at the new
        minimum.
    plain, spread :
        The two surfaces recomputed from the samples on the stored grid.
    """

    F: np.ndarray
    delta: np.ndarray
    shift: float
    plain: np.ndarray
    spread: np.ndarray

    def shifted_profile(self, xy: np.ndarray, F: np.ndarray, x_edges: np.ndarray, y_edges: np.ndarray) -> np.ndarray:
        """The profile ``F`` of a string through the points ``xy`` with the change of the spreading added."""
        xy, F = np.asarray(xy, dtype=float), np.asarray(F, dtype=float)
        ok = np.isfinite(xy).all(1) & np.isfinite(F)
        out = F.copy()
        out[ok] = F[ok] + interpolate(self.delta, x_edges, y_edges, xy[ok]) - self.shift
        return out


def spread_landscape(
    F0: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    step: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    settings: SpreadingSettings = SpreadingSettings(),
) -> SpreadLandscape:
    """The stored landscape ``F0`` carrying the effect of the spreading and nothing else.

    The plain and the spread surface are both recomputed from the samples on the grid of ``F0`` with its
    smoothing, and their difference is added to ``F0``; its support is kept.
    """
    plain = plain_surface(x, y, w, x_edges, y_edges, settings)
    box = spread_surface(x, y, w, step, x_edges, y_edges, settings)
    both = np.isfinite(plain) & np.isfinite(box)
    delta = np.where(both, box - plain, 0.0)
    F1 = F0 + delta
    shift = float(np.nanmin(F1))
    F1 = F1 - np.nanmin(F1)
    F1 = np.minimum(F1, np.nanmax(F0))
    return SpreadLandscape(F=F1, delta=delta, shift=shift, plain=plain, spread=box)
