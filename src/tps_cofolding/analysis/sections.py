"""The landscape of a section through the samples of one cell, and the pass between two of its wells.

When a third coordinate is added to a plane, the plane of the first and the third is read for the samples of a
strip of the second: a *section*. Such a section holds a part of a cell's samples only, on a grid chosen for the
question, so it is not a reading of the landscape analysis; it has its own, simpler rules:

* the weighted histogram of the section on a fixed grid, smoothed by a Gaussian kernel, normalised by the weight
  of *all* samples of the cell and by the area of a bin, so that ``F = -ln`` of a probability density and the
  sections of different strips share one zero (:func:`section_surface`);
* a bin is supported where the kernel holds enough effective samples, counted as on the surfaces of the
  landscape analysis: ``(sum w k)^2 / sum w^2 k^2`` with ``k = 1`` at the centre, at most ``sum k``;
* a well is the lowest supported bin of a box (:func:`lowest_in_box`), the pass between two wells the highest
  point of the path whose highest point is lowest (:func:`lowest_pass`), and the basin of a well the supported
  bins joined to it below a level (:func:`basin_below`).
"""
from __future__ import annotations

import heapq
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter, label

from tps_cofolding.analysis.settings import SectionSettings

__all__ = ["Section", "basin_below", "lowest_in_box", "lowest_pass", "section_surface", "two_wells"]

_N8 = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]


@dataclass
class Section:
    """A section on its grid.

    Attributes
    ----------
    F :
        ``-ln`` of the probability density, ``nan`` outside the support.
    ess :
        Effective number of samples under the kernel.
    x, y :
        The samples of the section.
    x_edges, y_edges :
        Bin edges.
    """

    F: np.ndarray
    ess: np.ndarray
    x: np.ndarray
    y: np.ndarray
    x_edges: np.ndarray
    y_edges: np.ndarray

    @property
    def n(self) -> int:
        return len(self.x)

    def centre(self, q: Sequence[int]) -> tuple[float, float]:
        """Centre of the bin ``q``."""
        return (float(self.x_edges[q[0]] + 0.5 * (self.x_edges[1] - self.x_edges[0])),
                float(self.y_edges[q[1]] + 0.5 * (self.y_edges[1] - self.y_edges[0])))


def section_surface(
    x: np.ndarray,
    y: np.ndarray,
    log_weights: np.ndarray,
    inside: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    settings: SectionSettings = SectionSettings(),
    *,
    independent: bool = False,
) -> Section:
    """The landscape of the samples ``inside`` a section on the plane ``(x, y)``.

    ``log_weights`` are those of every sample of the cell; samples without a finite log-weight are left out of
    the section and of the total. ``independent`` selects the support threshold of independent draws.
    """
    has = np.isfinite(log_weights)
    ok = has & inside
    top = log_weights[has].max()
    wr = np.exp(log_weights[ok] - top)
    total = np.exp(log_weights[has] - top).sum()
    xs, ys = x[ok], y[ok]
    sig = settings.sigma
    area = (x_edges[1] - x_edges[0]) * (y_edges[1] - y_edges[0])

    def hist(w: np.ndarray | None = None) -> np.ndarray:
        return np.histogram2d(xs, ys, bins=[x_edges, y_edges], weights=w)[0]

    num = gaussian_filter(hist(wr), sig, mode="constant") * 2 * np.pi * sig ** 2
    den = gaussian_filter(hist(wr ** 2), sig / np.sqrt(2), mode="constant") * np.pi * sig ** 2
    cnt = gaussian_filter(hist(), sig, mode="constant") * 2 * np.pi * sig ** 2
    with np.errstate(all="ignore"):
        ess = np.clip(np.nan_to_num(np.where(den > 1e-280, num ** 2 / den, 0.0), posinf=0.0), 0.0, cnt)
        F = -np.log(gaussian_filter(hist(wr / total), sig, mode="constant") / area)
    sup = np.isfinite(F) & (ess >= (settings.independent_min_ess if independent else settings.min_ess))
    return Section(F=np.where(sup, F, np.nan), ess=ess, x=xs, y=ys, x_edges=x_edges, y_edges=y_edges)


def lowest_in_box(section: Section, box: tuple[tuple[float, float], tuple[float, float]]) -> tuple[int, int]:
    """The lowest supported bin whose centre lies in ``box = ((x0, x1), (y0, y1))``."""
    (x0, x1), (y0, y1) = box
    xc = 0.5 * (section.x_edges[1:] + section.x_edges[:-1])
    yc = 0.5 * (section.y_edges[1:] + section.y_edges[:-1])
    G = np.where(((xc >= x0) & (xc <= x1))[:, None] & ((yc >= y0) & (yc <= y1))[None], section.F, np.nan)
    return tuple(int(v) for v in np.unravel_index(np.nanargmin(G), G.shape))


def lowest_pass(F: np.ndarray, src: tuple[int, int], dst: tuple[int, int]) -> tuple[float, tuple[int, int] | None]:
    """The highest point of the lowest path between two bins: its level and its bin.

    Paths step between the eight neighbours through supported bins. Returns ``(inf, None)`` when the two bins do
    not connect.
    """
    def inside(p: tuple[int, int]) -> bool:
        return 0 <= p[0] < F.shape[0] and 0 <= p[1] < F.shape[1] and bool(np.isfinite(F[p]))

    best = np.full(F.shape, np.inf)
    best[src] = F[src]
    prev: dict[tuple[int, int], tuple[int, int]] = {}
    heap = [(F[src], src)]
    while heap:
        lev, q = heapq.heappop(heap)
        if q == dst:
            break
        if lev > best[q]:
            continue
        for a, b in _N8:
            p = (q[0] + a, q[1] + b)
            if inside(p) and max(lev, F[p]) < best[p]:
                best[p] = max(lev, F[p])
                prev[p] = q
                heapq.heappush(heap, (best[p], p))
    if dst not in prev:
        return float("inf"), None
    path = [dst]
    while path[-1] != src:
        path.append(prev[path[-1]])
    k = max(path, key=lambda p: F[p])
    return float(F[k]), k


def basin_below(F: np.ndarray, q: tuple[int, int], level: float) -> np.ndarray:
    """The supported bins joined to ``q`` at or below ``level`` (eight neighbours)."""
    lab, _ = label(np.isfinite(F) & (F <= level), structure=np.ones((3, 3), dtype=int))
    return lab == lab[q]


def two_wells(
    section: Section,
    box_a: tuple[tuple[float, float], tuple[float, float]],
    box_b: tuple[tuple[float, float], tuple[float, float]],
) -> dict[str, Any]:
    """Two wells of a section and the pass between them.

    Each well is the lowest supported bin of its box. Returned are, for both wells, the centre, ``F`` and the
    effective number of samples of that bin; the pass (centre and level, ``None`` and infinity when the wells do
    not connect); the height of the second well above the first and the depth of each well below the pass.
    """
    F = section.F
    qa, qb = lowest_in_box(section, box_a), lowest_in_box(section, box_b)
    level, saddle = lowest_pass(F, qa, qb)
    return {
        "samples_in_strip": section.n,
        "a": {"xy": section.centre(qa), "F": float(F[qa]), "ess": float(section.ess[qa])},
        "b": {"xy": section.centre(qb), "F": float(F[qb]), "ess": float(section.ess[qb])},
        "pass": {"xy": None if saddle is None else section.centre(saddle), "F": level},
        "b_above_a": float(F[qb] - F[qa]), "depth_of_b": level - float(F[qb]), "depth_of_a": level - float(F[qa]),
    }
