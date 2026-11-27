"""States of a landscape: true minima, their basins and which of them are neighbours.

A grid minimum alone is not a state, since noise leaves dimples on any sampled slope. On a surface ``F`` with a
support mask (:mod:`tps_cofolding.analysis.pooling`):

* a candidate is a supported bin lower than its eight neighbours (a bin at the edge of the mask with a lower
  supported neighbour outside the mask is a cut slope, not a minimum);
* it is refined by Newton's method on a cubic spline of ``F`` (:class:`SplineField`) to a stationary point at most
  ``refine_bins`` away, where the Hessian of the spline and the finite-difference Hessian of the grid
  (:func:`fd_hessian`, the independent check) must both be positive definite;
* **merge rule**: the lowest level at which it connects to a deeper minimum (:func:`minimax_level`) must lie at
  least ``max(merge, merge_errors * err)`` above it;
* it must hold ``min_state_ess`` effective samples and not sit on the edge of the support;
* **persistence**: a hollow must still be there in a fraction ``persist`` of the bootstrap surfaces
  (:func:`hollow_persistence`).

Heights are spline values at the refined points. Every supported bin then drains to one state
(:func:`watershed`: the state it reaches at the lowest level), which gives the basins, and two states are
neighbours when their basins touch (:func:`neighbours`).

Positions are in bin coordinates: bin ``i`` of an axis has its centre at ``u = i``.
"""
from __future__ import annotations

import heapq
from collections.abc import Iterable, Sequence

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import binary_dilation, distance_transform_edt, label, map_coordinates

from tps_cofolding.analysis.documents import State
from tps_cofolding.analysis.pooling import PooledSurface
from tps_cofolding.analysis.settings import LandscapeSettings, StateSettings

__all__ = [
    "STEPS",
    "SplineField",
    "curvatures_agree",
    "fd_hessian",
    "find_states",
    "grid_minima",
    "hollow_persistence",
    "minimax_level",
    "neighbours",
    "significant",
    "watershed",
]

#: The eight neighbours of a bin.
STEPS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


class SplineField:
    """Cubic spline of ``F`` in bin coordinates.

    Outside the support the spline is fed the nearest supported value plus ``wall_slope`` per bin of distance,
    which is continuous at the boundary, so the spline does not overshoot into false hollows.
    """

    def __init__(self, F: np.ndarray, sup: np.ndarray, settings: StateSettings = StateSettings()) -> None:
        self.F, self.sup, self.settings = F, sup, settings
        self.shape = F.shape
        d, (ii, jj) = distance_transform_edt(~sup, return_indices=True)
        wall = np.where(sup, F, F[ii, jj] + settings.wall_slope * d)
        self.spl = RectBivariateSpline(np.arange(F.shape[0], dtype=float), np.arange(F.shape[1], dtype=float), wall)

    def f(self, p: Sequence[float]) -> float:
        """The spline at ``p``."""
        return float(self.spl.ev(p[0], p[1]))

    def grad(self, p: Sequence[float]) -> np.ndarray:
        """Gradient of the spline at ``p``."""
        return np.array([self.spl.ev(p[0], p[1], dx=1), self.spl.ev(p[0], p[1], dy=1)], dtype=float)

    def values(self, points: np.ndarray) -> np.ndarray:
        """The spline at every row of ``points`` (``(n, 2)``); the same numbers as :meth:`f` point by point."""
        return np.asarray(self.spl.ev(points[:, 0], points[:, 1]), dtype=float)

    def grads(self, points: np.ndarray) -> np.ndarray:
        """Gradient of the spline at every row of ``points``; the same numbers as :meth:`grad` point by point."""
        return np.column_stack([self.spl.ev(points[:, 0], points[:, 1], dx=1), self.spl.ev(points[:, 0], points[:, 1], dy=1)])

    def hess(self, p: Sequence[float]) -> np.ndarray:
        """Hessian of the spline at ``p``."""
        a, b, c = (float(self.spl.ev(p[0], p[1], dx=2)), float(self.spl.ev(p[0], p[1], dx=1, dy=1)),
                   float(self.spl.ev(p[0], p[1], dy=2)))
        return np.array([[a, b], [b, c]])

    def supported(self, p: Sequence[float], margin: int = 1) -> bool:
        """Whether the bin nearest ``p`` and every bin within ``margin`` of it are supported."""
        i, j = int(round(p[0])), int(round(p[1]))
        if not (0 <= i < self.shape[0] and 0 <= j < self.shape[1]):
            return False
        return bool(self.sup[max(i - margin, 0):i + margin + 1, max(j - margin, 0):j + margin + 1].all())

    def newton(self, p0: Sequence[float]) -> tuple[np.ndarray, bool]:
        """Newton's method for a stationary point of the spline, started at ``p0``.

        Steps are capped at ``newton_step`` bins. Returns the end point and whether the iteration converged
        (step below ``newton_tol``, or gradient below ``newton_gradient`` when the iterations ran out); leaving
        the grid or a singular Hessian is not convergence.
        """
        s = self.settings
        p = np.array(p0, dtype=float)
        for _ in range(s.newton_iters):
            g, H = self.grad(p), self.hess(p)
            try:
                step = -np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                return p, False
            n = float(np.hypot(*step))
            if n > s.newton_step:
                step *= s.newton_step / n
            p = p + step
            if not (0 <= p[0] <= self.shape[0] - 1 and 0 <= p[1] <= self.shape[1] - 1):
                return p, False
            if n < s.newton_tol:
                return p, True
        return p, bool(np.hypot(*self.grad(p)) < s.newton_gradient)


def fd_hessian(F: np.ndarray, p: Sequence[float]) -> np.ndarray:
    """Central finite-difference Hessian of the grid at ``p`` (bilinear interpolation, one-bin step).

    It uses the grid values themselves and no spline, so it checks the spline's curvatures independently.
    """

    def f(q):
        return float(map_coordinates(F, np.array([[q[0]], [q[1]]]), order=1, mode="nearest")[0])

    x, y = p
    fxx = f((x + 1, y)) - 2 * f((x, y)) + f((x - 1, y))
    fyy = f((x, y + 1)) - 2 * f((x, y)) + f((x, y - 1))
    fxy = (f((x + 1, y + 1)) - f((x + 1, y - 1)) - f((x - 1, y + 1)) + f((x - 1, y - 1))) / 4.0
    return np.array([[fxx, fxy], [fxy, fyy]])


def significant(lam: float, err: float, settings: LandscapeSettings = LandscapeSettings()) -> bool:
    """Whether a curvature is significant: it changes ``F`` by more than ``curv_z`` errors over one kernel
    width, ``|lam| sigma^2 / 2 >= curv_z * err``."""
    return abs(lam) * settings.pooling.sigma ** 2 / 2.0 >= settings.strings.curv_z * err


def curvatures_agree(ev: np.ndarray, fd: np.ndarray, err: float, settings: LandscapeSettings = LandscapeSettings()) -> bool:
    """Whether the eigenvalues of the spline Hessian and of the finite-difference Hessian agree.

    Where either of a pair is significant, the two must have the same sign and lie within a factor ``fd_ratio``;
    where both are within the noise they both count as zero (a flat direction).
    """
    if not np.isfinite(fd).all():
        return False
    ratio = settings.strings.fd_ratio
    for a, b in zip(sorted(ev), sorted(fd)):
        if not (significant(a, err, settings) or significant(b, err, settings)):
            continue
        if np.sign(a) != np.sign(b) or not (1.0 / ratio <= abs(a) / max(abs(b), 1e-12) <= ratio):
            return False
    return True


def minimax_level(F: np.ndarray, sup: np.ndarray, src: tuple[int, int], targets: Iterable[tuple[int, int]]) -> float:
    """The lowest level at which ``src`` connects to any of ``targets`` through supported bins.

    Over all eight-connected routes the highest ``F`` on the route is minimised (Dijkstra on the running
    maximum); ``inf`` when no route exists.
    """
    targets = set(targets)
    n0, n1 = F.shape
    best = np.full(F.shape, np.inf)
    best[src] = F[src]
    pq = [(F[src], src)]
    while pq:
        v, (i, j) = heapq.heappop(pq)
        if (i, j) in targets:
            return float(v)
        if v > best[i, j]:
            continue
        for di, dj in STEPS:
            a, b = i + di, j + dj
            if 0 <= a < n0 and 0 <= b < n1 and sup[a, b]:
                w = max(v, F[a, b])
                if w < best[a, b]:
                    best[a, b] = w
                    heapq.heappush(pq, (w, (a, b)))
    return float("inf")


def hollow_persistence(
    replicas: Sequence[np.ndarray],
    b: tuple[int, int],
    mask: np.ndarray,
    F0: np.ndarray | None = None,
    settings: StateSettings = StateSettings(),
) -> float:
    """Fraction of bootstrap surfaces with a hollow at bin ``b``.

    A copy has the hollow when its lowest value inside the hollow is below the lowest on the rim. With the
    surface ``F0`` the hollow is the state's own region, the connected bins within ``merge`` of ``F0`` at ``b``,
    and the rim the bins just outside it, so the test does not depend on the resolution of the grid (a broad
    basin on a fine grid keeps its bootstrap minimum inside itself). Without it (or where ``F0`` has no value at
    ``b``) the hollow is a disk of ``r_state`` bins and the rim the ring up to three bins beyond. Both must be
    covered by the copy; an empty rim is not a hollow.
    """
    if F0 is not None and np.isfinite(F0[b]):
        lab, _n = label(mask & np.isfinite(F0) & (F0 <= F0[b] + settings.merge), structure=np.ones((3, 3)))
        disk = lab == lab[b]
        ring = binary_dilation(disk, structure=np.ones((3, 3))) & ~disk & mask
    else:
        ii, jj = np.indices(mask.shape)
        d = np.hypot(ii - b[0], jj - b[1])
        disk, ring = (d <= settings.r_state) & mask, (d > settings.r_state) & (d <= settings.r_state + 3) & mask
    hits = 0
    for F in replicas:
        a, r = F[disk], F[ring]
        if np.isfinite(a).any() and np.isfinite(r).any() and np.nanmin(a) < np.nanmin(r):
            hits += 1
    return hits / max(len(replicas), 1)


def grid_minima(F: np.ndarray, mask: np.ndarray, support: np.ndarray) -> list[tuple[int, int]]:
    """Bins of ``mask`` with no lower neighbour in ``support``, from the lowest up (ties in scan order)."""
    n0, n1 = F.shape
    out = []
    for i in range(n0):
        for j in range(n1):
            if not mask[i, j]:
                continue
            v = F[i, j]
            if all(not (0 <= i + di < n0 and 0 <= j + dj < n1 and support[i + di, j + dj] and F[i + di, j + dj] < v)
                   for di, dj in STEPS):
                out.append((i, j))
    out.sort(key=lambda q: F[q])
    return out


def find_states(
    surface: PooledSurface,
    mask: np.ndarray,
    fld: SplineField,
    replicas: Sequence[np.ndarray],
    settings: LandscapeSettings = LandscapeSettings(),
) -> tuple[list[State], list[State]]:
    """The states of one layer ``mask`` of a surface, and the minima rejected with the reason.

    ``fld`` is the spline of the layer and ``replicas`` the bootstrap surfaces with the zero of ``surface``. The
    candidates are tested from the lowest up, so the depth of each is measured against the states already kept.
    """
    st = settings.states
    F, supall = surface.F, surface.sup
    kept: list[State] = []
    rejected: list[State] = []
    for q in grid_minima(F, mask, supall):
        p, conv = fld.newton(np.array(q, dtype=float))
        ev = np.linalg.eigvalsh(fld.hess(p)) if conv else np.array([np.nan, np.nan])
        fd = np.linalg.eigvalsh(fd_hessian(np.where(supall, F, np.nan), p)) if conv else np.array([np.nan, np.nan])
        err = float(surface.err[q])
        rec = State(bin=[int(q[0]), int(q[1])], u=[float(p[0]), float(p[1])], F=fld.f(p) if conv else float(F[q]),
                    err=err, spread=float(surface.spread[q]), eig=[float(e) for e in ev], eig_fd=[float(e) for e in fd],
                    ess_bin=float(surface.ess[q]), edge=not fld.supported(q, 1))
        deeper = {tuple(k.bin) for k in kept}
        rec.depth = minimax_level(F, mask, q, deeper) - float(F[q]) if deeper else float("inf")
        why = []
        if not conv or np.hypot(*(p - np.array(q))) > st.refine_bins:
            why.append(f"no stationary point on the spline within {st.refine_bins:g} bins")
        elif not (ev > 0).all():
            why.append(f"Hessian not positive definite ({ev[0]:.3g}, {ev[1]:.3g})")
        elif not (fd > 0).all():
            why.append(f"finite-difference Hessian not positive definite ({fd[0]:.3g}, {fd[1]:.3g})")
        if rec.depth < max(st.merge, st.merge_errors * err):
            why.append(f"only {rec.depth:.2f} below the level joining a deeper minimum (merged; err {err:.2f})")
        if rec.ess_bin < st.min_state_ess:
            why.append(f"{rec.ess_bin:.1f} effective samples (< {st.min_state_ess:.0f})")
        if rec.edge:
            why.append("on the edge of the support")
        if not why:
            rec.persistence = hollow_persistence(replicas, q, mask, np.where(mask, F, np.nan), st)
            if rec.persistence < st.persist:
                why.append(f"a hollow in only {rec.persistence:.0%} of {settings.pooling.n_boot} bootstrap surfaces")
        if why:
            rec.why = "; ".join(why)
            rejected.append(rec)
        else:
            kept.append(rec)
    return kept, rejected


def watershed(F: np.ndarray, mask: np.ndarray, seeds: Sequence[tuple[int, tuple[int, int]]]) -> np.ndarray:
    """Basin label of every bin of ``mask``: the starting bin it reaches at the lowest level.

    ``seeds`` are the starting bins of the basins, ``(id, bin)`` pairs with positive ids. The level at which a bin
    joins a starting bin is the highest ``F`` on the eight-connected route between them on which that highest value
    is lowest. Bins outside the mask, and bins of the mask that no starting bin reaches, are zero.
    """
    n0, n1 = F.shape
    lab = np.zeros(F.shape, dtype=int)
    best = np.full(F.shape, np.inf)
    pq: list = []
    for k, q in seeds:
        q = tuple(q)
        best[q], lab[q] = F[q], k
        heapq.heappush(pq, (F[q], q, k))
    while pq:
        v, (i, j), k = heapq.heappop(pq)
        if v > best[i, j] or lab[i, j] != k:
            continue
        for di, dj in STEPS:
            a, b = i + di, j + dj
            if 0 <= a < n0 and 0 <= b < n1 and mask[a, b]:
                w = max(v, F[a, b])
                if w < best[a, b]:
                    best[a, b], lab[a, b] = w, k
                    heapq.heappush(pq, (w, (a, b), k))
    return lab


def neighbours(F: np.ndarray, lab: np.ndarray) -> dict[tuple[int, int], tuple[float, tuple[int, int]]]:
    """Pairs of basins that touch, each with the lowest level on their common boundary and the bin there.

    Two bins of different basins that are neighbours (eight-connected) form a crossing at the level of the higher
    one; per pair ``(a, b)`` with ``a < b`` the lowest crossing and its higher bin are returned.
    """
    n0, n1 = lab.shape
    out: dict = {}
    for i in range(n0):
        for j in range(n1):
            a = lab[i, j]
            if a == 0:
                continue
            for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
                p, q = i + di, j + dj
                if 0 <= p < n0 and 0 <= q < n1 and lab[p, q] not in (0, a):
                    b = lab[p, q]
                    lev = max(F[i, j], F[p, q])
                    key = (min(a, b), max(a, b))
                    if key not in out or lev < out[key][0]:
                        out[key] = (float(lev), (i, j) if F[i, j] >= F[p, q] else (p, q))
    return out
