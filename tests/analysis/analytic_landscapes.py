"""Analytic landscapes on a grid, with their true minima and saddles, for the tests of states and strings.

A landscape is a function ``F(x, y)``; :func:`reading_of` evaluates it at the bin centres of a grid, wraps it as a
surface with a uniform small error and reads it. The bootstrap copies are the surface itself, so persistence is
one wherever the surface has the feature. The grids are deliberately not symmetric about the wells, so that no two
bins tie.
"""
from __future__ import annotations

import warnings
from collections.abc import Callable

import numpy as np
from scipy import optimize

from tps_cofolding.analysis import LandscapeReading, LandscapeSettings, PooledSurface, plane_cell, read_surface

ERR = 0.05


def grid(n: int, xlim: tuple[float, float], ylim: tuple[float, float]):
    """Bin edges and the mesh of bin centres (first index x)."""
    xe, ye = np.linspace(*xlim, n + 1), np.linspace(*ylim, n + 1)
    X, Y = np.meshgrid(0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1]), indexing="ij")
    return xe, ye, X, Y


def surface_of(F: np.ndarray, xe: np.ndarray, ye: np.ndarray, *, err: float | np.ndarray = ERR,
               cap: float | None = None, ess: float = 100.0) -> PooledSurface:
    """A surface from grid values: zero at its lowest bin, supported where finite (and at most ``cap``)."""
    sup = np.isfinite(F) if cap is None else (F - np.nanmin(F) <= cap)
    F = np.where(sup, F - np.nanmin(np.where(sup, F, np.nan)), np.nan)
    err = np.broadcast_to(np.asarray(err, dtype=float), F.shape)
    return PooledSurface(F=F, ess=np.full(F.shape, ess), sup=sup, err=np.where(sup, err, np.nan),
                         spread=np.where(sup, 0.0, np.nan), iid_ok=np.zeros(F.shape, dtype=bool), xe=xe, ye=ye,
                         per_method={}, excluded={})


def reading_of(surface: PooledSurface, settings: LandscapeSettings = LandscapeSettings()) -> LandscapeReading:
    """The reading of a surface with itself as its bootstrap copies."""
    cell = plane_cell("analytic", np.zeros((2, 2)), np.zeros(2), np.zeros(2, dtype=int))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return read_surface(surface, [surface.F.copy() for _ in range(3)], [cell], settings=settings)


def stationary_point(f: Callable[[np.ndarray], float], start: tuple[float, float]) -> np.ndarray:
    """The stationary point of ``f`` nearest ``start``: a root of its gradient (central differences)."""
    h = 1e-5

    def gradient(p):
        return np.array([(f(p + [h, 0]) - f(p - [h, 0])) / (2 * h), (f(p + [0, h]) - f(p - [0, h])) / (2 * h)])

    sol = optimize.root(gradient, np.asarray(start, dtype=float), tol=1e-12)
    # MINPACK can stop on "not making good progress" at a point whose gradient is already at round-off level
    # (it does with numpy 1.26); such a point is the stationary point.
    assert sol.success or np.max(np.abs(gradient(sol.x))) < 1e-8, sol.message
    return sol.x


def curvatures(f: Callable[[np.ndarray], float], p: np.ndarray) -> np.ndarray:
    """Eigenvalues of the Hessian of ``f`` at ``p`` (central differences), ascending."""
    h = 1e-3
    fxx = (f(p + [h, 0]) - 2 * f(p) + f(p - [h, 0])) / h**2
    fyy = (f(p + [0, h]) - 2 * f(p) + f(p - [0, h])) / h**2
    fxy = (f(p + [h, h]) - f(p + [h, -h]) - f(p + [-h, h]) + f(p + [-h, -h])) / (4 * h * h)
    return np.linalg.eigvalsh(np.array([[fxx, fxy], [fxy, fyy]]))


# ------------------------------------------------------------------------------------------- landscapes
def double_well(barrier: float = 4.0, tilt: float = 0.5, stiffness: float = 6.0) -> Callable[[np.ndarray], float]:
    """``barrier * (x^2 - 1)^2 + stiffness * y^2 / 2 + tilt * x``: two wells near ``x = -1, +1`` and a saddle
    near the origin, ``barrier`` above the mean of the two minima."""
    return lambda p: barrier * (p[0] ** 2 - 1) ** 2 + 0.5 * stiffness * p[1] ** 2 + tilt * p[0]


#: centre, width and weight of the three wells: A and B are close (low pass), C is far from B (high pass) and
#: farther from A (the way from A to C leads through B)
THREE_WELLS = (((-1.6, 0.0), 0.5, 1.0), ((1.2, 0.0), 0.5, 0.6), ((1.2, 3.6), 0.5, 0.3))


def three_wells(p: np.ndarray) -> float:
    """``-ln`` of a sum of three Gaussians."""
    return -np.log(sum(a * np.exp(-((p[0] - m[0]) ** 2 + (p[1] - m[1]) ** 2) / (2 * s * s)) for m, s, a in THREE_WELLS))


def _smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t ** 3 * (10 - 15 * t + 6 * t * t)


def shelf(p: np.ndarray) -> float:
    """A well at ``x = 0``, a rise of 3 to a flat shelf from ``x = 3`` to ``9``, and a drop of 4 into a well at
    ``x = 12``; harmonic in ``y``."""
    x, y = p[0], p[1]
    g = (2.0 * x ** 2 * (x < 0) + 3.0 * _smoothstep(x / 3.0) - 4.0 * _smoothstep((x - 9.0) / 3.0)
         + 2.0 * (x - 12.0) ** 2 * (x > 12))
    return g + 3.0 * y ** 2


def sloping_ridge(p: np.ndarray) -> float:
    """A ridge along ``y`` whose crest rises with ``y``: a maximum across it everywhere, a saddle nowhere."""
    return 4.0 * np.exp(-p[0] ** 2 / (2 * 0.6 ** 2)) * (1.0 + 0.25 * p[1]) + 0.2 * p[0] ** 2


def hill(p: np.ndarray) -> float:
    """A round hill at the origin on a bowl."""
    return 4.0 * np.exp(-(p[0] ** 2 + p[1] ** 2) / (2 * 0.6 ** 2)) + 0.2 * (p[0] ** 2 + p[1] ** 2)
