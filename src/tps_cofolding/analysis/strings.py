"""Paths between minima of a landscape and what is read off them.

**Valley route.** Two bins connect at the *bottleneck level*, the lowest value of ``F`` at which a route of
neighbouring bins joins them (:func:`bottleneck_level`). Among the routes through bins at most ``slack`` above
that level, the valley route minimises ``sum(step length * exp(F / tau))`` (:func:`valley_route`); it starts the
string.

**Zero-temperature string.** ``n_images`` points on a curve, each moved down the gradient of the spline of ``F``,

    ``phi_k <- phi_k - dt * grad F(phi_k)``     (at most ``max_step`` bins per step),

and re-spaced to equal arc length after every step (:func:`resample_equal_arc`), until no image moves more than
``tol``. The curve then follows the gradient everywhere, so it is a minimum-``F`` path, and it crosses ridges at
saddles. :func:`relax_string` holds the two ends at the minima; :func:`free_string` lets them settle.

**Reading the profile** ``F(s)`` along the string (:func:`classify_profile`):

* a local maximum with topographic prominence (:func:`prominence`) of at least ``prom`` is a candidate. It is a
  *transition state* if Newton's method finds a stationary point of the spline within ``refine_bins``, inside the
  support, with one negative Hessian eigenvalue that is resolved (significant curvature, or prominence of at
  least ``prom_errors`` errors), the other eigenvalue not significantly negative (that would be a hill), the
  direction of negative curvature along the string (``|cos| >= align``), the finite-difference Hessian of the
  grid agreeing, and the maximum still standing ``prom`` above its sides in a fraction ``persist`` of the
  bootstrap surfaces (:func:`maximum_persistence`);
* a local minimum is an *intermediate* (a two-dimensional minimum of the spline or not, persistent or not);
* a stretch of at least ``flat_len`` bins of arc length within ``flat_band`` is a *plateau*, unless it belongs to
  the basin of an end state or is the broad top of a barrier holding a transition state.

A saddle of the model's landscape is the least improbable crossing between two states on the plane of the
collective variables. It is not a dynamical transition state: the generative model has no dynamics and the plane
is a projection.
"""
from __future__ import annotations

import heapq
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import gaussian_filter, map_coordinates

from tps_cofolding.analysis.documents import OMIT, Intermediate, Plateau, StringPath, TransitionState
from tps_cofolding.analysis.settings import LandscapeSettings, StringSettings
from tps_cofolding.analysis.states import (
    STEPS,
    SplineField,
    curvatures_agree,
    fd_hessian,
    hollow_persistence,
    significant,
)

__all__ = [
    "NoRoute",
    "StringProfile",
    "bottleneck_level",
    "classify_profile",
    "dedupe_transition_states",
    "free_string",
    "maximum_persistence",
    "prominence",
    "relax_string",
    "resample_equal_arc",
    "valley_route",
]


class NoRoute(KeyError):
    """No route joins the two bins through the allowed bins."""


def bottleneck_level(f: np.ndarray, s: tuple[int, int], g: tuple[int, int]) -> float:
    """The lowest level at which bins ``s`` and ``g`` are connected through finite bins of ``f``.

    The minimax value over eight-connected routes (Dijkstra on the running maximum); ``inf`` if they are not
    connected.
    """
    best = np.full(f.shape, np.inf)
    best[s] = f[s]
    pq = [(f[s], s)]
    while pq:
        v, (j, i) = heapq.heappop(pq)
        if (j, i) == g:
            return float(v)
        if v > best[j, i]:
            continue
        for dj, di in STEPS:
            a, b = j + dj, i + di
            if 0 <= a < f.shape[0] and 0 <= b < f.shape[1] and np.isfinite(f[a, b]):
                w = max(v, f[a, b])
                if w < best[a, b]:
                    best[a, b] = w
                    heapq.heappush(pq, (w, (a, b)))
    return float("inf")


def valley_route(
    f: np.ndarray,
    s: tuple[int, int],
    g: tuple[int, int],
    level: float,
    settings: StringSettings = StringSettings(),
) -> list[tuple[int, int]]:
    """The least-cost route of bins from ``s`` to ``g`` through the finite bins of ``f`` at most ``level + slack``.

    A step between neighbouring bins costs its length times the mean of ``exp(F / tau)`` at its two ends, so the
    route keeps to the valley floor. Raises :class:`NoRoute` when the allowed bins do not join the two.
    """
    tau = settings.tau
    ok = np.isfinite(f) & (f <= level + settings.slack)
    cost = np.full(f.shape, np.inf)
    prev: dict = {}
    cost[s] = 0.0
    pq = [(0.0, s)]
    while pq:
        c, (j, i) = heapq.heappop(pq)
        if (j, i) == g:
            break
        if c > cost[j, i]:
            continue
        for dj, di in STEPS:
            a, b = j + dj, i + di
            if 0 <= a < f.shape[0] and 0 <= b < f.shape[1] and ok[a, b]:
                w = c + np.hypot(dj, di) * 0.5 * (np.exp(f[j, i] / tau) + np.exp(f[a, b] / tau))
                if w < cost[a, b]:
                    cost[a, b] = w
                    prev[(a, b)] = (j, i)
                    heapq.heappush(pq, (w, (a, b)))
    path, k = [g], g
    while k != s:
        if k not in prev:
            raise NoRoute(k)
        k = prev[k]
        path.append(k)
    return path[::-1]


def resample_equal_arc(phi: np.ndarray, n: int) -> np.ndarray:
    """``n`` points at equal arc length along the polyline ``phi`` (``(m, 2)``), ends included."""
    d = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(phi, axis=0).T))])
    u = np.linspace(0.0, d[-1], n)
    return np.column_stack([np.interp(u, d, phi[:, 0]), np.interp(u, d, phi[:, 1])])


def relax_string(
    fld: SplineField,
    route: Sequence[Sequence[float]],
    ends: tuple[Sequence[float], Sequence[float]],
    settings: StringSettings = StringSettings(),
) -> tuple[np.ndarray, np.ndarray, int, bool]:
    """Zero-temperature string on the spline ``fld`` with its two ends held at ``ends``.

    ``route`` (bin coordinates) is the initial curve between the ends. Returns the images, ``F`` on them (the
    spline), the number of iterations and whether the string converged.
    """
    n_images = settings.n_images
    pts = np.vstack([np.asarray(ends[0], float), np.array(route, dtype=float), np.asarray(ends[1], float)])
    phi = resample_equal_arc(pts, n_images)
    hi = np.array([fld.shape[0] - 1, fld.shape[1] - 1], dtype=float)
    it, conv = 0, False
    for it in range(1, settings.max_iters + 1):
        step = -settings.dt * fld.grads(phi)
        n = np.hypot(*step.T)[:, None]
        step = np.where(n > settings.max_step, step * settings.max_step / np.maximum(n, 1e-12), step)
        step[0] = step[-1] = 0.0
        new = resample_equal_arc(np.clip(phi + step, 0.0, hi), n_images)
        moved = float(np.max(np.hypot(*(new - phi).T)))
        phi = new
        if moved < settings.tol:
            conv = True
            break
    return phi, fld.values(phi), it, conv


def free_string(
    f: np.ndarray,
    route: Sequence[Sequence[float]],
    settings: StringSettings = StringSettings(),
) -> tuple[np.ndarray, np.ndarray, int]:
    """Zero-temperature string from a route of bins on the surface ``f``, with free ends.

    Bins without a value are filled with a wall five above the highest value, and the surface is smoothed by
    ``smooth`` bins for the gradient only; the end images are free, so they settle into the two minima. Returns
    the images, ``F`` along them read from the surface itself (bilinear; ``nan`` where a corner bin has no
    value) and the number of iterations.
    """
    ok = np.isfinite(f)
    wall = np.where(ok, f, np.nanmax(f) + 5.0)
    spl = RectBivariateSpline(np.arange(f.shape[0]), np.arange(f.shape[1]), gaussian_filter(wall, settings.smooth))
    phi = resample_equal_arc(np.array(route, dtype=float), settings.n_images)
    hi = np.array(f.shape, dtype=float) - 1.0
    it = 0
    for it in range(1, settings.max_iters + 1):
        g = np.column_stack([spl.ev(phi[:, 0], phi[:, 1], dx=1), spl.ev(phi[:, 0], phi[:, 1], dy=1)])
        step = -settings.dt * g
        norm = np.hypot(*step.T)[:, None]
        step = np.where(norm > settings.max_step, step * settings.max_step / np.maximum(norm, 1e-12), step)
        new = resample_equal_arc(np.clip(phi + step, 0.0, hi), settings.n_images)
        moved = float(np.max(np.hypot(*(new - phi).T)))
        phi = new
        if moved < settings.tol:
            break
    fv = map_coordinates(np.where(ok, f, np.nan), phi.T, order=1, mode="nearest")
    return phi, fv, it


def prominence(fv: np.ndarray, k: int) -> float:
    """Topographic prominence of the local maximum ``k`` of a profile.

    On each side, the lowest point before a higher one (or before the end); the prominence is ``fv[k]`` minus the
    higher of those two lows.
    """
    lows = []
    for rng in (range(k - 1, -1, -1), range(k + 1, len(fv))):
        low = fv[k]
        for j in rng:
            if fv[j] > fv[k]:
                break
            low = min(low, fv[j])
        lows.append(low)
    return float(fv[k] - max(lows))


def maximum_persistence(
    replicas: Sequence[np.ndarray],
    phi: np.ndarray,
    k: int,
    settings: StringSettings = StringSettings(),
) -> float:
    """Fraction of bootstrap surfaces on which the string ``phi`` still has a maximum near image ``k``.

    The copy is read along the string (bilinear); its highest image within ``r_ts`` of ``k`` must be a local
    maximum with prominence of at least ``prom``. A copy that does not cover the whole string does not count.
    """
    hits = 0
    for F in replicas:
        fr = map_coordinates(F, phi.T, order=1, mode="nearest")
        lo, hi = max(1, k - settings.r_ts), min(len(fr) - 1, k + settings.r_ts + 1)
        if not np.isfinite(fr).all():
            continue
        m = lo + int(np.argmax(fr[lo:hi]))
        if fr[m] > fr[m - 1] and fr[m] >= fr[m + 1] and prominence(fr, m) >= settings.prom:
            hits += 1
    return hits / max(len(replicas), 1)


@dataclass
class StringProfile:
    """What :func:`classify_profile` reads off a string.

    Attributes
    ----------
    s :
        Normalised arc length of every image.
    length_bins :
        Length of the string in bins.
    transition_states, rejected_maxima :
        The maxima that passed every test, and those that failed with the reason.
    intermediates :
        Local minima of the profile.
    plateaus :
        Flat stretches.
    """

    s: list[float]
    length_bins: float
    transition_states: list[TransitionState]
    rejected_maxima: list[TransitionState]
    intermediates: list[Intermediate]
    plateaus: list[Plateau]


def classify_profile(
    err: np.ndarray,
    fld: SplineField,
    phi: np.ndarray,
    fv: np.ndarray,
    replicas: Sequence[np.ndarray],
    settings: LandscapeSettings = LandscapeSettings(),
) -> StringProfile:
    """Transition states, intermediates and plateaus of the string ``phi`` with profile ``fv`` on ``fld``.

    ``err`` is the statistical error of ``F`` per bin (``nan`` outside the support). ``replicas`` are bootstrap
    surfaces with the zero of the surface; with none (an empty sequence) persistence is not tested and is
    reported as ``None``, which is how readings of single methods are compared across methods instead.
    """
    g, st = settings.strings, settings.states
    n0, n1 = fld.shape
    tang = np.gradient(phi, axis=0)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(phi, axis=0).T))])
    Fg = np.where(fld.sup, fld.F, np.nan)
    ts: list[TransitionState] = []
    rej: list[TransitionState] = []
    inter: list[Intermediate] = []
    for k in range(1, len(fv) - 1):
        if fv[k] > fv[k - 1] and fv[k] >= fv[k + 1]:
            prom = prominence(fv, k)
            if prom < g.prom:
                continue
            p, conv = fld.newton(phi[k])
            ev, evec = np.linalg.eigh(fld.hess(p))
            t = tang[k] / max(np.hypot(*tang[k]), 1e-12)
            cos = float(abs(evec[:, 0] @ t))
            fd = np.linalg.eigvalsh(fd_hessian(Fg, p))
            i, j = int(round(p[0])), int(round(p[1]))
            e = float(err[i, j]) if 0 <= i < n0 and 0 <= j < n1 and np.isfinite(err[i, j]) else float("nan")
            rec = TransitionState(k=k, s=float(s[k] / s[-1]), u=[float(p[0]), float(p[1])], u_string=phi[k].tolist(),
                                  F=fld.f(p), F_string=float(fv[k]), prominence=prom, eig=ev.tolist(), eig_fd=fd.tolist(),
                                  cos_neg_to_tangent=cos, err=e, moved_bins=float(np.hypot(*(p - phi[k]))))
            why = []
            if not conv or rec.moved_bins > st.refine_bins:
                why.append(f"no stationary point within {st.refine_bins:g} bins")
            elif not fld.supported(p, 1):
                why.append("on or outside the edge of the support")
            # along the path: negative curvature, resolved either locally (|lambda| sigma^2 / 2 >= curv_z err) or
            # by the maximum's prominence on the string (>= prom_errors err), which measures the same descent on
            # both sides over more than one kernel width
            elif not np.isfinite(e) or not (ev[0] < 0 and (significant(ev[0], e, settings) or prom >= g.prom_errors * e)):
                why.append(f"no resolved negative curvature ({ev[0]:.3g} against err {e:.2f}, prominence {prom:.2f})")
            elif ev[1] < 0 and significant(ev[1], e, settings):
                why.append(f"a hill, not a saddle: both curvatures significantly negative ({ev[0]:.3g}, {ev[1]:.3g})")
            elif cos < g.align:
                why.append(f"negative curvature not along the path (|cos| {cos:.2f})")
            elif not curvatures_agree(ev, fd, e, settings):
                why.append(f"finite-difference Hessian disagrees ({fd[0]:.3g}, {fd[1]:.3g})")
            elif prom < g.prom_errors * e:
                why.append(f"prominence {prom:.2f} below twice the error {e:.2f}")
            if not why and (not significant(ev[1], e, settings) or not significant(fd[1], e, settings)):
                rec.note = f"flat ridge: curvature across the path within the noise ({ev[1]:.3g}, {fd[1]:.3g})"
            if not why:
                rec.persistence = maximum_persistence(replicas, phi, k, g) if replicas else None
                if replicas and rec.persistence < st.persist:
                    why.append(f"present in only {rec.persistence:.0%} of {settings.pooling.n_boot} bootstrap surfaces")
            if why:
                rec.why = "; ".join(why)
                rej.append(rec)
            else:
                ts.append(rec)
        elif fv[k] < fv[k - 1] and fv[k] <= fv[k + 1]:
            p, conv = fld.newton(phi[k])
            ev = np.linalg.eigvalsh(fld.hess(p))
            if replicas:
                persistence = (hollow_persistence(replicas, (int(round(p[0])), int(round(p[1]))), fld.sup,
                                                  np.where(fld.sup, fld.F, np.nan), st) if conv else 0.0)
            else:
                persistence = None
            inter.append(Intermediate(
                k=k, s=float(s[k] / s[-1]), u=[float(p[0]), float(p[1])], F=fld.f(p) if conv else float(fv[k]),
                is_2d_minimum=bool(conv and (ev > 0).all() and np.hypot(*(p - phi[k])) <= st.refine_bins),
                persistence=persistence))
    plateaus: list[Plateau] = []
    k = 1
    while k < len(fv) - 1:
        e = k
        while e + 1 < len(fv) - 1 and np.nanmax(fv[k:e + 2]) - np.nanmin(fv[k:e + 2]) <= g.flat_band:
            e += 1
        if s[e] - s[k] >= g.flat_len:
            plateaus.append(Plateau(k0=k, k1=e, s0=float(s[k] / s[-1]), s1=float(s[e] / s[-1]),
                                    F_mean=float(fv[k:e + 1].mean()), length_bins=float(s[e] - s[k])))
            k = e + 1
        else:
            k += 1
    # a plateau that is part of an end state's basin is not flat land, nor is the broad top of a barrier holding a
    # transition state
    plateaus = [pl for pl in plateaus if pl.F_mean - min(fv[0], fv[-1]) > g.flat_band and pl.k0 > 1
                and pl.k1 < len(fv) - 2 and not any(pl.k0 <= r.k <= pl.k1 for r in ts)]
    return StringProfile(s=(s / s[-1]).tolist(), length_bins=float(s[-1]), transition_states=ts, rejected_maxima=rej,
                         intermediates=inter, plateaus=plateaus)


def dedupe_transition_states(edges: Sequence[StringPath], settings: StringSettings = StringSettings()) -> None:
    """Keep a saddle found on two strings once, in place.

    Transition states of different strings whose refined points lie within ``dedupe_bins`` are the same saddle;
    it stays on the first string and becomes a rejected maximum of the others.
    """
    seen: list[tuple[str, list[float]]] = []
    for e in edges:
        if e.transition_states is OMIT:
            continue
        keep = []
        for ts in e.transition_states:
            dup = next((d for d in seen if np.hypot(ts.u[0] - d[1][0], ts.u[1] - d[1][1]) <= settings.dedupe_bins), None)
            if dup is None:
                seen.append((f"{e.start}-{e.end}", ts.u))
                keep.append(ts)
            else:
                ts.why = f"the same saddle as on edge {dup[0]}"
                e.rejected_maxima.append(ts)
        e.transition_states = keep
