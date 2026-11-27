"""A reading: the states, strings and transition states of one surface.

:func:`read_landscape` runs the chain for a set of cells of one target on a given grid:

1. bootstrap copies of the pooled surface and the analysed surface with its support
   (:mod:`tps_cofolding.analysis.pooling`);
2. the layers: with independent draws and at least one biased cell, the bins that independent draws reach
   (``"iid-supported"``) and the rest (``"biased only"``); otherwise one layer (``"pooled"``). Heights of the two
   layers are not comparable, so each is analysed on its own and no string crosses between them;
3. per layer (:func:`read_layer`): states (:mod:`tps_cofolding.analysis.states`), their watershed basins, and for
   every pair of neighbouring states the valley route through their two basins, the string with its ends held at
   the two minima and the reading of its profile (:mod:`tps_cofolding.analysis.strings`). A string that leaves
   the layer or passes through a third basin is reported and not used: the path goes through that basin;
4. a saddle found on two strings is kept once.

With one cell the reading is that method's own surface; the pooled reading takes all cells. The result is a
:class:`~tps_cofolding.analysis.documents.Reading` with the surface it was read on.
"""
from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label as _label

from tps_cofolding.analysis.documents import CellSummary, Reading, State, StringPath
from tps_cofolding.analysis.pooling import (
    INDEPENDENT,
    PlaneCell,
    PooledSurface,
    bootstrap_surfaces,
    pooled_surface,
)
from tps_cofolding.analysis.populations import basin_mass, labels_of_samples
from tps_cofolding.analysis.settings import LandscapeSettings
from tps_cofolding.analysis.states import SplineField, find_states, neighbours, watershed
from tps_cofolding.analysis.strings import classify_profile, dedupe_transition_states, relax_string, valley_route

__all__ = ["LAYER_BIASED", "LAYER_INDEPENDENT", "LAYER_POOLED", "LandscapeReading", "read_landscape", "read_layer",
           "read_surface"]

#: Names of the layers of a surface, as stored in the documents.
LAYER_INDEPENDENT = "iid-supported"
LAYER_BIASED = "biased only"
LAYER_POOLED = "pooled"


@dataclass
class LandscapeReading:
    """A reading with the surface it was read on (``surface.labels`` holds the basin of every bin)."""

    document: Reading
    surface: PooledSurface


def read_layer(
    surface: PooledSurface,
    mask: np.ndarray,
    offset: int,
    replicas: Sequence[np.ndarray],
    independent: PlaneCell | None,
    settings: LandscapeSettings = LandscapeSettings(),
) -> tuple[list[State], list[State], list[StringPath], np.ndarray]:
    """States, rejected minima, strings and basin labels of one layer ``mask`` of a surface.

    State ids start at ``offset + 1``. ``replicas`` are the bootstrap surfaces with the zero of ``surface``.
    With the cell of independent draws, every state also gets the number of those draws in its basin.
    """
    F = np.where(mask, surface.F, np.nan)
    fld = SplineField(F, mask, settings.states)
    states, rejected = find_states(surface, mask, fld, replicas, settings)
    for k, st in enumerate(states):
        st.id = offset + k + 1
    lab = watershed(F, mask, [(s.id, tuple(s.bin)) for s in states])
    mass = basin_mass(F, mask, lab, [s.id for s in states])
    draws = labels_of_samples(independent.xy, lab, surface.xe, surface.ye) if independent is not None else None
    for st in states:
        q = tuple(st.bin)
        st.xy = surface.centre(st.u)
        st.F_by_method = {m: (None if not np.isfinite(v[q]) else float(v[q])) for m, v in surface.per_method.items()}
        st.population_pooled = mass[st.id]
        st.iid_count = int((draws == st.id).sum()) if draws is not None else None
    for r in rejected:
        r.xy = surface.centre(r.u)
    by_id = {s.id: s for s in states}
    edges: list[StringPath] = []
    for (a, b), (lev, hb) in sorted(neighbours(F, lab).items(), key=lambda kv: kv[1][0]):
        A, B = by_id[a], by_id[b]
        route = valley_route(np.where(np.isin(lab, (a, b)), F, np.nan), tuple(A.bin), tuple(B.bin), lev, settings.strings)
        phi, fv, it, conv = relax_string(fld, route, (A.u, B.u), settings.strings)
        edge = StringPath(start=a, end=b, boundary_level=lev, boundary_xy=surface.centre(hb), string_iterations=it,
                          string_converged=conv, string_xy=[surface.centre(p) for p in phi], F=fv.tolist(),
                          transition_states=[], rejected_maxima=[], intermediates=[], plateaus=[], s=[])
        edges.append(edge)
        ii = np.clip(np.round(phi).astype(int), 0, np.array(F.shape) - 1)
        labs = lab[ii[:, 0], ii[:, 1]]
        if not mask[ii[:, 0], ii[:, 1]].all():
            edge.valid, edge.why = False, "the string leaves the supported region"
            continue
        others = sorted(set(labs.tolist()) - {a, b, 0})
        if others:
            edge.valid, edge.why = False, f"the string passes through basin {others}"
            continue
        profile = classify_profile(surface.err, fld, phi, fv, replicas, settings)
        for rec in profile.transition_states + profile.rejected_maxima + profile.intermediates:
            rec.xy = surface.centre(rec.u)
            rec.height_above = {str(a): float(rec.F - A.F), str(b): float(rec.F - B.F)}
        edge.s, edge.length_bins = profile.s, profile.length_bins
        edge.transition_states, edge.rejected_maxima = profile.transition_states, profile.rejected_maxima
        edge.intermediates, edge.plateaus = profile.intermediates, profile.plateaus
        edge.valid = True
    return states, rejected, edges, lab


def read_surface(
    surface: PooledSurface,
    replicas_raw: Sequence[np.ndarray],
    cells: Sequence[PlaneCell],
    *,
    target: str = "",
    settings: LandscapeSettings = LandscapeSettings(),
) -> LandscapeReading:
    """The reading of an analysed surface (steps 2 to 4 of the module docstring).

    ``replicas_raw`` are the bootstrap copies as :func:`~tps_cofolding.analysis.pooling.bootstrap_surfaces`
    returns them; each is shifted to the zero of the surface (its value in the lowest bin of the surface, or its
    own minimum where it does not cover that bin). ``cells`` are the cells the surface was pooled from.
    """
    ref = np.unravel_index(np.nanargmin(surface.F), surface.F.shape)
    with warnings.catch_warnings():  # a copy without any covered bin stays nan, without the warning
        warnings.simplefilter("ignore", category=RuntimeWarning)
        replicas = [r - r[ref] if np.isfinite(r[ref]) else r - np.nanmin(r) for r in replicas_raw]
    iid = next((c for c in cells if c.method == INDEPENDENT), None)
    if iid is not None and len(cells) > 1:
        layers = [(LAYER_INDEPENDENT, surface.sup & surface.iid_ok), (LAYER_BIASED, surface.sup & ~surface.iid_ok)]
    else:
        layers = [(LAYER_POOLED, surface.sup)]
    states: list[State] = []
    rejected: list[State] = []
    edges: list[StringPath] = []
    lab = np.zeros(surface.F.shape, dtype=int)
    for name, mask in layers:
        if mask.sum() < 9:
            continue
        st, rj, ed, lb = read_layer(surface, mask, len(states), replicas, iid, settings)
        for x in st + rj + ed:
            x.layer = name
        states, rejected, edges = states + st, rejected + rj, edges + ed
        lab = np.where(lb > 0, lb, lab)
    dedupe_transition_states(edges, settings.strings)
    comp, n_comp = _label(surface.sup, structure=np.ones((3, 3), dtype=int))
    for s in states:
        s.component = int(comp[tuple(s.bin)])
    surface.labels = lab
    document = Reading(
        target=target, cv_x=cells[0].cv_x, cv_y=cells[0].cv_y,
        x=[float(surface.xe[0]), float(surface.xe[-1])], y=[float(surface.ye[0]), float(surface.ye[-1])],
        nb=int(surface.F.shape[0]), settings=settings.as_document(),
        cells=[CellSummary(method=c.method, n=c.n, ess=c.ess, estimator=c.estimator, last_round=int(c.round.max()))
               for c in cells],
        supported_fraction=float(surface.sup.mean()), excluded_bins_by_method=surface.excluded,
        dropped_uncertain_fraction=surface.dropped_uncertain, F_max_supported=float(np.nanmax(surface.F)),
        states=states, rejected_minima=rejected, edges=edges, n_components=int(n_comp),
        disconnected=[[a.id, b.id] for i, a in enumerate(states) for b in states[i + 1:] if a.component != b.component])
    return LandscapeReading(document=document, surface=surface)


def read_landscape(
    cells: Sequence[PlaneCell],
    extent: tuple[np.ndarray, np.ndarray],
    *,
    target: str = "",
    settings: LandscapeSettings = LandscapeSettings(),
) -> LandscapeReading:
    """Pooled surface of ``cells`` on the grid spanned by ``extent = (low, high)``, and its reading.

    Pass one cell for that method's own surface. The extent is an argument because all readings of a target
    share one grid (:func:`~tps_cofolding.analysis.pooling.full_extent` or
    :func:`~tps_cofolding.analysis.pooling.core_extent` of all its cells), whichever cells a reading takes.
    """
    if not cells:
        raise ValueError("no cells to read")
    replicas_raw = bootstrap_surfaces(cells, extent, settings.pooling)
    surface = pooled_surface(cells, extent, replicas_raw, settings.pooling)
    return read_surface(surface, replicas_raw, cells, target=target, settings=settings)
