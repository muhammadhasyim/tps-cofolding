"""Strings to the shallow hollows of a landscape.

The consensus of the methods' readings (:mod:`tps_cofolding.analysis.consensus`) keeps a hollow that several
methods reproduce, but merges it into a deeper state when the ridge between the two lies below the merge level.
Such a hollow is listed under ``shallow_hollows`` and no string reaches it. :func:`connect_shallow_hollows`
connects every hollow that enough methods reproduce in the way a reading connects two states
(:func:`tps_cofolding.analysis.readings.read_layer`):

* the merged surface is divided into the watershed basins of the states and of the hollow;
* the hollow is joined to the neighbour reached at the lowest level of their common boundary, by the valley
  route through the two basins relaxed into a zero-temperature string with its ends held;
* a string that does not converge, leaves the support or passes through a third basin is not used;
* the hollow is kept only if the top of the string lies inside it and stands at least ``min_ridge`` above the
  higher end; otherwise it is flat land and stays merged;
* the maxima of the string go through the tests of a transition state; one that lies below either end, or
  within ``same_saddle_bins`` of a saddle already on another string, is a rejected maximum.

A hollow that passes becomes a state marked ``shallow`` and ``promoted_hollow``, without a chance of its own (its
basin belongs to the state it had merged into), and the string to it an edge marked ``to_shallow_hollow`` that
also carries the height of the ridge on the merged surface and on every method's own surface. The input document
is not changed; the document before the hollows were connected is what the consensus wrote.
"""
from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import map_coordinates

from tps_cofolding.analysis.documents import Consensus, plain
from tps_cofolding.analysis.pooling import PooledSurface
from tps_cofolding.analysis.settings import HollowSettings, LandscapeSettings
from tps_cofolding.analysis.states import SplineField, neighbours, watershed
from tps_cofolding.analysis.strings import classify_profile, relax_string, valley_route

__all__ = ["HollowOutcome", "connect_shallow_hollows"]


@dataclass
class HollowOutcome:
    """What became of one reproduced hollow.

    Attributes
    ----------
    xy :
        Where the hollow lies on the plane.
    methods :
        The methods that reproduce it.
    state :
        The id of the state it became (``None`` when it stayed merged).
    joined_to :
        The state its string starts from.
    why :
        Why it stayed merged.
    """

    xy: list[float]
    methods: list[str]
    state: int | None = None
    joined_to: int | None = None
    why: str | None = None


def _bin(u: np.ndarray, n: int) -> tuple[int, int]:
    return tuple(int(np.clip(round(float(v)), 0, n - 1)) for v in u)  # type: ignore[return-value]


def connect_shallow_hollows(
    document: Consensus | Mapping[str, Any],
    surface: PooledSurface,
    settings: LandscapeSettings = LandscapeSettings(),
    hollows: HollowSettings = HollowSettings(),
) -> tuple[Consensus, list[HollowOutcome]]:
    """The consensus ``document`` with a string to every reproduced shallow hollow of its merged ``surface``.

    Returns the new document and, for every hollow that at least ``min_methods`` methods reproduce, what became
    of it.
    """
    doc = copy.deepcopy(plain(document) if isinstance(document, Consensus) else dict(document))
    wanted = [h for h in doc.get("shallow_hollows", []) if len(h.get("methods", [])) >= hollows.min_methods]
    outcomes: list[HollowOutcome] = []
    if not wanted:
        return Consensus.from_dict(doc), outcomes
    nb = surface.F.shape[0]
    sup = surface.sup.astype(bool)
    F = np.where(sup, surface.F, np.nan)
    fld = SplineField(F, sup, settings.states)
    saddles = [surface.bin_coordinates(ts["xy"]) for e in doc["edges"] for ts in e.get("transition_states", [])]
    new_id = max(st["id"] for st in doc["states"]) + 1
    for h in wanted:
        out = HollowOutcome(xy=list(h["xy"]), methods=list(h["methods"]))
        outcomes.append(out)
        uh = surface.bin_coordinates(h["xy"])
        if any(np.hypot(*(surface.bin_coordinates(st["xy"]) - uh)) <= hollows.same_state_bins for st in doc["states"]):
            out.why = "already a state"
            continue
        seeds = [(int(st["id"]), _bin(surface.bin_coordinates(st["xy"]), nb)) for st in doc["states"]]
        seeds.append((new_id, _bin(uh, nb)))
        seeds = [s for s in seeds if sup[s[1]]]
        if not any(i == new_id for i, _q in seeds):
            out.why = "outside the merged support"
            continue
        lab = watershed(F, sup, seeds)
        around = sorted(((lev, hb, (a if b == new_id else b)) for (a, b), (lev, hb) in neighbours(F, lab).items()
                         if new_id in (a, b)), key=lambda x: x[0])
        if not around:
            out.why = "no neighbouring basin"
            continue
        lev, _hb, other = around[0]
        other = int(other)
        target = next(st for st in doc["states"] if st["id"] == other)
        ua = surface.bin_coordinates(target["xy"])
        route = valley_route(np.where(np.isin(lab, (other, new_id)), F, np.nan), _bin(ua, nb), _bin(uh, nb), lev,
                             settings.strings)
        phi, fv, iterations, converged = relax_string(fld, route, (ua, uh), settings.strings)
        ii = np.clip(np.round(phi).astype(int), 0, nb - 1)
        labs = lab[ii[:, 0], ii[:, 1]]
        inside = bool(sup[ii[:, 0], ii[:, 1]].all())
        others = sorted(set(labs.tolist()) - {other, new_id, 0})
        kmax = int(np.argmax(fv))
        ridge = float(fv[kmax] - max(fv[0], fv[-1]))
        why = []
        if not converged:
            why.append("string not converged")
        if not inside:
            why.append("the string leaves the supported region")
        if others:
            why.append(f"the string passes through basin {others}")
        if not (0 < kmax < len(fv) - 1) or ridge < hollows.min_ridge:
            why.append(f"the string's top is only {ridge:.2f} above its higher end (flat land, not a hollow)")
        if why:
            out.why = "; ".join(why)
            continue
        profile = classify_profile(surface.err, fld, phi, fv, [], settings)
        for rec in profile.transition_states + profile.rejected_maxima + profile.intermediates:
            rec.xy = surface.centre(rec.u)
            rec.height_above = {str(other): float(rec.F - fv[0]), str(new_id): float(rec.F - fv[-1])}
        kept = []
        for ts in profile.transition_states:
            if min(ts.height_above.values()) <= 0:
                ts.why = "below one of its end states"
                profile.rejected_maxima.append(ts)
            elif any(np.hypot(*(np.array(ts.u) - u0)) <= hollows.same_saddle_bins for u0 in saddles):
                ts.why = "the saddle of another string"
                profile.rejected_maxima.append(ts)
            else:
                kept.append(ts)
        for r in profile.intermediates:
            r.persistence = 0.0 if r.persistence is None else r.persistence  # no bootstrap surfaces here
        by_method = {}
        for m, own in surface.per_method.items():
            fm = map_coordinates(own, phi.T, order=1, mode="nearest")
            if np.isfinite(fm).all():
                by_method[m] = {"from": float(fm[0]), "to": float(fm[-1]), "ridge": float(fm.max()),
                                "above_from": float(fm.max() - fm[0]), "above_to": float(fm.max() - fm[-1])}
        values = h.get("F_by_method")
        doc["states"].append({
            "id": new_id, "u": uh.tolist(), "xy": h["xy"], "F": float(fv[-1]), "F_by_method": values,
            "F_range": [min(values.values()), max(values.values())] if values else None, "methods": h["methods"],
            "layer": target.get("layer"), "iid_count": None, "population_pooled": 0.0, "shallow": True,
            "promoted_hollow": True, "barrier_to_merge": h.get("barrier_to_merge"), "scale": "full"})
        doc["edges"].append({
            "from": other, "to": new_id, "valid": True, "reading": "merged surface", "readings": h["methods"],
            "boundary_level": float(lev), "string_xy": [surface.centre(q) for q in phi], "F": fv.tolist(),
            "s": profile.s, "string_converged": bool(converged), "string_iterations": int(iterations),
            "transition_states": [plain(ts) for ts in kept],
            "rejected_maxima": [plain(r) for r in profile.rejected_maxima],
            "intermediates": [plain(r) for r in profile.intermediates],
            "plateaus": [plain(p) for p in profile.plateaus],
            "ridge": {"F": float(fv[kmax]), "s": profile.s[kmax], "xy": surface.centre(phi[kmax]),
                      "above_from": float(fv[kmax] - fv[0]), "above_to": float(fv[kmax] - fv[-1])},
            "ridge_by_method": by_method, "to_shallow_hollow": True, "scale": "full"})
        saddles += [np.array(ts.u) for ts in kept]
        out.state, out.joined_to = new_id, other
        new_id += 1
    return Consensus.from_dict(doc), outcomes
