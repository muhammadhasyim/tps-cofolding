"""States and transition states that the sampling methods reproduce.

Pooling every method into one surface hides minima whose heights the methods disagree about: in rare regions the
methods' ``F`` can differ by several units in either direction while the positions of the minima agree. A feature
that independent samplers reproduce at the same place is real; its height is uncertain and is reported as the
range over them. :func:`consensus` therefore works on each method's own reading
(:func:`~tps_cofolding.analysis.readings.read_landscape` with one cell), all on one grid.

Rules (distances in bins):

* **candidates** of a method (:func:`candidates`): grid minima of its surface that Newton's method refines within
  ``refine_bins`` to a point where the spline and the finite-difference Hessians are positive definite, at least
  ``shallow_min`` below the level joining a deeper candidate (``merge`` below: a *deep* candidate), with
  ``cand_ess`` effective samples and off the edge of the support. The states of the *reference* reading, which
  passed more (bootstrap persistence), are candidates too. The reference is the reading of independent draws, or
  the only reading of a target sampled by one method;
* a **state** is a cluster of candidates of different methods within ``r_c`` (:func:`cluster`), accepted if two
  methods hold it deep, or if the reference holds it as a state of its own reading (an unbiased sampler alone
  suffices), or if ``shallow_methods`` methods reproduce it (then a *shallow* state unless deep). The lowest
  point of a detached island that one method alone reaches is not a state: no surface joins it to the rest, so no
  barrier can be measured;
* **merge rule**: two accepted states whose barrier, as the median over the methods holding both, is below
  ``merge`` are one state (the one more methods hold, then the lower). A merged hollow that ``shallow_methods``
  methods reproduce is listed as a shallow hollow;
* **strings**: on each method's surface, the watershed of the accepted states it holds gives neighbouring pairs;
  the string between them and its candidate transition states follow
  :mod:`tps_cofolding.analysis.strings`, with reproduction across methods in place of bootstrap persistence;
* a **transition state** (or an intermediate) is a cluster of the methods' candidates, accepted by the same rule
  (two methods, or the reference reading's own). It must lie on the string shown for its pair, above both end
  states, and where samples are: a maximum in a gap of the plane that fewer than ``raw_min`` samples occupy is
  the smoothing kernel joining the two sides, not a saddle;
* **heights** above the two states are taken within each method (same zero) and reported as a range; the value
  shown is that of the independent draws where they hold the feature, else the median;
* **chances**: a state's ``population_pooled`` is the share of the independent draws in its basin on the reading
  of the independent draws; where there are none, the share of ``exp(-F)`` in its basin on the pooled surface
  (``population_basin``, always given).

:func:`merge_scales` combines the consensus on the full grid with that on the core view.

The algorithms here work on the plain form of the documents (dictionaries, as stored); the results are
:class:`~tps_cofolding.analysis.documents.Consensus` records.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from tps_cofolding.analysis.documents import Consensus, Reading, plain
from tps_cofolding.analysis.pooling import INDEPENDENT, PooledSurface
from tps_cofolding.analysis.populations import basin_mass
from tps_cofolding.analysis.settings import LandscapeSettings
from tps_cofolding.analysis.states import SplineField, fd_hessian, grid_minima, minimax_level, neighbours, watershed
from tps_cofolding.analysis.strings import NoRoute, classify_profile, relax_string, valley_route

__all__ = ["candidates", "cluster", "consensus", "merge_scales"]


def _dist(u, v) -> float:
    return float(np.hypot(u[0] - v[0], u[1] - v[1]))


def _xy(doc: Mapping[str, Any], u) -> list[float]:
    nb = doc["nb"]
    dx, dy = (doc["x"][1] - doc["x"][0]) / nb, (doc["y"][1] - doc["y"][0]) / nb
    return [float(doc["x"][0] + (u[0] + 0.5) * dx), float(doc["y"][0] + (u[1] + 0.5) * dy)]


def _document(reading: Reading | Mapping[str, Any]) -> dict[str, Any]:
    return plain(reading) if isinstance(reading, Reading) else dict(reading)


def candidates(surface: PooledSurface, settings: LandscapeSettings = LandscapeSettings()) -> list[dict[str, Any]]:
    """Candidate minima of one method's surface (see the module rules), from the lowest up.

    Each is a dictionary with its ``bin``, refined position ``u``, ``F`` there, ``depth`` below the level joining
    a deeper candidate, effective samples ``ess`` and whether it is ``deep`` (``depth >= merge``).
    """
    st, cs = settings.states, settings.consensus
    F, sup, ess = surface.F, surface.sup.astype(bool), surface.ess
    fld = SplineField(F, sup, st)
    Fg = np.where(sup, F, np.nan)
    out: list[dict[str, Any]] = []
    for q in grid_minima(F, sup, sup):
        p, conv = fld.newton(np.array(q, dtype=float))
        if not conv or _dist(p, q) > st.refine_bins or not fld.supported(q, 1) or ess[q] < cs.cand_ess:
            continue
        if not (np.linalg.eigvalsh(fld.hess(p)) > 0).all() or not (np.linalg.eigvalsh(fd_hessian(Fg, p)) > 0).all():
            continue
        deeper = {tuple(c["bin"]) for c in out}
        depth = minimax_level(F, sup, q, deeper) - float(F[q]) if deeper else float("inf")
        if depth < cs.shallow_min:
            continue
        out.append({"bin": [int(q[0]), int(q[1])], "u": [float(p[0]), float(p[1])], "F": fld.f(p), "depth": depth,
                    "ess": float(ess[q]), "deep": bool(depth >= st.merge)})
    return out


def cluster(items: Sequence[tuple[str, dict[str, Any]]], r_c: float, seed_first: str = INDEPENDENT) -> list[dict[str, Any]]:
    """Group records of different methods that lie within ``r_c`` bins.

    ``items`` are ``(method, record)`` pairs; a record has a position ``u`` and a value ``F``. The records are
    taken with those of ``seed_first`` first and then from the lowest ``F`` up; each joins the first cluster
    within ``r_c`` of that cluster's first record that has none of its method yet, or starts a new one. A cluster
    is ``{"u": position of its first record, "by": {method: record}}``.
    """
    out: list[dict[str, Any]] = []
    for m, r in sorted(items, key=lambda x: (x[0] != seed_first, x[1]["F"])):
        c = next((c for c in out if _dist(c["u"], r["u"]) <= r_c and m not in c["by"]), None)
        if c is None:
            out.append({"u": list(r["u"]), "by": {m: r}})
        else:
            c["by"][m] = r
    return out


def consensus(
    pooled: Reading | Mapping[str, Any],
    pooled_surface: PooledSurface,
    readings: Mapping[str, Reading | Mapping[str, Any]],
    surfaces: Mapping[str, PooledSurface],
    samples: Sequence[np.ndarray],
    *,
    core_scale: bool = False,
    settings: LandscapeSettings = LandscapeSettings(),
) -> Consensus:
    """The states, strings and transition states that the methods' readings agree on, at one scale.

    Parameters
    ----------
    pooled, pooled_surface :
        The pooled reading of all cells and its surface (for the grid, the cells and the basin masses).
    readings, surfaces :
        Per method, its own reading and surface, all on the grid of the pooled one. The order of the methods
        breaks ties (which reading is the reference when there is one reading only, which string is shown), so
        keep it fixed.
    samples :
        ``(n, 2)`` positions of the raw samples of every cell, for the test that a transition state lies where
        samples are.
    core_scale :
        On the core view a gap between narrow basins can be an unsampled strip of fine bins, so detached islands
        are not judged here but when the scales are merged (:func:`merge_scales`).
    """
    st, cs = settings.states, settings.consensus
    r_c = cs.r_c
    pooled = _document(pooled)
    reads = {m: _document(r) for m, r in readings.items()}
    surf = dict(surfaces)
    # the reference reading whose own (bootstrap-persistent) features suffice alone: that of the independent
    # draws, or the only reading of a target sampled by one method
    REF = INDEPENDENT if INDEPENDENT in reads else (next(iter(reads)) if len(reads) == 1 else None)
    strict_ref = reads[REF]["states"] if REF else []
    # ---- states
    cand = {m: candidates(R, settings) for m, R in surf.items()}
    for s in strict_ref:  # the reference reading's states are candidates too (they passed more)
        if not any(_dist(c["u"], s["u"]) <= 1.0 for c in cand.get(REF, [])):
            cand.setdefault(REF, []).append({"bin": s["bin"], "u": s["u"], "F": s["F"], "depth": s["depth"],
                                             "ess": s.get("ess_bin", 0)})
    clusters = cluster([(m, c) for m, cc in cand.items() for c in cc], r_c, seed_first=REF or INDEPENDENT)

    def ref_state_near(u) -> bool:
        return any(_dist(s["u"], u) <= r_c for s in strict_ref)

    def deep_ok(c) -> bool:
        deep = {m for m, r in c["by"].items() if r.get("deep", True)}
        return len(deep) >= 2 or (REF in c["by"] and ref_state_near(c["by"][REF]["u"]))

    def island(c) -> bool:
        # the lowest point of a detached island of the sampled region that only one method reaches: no surface
        # joins it to the rest, so no barrier can be measured, and no second estimate confirms it. An island that
        # several methods resolve at the same point is a state
        return (all(not np.isfinite(r["depth"]) for r in c["by"].values())
                and min(r["F"] for r in c["by"].values()) > cs.island_level and len(c["by"]) < 2)

    def accepted(c) -> bool:
        return (deep_ok(c) or len(c["by"]) >= cs.shallow_methods) and (core_scale or not island(c))

    acc = [c for c in clusters if accepted(c)]
    # the merge rule between accepted states: two states whose barrier, on the methods holding both, is below
    # ``merge`` (median over those methods) are one state (the one more methods hold, then the lower)
    shallow = []
    merged = True
    while merged:
        merged = False
        for i in range(len(acc)):
            for j in range(i + 1, len(acc)):
                ci, cj = acc[i], acc[j]
                # the barrier on the methods that hold both; when none does (two readings of one basin, each by
                # different methods), on the methods that hold either and cover both positions, the other state
                # taken at its cluster centre (on a slope into the first state its barrier is about zero)
                both = set(ci["by"]) & set(cj["by"])
                bars = []
                for m in (both or set(ci["by"]) | set(cj["by"])):
                    F, sup = surf[m].F, surf[m].sup.astype(bool)

                    def at(c, m=m):
                        r = c["by"].get(m)
                        return tuple(r["bin"]) if r else (int(round(c["u"][0])), int(round(c["u"][1])))

                    qi, qj = at(ci), at(cj)
                    if not (sup[qi] and sup[qj]):
                        continue
                    lev = minimax_level(F, sup, qi, {qj})
                    bars.append(lev - max(F[qi], F[qj]))
                if bars and float(np.median(bars)) < st.merge:
                    keep, drop = sorted((ci, cj), key=lambda c: (-len(c["by"]), min(r["F"] for r in c["by"].values())))
                    if both and len(drop["by"]) >= cs.shallow_methods:  # a hollow several methods reproduce: shown, not a state
                        shallow.append({"u": drop["u"], "methods": sorted(drop["by"]),
                                        "F_by_method": {m: float(r["F"]) for m, r in drop["by"].items()},
                                        "barrier_to_merge": float(np.median(bars)), "merged_into_u": keep["u"]})
                    keep.setdefault("merged", []).append(drop["u"])
                    if not both:  # two readings of one basin: the merged state carries both (independent draws first)
                        for m, r in drop["by"].items():
                            keep["by"].setdefault(m, r)
                        if INDEPENDENT in drop["by"]:
                            keep["u"] = list(drop["by"][INDEPENDENT]["u"])
                    acc.remove(drop)
                    merged = True
                    break
            if merged:
                break

    def value(by: dict) -> float:
        return float(by[INDEPENDENT]["F"]) if INDEPENDENT in by else float(np.median([r["F"] for r in by.values()]))

    acc.sort(key=lambda c: value(c["by"]))
    states = []
    iid_tot = sum(c["n"] for c in pooled["cells"] if c["method"] == INDEPENDENT)
    for k, c in enumerate(acc):
        by = c["by"]
        u = (by[INDEPENDENT]["u"] if INDEPENDENT in by
             else [float(np.median([r["u"][d] for r in by.values()])) for d in (0, 1)])
        Fs = {m: float(r["F"]) for m, r in by.items()}
        iid_count = None
        if INDEPENDENT in reads:  # the independent draws in this state's basin on their own reading
            near = min(reads[INDEPENDENT]["states"], key=lambda s: _dist(s["u"], u), default=None)
            if near is not None and _dist(near["u"], u) <= r_c:
                iid_count = near.get("iid_count")
        states.append({"id": k + 1, "u": u, "bin": [int(round(u[0])), int(round(u[1]))], "xy": _xy(pooled, u),
                       "F": value(by), "F_by_method": Fs, "F_range": [min(Fs.values()), max(Fs.values())],
                       "methods": sorted(Fs), "layer": "iid-supported" if INDEPENDENT in by else "biased consensus",
                       "iid_count": iid_count if iid_count is not None else (0 if iid_tot else None),
                       "population_pooled": (iid_count / iid_tot) if (iid_count and iid_tot) else float(np.exp(-value(by))),
                       "depth": min(r["depth"] for r in by.values()),
                       "depth_range": [min(r["depth"] for r in by.values()), max(r["depth"] for r in by.values())],
                       "shallow": not deep_ok(c)})
    # basin chances where no count of independent draws exists: the mass of each state's watershed basin on the
    # pooled surface (every supported bin goes to the state it drains to)
    Fp, supp = pooled_surface.F, pooled_surface.sup.astype(bool)
    lab = watershed(np.where(supp, Fp, np.nan), supp, [(s["id"], tuple(s["bin"])) for s in states])
    mass = basin_mass(Fp, supp, lab, [s["id"] for s in states], from_minimum=True)
    for s in states:
        s["population_basin"] = mass[s["id"]]
        if not (s["iid_count"] and iid_tot):
            s["population_pooled"] = s["population_basin"]
    rejected = [{"xy": _xy(pooled, c["u"]), "u": c["u"], "F": min(r["F"] for r in c["by"].values()),
                 "methods": sorted(c["by"]),
                 "why": "the lowest point of a detached island (no barrier to measure)" if island(c)
                 else f"a candidate of {', '.join(sorted(c['by']))} only"}
                for c in clusters if not accepted(c)]
    # ---- strings per method between the accepted states it holds
    per_pair: dict = {}
    for m, R in surf.items():
        held = []
        for s in states:
            if m in s["methods"]:
                cu = next(r["u"] for mm, r in acc[s["id"] - 1]["by"].items() if mm == m)
                held.append({"id": s["id"], "bin": [int(round(cu[0])), int(round(cu[1]))], "u": cu})
        if len(held) < 2:
            continue
        F, sup = R.F, R.sup.astype(bool)
        Fm = np.where(sup, F, np.nan)
        fld = SplineField(Fm, sup, st)
        lab_m = watershed(Fm, sup, [(h["id"], tuple(h["bin"])) for h in held])
        for (a, b), (lev, _hb) in neighbours(Fm, lab_m).items():
            Ha = next(h for h in held if h["id"] == a)
            Hb = next(h for h in held if h["id"] == b)
            try:
                route = valley_route(np.where(np.isin(lab_m, (a, b)), F, np.nan), tuple(Ha["bin"]), tuple(Hb["bin"]),
                                     lev, settings.strings)
            except NoRoute:
                continue
            phi, fv, _it, conv = relax_string(fld, route, (Ha["u"], Hb["u"]), settings.strings)
            ii = np.clip(np.round(phi).astype(int), 0, np.array(F.shape) - 1)
            if not sup[ii[:, 0], ii[:, 1]].all() or set(lab_m[ii[:, 0], ii[:, 1]].tolist()) - {a, b, 0}:
                continue
            profile = classify_profile(R.err, fld, phi, fv, [], settings)
            ts = [plain(x) for x in profile.transition_states]
            inter = [plain(x) for x in profile.intermediates]
            for rec in ts + inter:
                rec["xy"] = _xy(pooled, rec["u"])
            per_pair.setdefault((min(a, b), max(a, b)), []).append(
                {"m": m, "from": a, "to": b, "phi": phi, "F": fv, "xy": [_xy(pooled, p) for p in phi], "conv": conv,
                 "ts": ts, "inter": [x for x in inter if x["is_2d_minimum"]],
                 "plateaus": [plain(x) for x in profile.plateaus], "Fa": float(fld.f(Ha["u"])), "Fb": float(fld.f(Hb["u"]))})
    strict_ref_ts = ([ts for e in reads.get(REF, {}).get("edges", []) for ts in e.get("transition_states", [])]
                     if REF else [])
    # transition states are clustered across all pairs: a method that does not resolve a state crosses the same
    # saddle on a string between other states
    tsc_all = cluster([(r["m"], {**ts, "_pair": pair}) for pair, lst in per_pair.items() for r in lst for ts in r["ts"]],
                      r_c, seed_first=REF or INDEPENDENT)
    gbx, gby = (pooled["x"][1] - pooled["x"][0]) / pooled["nb"], (pooled["y"][1] - pooled["y"][0]) / pooled["nb"]
    edges = []
    for (A_, B_), lst in sorted(per_pair.items()):
        def acc_feature(c, strict):
            ms = set(c["by"])
            return len(ms) >= 2 or (REF in ms and any(_dist(x["u"], c["by"][REF]["u"]) <= r_c for x in strict))

        tsc = [c for c in tsc_all if any(r["_pair"] == (A_, B_) for r in c["by"].values())]
        ts_ok = [c for c in tsc if acc_feature(c, strict_ref_ts)]
        strict_inter = [x for e in reads.get(REF, {}).get("edges", []) for x in e.get("intermediates", [])
                        if x.get("is_2d_minimum") and (x.get("persistence") or 0) >= st.persist]
        itc = cluster([(r["m"], x) for r in lst for x in r["inter"]], r_c)
        it_ok = [c for c in itc if acc_feature(c, strict_inter)]
        # the string shown: that of the independent draws when they have this path, else the reading with the
        # most accepted features
        score = {id(r): sum(1 for c in ts_ok + it_ok if r["m"] in c["by"]) for r in lst}
        r0 = sorted(lst, key=lambda r: (r["m"] != INDEPENDENT, -score[id(r)]))[0]
        a0, b0 = int(r0["from"]), int(r0["to"])
        Pu = np.array(r0["phi"])
        s_arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(Pu, axis=0).T))])
        s_arc = s_arc / s_arc[-1] if s_arc[-1] > 0 else s_arc
        Fa = {r["m"]: (r["Fa"] if r["from"] == a0 else r["Fb"]) for r in lst}
        Fb = {r["m"]: (r["Fb"] if r["from"] == a0 else r["Fa"]) for r in lst}

        def place(c, r0=r0, Pu=Pu, Fa=Fa, Fb=Fb):
            ref = c["by"].get(r0["m"]) or c["by"].get(INDEPENDENT) or next(iter(c["by"].values()))
            k = int(np.argmin([_dist(p, ref["u"]) for p in Pu]))
            Fs = {m: float(r["F"]) for m, r in c["by"].items()}
            hA = {m: Fs[m] - Fa[m] for m in Fs if m in Fa}
            hB = {m: Fs[m] - Fb[m] for m in Fs if m in Fb}

            def pick(h):
                return h.get(INDEPENDENT, float(np.median(list(h.values())))) if h else float("nan")

            return ref, k, Fs, hA, hB, pick

        tss = []
        for c in ts_ok:
            ref, k, Fs, hA, hB, pick = place(c)
            if _dist(Pu[k], ref["u"]) > r_c:  # a saddle reproduced elsewhere, not on this pair's string
                continue
            tss.append({"xy": _xy(pooled, ref["u"]), "u": ref["u"], "k": k, "s": float(s_arc[k]),
                        "F": Fs.get(INDEPENDENT, float(np.median(list(Fs.values())))), "F_string": float(r0["F"][k]),
                        "F_by_method": Fs, "F_range": [min(Fs.values()), max(Fs.values())], "methods": sorted(Fs),
                        "eig": ref.get("eig"), "eig_fd": ref.get("eig_fd"), "cos_neg_to_tangent": ref.get("cos_neg_to_tangent"),
                        "note": ref.get("note"), "height_above": {str(a0): pick(hA), str(b0): pick(hB)},
                        "height_range": {str(a0): [min(hA.values()), max(hA.values())] if hA else None,
                                         str(b0): [min(hB.values()), max(hB.values())] if hB else None}})
        inter = []
        for c in it_ok:
            ref, k, Fs, _hA, _hB, _p = place(c)
            inter.append({"xy": _xy(pooled, ref["u"]), "u": ref["u"], "k": k, "s": float(s_arc[k]),
                          "F": Fs.get(INDEPENDENT, float(np.median(list(Fs.values())))), "F_by_method": Fs,
                          "methods": sorted(Fs), "is_2d_minimum": True, "persistence": 1.0})
        # one intermediate per stretch of the string between transition states (the lowest; the others are the
        # same flat land read by another method a few bins away)
        cuts = [0.0] + sorted(x["s"] for x in tss) + [1.0]
        inter = [min(seg, key=lambda r: r["F"]) for seg in
                 ([x for x in inter if lo <= x["s"] < hi] for lo, hi in zip(cuts[:-1], cuts[1:])) if seg]
        rej = [{"xy": _xy(pooled, c["u"]), "F": min(r["F"] for r in c["by"].values()), "s": 0.0,
                "methods": sorted(c["by"]), "why": f"a saddle of {', '.join(sorted(c['by']))} only"}
               for c in tsc if c not in ts_ok]
        # a transition state of this pair lies above both of its states; a maximum below an end state is the
        # saddle to a hollow on the way that is not a state, so it is reported and not marked
        for x in [x for x in tss if min(x["height_above"].values()) <= 0]:
            tss.remove(x)
            rej.append({"xy": x["xy"], "F": x["F"], "s": x["s"], "methods": x["methods"],
                        "why": "below an end state (the saddle to a hollow that is not a state)"})
        # and where samples are: a maximum in a gap of the plane that no sample occupies is the smoothing kernel
        # joining the two sides, not a saddle
        for x in list(tss):
            n_raw = int(sum(np.sum((np.abs(xy[:, 0] - x["xy"][0]) <= gbx) & (np.abs(xy[:, 1] - x["xy"][1]) <= gby))
                            for xy in samples))
            if n_raw < cs.raw_min:
                tss.remove(x)
                rej.append({"xy": x["xy"], "F": x["F"], "s": x["s"], "methods": x["methods"],
                            "why": f"in an unsampled gap ({n_raw} samples within one bin)"})
        edges.append({"from": a0, "to": b0, "valid": True, "reading": r0["m"], "readings": sorted({r["m"] for r in lst}),
                      "string_xy": r0["xy"], "F": [float(v) for v in r0["F"]], "s": s_arc.tolist(),
                      "string_converged": r0["conv"], "transition_states": sorted(tss, key=lambda r: r["s"]),
                      "rejected_maxima": rej, "intermediates": sorted(inter, key=lambda r: r["s"]),
                      "plateaus": r0["plateaus"], "F_ends_by_method": {"from": Fa, "to": Fb}})
    doc = {**{k: pooled[k] for k in ("target", "cv_x", "cv_y", "x", "y", "nb", "cells")}, "readings": sorted(reads),
           "rule": {"R_C_bins": r_c, "candidate_ess": cs.cand_ess,
                    "accept": "two methods, or the strict (bootstrap-persistent) i.i.d. reading"},
           "states": states, "rejected_minima": rejected, "edges": edges,
           "shallow_hollows": [{**h, "xy": _xy(pooled, h["u"])} for h in shallow]}
    return Consensus.from_dict(plain(doc))


def merge_scales(
    core: Consensus | Mapping[str, Any],
    full: Consensus | Mapping[str, Any],
    full_readings: Sequence[Reading | Mapping[str, Any]],
    settings: LandscapeSettings = LandscapeSettings(),
) -> Consensus:
    """The consensus of the core view and of the full grid as one document.

    With several cells the full scale stands alone: its readings already cross-check each other, while on the
    core view the sparse rare regions of the biased cells break into fragments that read as deep hollows.

    With one cell: inside the core view, the states, strings, transition states and hollows of the core-view
    consensus (the full resolution of the grid); outside it, those of the full grid, with a full-grid string that
    ends inside the core view attached to the nearest core state. A core state stands only where the full scale
    has a hollow too, a state or a rejected minimum of a full-grid reading (``full_readings``) at least as deep
    as its own error: the finer grid may deepen a hollow that the coarse one smoothed, not invent one. Each mark
    keeps the bin size of its own scale (``bin_xy``).
    """
    cs = settings.consensus
    near = cs.scale_match_bins
    core = plain(core) if isinstance(core, Consensus) else dict(core)
    full = plain(full) if isinstance(full, Consensus) else dict(full)
    if len(full["cells"]) > 1:
        doc = {**full, "states": [{**s, "scale": "full"} for s in full["states"]],
               "edges": [{**e, "scale": "full"} for e in full["edges"]], "core_view": None}
        return Consensus.from_dict(doc)
    seen = [s["xy"] for d in (_document(r) for r in full_readings)
            for s in d["states"] + [r for r in d["rejected_minima"] if r.get("depth", 0) >= r.get("err", np.inf)]]
    (cx0, cx1), (cy0, cy1), nb = core["x"], core["y"], core["nb"]
    fbin = [(full["x"][1] - full["x"][0]) / full["nb"], (full["y"][1] - full["y"][0]) / full["nb"]]
    cbin = [(cx1 - cx0) / nb, (cy1 - cy0) / nb]

    def inside(xy) -> bool:
        return cx0 <= xy[0] <= cx1 and cy0 <= xy[1] <= cy1

    def fdist(a, b) -> float:
        return float(np.hypot((a[0] - b[0]) / fbin[0], (a[1] - b[1]) / fbin[1]))

    states = []
    for s in core["states"]:
        # a core state detached at the core scale (no finite depth) and not the global minimum stands only where
        # the full scale also has a state (its gap is then a strip of fine bins; the full scale joins it to the rest)
        if not np.isfinite(s.get("depth", np.inf)) and s["F"] > cs.island_level and not any(
                fdist(f["xy"], s["xy"]) <= near for f in full["states"]):
            continue
        if s["F"] > cs.island_level and not any(fdist(xy, s["xy"]) <= near for xy in seen):
            continue  # no minimum of the full-scale reading here
        states.append({**s, "scale": "core", "bin_xy": cbin})
    kept = list(states)
    core_ids = {s["id"] for s in kept}
    remap = {}
    for s in full["states"]:
        if inside(s["xy"]):
            continue
        new = max([x["id"] for x in states], default=0) + 1
        remap[s["id"]] = new
        states.append({**s, "id": new, "scale": "full", "bin_xy": fbin})

    def to_final(i):
        # a full-grid state id in final ids: its own if it lies outside, else the nearest kept core state (None
        # if that is too far: the full state has no core counterpart)
        if i in remap:
            return remap[i]
        fs = next(s for s in full["states"] if s["id"] == i)
        c = min(kept, key=lambda c: fdist(c["xy"], fs["xy"]))
        return c["id"] if fdist(c["xy"], fs["xy"]) <= near else None

    def relabel(rec: dict, a: int, b: int, a2: int, b2: int) -> dict:
        out = dict(rec)
        if "height_above" in out:
            out["height_above"] = {str(a2 if k == str(a) else b2): v for k, v in out["height_above"].items()}
            out["height_range"] = {str(a2 if k == str(a) else b2): v for k, v in (out.get("height_range") or {}).items()}
        return out

    edges = [{**e, "scale": "core"} for e in core["edges"] if e["from"] in core_ids and e["to"] in core_ids]
    # full-grid strings: to the outer states, and between core states that the core scale does not join (narrow
    # basins whose gap is unsampled at the fine bins of the core view)
    for e in full["edges"]:
        a2, b2 = to_final(e["from"]), to_final(e["to"])
        if a2 is None or b2 is None or a2 == b2:
            continue
        new = {**e, "from": a2, "to": b2, "scale": "full",
               "transition_states": [relabel(x, e["from"], e["to"], a2, b2) for x in e["transition_states"]]}
        old = next((x for x in edges if {x["from"], x["to"]} == {a2, b2}), None)
        if old is None:
            edges.append(new)
        elif len(new["transition_states"]) > len(old["transition_states"]):
            # both scales join the pair: the string whose saddle passes the tests (the fine bins can break it)
            edges[edges.index(old)] = new
    hollows = list(core.get("shallow_hollows", [])) + [h for h in full.get("shallow_hollows", []) if not inside(h["xy"])]
    rejected = core.get("rejected_minima", []) + [r for r in full.get("rejected_minima", []) if not inside(r["xy"])]
    doc = {**{k: full[k] for k in ("target", "cv_x", "cv_y", "x", "y", "nb", "cells")}, "readings": full["readings"],
           "rule": core.get("rule"), "core_view": {"x": core["x"], "y": core["y"], "nb": nb},
           "states": states, "edges": edges, "shallow_hollows": hollows, "rejected_minima": rejected,
           "merged_from": {"core": sorted(core_ids), "full_outside": sorted(remap)}}
    return Consensus.from_dict(plain(doc))
