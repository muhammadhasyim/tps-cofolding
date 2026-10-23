"""States and transition states that the sampling methods reproduce, drawn on the pooled surface (``landscape_states``).

Why. Pooling every method into one surface hides minima the methods disagree about in height. In rare regions the
methods' -ln p differ by several units in either direction (chignolin's flat land reads 10 on the i.i.d. surface and
27-90 on the biased ones; Src's rim minima read 12-15 on the biased surfaces and 16.5 on the i.i.d. one), while the
positions of the minima agree. A feature that independent samplers reproduce at the same place is real; its height is
uncertain and is reported as the range over them.

Rules (positions in bins of the common grid; every per-method reading uses the same extent and NB):

* candidate minima of each method's own surface: Newton on the spline converges within 2 bins to a point whose
  spline and finite-difference Hessians are both positive definite, at least MERGE below the level joining a deeper
  candidate, with CAND_ESS effective samples, not on the edge of that method's support;
* a state is a cluster of candidates within R_C bins, accepted if at least two methods hold it at least MERGE deep, or
  if the i.i.d. reading holds it as a strict state (its own bootstrap-persistent minimum: an unbiased sampler alone
  suffices); a cluster that SHALLOW_METHODS methods reproduce but fewer than two of them MERGE deep is a *shallow*
  state (a reproducible hollow, arguable as a state; MAP2K1's region 3, 0.1-0.5 deep on four surfaces);
* paths: on each method's surface, the watershed of the accepted states it holds gives neighbouring pairs; the string
  between them and its transition-state candidates follow ``landscape_states_analysis`` (curvature, alignment and
  finite-difference checks; robustness by reproduction instead of bootstrap);
* a transition state (or an intermediate on the path) is a cluster of the readings' candidates on paths between the
  same two states, accepted by the same rule (two methods, or the strict i.i.d. reading);
* heights above the two states are taken within each method (same zero) and reported as a range; the figure's value is
  the i.i.d. one where i.i.d. holds the feature, else the median.

Writes ``{target}.json`` (the schema of ``landscape_states_analysis`` plus ``methods``, ``F_by_method``, ``F_range``),
``{target}_surface.npz`` (the pooled surface, for drawing) and ``{target}.png`` (sign-off view).
"""
from __future__ import annotations

import json

import numpy as np

from scripts.paper import landscape_states_analysis as A
from scripts.paper.landscape_states import OUT, log

R_C = 3.0  # bins
CAND_ESS = 3.0
SHALLOW_MIN = 0.1  # a hollow shallower than the merge rule but reproduced by SHALLOW_METHODS methods is a shallow state
SHALLOW_METHODS = 3
RAW_MIN = 5  # raw samples within one bin of a transition state (it must lie where samples are)


def _dist(u, v) -> float:
    return float(np.hypot(u[0] - v[0], u[1] - v[1]))


def _xy(doc: dict, u) -> list[float]:
    nb = doc["nb"]
    dx, dy = (doc["x"][1] - doc["x"][0]) / nb, (doc["y"][1] - doc["y"][0]) / nb
    return [float(doc["x"][0] + (u[0] + 0.5) * dx), float(doc["y"][0] + (u[1] + 0.5) * dy)]


def candidates(R: dict) -> list[dict]:
    """Candidate minima of one method's surface (see the module rules)."""
    F, sup, ess = R["F"], R["sup"].astype(bool), R["ess"]
    fld = A.Field(F, sup)
    Fg = np.where(sup, F, np.nan)
    grid = []
    for i in range(A.NB):
        for j in range(A.NB):
            if sup[i, j] and all(not (0 <= i + di < A.NB and 0 <= j + dj < A.NB and sup[i + di, j + dj]
                                      and F[i + di, j + dj] < F[i, j]) for di, dj in A.STEPS):
                grid.append((i, j))
    grid.sort(key=lambda q: F[q])
    out = []
    for q in grid:
        p, conv = fld.newton(np.array(q, dtype=float))
        if not conv or _dist(p, q) > 2.0 or not fld.supported(q, 1) or ess[q] < CAND_ESS:
            continue
        if not (np.linalg.eigvalsh(fld.hess(p)) > 0).all() or not (np.linalg.eigvalsh(A.fd_hessian(Fg, p)) > 0).all():
            continue
        deeper = {tuple(c["bin"]) for c in out}
        depth = A.minimax_to(F, sup, q, deeper) - float(F[q]) if deeper else float("inf")
        if depth < SHALLOW_MIN:
            continue
        out.append({"bin": [int(q[0]), int(q[1])], "u": [float(p[0]), float(p[1])], "F": fld.f(p), "depth": depth,
                    "ess": float(ess[q]), "deep": bool(depth >= A.MERGE)})
    return out


def _cluster(items: list[tuple[str, dict]], seed_first: str = "iid") -> list[dict]:
    out = []
    for m, r in sorted(items, key=lambda x: (x[0] != seed_first, x[1]["F"])):
        c = next((c for c in out if _dist(c["u"], r["u"]) <= R_C and m not in c["by"]), None)
        if c is None:
            out.append({"u": list(r["u"]), "by": {m: r}})
        else:
            c["by"][m] = r
    return out


def consensus(t: str, scope: str = "") -> dict:
    """The consensus of one scale: ``scope`` "" or "_full" reads the full-extent readings ({t}_pooled, {t}_m_*), "_core"
    the core-view ones ({t}_core_pooled, {t}_core_m_*); the result is written as {t}{scope}.json."""
    src = t + ("" if scope in ("", "_full") else scope)
    pooled = json.loads((OUT / f"{src}_pooled.json").read_text())
    S = dict(np.load(OUT / f"{src}_pooled_surface.npz"))
    reads, surf = {}, {}
    for p in sorted(OUT.glob(f"{src}_m_*_surface.npz")):
        m = p.name[len(f"{src}_m_"):-len("_surface.npz")]
        surf[m] = dict(np.load(p))
        reads[m] = json.loads((OUT / f"{src}_m_{m}.json").read_text())
    # the reference reading whose strict (bootstrap-persistent) features suffice alone: the unbiased i.i.d. one, or the
    # only reading of a target sampled by one method (the Runs N' Poses complexes)
    REF = "iid" if "iid" in reads else (next(iter(reads)) if len(reads) == 1 else None)
    strict_iid = reads[REF]["states"] if REF else []
    # ---- states
    cand = {m: candidates(R) for m, R in surf.items()}
    for s in strict_iid:  # the reference reading's strict states are candidates too (they passed more)
        if not any(_dist(c["u"], s["u"]) <= 1.0 for c in cand.get(REF, [])):
            cand.setdefault(REF, []).append({"bin": s["bin"], "u": s["u"], "F": s["F"], "depth": s["depth"],
                                             "ess": s.get("ess_bin", 0)})
    clusters = _cluster([(m, c) for m, cs in cand.items() for c in cs], seed_first=REF or "iid")

    def iid_strict_near(u) -> bool:
        return any(_dist(s["u"], u) <= R_C for s in strict_iid)

    def deep_ok(c) -> bool:
        deep = {m for m, r in c["by"].items() if r.get("deep", True)}
        return len(deep) >= 2 or (REF in c["by"] and iid_strict_near(c["by"][REF]["u"]))

    def island(c) -> bool:
        """The lowest point of a detached island of the sampled region that only one method reaches: no surface joins
        it to the rest, so no barrier can be measured, and no second estimate confirms it (e.g. 8C3U's strip at
        SuCOS = 0, where the coordinate is identically zero): not a state. An island that several methods resolve at
        the same point is a state (p38alpha + 4-FPP: the lipid pocket, 33 A from the ATP site, generated directly)."""
        return (all(not np.isfinite(r["depth"]) for r in c["by"].values()) and min(r["F"] for r in c["by"].values()) > 0.5
                and len(c["by"]) < 2)

    def accepted(c) -> bool:
        # at the core scale a gap between narrow basins can be an unsampled strip of fine bins, so an island there is
        # judged in the merge (against the full scale, which joins or does not join it)
        return (deep_ok(c) or len(c["by"]) >= SHALLOW_METHODS) and (scope == "_core" or not island(c))

    acc = [c for c in clusters if accepted(c)]
    # the merge rule between accepted states: two states whose barrier, on the methods holding both, is below MERGE
    # (median over those methods) are one state (the one more methods hold, then the lower)
    shallow = []
    merged = True
    while merged:
        merged = False
        for i in range(len(acc)):
            for j in range(i + 1, len(acc)):
                ci, cj = acc[i], acc[j]
                # the barrier on the methods that hold both; when none does (two readings of one basin, each by
                # different methods), on the methods that hold either and cover both positions, the other state
                # taken at its cluster centre (on a slope into the first state its barrier is ~0)
                both = set(ci["by"]) & set(cj["by"])
                bars = []
                for m in (both or set(ci["by"]) | set(cj["by"])):
                    R = surf[m]
                    F, sup = R["F"], R["sup"].astype(bool)

                    def at(c):
                        r = c["by"].get(m)
                        return tuple(r["bin"]) if r else (int(round(c["u"][0])), int(round(c["u"][1])))

                    qi, qj = at(ci), at(cj)
                    if not (sup[qi] and sup[qj]):
                        continue
                    lev = A.minimax_to(F, sup, qi, {qj})
                    bars.append(lev - max(F[qi], F[qj]))
                if bars and float(np.median(bars)) < A.MERGE:
                    keep, drop = sorted((ci, cj), key=lambda c: (-len(c["by"]), min(r["F"] for r in c["by"].values())))
                    if both and len(drop["by"]) >= SHALLOW_METHODS:  # a hollow several methods reproduce: shown, not a state
                        shallow.append({"u": drop["u"], "methods": sorted(drop["by"]),
                                        "F_by_method": {m: float(r["F"]) for m, r in drop["by"].items()},
                                        "barrier_to_merge": float(np.median(bars)), "merged_into_u": keep["u"]})
                    keep.setdefault("merged", []).append(drop["u"])
                    if not both:  # two readings of one basin: the merged state carries both (i.i.d. first)
                        for m, r in drop["by"].items():
                            keep["by"].setdefault(m, r)
                        if "iid" in drop["by"]:
                            keep["u"] = list(drop["by"]["iid"]["u"])
                    acc.remove(drop)
                    merged = True
                    break
            if merged:
                break

    def value(by: dict) -> float:
        return float(by["iid"]["F"]) if "iid" in by else float(np.median([r["F"] for r in by.values()]))

    acc.sort(key=lambda c: value(c["by"]))
    states = []
    iid_tot = sum(c["n"] for c in pooled["cells"] if c["method"] == "iid")
    for k, c in enumerate(acc):
        by = c["by"]
        u = by["iid"]["u"] if "iid" in by else [float(np.median([r["u"][d] for r in by.values()])) for d in (0, 1)]
        Fs = {m: float(r["F"]) for m, r in by.items()}
        iid_count = None
        if "iid" in reads:  # the i.i.d. draws in this state's basin on the i.i.d. reading
            st = min(reads["iid"]["states"], key=lambda s: _dist(s["u"], u), default=None)
            if st is not None and _dist(st["u"], u) <= R_C:
                iid_count = st.get("iid_count")
        states.append({"id": k + 1, "u": u, "bin": [int(round(u[0])), int(round(u[1]))], "xy": _xy(pooled, u),
                       "F": value(by), "F_by_method": Fs, "F_range": [min(Fs.values()), max(Fs.values())],
                       "methods": sorted(Fs), "layer": "iid-supported" if "iid" in by else "biased consensus",
                       "iid_count": iid_count if iid_count is not None else (0 if iid_tot else None),
                       "population_pooled": (iid_count / iid_tot) if (iid_count and iid_tot) else float(np.exp(-value(by))),
                       "depth": min(r["depth"] for r in by.values()),
                       "depth_range": [min(r["depth"] for r in by.values()), max(r["depth"] for r in by.values())],
                       "shallow": not deep_ok(c)})
    # basin populations where no i.i.d. count exists: the probability mass of each state's watershed basin on the
    # pooled surface (every supported bin goes to the state it drains to)
    Fp, supp = S["F"], S["sup"].astype(bool)
    lab = A.watershed(np.where(supp, Fp, np.nan), supp, [{"id": s["id"], "bin": s["bin"]} for s in states])
    mass = np.where(supp, np.exp(-(np.nan_to_num(Fp, nan=np.inf) - np.nanmin(np.where(supp, Fp, np.nan)))), 0.0)
    for s in states:
        s["population_basin"] = float(mass[lab == s["id"]].sum() / mass.sum())
        if not (s["iid_count"] and iid_tot):
            s["population_pooled"] = s["population_basin"]
    rejected = [{"xy": _xy(pooled, c["u"]), "u": c["u"], "F": min(r["F"] for r in c["by"].values()),
                 "methods": sorted(c["by"]),
                 "why": "the lowest point of a detached island (no barrier to measure)" if island(c)
                 else f"a candidate of {', '.join(sorted(c['by']))} only"}
                for c in clusters if not accepted(c)]
    # ---- paths per method between the accepted states it holds
    per_pair: dict = {}
    for m, R in surf.items():
        held = []
        for st in states:
            if m in st["methods"]:
                cu = next(r["u"] for mm, r in acc[st["id"] - 1]["by"].items() if mm == m)
                held.append({"id": st["id"], "bin": [int(round(cu[0])), int(round(cu[1]))], "u": cu})
        if len(held) < 2:
            continue
        F, sup = R["F"], R["sup"].astype(bool)
        Sm = {"F": F, "sup": sup, "err": R["err"], "spread": R["spread"], "xe": R["xe"], "ye": R["ye"]}
        fld = A.Field(np.where(sup, F, np.nan), sup)
        lab = A.watershed(np.where(sup, F, np.nan), sup, held)
        for (a, b), (lev, _hb) in A.neighbours(np.where(sup, F, np.nan), lab).items():
            Ha = next(h for h in held if h["id"] == a)
            Hb = next(h for h in held if h["id"] == b)
            from scripts.paper.landscape_saddles import valley_path

            try:
                path = valley_path(np.where(np.isin(lab, (a, b)), F, np.nan), tuple(Ha["bin"]), tuple(Hb["bin"]), lev)
            except KeyError:
                continue
            phi, fv, it, conv = A.relax_string(fld, path, (Ha["u"], Hb["u"]))
            ii = np.clip(np.round(phi).astype(int), 0, A.NB - 1)
            if not sup[ii[:, 0], ii[:, 1]].all() or set(lab[ii[:, 0], ii[:, 1]].tolist()) - {a, b, 0}:
                continue
            cls = A.classify(Sm, fld, phi, fv, [])
            for rec in cls["transition_states"] + cls["intermediates"]:
                rec["xy"] = _xy(pooled, rec["u"])
            per_pair.setdefault((min(a, b), max(a, b)), []).append(
                {"m": m, "from": a, "to": b, "phi": phi, "F": fv, "xy": [_xy(pooled, p) for p in phi], "conv": conv,
                 "ts": cls["transition_states"], "inter": [x for x in cls["intermediates"] if x["is_2d_minimum"]],
                 "plateaus": cls["plateaus"], "Fa": float(fld.f(Ha["u"])), "Fb": float(fld.f(Hb["u"]))})
    strict_iid_ts = [ts for e in reads.get(REF, {}).get("edges", []) for ts in e.get("transition_states", [])] if REF else []
    # transition states are clustered across all pairs: a method that does not resolve a state crosses the same saddle
    # on a string between other states (EF-Tu: OPES MetaD runs compact -> open through the half-open region)
    tsc_all = _cluster([(r["m"], {**ts, "_pair": pair}) for pair, lst in per_pair.items() for r in lst for ts in r["ts"]],
                       seed_first=REF or "iid")
    cells_xy = A.load_cells(t)
    gbx, gby = (pooled["x"][1] - pooled["x"][0]) / pooled["nb"], (pooled["y"][1] - pooled["y"][0]) / pooled["nb"]
    edges = []
    for (A_, B_), lst in sorted(per_pair.items()):
        def acc_feature(c, strict):
            ms = set(c["by"])
            return len(ms) >= 2 or (REF in ms and any(_dist(x["u"], c["by"][REF]["u"]) <= R_C for x in strict))

        tsc = [c for c in tsc_all if any(r["_pair"] == (A_, B_) for r in c["by"].values())]
        ts_ok = [c for c in tsc if acc_feature(c, strict_iid_ts)]
        strict_inter = [x for e in reads.get(REF, {}).get("edges", []) for x in e.get("intermediates", [])
                        if x.get("is_2d_minimum") and (x.get("persistence") or 0) >= A.PERSIST]
        itc = _cluster([(r["m"], x) for r in lst for x in r["inter"]])
        it_ok = [c for c in itc if acc_feature(c, strict_inter)]
        # the string: the i.i.d. one when i.i.d. has this path, else the reading with the most accepted features
        score = {id(r): sum(1 for c in ts_ok + it_ok if r["m"] in c["by"]) for r in lst}
        r0 = sorted(lst, key=lambda r: (r["m"] != "iid", -score[id(r)]))[0]
        a0, b0 = int(r0["from"]), int(r0["to"])
        Pu = np.array(r0["phi"])
        s_arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(Pu, axis=0).T))])
        s_arc = s_arc / s_arc[-1] if s_arc[-1] > 0 else s_arc
        Fa = {r["m"]: (r["Fa"] if r["from"] == a0 else r["Fb"]) for r in lst}
        Fb = {r["m"]: (r["Fb"] if r["from"] == a0 else r["Fa"]) for r in lst}

        def place(c):
            ref = c["by"].get(r0["m"]) or c["by"].get("iid") or next(iter(c["by"].values()))
            k = int(np.argmin([_dist(p, ref["u"]) for p in Pu]))
            Fs = {m: float(r["F"]) for m, r in c["by"].items()}
            hA = {m: Fs[m] - Fa[m] for m in Fs if m in Fa}
            hB = {m: Fs[m] - Fb[m] for m in Fs if m in Fb}

            def pick(h):
                return h.get("iid", float(np.median(list(h.values())))) if h else float("nan")

            return ref, k, Fs, hA, hB, pick

        tss = []
        for c in ts_ok:
            ref, k, Fs, hA, hB, pick = place(c)
            if _dist(Pu[k], ref["u"]) > R_C:  # a saddle reproduced elsewhere, not on this pair's string
                continue
            tss.append({"xy": _xy(pooled, ref["u"]), "u": ref["u"], "k": k, "s": float(s_arc[k]),
                        "F": Fs.get("iid", float(np.median(list(Fs.values())))), "F_string": float(r0["F"][k]),
                        "F_by_method": Fs, "F_range": [min(Fs.values()), max(Fs.values())], "methods": sorted(Fs),
                        "eig": ref.get("eig"), "eig_fd": ref.get("eig_fd"), "cos_neg_to_tangent": ref.get("cos_neg_to_tangent"),
                        "note": ref.get("note"), "height_above": {str(a0): pick(hA), str(b0): pick(hB)},
                        "height_range": {str(a0): [min(hA.values()), max(hA.values())] if hA else None,
                                         str(b0): [min(hB.values()), max(hB.values())] if hB else None}})
        inter = []
        for c in it_ok:
            ref, k, Fs, _hA, _hB, _p = place(c)
            inter.append({"xy": _xy(pooled, ref["u"]), "u": ref["u"], "k": k, "s": float(s_arc[k]),
                          "F": Fs.get("iid", float(np.median(list(Fs.values())))), "F_by_method": Fs,
                          "methods": sorted(Fs), "is_2d_minimum": True, "persistence": 1.0})
        # one intermediate per stretch of the path between transition states (the lowest; the others are the same
        # flat land read by another method a few bins away)
        cuts = [0.0] + sorted(x["s"] for x in tss) + [1.0]
        inter = [min(seg, key=lambda r: r["F"]) for seg in
                 ([x for x in inter if lo <= x["s"] < hi] for lo, hi in zip(cuts[:-1], cuts[1:])) if seg]
        rej = [{"xy": _xy(pooled, c["u"]), "F": min(r["F"] for r in c["by"].values()), "s": 0.0,
                "methods": sorted(c["by"]), "why": f"a saddle of {', '.join(sorted(c['by']))} only"}
               for c in tsc if c not in ts_ok]
        # a transition state of this pair lies above both of its states; a maximum below an end state is the saddle
        # to a hollow on the way that is not a state, so it is reported and not marked
        for x in [x for x in tss if min(x["height_above"].values()) <= 0]:
            tss.remove(x)
            rej.append({"xy": x["xy"], "F": x["F"], "s": x["s"], "methods": x["methods"],
                        "why": "below an end state (the saddle to a hollow that is not a state)"})
        # and where samples are: a maximum in a gap of the CV that no sample occupies (8A3A: a Phe77 flip changes the
        # pocket coverage of SuCOS in one step) is the smoothing kernel joining the two sides, not a saddle
        for x in list(tss):
            n_raw = int(sum(np.sum((np.abs(c["xy"][:, 0] - x["xy"][0]) <= gbx) & (np.abs(c["xy"][:, 1] - x["xy"][1]) <= gby))
                            for c in cells_xy))
            if n_raw < RAW_MIN:
                tss.remove(x)
                rej.append({"xy": x["xy"], "F": x["F"], "s": x["s"], "methods": x["methods"],
                            "why": f"in an unsampled gap ({n_raw} samples within one bin)"})
        edges.append({"from": a0, "to": b0, "valid": True, "reading": r0["m"], "readings": sorted({r["m"] for r in lst}),
                      "string_xy": r0["xy"], "F": [float(v) for v in r0["F"]], "s": s_arc.tolist(),
                      "string_converged": r0["conv"], "transition_states": sorted(tss, key=lambda r: r["s"]),
                      "rejected_maxima": rej, "intermediates": sorted(inter, key=lambda r: r["s"]),
                      "plateaus": r0["plateaus"], "F_ends_by_method": {"from": Fa, "to": Fb}})
    doc = {**{k: pooled[k] for k in ("target", "cv_x", "cv_y", "x", "y", "nb", "cells")}, "readings": sorted(reads),
           "rule": {"R_C_bins": R_C, "candidate_ess": CAND_ESS,
                    "accept": "two methods, or the strict (bootstrap-persistent) i.i.d. reading"},
           "states": states, "rejected_minima": rejected, "edges": edges,
           "shallow_hollows": [{**h, "xy": _xy(pooled, h["u"])} for h in shallow]}
    (OUT / f"{t}{scope}.json").write_text(json.dumps(doc, indent=1, default=float))
    np.savez(OUT / f"{t}{scope}_surface.npz", **S)
    diagnostic(t + scope, doc, S, cand, per_pair)
    log(f"{t}{scope} consensus: states " + ", ".join(f"{s['id']}[{'+'.join(m[:4] for m in s['methods'])}]" for s in states)
        + "; paths " + ", ".join(f"{e['from']}-{e['to']}({e['reading'][:4]}:{len(e['transition_states'])} TS)" for e in edges))
    return doc


def diagnostic(t: str, doc: dict, S: dict, cand: dict, per_pair: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 7})
    fig = plt.figure(figsize=(12, 6.5))
    ax = fig.add_axes([0.05, 0.1, 0.5, 0.8])
    X, Y = np.meshgrid(S["xe"], S["ye"], indexing="ij")
    pcm = ax.pcolormesh(X, Y, np.minimum(S["F"], 16.0), cmap="cividis", vmin=0, vmax=16.0, shading="flat")
    fig.colorbar(pcm, ax=ax, fraction=0.03, label="pooled -ln p")
    sym = {"iid": "o", "opes_metad": "s", "opes_explore": "D", "composite_metad": "^", "composite_explore": "v"}
    for m, cs in cand.items():
        for c in cs:
            ax.plot(*_xy(doc, c["u"]), sym.get(m, "P"), ms=4, mfc="none", mec="orange", mew=0.7)
    for lst in per_pair.values():
        for r in lst:
            for ts in r["ts"]:
                ax.plot(*ts["xy"], sym.get(r["m"], "P"), ms=4, mfc="none", mec="red", mew=0.7)
            P = np.array(r["xy"])
            ax.plot(P[:, 0], P[:, 1], color="0.75", lw=0.5)
    for e in doc["edges"]:
        P = np.array(e["string_xy"])
        ax.plot(P[:, 0], P[:, 1], color="white", lw=1.4)
        for ts in e["transition_states"]:
            ax.text(*ts["xy"], "‡", color="red", fontsize=13, ha="center", va="center", fontweight="bold")
        for it in e["intermediates"]:
            ax.plot(*it["xy"], "o", ms=7, mfc="white", mec="black", ls="none")
    for s in doc["states"]:
        ax.plot(*s["xy"], "o", ms=11, mfc="white", mec="black")
        ax.text(*s["xy"], str(s["id"]), ha="center", va="center", fontsize=7, fontweight="bold")
    ax.set_title(f"{t}: accepted states (numbers) and transition states (red ‡) over the pooled surface; small symbols: each "
                 "method's candidate minima (orange) and saddles (red): o i.i.d., s OPES MetaD, D OPES Explore, "
                 "^ Comp. MetaD, v Comp. Explore; grey lines: per-method strings", fontsize=6.3, loc="left")
    tx = fig.add_axes([0.6, 0.05, 0.38, 0.9])
    tx.axis("off")
    L = ["state  methods                       -ln p  [range]   iid n"]
    for s in doc["states"]:
        L.append(f"{s['id']:>3d}  {','.join(m[:8] for m in s['methods']):30s} {s['F']:5.1f} [{s['F_range'][0]:.1f}-{s['F_range'][1]:.1f}]"
                 f"  {s['iid_count']}")
    L += ["", "path (string from): TS -ln p, +above from / to [ranges], methods"]
    for e in doc["edges"]:
        L.append(f"{e['from']}-{e['to']} ({e['reading']}; readings {','.join(r[:6] for r in e['readings'])})")
        for ts in e["transition_states"]:
            hr = ts["height_range"]
            L.append(f"   TS {ts['F']:.1f} +{ts['height_above'][str(e['from'])]:.1f}/+{ts['height_above'][str(e['to'])]:.1f}"
                     f" {hr[str(e['from'])]} {hr[str(e['to'])]} {','.join(m[:6] for m in ts['methods'])}")
        for it in e["intermediates"]:
            L.append(f"   intermediate {it['F']:.1f} {','.join(m[:6] for m in it['methods'])}")
        for r in e["rejected_maxima"][:4]:
            L.append(f"   (saddle {r['F']:.1f}: {r['why']})")
    L += ["", "candidates of one method only:"]
    for r in sorted(doc["rejected_minima"], key=lambda r: r["F"])[:14]:
        L.append(f"   {r['xy'][0]:.2f},{r['xy'][1]:.2f} -ln p {r['F']:.1f} ({r['why']})")
    tx.text(0, 1, "\n".join(L), va="top", family="monospace", fontsize=5.6)
    fig.savefig(OUT / f"{t}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def merge_scopes(t: str) -> dict:
    """The two scales as one document ({t}.json, {t}_surface.npz on the full grid): inside the core view, the states,
    strings, transition states and hollows of the core-view consensus (the grid's full resolution); outside it, those of
    the full-extent consensus, with a full-extent string that ends inside the core view attached to the nearest core
    state. Each mark keeps the bin size of its own scale (``bin``), so structures are picked within its own radius."""
    core = json.loads((OUT / f"{t}_core.json").read_text())
    full = json.loads((OUT / f"{t}_full.json").read_text())
    S = dict(np.load(OUT / f"{t}_full_surface.npz"))
    if len(full["cells"]) > 1:
        # several methods: their full-scale readings already cross-check each other, while at the core scale the biased
        # cells' sparse rare regions break into fragments that read as deep hollows; the full scale stands alone
        doc = {**full, "states": [{**s, "scale": "full"} for s in full["states"]],
               "edges": [{**e, "scale": "full"} for e in full["edges"]], "core_view": None}
        (OUT / f"{t}.json").write_text(json.dumps(doc, indent=1, default=float))
        np.savez(OUT / f"{t}_surface.npz", **S)
        log(f"{t} merged: full scale only ({len(full['cells'])} methods)")
        return doc
    # one cell (Runs N' Poses): a core-scale state stands only where the full scale has a hollow too (a state, or a
    # rejected minimum of its reading at least as deep as its own error): the finer grid may deepen a hollow the coarse
    # one smoothed, not invent one (8CJG's dip at SuCOS 0.13: 0.01 +- 0.32 deep on the full grid, gone)
    seen = [s["xy"] for p in OUT.glob(f"{t}_m_*.json") for d in [json.loads(p.read_text())]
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
        # a core state detached at the core scale (no finite depth) and not the global minimum stands only where the
        # full scale also has a state (its gap is then a strip of fine bins; the full scale joins it to the rest)
        if not np.isfinite(s.get("depth", np.inf)) and s["F"] > 0.5 and not any(
                fdist(f["xy"], s["xy"]) <= 3 for f in full["states"]):
            continue
        if s["F"] > 0.5 and not any(fdist(xy, s["xy"]) <= 3 for xy in seen):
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
        """A full-extent state id in final ids: its own if it lies outside, else the nearest kept core state (None if
        that is more than 3 full bins away: the full state has no core counterpart)."""
        if i in remap:
            return remap[i]
        fs = next(s for s in full["states"] if s["id"] == i)
        cs = min(kept, key=lambda c: fdist(c["xy"], fs["xy"]))
        return cs["id"] if fdist(cs["xy"], fs["xy"]) <= 3 else None

    def relabel(rec: dict, a: int, b: int, a2: int, b2: int) -> dict:
        out = dict(rec)
        if "height_above" in out:
            out["height_above"] = {str(a2 if k == str(a) else b2): v for k, v in out["height_above"].items()}
            out["height_range"] = {str(a2 if k == str(a) else b2): v for k, v in (out.get("height_range") or {}).items()}
        return out

    edges = [{**e, "scale": "core"} for e in core["edges"] if e["from"] in core_ids and e["to"] in core_ids]
    # full-scale strings: to the outer states, and between core states that the core scale does not join (narrow
    # basins whose gap is unsampled at the core scale's fine bins)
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
            # both scales join the pair: the string whose saddle passes the tests (the fine core bins can break it)
            edges[edges.index(old)] = new
    hollows = [h for h in core.get("shallow_hollows", [])] + [h for h in full.get("shallow_hollows", []) if not inside(h["xy"])]
    rejected = core.get("rejected_minima", []) + [r for r in full.get("rejected_minima", []) if not inside(r["xy"])]
    doc = {**{k: full[k] for k in ("target", "cv_x", "cv_y", "x", "y", "nb", "cells")}, "readings": full["readings"],
           "rule": core.get("rule"), "core_view": {"x": core["x"], "y": core["y"], "nb": nb},
           "states": states, "edges": edges, "shallow_hollows": hollows, "rejected_minima": rejected,
           "merged_from": {"core": sorted(core_ids), "full_outside": sorted(remap)}}
    (OUT / f"{t}.json").write_text(json.dumps(doc, indent=1, default=float))
    np.savez(OUT / f"{t}_surface.npz", **S)
    log(f"{t} merged: {len([s for s in states if s['scale'] == 'core'])} core + "
        f"{len([s for s in states if s['scale'] == 'full'])} outer states; "
        + ", ".join(f"{e['from']}-{e['to']}({e['scale']}:{len(e['transition_states'])} TS)" for e in edges))
    return doc
