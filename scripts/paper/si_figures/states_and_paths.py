#!/usr/bin/env python
"""Teaching figures of the SI units "Identification of States" and "Minimum F_theta Paths" (29 Nov 2026).

The author, on ``anc/appendix_methods.tex``: "we say identification of states, and then we explain minimum F theta
paths. I think it's jarring to me that we don't have the mathematical illustrations to explain the methodologies and
some elementary examples on how these things are being used." Two figures, 6.5 in wide, in the family of
``sampling_pedagogy.py`` (same fonts, sizes, page class):

  fig_si_state_identification.pdf   A grid minima of a sampled surface, B Newton refinement and Hessian, C the depth test
                                    as a flooding picture, D bootstrap persistence, E agreement of two methods,
                                    F the same tests on MAP2K1-FZC
  fig_si_minimum_path.pdf           A the definition, B the lowest grid route, C the two steps of one iteration,
                                    D the relaxing string and the converged strings, E profile with flat land,
                                    intermediate and transition state, F the test at the saddle, G and H MAP2K1-FZC

    PYTHONPATH=src:. .pixi/envs/default/bin/python -P -m scripts.paper.si_figures.states_and_paths [--only states|paths] [--rebuild]

Labels inside the panels are symbols or one or two words, with no panel titles (the author, 29 Nov 2026: "Use the Arrow
Potts SM style to calibrate the style of labels inside figures. I'm not very wordy."; "Don't match it artistically! I
mean just from the point of view of density of number of labels"). The caption carries the description.

Nothing here re-implements the analysis. The elementary example is an analytic mixture of Gaussians (three wells, one
shelf with a shallow hollow) sampled twice (independent draws, and draws of a flattened mixture carried back by their
weights). Its samples are written as cells in the layout of ``outputs/analysis/landscape_states`` and go through the
paper's own pipeline (``landscape_states_analysis.analyze`` per method, ``landscape_consensus.consensus``), with the
modules' output folder pointed at ``OUT/toy``. The real landscape is MAP2K1-FZC, from the stored per-method surfaces of
the case figures (``outputs/analysis/landscape_states/mek1_*``): tests and strings are rerun on these surfaces with the
same functions and checked against the stored documents. Its bootstrap persistence is read from the stored documents,
because the bootstrap needs the samples, which are archived.

Every number the figures print is written to ``numbers.json`` beside the PDFs.
"""
from __future__ import annotations

import argparse
import heapq
import json
import pickle
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from scripts.paper import landscape_consensus as LC
from scripts.paper import landscape_states_analysis as A
from scripts.paper.landscape_saddles import N_STRING, SLACK, STRING_DT, STRING_ITERS, STRING_TOL, _resample, valley_path

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "outputs/analysis/si_pedagogy_20261129/states_and_paths"
TOY_DIR = OUT / "toy"  # the toy's analysis products, in the layout of outputs/analysis/landscape_states
CACHE = OUT / "cache"
LS_REAL = REPO / "outputs/analysis/landscape_states"
REAL = "mek1"
NB = A.NB

# ---------------------------------------------------------------------------------------------------------------------
# the elementary example: a mixture of Gaussians on the plane
#: name: (centre x, centre y, width a, width b, angle of a in degrees, F at the centre of the component alone)
TOY = {"1": (38.0, 40.0, 11.0, 8.0, 0.0, 0.0), "2": (78.0, 86.0, 9.0, 6.5, 30.0, 2.1), "3": (90.0, 44.0, 7.0, 7.0, 0.0, 3.2),
       "shelf": (41.0, 74.0, 6.0, 6.5, 0.0, 3.9)}
N_IID, N_BIASED = 1_500_000, 500_000
TILT = 0.35  # the biased cell draws from the mixture with weights raised to this power (rare wells visited more often)
TOY_SEED = 20261129
TOY_ROUNDS = 5000  # rounds the biased draws are spread over (the block bootstrap resamples blocks of rounds)


def toy_components(power: float = 1.0) -> list[tuple[np.ndarray, np.ndarray, float]]:
    out = []
    for mx, my, sa, sb, ang, f0 in TOY.values():
        c, s = np.cos(np.radians(ang)), np.sin(np.radians(ang))
        R = np.array([[c, -s], [s, c]])
        out.append((np.array([mx, my]), R @ np.diag([sa ** 2, sb ** 2]) @ R.T, (np.exp(-f0) * sa * sb) ** power))
    tot = sum(w for _m, _c, w in out)
    return [(m, c, w / tot) for m, c, w in out]


def toy_logp(xy: np.ndarray, power: float = 1.0) -> np.ndarray:
    p = np.zeros(len(xy))
    for m, cov, w in toy_components(power):
        ic = np.linalg.inv(cov)
        d = xy - m
        p += w * np.exp(-0.5 * np.einsum("ni,ij,nj->n", d, ic, d)) / (2 * np.pi * np.sqrt(np.linalg.det(cov)))
    return np.log(p)


def toy_sample(n: int, rng: np.random.Generator, power: float = 1.0) -> np.ndarray:
    cs = toy_components(power)
    k = rng.choice(len(cs), size=n, p=[w for _m, _c, w in cs])
    xy = np.empty((n, 2))
    for i, (m, cov, _w) in enumerate(cs):
        sel = k == i
        xy[sel] = rng.multivariate_normal(m, cov, size=int(sel.sum()))
    return xy


def toy_cells() -> None:
    d = TOY_DIR / "cells"
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(TOY_SEED)
    common = dict(names=np.array(["u1", "u2"]), cv_x="u1", cv_y="u2", cell="analytic mixture (states_and_paths.py)")
    xy = toy_sample(N_IID, rng)
    np.savez(d / "toy__iid.npz", cv=xy.astype(np.float32), lw=np.zeros(N_IID), step=rng.integers(1, TOY_ROUNDS + 1, N_IID),
             walker=np.zeros(N_IID, dtype=np.int64), estimator=json.dumps("uniform"), **common)
    xb = toy_sample(N_BIASED, rng, TILT)
    lw = toy_logp(xb) - toy_logp(xb, TILT)  # the weight that carries a draw of the flattened mixture back to the model
    np.savez(d / "toy__biased.npz", cv=xb.astype(np.float32), lw=lw, step=rng.integers(1, TOY_ROUNDS + 1, N_BIASED),
             walker=np.zeros(N_BIASED, dtype=np.int64), estimator=json.dumps("snis"), **common)


@contextmanager
def products_in(folder: Path):
    """The paper's analysis modules read and write ``landscape_states.OUT``; here they work in ``folder``."""
    from scripts.paper import case_figure_draw as C

    saved = (A.OUT, LC.OUT, C.LS)
    A.OUT = LC.OUT = C.LS = folder
    try:
        yield
    finally:
        A.OUT, LC.OUT, C.LS = saved


def run_toy(rebuild: bool = False) -> dict:
    """The toy through the paper's pipeline, as ``landscape_states.main`` runs a target at the full extent: the pooled
    surface, each method on its own surface (the i.i.d. cell with the support of a single draw), then the consensus."""
    done = TOY_DIR / "toy_full.json"
    if rebuild or not done.is_file():
        toy_cells()
        with products_in(TOY_DIR):
            A.analyze("toy", tag="_pooled", view="full")
            A.analyze("toy", only=("iid",), tag="_m_iid", min_ess=0.3, min_state_ess=3.0, view="full")
            A.analyze("toy", only=("biased",), tag="_m_biased", view="full")
            LC.consensus("toy", scope="_full")
    return json.loads(done.read_text())


def cached(name: str, fn, rebuild: bool = False):
    p = CACHE / f"{name}.pkl"
    if p.is_file() and not rebuild:
        return pickle.loads(p.read_bytes())
    val = fn()
    CACHE.mkdir(parents=True, exist_ok=True)
    p.write_bytes(pickle.dumps(val))
    return val


@contextmanager
def iid_settings():
    """The settings ``landscape_states.main`` gives the i.i.d. reading (``analyze(min_ess=0.3, min_state_ess=3.0)``)."""
    saved = (A.MIN_ESS, A.MIN_STATE_ESS)
    A.MIN_ESS, A.MIN_STATE_ESS = 0.3, 3.0
    try:
        yield
    finally:
        A.MIN_ESS, A.MIN_STATE_ESS = saved


def toy_iid_reading() -> dict:
    """What ``analyze`` builds for the toy's i.i.d. reading and does not store: the bootstrap surfaces and every grid
    minimum with its tests. Same calls and seed as ``landscape_states_analysis._analyze`` (one cell, one layer)."""
    with products_in(TOY_DIR), iid_settings():
        every = A.load_cells("toy")
        cells = [c for c in every if c["method"] == "iid"]
        lohi = A.extent(every)
        reps_raw = A.bootstrap(cells, lohi)
        S = A.surface(cells, lohi, reps_raw)
        ref = np.unravel_index(np.nanargmin(S["F"]), S["F"].shape)
        reps = [r - r[ref] if np.isfinite(r[ref]) else r - np.nanmin(r) for r in reps_raw]
        mask = S["sup"]
        F = np.where(mask, S["F"], np.nan)
        fld = A.Field(F, mask)
        states, rejected = A.find_states(S, mask, fld, reps)
        # the persistence of every grid minimum, also of those another test already rejected (``find_states`` skips them)
        for r in rejected:
            if "persistence" not in r:
                r["persistence_if_tested"] = A.hollow(reps, tuple(r["bin"]), mask, F)
    return {"S": {k: S[k] for k in ("F", "ess", "sup", "err", "spread", "xe", "ye")}, "reps": np.array(reps), "states": states,
            "rejected": rejected, "lohi": lohi}


# ---------------------------------------------------------------------------------------------------------------------
# helpers that record what the analysis functions compute on the way (each checked against the function itself)
def newton_trace(fld: A.Field, p0, iters: int = 80, tol: float = 1e-4) -> np.ndarray:
    """The iterates of ``Field.newton`` (same steps: the half-bin cap, the tolerance); the last one is its result."""
    p = np.array(p0, dtype=float)
    out = [p.copy()]
    for _ in range(iters):
        step = -np.linalg.solve(fld.hess(p), fld.grad(p))
        n = float(np.hypot(*step))
        if n > 0.5:
            step *= 0.5 / n
        p = p + step
        out.append(p.copy())
        if n < tol:
            break
    ref, conv = fld.newton(p0)
    assert conv and np.allclose(ref, out[-1], atol=1e-9), "newton_trace departs from Field.newton"
    return np.array(out)


def lowest_route(F: np.ndarray, sup: np.ndarray, src, targets: set) -> tuple[list, float]:
    """The grid route behind ``minimax_to`` (the same search, with the predecessors kept): from ``src`` to the first
    target reached, the highest F along it as low as possible. Returns the bins of the route and its level."""
    best = np.full(F.shape, np.inf)
    best[src] = F[src]
    prev: dict = {}
    pq = [(F[src], src)]
    while pq:
        v, q = heapq.heappop(pq)
        if q in targets:
            path = [q]
            while path[-1] != src:
                path.append(prev[path[-1]])
            assert abs(v - A.minimax_to(F, sup, src, targets)) < 1e-12
            return path[::-1], float(v)
        if v > best[q]:
            continue
        for di, dj in A.STEPS:
            a, b = q[0] + di, q[1] + dj
            if 0 <= a < NB and 0 <= b < NB and sup[a, b]:
                w = max(v, F[a, b])
                if w < best[a, b]:
                    best[a, b] = w
                    prev[(a, b)] = q
                    heapq.heappush(pq, (w, (a, b)))
    return [], float("inf")


def string_history(fld: A.Field, path, ends, keep=(0, 100, 300, 1000, 3000), detail=(1, 101, 1001)) -> dict:
    """``relax_string`` with its intermediate strings kept (the same loop; the final string is checked against it).
    ``moved`` is the largest displacement of an image in each iteration, ``steps`` the pieces of the iterations in
    ``detail`` (the string before, the displacement of every image, the string after the reparametrization)."""
    pts = np.vstack([np.asarray(ends[0], float), np.array(path, dtype=float), np.asarray(ends[1], float)])
    phi = _resample(pts, N_STRING)
    hi = np.array([NB - 1, NB - 1], dtype=float)
    snaps, moved, steps = {0: phi.copy()}, [], {}
    conv = False
    for it in range(1, STRING_ITERS + 1):
        step = -STRING_DT * np.array([fld.grad(p) for p in phi])
        n = np.hypot(*step.T)[:, None]
        step = np.where(n > 0.5, step * 0.5 / np.maximum(n, 1e-12), step)
        step[0] = step[-1] = 0.0
        new = _resample(np.clip(phi + step, 0.0, hi), N_STRING)
        if it in detail:
            steps[it] = {"phi": phi.copy(), "step": step.copy(), "new": new.copy()}
        moved.append(float(np.max(np.hypot(*(new - phi).T))))
        phi = new
        if it in keep:
            snaps[it] = phi.copy()
        if moved[-1] < STRING_TOL:
            conv = True
            break
    ref, fv, it_ref, conv_ref = A.relax_string(fld, path, ends)
    assert it_ref == it and conv_ref == conv and np.allclose(ref, phi, atol=1e-12), "string_history departs from relax_string"
    return {"initial": pts, "snaps": snaps, "phi": phi, "F": fv, "iterations": it, "converged": conv, "moved": np.array(moved),
            "steps": steps}


def perp_gradient(fld: A.Field, phi: np.ndarray) -> np.ndarray:
    """|[grad F]^perp| at every image: the gradient of the spline less its part along the unit tangent of the string."""
    tang = np.gradient(phi, axis=0)
    tang /= np.maximum(np.hypot(*tang.T)[:, None], 1e-12)
    g = np.array([fld.grad(p) for p in phi])
    return np.hypot(*(g - (g * tang).sum(1)[:, None] * tang).T)


def route_cost(F: np.ndarray, path) -> float:
    """The cost that ``valley_path`` minimizes, summed along a route of bins (TAU = 1)."""
    return float(sum(np.hypot(a[0] - b[0], a[1] - b[1]) * 0.5 * (np.exp(F[a]) + np.exp(F[b])) for a, b in zip(path[:-1], path[1:])))


def strings_of(S: dict, held: list[dict], pairs=None) -> dict:
    """The strings of one method's surface between the states it holds, with the calls of ``landscape_consensus.consensus``
    (watershed of the held states, lowest border, lowest grid route in the two basins, string with fixed ends, features
    of the profile), keeping the route, the basins and the history of the relaxation."""
    F, sup = S["F"], S["sup"].astype(bool)
    Fm = np.where(sup, F, np.nan)
    fld = A.Field(Fm, sup)
    lab = A.watershed(Fm, sup, held)
    out = {"lab": lab, "edges": {}}
    for (a, b), (lev, hb) in A.neighbours(Fm, lab).items():
        if pairs is not None and (a, b) not in pairs:
            continue
        Ha = next(h for h in held if h["id"] == a)
        Hb = next(h for h in held if h["id"] == b)
        allowed = np.where(np.isin(lab, (a, b)), F, np.nan)
        path = valley_path(allowed, tuple(Ha["bin"]), tuple(Hb["bin"]), lev)
        H = string_history(fld, path, (Ha["u"], Hb["u"]))
        cls = A.classify({"F": F, "sup": sup, "err": S["err"], "spread": S["spread"], "xe": S["xe"], "ye": S["ye"]}, fld,
                         H["phi"], H["F"], [])
        ii = np.clip(np.round(H["phi"]).astype(int), 0, NB - 1)
        out["edges"][(a, b)] = {"level": float(lev), "border_bin": hb, "route": path, "cost": route_cost(Fm, path),
                                "allowed": np.isfinite(allowed) & (allowed <= lev + SLACK), "hist": H, "cls": cls,
                                "valid": bool(sup[ii[:, 0], ii[:, 1]].all() and not (set(lab[ii[:, 0], ii[:, 1]].tolist()) - {a, b, 0})),
                                "perp0": perp_gradient(fld, H["snaps"][0]), "perp": perp_gradient(fld, H["phi"])}
    return out


# ---------------------------------------------------------------------------------------------------------------------
# the objects of the two figures
def consensus_objects(folder: Path, t: str, doc: dict) -> dict:
    """What ``landscape_consensus.consensus`` builds on the way to ``doc`` and does not store: the candidates of every
    method (``candidates``), their clusters (``_cluster``) and, on the i.i.d. surface, the strings between the accepted
    states it holds (``strings_of``). Checked against ``doc``: the clusters hold the states with the same methods, and
    the strings are the stored ones."""
    surf = {m: dict(np.load(folder / f"{t}_m_{m}_surface.npz")) for m in doc["readings"]}
    reads = {m: json.loads((folder / f"{t}_m_{m}.json").read_text()) for m in doc["readings"]}
    cand = {m: LC.candidates(R) for m, R in surf.items()}
    for s in reads["iid"]["states"]:  # the strict states of the reference reading are candidates too
        if not any(LC._dist(c["u"], s["u"]) <= 1.0 for c in cand["iid"]):
            cand["iid"].append({"bin": s["bin"], "u": s["u"], "F": s["F"], "depth": s["depth"], "ess": s.get("ess_bin", 0)})
    clusters = LC._cluster([(m, c) for m, cs in cand.items() for c in cs], seed_first="iid")
    held = []
    for st in doc["states"]:
        c = next(c for c in clusters if LC._dist(c["u"], st["u"]) <= LC.R_C)
        assert sorted(c["by"]) == st["methods"], "the clusters depart from the stored consensus"
        c["state"] = st["id"]
        cu = c["by"]["iid"]["u"]
        held.append({"id": st["id"], "bin": [int(round(cu[0])), int(round(cu[1]))], "u": cu})
    Si = {k: surf["iid"][k] for k in ("F", "ess", "err", "spread", "xe", "ye")} | {"sup": surf["iid"]["sup"].astype(bool)}
    strings = strings_of(Si, held)
    for e in doc["edges"]:
        if e["reading"] != "iid":
            continue
        E = strings["edges"][(e["from"], e["to"])]
        xy = np.array([LC._xy(doc, p) for p in E["hist"]["phi"]])
        assert np.allclose(xy, np.array(e["string_xy"]), atol=1e-8) and np.allclose(E["hist"]["F"], e["F"], atol=1e-8), \
            "a rerun string departs from the stored one"
    slim = {m: {k: r[k] for k in ("states", "rejected_minima", "edges", "settings", "cells")} for m, r in reads.items()}
    return {"reads": slim, "cand": cand, "clusters": clusters, "held": held, "strings": strings, "S": Si}


def toy_objects(rebuild: bool = False) -> dict:
    doc = run_toy(rebuild)
    R = cached("toy_iid", toy_iid_reading, rebuild)
    Cn = cached("toy_consensus", lambda: consensus_objects(TOY_DIR, "toy", doc), rebuild)
    stored = Cn["reads"]["iid"]["states"]
    assert [s["bin"] for s in R["states"]] == [s["bin"] for s in stored], "the rebuilt i.i.d. reading departs from the stored one"
    for s, t in zip(R["states"], stored):
        assert abs(s["persistence"] - t["persistence"]) < 1e-12 and np.allclose(s["u"], t["u"], atol=1e-9)
        s["id"] = t["id"]
    return {"doc": doc, "iid": R, **Cn}


def real_objects() -> dict:
    """MAP2K1-FZC from the stored surfaces of the case figures. Tests one to three of the i.i.d. reading are rerun on
    its stored surface with ``find_states``; the bootstrap surfaces are not stored, so the surface itself stands in for
    them there and the persistence is read from the stored document. Checked against the stored reading."""
    doc = json.loads((LS_REAL / f"{REAL}.json").read_text())
    Cn = consensus_objects(LS_REAL, REAL, doc)
    S = Cn["S"]
    sup = S["sup"]
    Fm = np.where(sup, S["F"], np.nan)
    with iid_settings():
        states, rejected = A.find_states(S, sup, A.Field(Fm, sup), [Fm] * A.N_BOOT)
    stored = Cn["reads"]["iid"]["states"]
    assert [s["bin"] for s in states] == [s["bin"] for s in stored], "the rerun finds other states than the stored reading"
    for s, t in zip(states, stored):
        assert np.allclose(s["u"], t["u"], atol=1e-6) and np.allclose(s["eig"], t["eig"], atol=1e-8)
        assert (not np.isfinite(t["depth"]) and not np.isfinite(s["depth"])) or abs(s["depth"] - t["depth"]) < 1e-8
        s["persistence"], s["id"] = t["persistence"], t["id"]  # persistence: the stored document (archived samples)
    old = {tuple(r["bin"]): r for r in Cn["reads"]["iid"]["rejected_minima"]}
    assert set(old) == {tuple(r["bin"]) for r in rejected}
    for r in rejected:
        r["xy"] = A.to_cv(S, r["u"])
        assert abs(r["depth"] - old[tuple(r["bin"])]["depth"]) < 1e-8 or not np.isfinite(r["depth"])
    e = doc["edges"][0]
    ts, ts0 = Cn["strings"]["edges"][(e["from"], e["to"])]["cls"]["transition_states"][0], e["transition_states"][0]
    assert np.allclose(ts["u"], ts0["u"], atol=1e-6) and np.allclose(ts["eig"], ts0["eig"], atol=1e-8)
    return {"doc": doc, "iid": {"S": S, "states": states, "rejected": rejected}, **Cn}


def hollow_margins(reps, b, mask: np.ndarray, F0: np.ndarray) -> dict:
    """The two numbers ``hollow`` compares in each bootstrap surface: the lowest value inside the hollow (the connected
    bins within MERGE of the minimum) and the lowest value on its rim. Its fraction is checked against ``hollow``."""
    from scipy.ndimage import binary_dilation, label

    lab, _n = label(mask & np.isfinite(F0) & (F0 <= F0[b] + A.MERGE), structure=np.ones((3, 3)))
    disk = lab == lab[b]
    ring = binary_dilation(disk, structure=np.ones((3, 3))) & ~disk & mask
    with np.errstate(all="ignore"):
        lo_in = np.array([np.nanmin(F[disk]) if np.isfinite(F[disk]).any() else np.nan for F in reps])
        lo_rim = np.array([np.nanmin(F[ring]) if np.isfinite(F[ring]).any() else np.nan for F in reps])
    frac = float(np.mean(np.isfinite(lo_in) & np.isfinite(lo_rim) & (lo_in < lo_rim)))
    assert abs(frac - A.hollow(list(reps), b, mask, F0)) < 1e-12
    return {"disk": disk, "ring": ring, "inside": lo_in, "rim": lo_rim, "fraction": frac}


def cross_section(F: np.ndarray, mask: np.ndarray, fld: A.Field, q, deeper: set, beyond: float = 14.0) -> dict:
    """F along the lowest route from the grid minimum ``q`` to the deeper minimum it joins first, for the flooding
    picture of the depth test. The level and the minimum joined are those of ``minimax_to``; the route drawn is the
    valley route through the bins at most SLACK above that level (``valley_path``), which crosses at the same level;
    past ``q`` the section continues straight on the spline (``tail``), to show the far wall of the hollow."""
    route, level = lowest_route(F, mask, q, deeper)
    vp = valley_path(np.where(mask, F, np.nan), q, route[-1], level)
    if abs(max(F[b] for b in vp) - level) > 1e-9:
        vp = route  # the valley route crosses a little higher: keep the search's own route
    pts = np.array(vp, dtype=float)
    x = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    d = pts[0] - pts[min(6, len(pts) - 1)]
    d /= np.hypot(*d)
    tail_x, tail_f = [], []
    for t in np.arange(0.5, beyond + 0.01, 0.5):
        p = pts[0] + t * d
        if not fld.supported(p, 0):
            break
        tail_x.append(t)
        tail_f.append(fld.f(p))
    return {"route": vp, "x": x, "F": np.array([F[b] for b in vp]), "level": level, "target": route[-1],
            "depth": level - float(F[q]), "tail_x": np.array(tail_x), "tail_F": np.array(tail_f)}


# ---------------------------------------------------------------------------------------------------------------------
# drawing
FES = ["#24305a", "#3f5a92", "#5f8fa8", "#8dba8f", "#c9dcaa", "#f1efd9"]  # the colour map of the case figures (draw_row)
TOY_CAP = 10.0
WATER = "#9ecae1"
E1, E2 = "#2f6f9f", "#d9730d"  # the two eigen-directions of a Hessian
RAMP = ["#f2c38b", "#e8922e", "#b85c00"]


def draw_surface(ax, xc, yc, F, cap: float, step: float, lw: float = 0.45):
    """A landscape as the case figures draw it (``case_figure_draw.draw_row``): filled contours at 65 levels of the
    soft colour map, white contour lines every ``step``."""
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("fes_soft", FES)
    pcm = ax.contourf(xc, yc, np.minimum(F, cap).T, levels=np.linspace(0, cap, 65), cmap=cmap, vmin=0, vmax=cap, antialiased=True)
    pcm.set_rasterized(True)
    pcm.set_edgecolor("face")
    ax.contour(xc, yc, F.T, levels=np.arange(step, cap, step), colors="white", linewidths=lw, alpha=0.7)
    return pcm


def colour_bar(pg, pcm, x, y, h, cap, FS, label):
    cax = pg.ax(x, y, 0.075, h)
    cb = pg.fig.colorbar(pcm, cax=cax)
    cb.set_ticks([0, cap / 2, cap])
    cb.ax.tick_params(labelsize=FS["tick"], length=2.0, pad=1.5)
    cb.outline.set_linewidth(0.5)
    pg.fig.text((x + 0.04) / pg.fig.get_size_inches()[0], (y + h + 0.07) / pg.H, label, fontsize=FS["label"], ha="center", va="bottom")


def arrow(ax, a, b, colour, lw=1.4, head=9.0, style="-|>", z=6, ls="-"):
    ax.annotate("", xy=b, xytext=a, zorder=z,
                arrowprops=dict(arrowstyle=style, color=colour, lw=lw, mutation_scale=head, shrinkA=0, shrinkB=0, linestyle=ls))


def halo(width=2.2):
    from matplotlib import patheffects as pe

    return [pe.withStroke(linewidth=width, foreground="white")]


def string_line(ax, P, colour, lw=1.5, z=5.0, ls="-"):
    ax.plot(P[:, 0], P[:, 1], color="white", lw=lw + 1.8, solid_capstyle="round", zorder=z)
    ax.plot(P[:, 0], P[:, 1], color=colour, lw=lw, ls=ls, solid_capstyle="round", zorder=z + 0.5)


def spline_patch(fld: A.Field, centre, half, n=121):
    xs, ys = np.linspace(centre[0] - half, centre[0] + half, n), np.linspace(centre[1] - half, centre[1] + half, n)
    return xs, ys, fld.spl(xs, ys)


def save(pg, path: Path) -> None:
    pg.fig.savefig(path, dpi=300)
    pg.fig.savefig(path.with_suffix(".png"), dpi=170)



def real_view(RL: dict, C) -> tuple:
    """The drawn surface of MAP2K1-FZC and its axes as ``case_figure_draw.draw_row`` sets them (the well-sampled part,
    the marks and the string, with a margin of a tenth)."""
    S, doc = RL["iid"]["S"], RL["doc"]
    Fd = C.display_surface(REAL)
    main = np.isfinite(Fd) & (Fd <= C.CAP + 4)
    reach = np.isfinite(Fd) & ((Fd <= C.CAP - 4) | (C.iid_ess(REAL) >= 1.0))
    ii, jj = np.nonzero(reach)
    P = np.array(doc["edges"][0]["string_xy"])
    xa = [S["xe"][ii.min()], S["xe"][ii.max() + 1]] + [s["xy"][0] for s in doc["states"]] + [P[:, 0].min(), P[:, 0].max()]
    ya = [S["ye"][jj.min()], S["ye"][jj.max() + 1]] + [s["xy"][1] for s in doc["states"]] + [P[:, 1].min(), P[:, 1].max()]
    lims = [(min(v) - 0.10 * (max(v) - min(v)), max(v) + 0.10 * (max(v) - min(v))) for v in (xa, ya)]
    xc, yc = 0.5 * (S["xe"][1:] + S["xe"][:-1]), 0.5 * (S["ye"][1:] + S["ye"][:-1])
    return xc, yc, np.where(main, Fd, np.nan), lims


def sci(v: float) -> str:
    e = int(np.floor(np.log10(v)))
    return rf"${v / 10 ** e:.1f}\times10^{{{e}}}$"


def cross(ax, x, y, colour, ms=5.5, **kw):
    ax.plot(x, y, marker="x", ms=ms + 1.5, mew=3.0, color="white", zorder=8, ls="none", **kw)
    ax.plot(x, y, marker="x", ms=ms, mew=1.5, color=colour, zorder=9, ls="none", **kw)


def fig_states(plt, SP, T: dict, RL: dict, numbers: dict) -> None:
    """Labels inside the panels are symbols or one or two words (the author, 29 Nov 2026: "Use the Arrow Potts SM
    style to calibrate the style of labels inside figures. I'm not very wordy."); the caption carries the rest."""
    from matplotlib.patches import Rectangle

    from scripts.paper import case_figure_draw as C

    FS, LW, INK = SP.FS, SP.LW, SP.INK
    H = 6.72
    pg = SP.Page(plt, H)
    R = T["iid"]
    S = R["S"]
    sup = S["sup"]
    F = np.where(sup, S["F"], np.nan)
    fld = A.Field(F, sup)
    idx = np.arange(NB, dtype=float)
    by_id = {s["id"]: s for s in R["states"]}
    rej = sorted(R["rejected"], key=lambda r: r["F"])
    shelf = rej[0]  # the shallow hollow on the shelf (a)

    def below(q):  # the minima already kept when ``find_states`` reaches the grid minimum q (they are lower)
        return {tuple(s["bin"]) for s in R["states"] if F[tuple(s["bin"])] < F[q]}

    cs3 = cross_section(F, sup, fld, tuple(by_id[3]["bin"]), below(tuple(by_id[3]["bin"])))
    csa = cross_section(F, sup, fld, tuple(shelf["bin"]), below(tuple(shelf["bin"])))
    assert abs(cs3["depth"] - by_id[3]["depth"]) < 1e-9 and abs(csa["depth"] - shelf["depth"]) < 1e-9
    assert cs3["target"] == csa["target"] == tuple(by_id[1]["bin"])

    # ---- A: the sampled surface and its grid minima
    sq, xa = 2.20, 0.62
    y1 = H - 0.10 - sq
    ax = pg.ax(xa, y1, sq, sq)
    pcm = draw_surface(ax, idx, idx, F, TOY_CAP, 1.0)
    for cs in (cs3, csa):
        P = np.array(cs["route"], dtype=float)
        ax.plot(P[:, 0], P[:, 1], color="white", lw=2.6, zorder=4)
        ax.plot(P[:, 0], P[:, 1], color=INK, lw=1.3, ls=(0, (1.0, 1.4)), zorder=5)
    for r in rej:
        cross(ax, *r["u"], C.TS_RED, clip_on=False)
    for s in R["states"]:
        C.glyph(ax, s["u"][0], s["u"][1], "state", str(s["id"]), size=FS["note"])
    ax.text(shelf["u"][0] - 5.0, shelf["u"][1] + 1.0, "a", fontsize=FS["label"], ha="right", va="center", path_effects=halo())
    ax.set_xlim(-0.5, NB - 0.5)
    ax.set_ylim(-0.5, NB - 0.5)
    ax.set_xticks([0, 40, 80])
    ax.set_yticks([0, 40, 80])
    ax.set_xlabel("$u_1$", labelpad=2)
    ax.set_ylabel("$u_2$", labelpad=1)
    colour_bar(pg, pcm, xa + sq + 0.10, y1 + 0.55, 1.10, TOY_CAP, FS, C.F_LABEL)
    pg.letter(0.06, y1 + sq - 0.13, "A")

    # ---- B: Newton refinement on the spline and the Hessian at the stationary point
    xb = 4.10
    s2 = by_id[2]
    q = tuple(s2["bin"])
    c0 = np.array(q, dtype=float)
    tr = newton_trace(fld, c0)
    ev, evec = np.linalg.eigh(fld.hess(tr[-1]))
    assert np.allclose(tr[-1], s2["u"], atol=1e-9) and np.allclose(ev, s2["eig"], atol=1e-12)
    ax = pg.ax(xb, y1, sq, sq)
    hw = 2.0  # the three by three bins round the grid minimum, and half a bin of room for the labels
    xs, ys, Z = spline_patch(fld, c0, hw)
    ax.add_patch(Rectangle(c0 - 0.5, 1, 1, fc="#f1ead0", ec="none", zorder=0))
    ax.contour(xs, ys, Z.T, levels=fld.f(tr[-1]) + ev[0] * (0.45 * np.arange(1, 9)) ** 2 / 2, colors="#a8a8a8", linewidths=0.7, zorder=1)
    for k in (-1.5, -0.5, 0.5, 1.5):
        ax.plot([c0[0] + k] * 2, [c0[1] - 1.5, c0[1] + 1.5], color="#bdbdbd", lw=0.6, zorder=1)
        ax.plot([c0[0] - 1.5, c0[0] + 1.5], [c0[1] + k] * 2, color="#bdbdbd", lw=0.6, zorder=1)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):  # the top row under the top edge of its bins, the others over the bottom edge: clear of the arrows
            ax.text(c0[0] + di, c0[1] + dj + (0.45 if dj == 1 else -0.45), f"{F[q[0] + di, q[1] + dj]:.3f}", fontsize=8.8, color="#4a4a4a",
                    ha="center", va="top" if dj == 1 else "bottom", zorder=2)
    half = 0.85 * np.sqrt(ev[0] / ev)  # semi-axes of one level ellipse of the quadratic form, the long one 0.85 bins
    tips = []
    for k, col in ((0, E1), (1, E2)):
        d = evec[:, k] * np.sign(evec[1, k])  # pointing up
        arrow(ax, tr[-1] - half[k] * d, tr[-1] + half[k] * d, col, lw=1.6, head=9, style="<|-|>", z=5)
        tips.append(tr[-1] + half[k] * d)
    order = np.argsort([t[0] for t in tips])  # the value of the left tip at the top left, of the right tip at the top right
    for side, k in zip(("left", "right"), order):
        ax.text(c0[0] + (-1.93 if side == "left" else 1.93), c0[1] + 1.77, rf"$\lambda_{k + 1}={ev[k]:.3f}$", color=(E1, E2)[k],
                fontsize=FS["label"], ha=side, va="center", zorder=7)
    for a_, b_ in zip(tr[:-1], tr[1:]):
        if np.hypot(*(b_ - a_)) > 0.02:
            arrow(ax, a_, b_, INK, lw=1.5, head=8, z=8)
    ax.plot(*tr[0], "o", ms=6.0, mfc="white", mec=INK, mew=1.3, zorder=9)
    ax.plot(*tr[-1], "o", ms=5.0, color=INK, zorder=9)
    ax.text(tr[0][0] - 0.10, tr[0][1] + 0.10, r"$\mathbf{u}_0$", fontsize=FS["label"], ha="right", va="bottom", zorder=9, path_effects=halo())
    ax.text(tr[-1][0] + 0.30, tr[-1][1] - 0.13, r"$\mathbf{u}_\star$", fontsize=FS["label"], ha="left", va="center", zorder=9,
            path_effects=halo())
    ax.set_xlim(c0[0] - hw, c0[0] + hw)
    ax.set_ylim(c0[1] - hw, c0[1] + hw)
    ax.set_xticks([q[0] - 1, q[0], q[0] + 1])
    ax.set_yticks([q[1] - 1, q[1], q[1] + 1])
    ax.set_xlabel("$u_1$", labelpad=2)
    ax.set_ylabel("$u_2$", labelpad=1)
    moved = float(np.hypot(*(tr[-1] - tr[0])))
    pg.letter(xb - 0.56, y1 + sq - 0.13, "B")

    # ---- C: the depth test as a flooding picture, along the lowest routes from a and from 3 to the deeper minimum 1
    h2, xc_, wc = 1.45, 0.62, 2.30
    y2 = y1 - 0.57 - h2
    ax = pg.ax(xc_, y2, wc, h2)
    zax = ax.inset_axes([0.30, 0.46, 0.27, 0.52])
    for cs, sign in ((csa, -1.0), (cs3, 1.0)):
        L, tot = cs["level"], cs["x"][-1]
        pos = np.concatenate([sign * (tot + cs["tail_x"][::-1]), sign * (tot - cs["x"])])
        val = np.concatenate([cs["tail_F"][::-1], cs["F"]])
        wet = (val < L) & (np.abs(pos) >= tot - cs["x"][int(np.argmax(cs["F"]))])
        for a_ in (ax, zax):
            a_.fill_between(pos, val, L, where=wet, color=WATER, lw=0, zorder=1, interpolate=True)
            a_.plot(sign * (tot - cs["x"]), cs["F"], color=INK, lw=LW["line"], zorder=3)
            a_.plot(sign * (tot + cs["tail_x"]), cs["tail_F"], color=INK, lw=LW["thin"], ls=(0, (1.2, 1.4)), zorder=3)
            a_.plot(pos[wet][[0, -1]], [L, L], color=E1, lw=LW["thin"], zorder=2)
    ax.set_xlim(-(csa["x"][-1] + csa["tail_x"][-1]) - 1, cs3["x"][-1] + cs3["tail_x"][-1] + 1)
    ax.set_ylim(-0.35, 7.9)
    ax.set_yticks([0, 2, 4, 6])
    ticks = [-40, -20, 0, 20, 40, 60]
    ax.set_xticks(ticks, [str(abs(t)) for t in ticks])
    ax.set_xlabel(r"$\ell$", labelpad=1)
    ax.set_ylabel(C.F_LABEL, labelpad=2)
    C.glyph(ax, 0.0, 0.95, "state", "1", size=FS["note"])
    x3, f3, l3 = cs3["x"][-1], cs3["F"][0], cs3["level"]
    C.glyph(ax, x3 + 9.0, f3 + 0.25, "state", "3", size=FS["note"])
    arrow(ax, (x3, f3), (x3, l3), INK, lw=1.3, head=7, style="<|-|>", z=6)
    ax.text(x3 + 1.5, 0.5 * (f3 + l3) + 0.05, "$D$", fontsize=FS["label"], ha="left", va="center", zorder=7)
    ax.annotate(r"$F_\theta^{\mathregular{join}}$", xy=(x3 - 7.0, l3), xytext=(x3 - 3.0, l3 + 1.35), fontsize=FS["label"], ha="center",
                va="bottom", arrowprops=dict(arrowstyle="-", color=INK, lw=0.6, shrinkA=1, shrinkB=1))
    ax.text(x3 + 0.5, f3 - 0.55, rf"$D={cs3['depth']:.2f}$", fontsize=FS["note"], ha="center", va="top")
    ax.text(x3 + 0.5, f3 - 1.60, "pass", fontsize=FS["note"], ha="center", va="top")
    xq, fq, lq = -csa["x"][-1], csa["F"][0], csa["level"]
    zax.set_xlim(xq - 8, xq + 8)
    zax.set_ylim(fq - 0.20, lq + 0.92)
    zax.set_xticks([])
    zax.set_yticks([])
    for sp in ("top", "right"):
        zax.spines[sp].set_visible(True)
    arrow(zax, (xq, fq), (xq, lq), INK, lw=1.3, head=6, style="<|-|>", z=6)
    zax.text(xq + 1.6, lq + 0.07, rf"$D={csa['depth']:.2f}$", fontsize=FS["note"], ha="center", va="bottom")
    zax.text(xq + 1.6, lq + 0.47, "fail", fontsize=FS["note"], ha="center", va="bottom")
    cross(zax, xq - 4.6, fq + 0.03, C.TS_RED)
    zax.text(xq - 6.0, fq + 0.03, "a", fontsize=FS["label"], ha="right", va="center")
    ax.indicate_inset_zoom(zax, edgecolor="#555555", lw=0.7, alpha=1.0)
    pg.letter(0.06, y2 + h2 - 0.13, "C")

    # ---- D: bootstrap persistence of the three states (the two numbers ``hollow`` compares, in each bootstrap surface)
    xd, wd = xc_ + wc + 0.70, 1.10
    ax = pg.ax(xd, y2, wd, h2)
    per = {}
    rng = np.random.default_rng(3)
    for i, col in ((1, INK), (2, E1), (3, E2)):
        hm = hollow_margins(R["reps"], tuple(by_id[i]["bin"]), sup, F)
        assert abs(hm["fraction"] - by_id[i]["persistence"]) < 1e-12
        per[i] = hm
        ax.plot(hm["rim"] - hm["inside"], 3 - i + rng.uniform(-0.22, 0.22, A.N_BOOT), "o", ms=3.6, mfc=col, mec=col, alpha=0.8, ls="none",
                zorder=3)
        ax.text(1.30, 3 - i, f"{int(round(hm['fraction'] * A.N_BOOT))}/{A.N_BOOT}", fontsize=FS["note"], ha="left", va="center")
    ax.axvline(0.0, color=INK, lw=LW["thin"], ls=(0, (4, 2)))
    ax.text(-0.05, 2.72, "fail", fontsize=FS["note"], ha="right", va="center", color="#444444")
    ax.text(0.07, 2.72, "pass", fontsize=FS["note"], ha="left", va="center", color="#444444")
    ax.set_xlim(-0.42, 1.95)
    ax.set_ylim(-0.6, 3.05)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    for i in (1, 2, 3):
        C.glyph(ax, -0.70, 3 - i, "state", str(i), size=FS["note"])
        ax.texts[-1].set_clip_on(False)
    ax.set_xlabel(r"$\Delta_j$", labelpad=1)
    pg.letter(xd - 0.50, y2 + h2 - 0.13, "D")

    # ---- E: the candidates of the two methods (filled: at least 1 deep on that method's surface)
    xe_, we = xd + wd + 0.78, 0.96
    ax = pg.ax(xe_, y2, we, h2)
    ax.axis("off")
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(-0.3, 4.6)
    cl = [next(c for c in T["clusters"] if c.get("state") == i) for i in (1, 2, 3)]
    cl.append(next(c for c in T["clusters"] if c.get("state") is None and LC._dist(c["u"], shelf["u"]) <= LC.R_C))
    for j, c in enumerate(cl):
        if c.get("state"):
            C.glyph(ax, j, 4.0, "state", str(c["state"]), size=FS["note"])
        else:
            cross(ax, j - 0.18, 4.0, C.TS_RED)
            ax.text(j + 0.10, 4.0, "a", fontsize=FS["label"], ha="left", va="center")
        for i, m in enumerate(("iid", "biased")):
            r = c["by"].get(m)
            if r is not None:
                ax.plot(j, 2.85 - 1.0 * i, "o", ms=8.0, mfc=INK if r.get("deep", True) else "white", mec=INK, mew=1.3)
        ax.text(j, 0.65, f"{LC._dist(c['by']['iid']['u'], c['by']['biased']['u']):.1f}", fontsize=FS["note"], ha="center", va="center")
    for yy, txt in ((2.85, "i.i.d."), (1.85, "biased"), (0.65, r"$|\Delta\mathbf{u}|$")):
        ax.text(-0.85, yy, txt, fontsize=FS["note"], ha="right", va="center")
    pg.letter(xe_ - 0.78, y2 + h2 - 0.13, "E")

    # ---- F: MAP2K1-FZC
    hm_, wm, xf = 1.20, 2.20, 0.62
    y3 = y2 - 0.60 - hm_
    ax = pg.ax(xf, y3, wm, hm_)
    xcr, ycr, Fd, lims = real_view(RL, C)
    pcm = draw_surface(ax, xcr, ycr, Fd, C.CAP, 2.0)
    doc, Ri = RL["doc"], RL["iid"]
    rj = sorted(Ri["rejected"], key=lambda r: r["F"])
    for r in rj:
        cross(ax, *r["xy"], C.TS_RED)
    ax.text(rj[0]["xy"][0], rj[0]["xy"][1] - 0.035, "c", fontsize=FS["label"], ha="center", va="top", path_effects=halo())
    for s in doc["states"]:
        C.glyph(ax, s["xy"][0], s["xy"][1], "state", str(s["id"]), size=FS["note"])
    ax.set_xlim(*lims[0])
    ax.set_ylim(*lims[1])
    ax.set_xlabel("$s_1$ (Å)", labelpad=2)
    ax.set_ylabel("$s_2$ (Å)", labelpad=2)
    colour_bar(pg, pcm, xf + wm + 0.10, y3 + 0.08, 0.85, C.CAP, FS, C.F_LABEL)
    pg.letter(0.06, y3 + hm_ - 0.13, "F")
    ax = pg.ax(3.72, y3 - 0.38, 2.72, hm_ + 0.50)
    ax.axis("off")
    ax.set_xlim(0, 2.72)
    ax.set_ylim(0, 7.6)
    xcol = [1.22, 1.86, 2.46]
    st = {s["id"]: s for s in Ri["states"]}
    c_r = rj[0]
    ccl = next(c for c in RL["clusters"] if LC._dist(c["u"], c_r["u"]) <= LC.R_C and "iid" in c["by"])

    def n_deep(c):
        return sum(1 for r in c["by"].values() if r.get("deep", True))

    cst = {i: next(c for c in RL["clusters"] if c.get("state") == i) for i in (1, 2)}
    nm = len(doc["readings"])

    def bound(s):
        return f"{max(1.0, 3 * s['err']):.2f}".rstrip("0").rstrip(".")

    rows = [(r"$\lambda_1,\lambda_2$", [f"{s['eig'][0]:.2f}, {s['eig'][1]:.2f}" for s in (st[1], st[2], c_r)]),
            ("$D$", [r"$\infty$", f"{st[2]['depth']:.2f}", f"{c_r['depth']:.2f}"]),
            (r"$\max(1,3\sigma)$", [bound(s) for s in (st[1], st[2], c_r)]),
            (r"$n_{\mathregular{eff}}$", [sci(st[1]["ess_bin"]), sci(st[2]["ess_bin"]), f"{c_r['ess_bin']:.1f}"]),
            ("bootstrap", [f"{int(round(st[i]['persistence'] * A.N_BOOT))}/{A.N_BOOT}" for i in (1, 2)] + ["–"]),
            ("methods", [f"{n_deep(cst[1])}/{nm}", f"{n_deep(cst[2])}/{nm}", f"{n_deep(ccl)}/{nm}"]),
            ("", ["pass", "pass", "fail"])]
    C.glyph(ax, xcol[0], 7.05, "state", "1", size=FS["note"])
    C.glyph(ax, xcol[1], 7.05, "state", "2", size=FS["note"])
    cross(ax, xcol[2] - 0.07, 7.05, C.TS_RED)
    ax.text(xcol[2] + 0.05, 7.05, "c", fontsize=FS["label"], ha="left", va="center")
    ax.plot([0.0, 2.72], [6.52, 6.52], color=INK, lw=0.7)
    for k, (lab, vals) in enumerate(rows):
        yy = 6.02 - 0.93 * k
        ax.text(0.0, yy, lab, fontsize=FS["note"], ha="left", va="center")
        for x_, v in zip(xcol, vals):
            ax.text(x_, yy, v, fontsize=FS["note"], ha="center", va="center")

    numbers["states"] = {
        "toy": {"samples_iid": N_IID, "samples_biased": N_BIASED, "grid": NB, "kernel_bins": A.SIGMA, "bootstrap_surfaces": A.N_BOOT,
                "states": [{k: s[k] for k in ("id", "bin", "u", "F", "err", "depth", "ess_bin", "persistence", "eig", "eig_fd")} for s in R["states"]],
                "rejected": [{k: r.get(k) for k in ("bin", "u", "F", "err", "depth", "ess_bin", "eig", "why")} for r in rej],
                "newton_state2": {"start": list(q), "end": tr[-1].tolist(), "steps": len(tr) - 1, "moved_bins": moved,
                                  "grid_values_3x3": F[q[0] - 1:q[0] + 2, q[1] - 1:q[1] + 2].tolist()},
                "depth_3": {"level": cs3["level"], "depth": cs3["depth"], "bound": max(1.0, 3 * by_id[3]["err"])},
                "depth_a": {"level": csa["level"], "depth": csa["depth"], "bound": max(1.0, 3 * shelf["err"])},
                "persistence_margins": {str(i): {"min": float(np.min(h["rim"] - h["inside"])), "max": float(np.max(h["rim"] - h["inside"])),
                                                  "fraction": h["fraction"]} for i, h in per.items()},
                "clusters": [{"state": c.get("state"), "apart_bins": LC._dist(c["by"]["iid"]["u"], c["by"]["biased"]["u"]),
                              "by": {m: {"depth": r["depth"], "deep": r.get("deep", True), "u": r["u"]} for m, r in c["by"].items()}}
                             for c in cl]},
        "mek1": {"states": [{k: s[k] for k in ("id", "bin", "u", "F", "err", "depth", "ess_bin", "persistence", "eig", "eig_fd")} for s in Ri["states"]],
                 "rejected_c": {k: c_r.get(k) for k in ("bin", "xy", "F", "err", "depth", "ess_bin", "eig", "why")},
                 "bound_c": max(1.0, 3 * c_r["err"]),
                 "methods_deep": {"1": n_deep(cst[1]), "2": n_deep(cst[2]), "c": n_deep(ccl), "c_held_by": sorted(ccl["by"])},
                 "rejected_iid_grid_minima": len(rj)}}
    save(pg, OUT / "fig_si_state_identification.pdf")
    plt.close(pg.fig)


def nice_factor(v: float) -> int:
    """The largest of 1, 2, 5 times a power of ten not above v."""
    e = 10 ** np.floor(np.log10(v))
    return int(max(m for m in (1, 2, 5) if m * e <= v) * e)


def fig_paths(plt, SP, T: dict, RL: dict, numbers: dict) -> None:
    """Same label rule as ``fig_states``: symbols or one or two words inside the panels."""
    from scripts.paper import case_figure_draw as C

    FS, LW, INK = SP.FS, SP.LW, SP.INK
    CONT = "#b4b4b4"  # contour lines of the spline in the close-ups (no fill there: the symbols carry the panel)
    H = 6.36
    pg = SP.Page(plt, H)
    S = T["S"]
    sup = S["sup"]
    F = np.where(sup, S["F"], np.nan)
    fld = A.Field(F, sup)
    idx = np.arange(NB, dtype=float)
    doc = T["doc"]
    E12 = T["strings"]["edges"][(1, 2)]
    Hs = E12["hist"]
    phi0, phi = Hs["snaps"][0], Hs["phi"]
    held = {h["id"]: h for h in T["held"]}
    e12 = next(e for e in doc["edges"] if (e["from"], e["to"]) == (1, 2))
    ts = E12["cls"]["transition_states"][0]

    def unit(v):
        return v / max(float(np.hypot(*v)), 1e-12)

    def tangent(P, k_):
        return unit(np.gradient(P, axis=0)[k_])

    def close_up(ax, centre, half, step):
        xs, ys, Z = spline_patch(fld, centre, half, 161)
        lo = np.floor(Z.min() / step) * step
        ax.contour(xs, ys, Z.T, levels=np.arange(lo, Z.max() + step, step), colors=CONT, linewidths=0.6, zorder=1)
        ax.set_xlim(centre[0] - half, centre[0] + half)
        ax.set_ylim(centre[1] - half, centre[1] + half)

    # ---- A: the definition, on the initial string (a curve off the path) and on the converged string
    sq, xA, xB, xC = 1.60, 0.58, 2.74, 4.86
    y1 = H - 0.10 - sq
    ax = pg.ax(xA, y1, sq, sq)
    off = np.min(np.hypot(phi0[:, None, 0] - phi[None, :, 0], phi0[:, None, 1] - phi[None, :, 1]), axis=1)  # bins off the converged string
    k = 4 + int(np.argmax((E12["perp0"] * np.minimum(off, 2.5))[4:-4]))
    p = phi0[k]
    j = int(np.argmin(np.hypot(*(phi - p).T)))
    g, t = fld.grad(p), tangent(phi0, k)
    g_par = (g @ t) * t
    g_perp = g - g_par
    hw = 7.0
    sg = 0.50 * hw / float(np.hypot(*g))  # bins drawn per unit of gradient
    centre = 0.5 * (p + phi[j]) + 0.30 * sg * g
    close_up(ax, centre, hw, 0.25)
    ax.plot(phi0[:, 0], phi0[:, 1], color=RAMP[1], lw=1.5, zorder=3)
    ax.plot(phi[:, 0], phi[:, 1], color=INK, lw=1.5, zorder=3)
    for a_ in (p + sg * g_par, p + sg * g_perp):
        ax.plot([a_[0], p[0] + sg * g[0]], [a_[1], p[1] + sg * g[1]], color="#8a8a8a", lw=0.7, ls=(0, (2, 2)), zorder=4)
    arrow(ax, p, p + sg * g_par, "#8a8a8a", lw=1.4, head=8, z=5)
    arrow(ax, p, p + sg * g_perp, C.TS_RED, lw=1.8, head=9, z=6)
    arrow(ax, p, p + sg * g, INK, lw=1.8, head=9, z=7)
    ax.plot(*p, "o", ms=5.0, color=INK, zorder=9)
    ax.text(*(p + sg * g + 1.25 * unit(g)), r"$\nabla F_\theta$", fontsize=FS["label"], ha="center", va="center", zorder=9)
    ax.text(*(p + sg * g_perp + 1.0 * unit(g_perp) - 0.9 * unit(g_par)), r"$[\nabla F_\theta]^{\perp}$", fontsize=FS["label"], color=C.TS_RED,
            ha="center", va="center", zorder=9)
    kt = k - 5 if g @ t > 0 else k + 5  # the unit tangent, drawn a few images away from the gradient
    tt = tangent(phi0, kt)
    arrow(ax, phi0[kt], phi0[kt] + 2.0 * tt, INK, lw=1.4, head=8, z=8)
    away = unit(phi0[kt] - phi[int(np.argmin(np.hypot(*(phi - phi0[kt]).T)))])
    ax.text(*(phi0[kt] + 1.0 * tt + 1.0 * away), r"$\hat{\mathbf{t}}$", fontsize=FS["label"], ha="center", va="center", zorder=9)
    g2 = fld.grad(phi[j])
    arrow(ax, phi[j], phi[j] + sg * g2, INK, lw=1.8, head=9, z=7)
    ax.plot(*phi[j], "o", ms=5.0, color=INK, zorder=9)
    side = unit(phi[j] - p)  # the label of the path on the far side of the path from the curve
    ax.text(*(phi[j] + 0.25 * sg * g2 + 2.1 * side), r"$[\nabla F_\theta]^{\perp}=0$", fontsize=FS["label"], ha="center", va="center", zorder=9)
    ax.set_xlabel("$u_1$", labelpad=2)
    ax.set_ylabel("$u_2$", labelpad=1)
    ax.xaxis.set_major_locator(plt.MultipleLocator(4))
    ax.yaxis.set_major_locator(plt.MultipleLocator(4))
    pg.letter(0.06, y1 + sq - 0.13, "A")

    # ---- B: the lowest grid route through the two basins
    ax = pg.ax(xB, y1, sq, sq)
    draw_surface(ax, idx, idx, F, TOY_CAP, 1.0)
    veil = sup & ~E12["allowed"]
    ax.contourf(idx, idx, veil.T.astype(float), levels=[0.5, 1.5], colors=["white"], alpha=0.55, zorder=2)
    ax.contour(idx, idx, E12["allowed"].T.astype(float), levels=[0.5], colors=[INK], linewidths=0.8, zorder=3)
    route = np.array(E12["route"], dtype=float)
    string_line(ax, route, INK, lw=1.4)
    hb = E12["border_bin"]
    ax.plot(hb[0], hb[1], marker="D", ms=5.0, mfc="white", mec=INK, mew=1.1, zorder=8)
    for i in (1, 2):
        C.glyph(ax, held[i]["u"][0], held[i]["u"][1], "state", str(i), size=FS["note"])
    ax.set_xlim(-8.5, 111.5)
    ax.set_ylim(-18.5, 101.5)
    ax.set_xticks([0, 40, 80])
    ax.set_yticks([0, 40, 80])
    ax.set_xlabel("$u_1$", labelpad=2)
    ax.set_ylabel("$u_2$", labelpad=1)
    ax.text(0.5, 0.025, r"$\mathcal{C}=\sum\Vert\Delta b\Vert\,\langle e^{F_\theta}\rangle$", transform=ax.transAxes, fontsize=FS["label"] + 1.1,
            ha="center", va="bottom", zorder=9)  # a little larger: the subscript of the exponent is the smallest glyph of the figure
    pg.letter(xB - 0.52, y1 + sq - 0.13, "B")

    # ---- C: one iteration of the string from 1 to 2, where it bends, the displacements enlarged
    ax = pg.ax(xC, y1, sq, sq)
    it_c = 1001
    d = Hs["steps"][it_c]
    pc, st = d["phi"], d["step"]
    tg = np.gradient(pc, axis=0)
    tg /= np.hypot(*tg.T)[:, None]
    normal = np.hypot(*(st - (st * tg).sum(1)[:, None] * tg).T)
    kc = 4 + int(np.argmax(normal[4:-4]))
    spacing = float(np.hypot(*np.diff(pc, axis=0).T).mean())
    mag = nice_factor(0.80 * spacing / np.hypot(*st[kc - 2:kc + 3].T).max())
    star = pc + mag * st
    new = _resample(star, N_STRING)
    hwc = 2.2 * spacing
    cc = 0.5 * (pc[kc] + star[kc]) + np.array([-0.25, -0.2])
    close_up(ax, cc, hwc, 0.1)
    ax.plot(pc[:, 0], pc[:, 1], color=INK, lw=1.3, zorder=3)
    ax.plot(star[:, 0], star[:, 1], color=E2, lw=1.3, ls=(0, (3, 1.6)), zorder=3)
    def inside(P_):  # marks are drawn whole or not at all
        return np.abs(P_ - cc).max(axis=-1) < hwc - 0.28

    for a_, b_ in zip(pc, star):
        if np.hypot(*(b_ - a_)) > 0.2 and inside(a_) and inside(b_):
            arrow(ax, a_, b_, E2, lw=1.5, head=8, z=6)
    ax.plot(*new[inside(new)].T, "s", ms=8.0, mfc="none", mec=E1, mew=1.4, ls="none", zorder=5, label=r"$\ell_k^{\mathregular{new}}$")
    ax.plot(*pc[inside(pc)].T, "o", ms=4.6, color=INK, ls="none", zorder=7, label=r"$\varphi_k$")
    ax.plot(*star[inside(star)].T, "o", ms=4.6, mfc="white", mec=E2, mew=1.3, ls="none", zorder=5.5, label=r"$\varphi_k^{\ast}$")
    ax.xaxis.set_major_locator(plt.MultipleLocator(2))
    ax.yaxis.set_major_locator(plt.MultipleLocator(2))
    ax.set_xlabel("$u_1$", labelpad=2)
    ax.set_ylabel("$u_2$", labelpad=1)
    hnd, lab = ax.get_legend_handles_labels()
    ax.legend([hnd[1], hnd[2], hnd[0]], [lab[1], lab[2], lab[0]], loc="lower right", frameon=False, handletextpad=0.1, borderpad=0.1,
              labelspacing=0.25, borderaxespad=0.2, fontsize=FS["label"])
    ax.text(0.04, 0.96, rf"$\times{mag}$", transform=ax.transAxes, fontsize=FS["label"], color=E2, ha="left", va="top", zorder=9)
    pg.letter(xC - 0.52, y1 + sq - 0.13, "C")

    # ---- D: the relaxing string and the converged strings of the three pairs
    sD = 1.85
    y2 = y1 - 0.55 - sD
    ax = pg.ax(xA, y2, sD, sD)
    draw_surface(ax, idx, idx, F, TOY_CAP, 1.0)
    for key, E in T["strings"]["edges"].items():
        if key != (1, 2):
            string_line(ax, E["hist"]["phi"], INK, lw=1.3, z=4.0)
    shown = [0, 1000, 3000]
    ax.plot(phi[:, 0], phi[:, 1], color="white", lw=3.2, zorder=4.8)
    for it, col in zip(shown, RAMP):
        ax.plot(Hs["snaps"][it][:, 0], Hs["snaps"][it][:, 1], color=col, lw=1.4, zorder=5.0 + 0.01 * shown.index(it))
    ax.plot(phi[:, 0], phi[:, 1], color=INK, lw=1.5, zorder=5.6)
    for (it, col), at in zip(list(zip(shown, RAMP)) + [(None, INK)], ((63.0, 66.0), (63.0, 58.0), (63.0, 50.0), (42.5, 63.0))):
        P_ = phi if it is None else Hs["snaps"][it]
        near = P_[int(np.argmin(np.abs(P_[:20, 1] - at[1])))]
        ax.annotate(str(Hs["iterations"] if it is None else it), xy=near, xytext=at, fontsize=FS["note"], color=INK, ha="left" if at[0] > near[0] else "right",
                    va="center", zorder=9, path_effects=halo(2.0), arrowprops=dict(arrowstyle="-", color=col, lw=1.0, shrinkA=1, shrinkB=1))
    for e in doc["edges"]:
        for x in e["transition_states"]:
            C.glyph(ax, x["u"][0], x["u"][1], "ts", size=FS["note"] - 1.5)
        for x in e["intermediates"]:
            C.glyph(ax, x["u"][0], x["u"][1], "inter", "i", size=FS["note"] + 0.6)
    for st_ in doc["states"]:
        C.glyph(ax, st_["u"][0], st_["u"][1], "state", str(st_["id"]), size=FS["note"])
    ax.set_xlim(24, 104)
    ax.set_ylim(22, 102)
    ax.set_xticks([40, 60, 80, 100])
    ax.set_yticks([40, 60, 80, 100])
    ax.set_xlabel("$u_1$", labelpad=2)
    ax.set_ylabel("$u_2$", labelpad=1)
    pg.letter(0.06, y2 + sD - 0.13, "D")

    # ---- E: the profile of the converged string from 1 to 2
    xE, wE = 2.99, 1.75
    ax = pg.ax(xE, y2, wE, sD)
    s_, Fv = np.array(E12["cls"]["s"]), Hs["F"]
    assert np.allclose(s_, e12["s"], atol=1e-9)
    for pl in e12["plateaus"]:
        ax.axvspan(pl["s0"], pl["s1"], color=C.PLATEAU, lw=0, zorder=0)
        ax.text(0.5 * (pl["s0"] + pl["s1"]), 7.3, "flat land", fontsize=FS["note"], ha="center", va="center")
    ax.plot(s_, Fv, color=INK, lw=LW["line"], zorder=3)
    low = max(Fv[0], Fv[-1])  # the higher of the two lowest points beside the maximum: the smaller height counts
    assert abs((ts["F_string"] - low) - ts["prominence"]) < 1e-9
    ax.plot([ts["s"], 1.0], [low, low], color=INK, lw=0.7, ls=(0, (1.2, 1.6)), zorder=2)
    arrow(ax, (ts["s"], low), (ts["s"], ts["F_string"] - 0.06), INK, lw=1.1, head=6, style="<|-|>", z=4)
    ax.annotate(r"$\geq\max(1,2\sigma)$", xy=(ts["s"] + 0.012, 0.5 * (low + ts["F_string"]) - 0.6), xytext=(1.03, 0.75), fontsize=FS["note"],
                ha="right", va="center", arrowprops=dict(arrowstyle="-", color=INK, lw=0.6, shrinkA=1, shrinkB=1))
    C.glyph(ax, 0.0, Fv[0], "state", "1", size=FS["note"])
    C.glyph(ax, 1.0, Fv[-1], "state", "2", size=FS["note"])
    for x in e12["intermediates"]:
        C.glyph(ax, x["s"], Fv[x["k"]], "inter", "i", size=FS["note"] + 0.6)
    for x in e12["transition_states"]:
        C.glyph(ax, x["s"], x["F_string"] + 0.55, "ts", size=FS["note"], box=False)
    ax.set_xlim(-0.07, 1.07)
    ax.set_ylim(-0.6, 7.8)
    ax.set_yticks([0, 2, 4, 6])
    ax.set_xticks([0, 0.5, 1.0], ["0", "0.5", "1"])
    ax.set_xlabel(r"$\ell/\ell_{M-1}$", labelpad=1)
    ax.set_ylabel(C.F_LABEL, labelpad=2)
    pg.letter(xE - 0.52, y2 + sD - 0.13, "E")

    # ---- F: the test at the maximum of the profile: Newton to the stationary point, its Hessian, the tangent
    sF = 1.30
    xF = 6.46 - sF
    ax = pg.ax(xF, y2 + sD - sF, sF, sF)
    u, us = np.array(ts["u"]), np.array(ts["u_string"])
    ev, evec = np.linalg.eigh(fld.hess(u))
    tang = tangent(phi, ts["k"])
    assert np.allclose(ev, ts["eig"], atol=1e-12) and abs(abs(evec[:, 0] @ tang) - ts["cos_neg_to_tangent"]) < 1e-12
    hwf = 3.8
    close_up(ax, u, hwf, 0.1)
    ax.plot(phi[:, 0], phi[:, 1], color=INK, lw=1.4, zorder=3)
    halfm, halfp = 1.45, min(1.45 * np.sqrt(abs(ev[0]) / ev[1]), 0.80 * hwf)
    vm, vp = evec[:, 0] * np.sign(evec[0, 0]), evec[:, 1] * np.sign(evec[1, 1])
    arrow(ax, u - halfp * vp, u + halfp * vp, E1, lw=1.7, head=9, style="<|-|>", z=6)
    arrow(ax, u - halfm * vm, u + halfm * vm, C.TS_RED, lw=1.9, head=9, style="<|-|>", z=7)
    ax.plot(*us, "o", ms=4.6, mfc="white", mec=INK, mew=1.2, zorder=9)
    ax.plot(*u, "o", ms=4.6, color=INK, zorder=9)
    kt = ts["k"] + 2
    arrow(ax, phi[kt], phi[kt] + 1.4 * tangent(phi, kt), INK, lw=1.4, head=8, z=8)
    nrm_t = np.array([-tangent(phi, kt)[1], tangent(phi, kt)[0]])
    ax.text(*(phi[kt] + 0.8 * tangent(phi, kt) - 0.85 * nrm_t * np.sign(nrm_t[1])), r"$\hat{\mathbf{t}}$", fontsize=FS["label"], ha="center",
            va="center", zorder=9)
    ax.text(*(u - (halfm + 0.15) * vm + 0.8 * vp), r"$\lambda_-$", fontsize=FS["label"], color=C.TS_RED, ha="center", va="center", zorder=9)
    ax.text(*(u + (halfp - 0.35) * vp + 0.75 * vm), r"$\lambda_+$", fontsize=FS["label"], color=E1, ha="center", va="center", zorder=9)
    ax.plot([u[0] + hwf - 1.75, u[0] + hwf - 0.75], [u[1] - hwf + 0.45] * 2, color=INK, lw=1.3, solid_capstyle="butt", zorder=9)
    ax.text(u[0] + hwf - 1.25, u[1] - hwf + 0.62, "1 bin", fontsize=FS["note"], ha="center", va="bottom", zorder=9)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(True)
    for n_, (txt, col) in enumerate(((rf"$\lambda_-={ev[0]:.3f}$", C.TS_RED), (rf"$\lambda_+={ev[1]:.3f}$", E1),
                                     (rf"$|\cos|={ts['cos_neg_to_tangent']:.2f}$", INK))):
        pg.fig.text((xF + 0.02) / SP.W, (y2 + sD - sF - 0.17 - 0.19 * n_) / H, txt, fontsize=FS["note"], color=col, ha="left", va="center")
    pg.letter(xF - 0.26, y2 + sD - 0.13, "F")

    # ---- G, H: MAP2K1-FZC
    hm_, wm = 1.20, 2.20
    y3 = y2 - 0.58 - hm_
    ax = pg.ax(0.62, y3, wm, hm_)
    xcr, ycr, Fd, lims = real_view(RL, C)
    pcm = draw_surface(ax, xcr, ycr, Fd, C.CAP, 2.0)
    dr = RL["doc"]
    er = dr["edges"][0]
    Er = RL["strings"]["edges"][(er["from"], er["to"])]
    tr_ = Er["cls"]["transition_states"][0]
    string_line(ax, np.array(er["string_xy"]), INK, lw=1.4)
    for x in er["transition_states"]:
        C.glyph(ax, x["xy"][0], x["xy"][1], "ts", size=FS["note"] - 1.5)
    for st_ in dr["states"]:
        C.glyph(ax, st_["xy"][0], st_["xy"][1], "state", str(st_["id"]), size=FS["note"])
    ax.set_xlim(*lims[0])
    ax.set_ylim(*lims[1])
    ax.set_xlabel("$s_1$ (Å)", labelpad=2)
    ax.set_ylabel("$s_2$ (Å)", labelpad=2)
    colour_bar(pg, pcm, 0.62 + wm + 0.10, y3 + 0.08, 0.85, C.CAP, FS, C.F_LABEL)
    pg.letter(0.06, y3 + hm_ - 0.13, "G")
    xH, wH = 3.95, 2.45
    ax = pg.ax(xH, y3, wH, hm_)
    sr, Fr = np.array(er["s"]), np.array(er["F"])
    ax.plot(sr, Fr, color=INK, lw=LW["line"], zorder=3)
    C.glyph(ax, 0.0, Fr[0], "state", "1", size=FS["note"])
    C.glyph(ax, 1.0, Fr[-1], "state", "2", size=FS["note"])
    C.glyph(ax, tr_["s"], tr_["F_string"] + 0.62, "ts", size=FS["note"], box=False)
    ax.set_xlim(-0.06, 1.06)
    ax.set_ylim(-0.7, 6.2)
    ax.set_yticks([0, 2, 4])
    ax.set_xticks([0, 0.5, 1.0], ["0", "0.5", "1"])
    ax.set_xlabel(r"$\ell/\ell_{M-1}$", labelpad=1)
    ax.set_ylabel(C.F_LABEL, labelpad=2)
    for n_, (txt, col) in enumerate(((rf"$\lambda_-={tr_['eig'][0]:.3f}$", C.TS_RED), (rf"$\lambda_+={tr_['eig'][1]:.3f}$", E1),
                                     (rf"$|\cos|={tr_['cos_neg_to_tangent']:.2f}$", INK))):
        ax.text(0.90, 0.40 - 0.15 * n_, txt, transform=ax.transAxes, fontsize=FS["note"], color=col, ha="right", va="center")
    pg.letter(xH - 0.52, y3 + hm_ - 0.13, "H")

    def edge_numbers(E, e):
        H_ = E["hist"]
        return {"images": N_STRING, "dtau": STRING_DT, "tolerance": STRING_TOL, "max_iterations": STRING_ITERS, "iterations": H_["iterations"],
                "converged": H_["converged"], "length_bins": E["cls"]["length_bins"], "route_level": E["level"], "slack": SLACK,
                "route_bins": len(E["route"]), "route_cost": E["cost"], "perp_gradient_max_initial": float(E["perp0"].max()),
                "perp_gradient_max_converged": float(E["perp"].max()), "tolerance_over_dtau": STRING_TOL / STRING_DT,
                "max_distance_initial_to_converged_bins": float(np.max(np.min(np.hypot(H_["snaps"][0][:, None, 0] - H_["phi"][None, :, 0],
                                                                                    H_["snaps"][0][:, None, 1] - H_["phi"][None, :, 1]), axis=1))),
                "transition_states": [{k_: x[k_] for k_ in ("k", "s", "F", "F_string", "prominence", "eig", "eig_fd", "cos_neg_to_tangent", "err",
                                                           "moved_bins", "note") if k_ in x} for x in E["cls"]["transition_states"]],
                "heights_above": [x["height_above"] for x in e["transition_states"]],
                "plateaus": e["plateaus"], "intermediates": [{k_: x[k_] for k_ in ("k", "s", "F", "methods")} for x in e["intermediates"]]}

    numbers["paths"] = {
        "toy": {f"{a}-{b}": edge_numbers(E, next(e for e in doc["edges"] if (e["from"], e["to"]) == (a, b))) for (a, b), E in T["strings"]["edges"].items()},
        "toy_panel_A": {"image": k, "grad": g.tolist(), "grad_norm": float(np.hypot(*g)), "perp_norm": float(np.hypot(*g_perp)),
                        "perp_norm_on_converged_image": float(E12["perp"][j])},
        "toy_panel_C": {"iteration": it_c, "image": kc, "magnification": mag, "largest_step_bins": float(np.hypot(*st.T).max()),
                        "image_spacing_bins": spacing},
        "toy_panel_D": {"iterations_shown": shown + [Hs["iterations"]]},
        "mek1": edge_numbers(Er, er)}
    save(pg, OUT / "fig_si_minimum_path.pdf")
    plt.close(pg.fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["states", "paths"])
    ap.add_argument("--rebuild", action="store_true", help="rerun the toy through the pipeline and rebuild the caches")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    T = toy_objects(a.rebuild)  # before the style is set: the pipeline's diagnostic figures change rcParams
    RL = cached("real", real_objects, a.rebuild)
    from scripts.paper.si_figures import sampling_pedagogy as SP

    plt = SP.setup()
    numbers_path = OUT / "numbers.json"
    numbers = json.loads(numbers_path.read_text()) if numbers_path.is_file() else {}
    if a.only in (None, "states"):
        fig_states(plt, SP, T, RL, numbers)
    if a.only in (None, "paths"):
        fig_paths(plt, SP, T, RL, numbers)
    numbers_path.write_text(json.dumps(numbers, indent=1, default=float))


if __name__ == "__main__":
    main()
