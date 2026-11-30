#!/usr/bin/env python
"""Teaching figure of the SI section "Exploration and Exploitation" (29 Nov 2026).

The author, on the SI: "it's jarring to me that we don't have the mathematical illustrations to explain the
methodologies and some elementary examples on how these things are being used". One figure, 6.5 in wide, in the family
of ``sampling_pedagogy.py`` (same fonts, sizes, page class), which follows the two scores of the section from the bins
to the front, first on an elementary example and then on p38alpha with SB203580 (target ``1a9u``):

  fig_si_scores.pdf   A pooled landscape, support and shared domain of the example, B bins visited by an independent
                      and a biased cell at three computes, C coverage against compute with the coverage law and the
                      local exponents, D one row of bins: surface of a cell, reference, offset, cap, E deviation of
                      every bin of the domain, F error against compute with the local exponents, G coverage against
                      error with the front, H to K the same for the real target (all eight targets in K)

    PYTHONPATH=src:. .pixi/envs/default/bin/python -P -m scripts.paper.si_figures.scores_pedagogy [--out DIR] [--seed-check]

Nothing here re-implements the scores. The cells of the example are written in the layout that
``frontier_absolute.gather`` hands to ``frontier_absolute.score_target`` (built with its ``bins_of`` and with
``convergence_basins.burnin_mask``), and ``score_target`` scores them as it scores the targets of the paper. The panels
that show the pieces of a score (support, domain, reference, offset, deviation) repeat the lines of ``score_target``
with its own functions and constants, and every such piece is checked against the value ``score_target`` returns. The
exponents are ``scaling_exponents.slope``, the coverage law is ``coverage_law_check.pooled_support``, the readings at a
budget are ``frontier_absolute.at``, and the front is the expression of ``prx_figures/sampling/tradeoff_figure.py``.
The real target is read from ``outputs/analysis/frontier_absolute/cache`` (the histograms behind Figure 3 of the main
text); rescoring them reproduces the stored ``frontier_absolute/<target>.json`` exactly, which is asserted.

The elementary example is the analytic mixture of ``states_and_paths.py`` (three wells and a shelf) with five cells, as
many as the methods of the paper: independent draws (one round costs one unit of compute), and four runs of a walk
under the bias V = (1 - 1/gamma) ln p, whose moves are reversible with respect to the mixture (a component is drawn
from its responsibility and the walker is refreshed inside it by a share phi of the variance, as a shooting move
refreshes a share of the noise) and are accepted with min{1, e^(-dV)}, so the walk samples p^(1/gamma) and a sample
carries the weight e^V. Two walks (gamma = 2 and 12) cost 0.5 independent rounds per round, and two more with the same
two biases cost 2, so each pair differs in the cost of a round alone. With five cells the reference of a cell pools
four others, each with at least 5 effective samples in a bin of the domain, so the threshold of 20 effective reference
samples holds by itself and the domain is the same for every cell, as for the seven targets of the paper with five
cells.

Every number the figure prints is written to ``numbers.json`` beside the PDF.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np

from scripts.paper import coverage_law_check as CL
from scripts.paper import scaling_exponents as SE
from scripts.progress_report import convergence_basins as CB
from scripts.progress_report import frontier_absolute as FA

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "outputs/analysis/si_pedagogy_20261129/scores"
NB = FA.NF  # 120
BURNIN = 0.4  # ``FesSpec.burnin`` of every campaign of the matrix (checked for the real target in ``real_objects``)
QUANTILES, PAD = (0.005, 0.995), 0.08  # extent of a basin map (``basin_structures.reference_density``)
X_MIN = SE.X_MIN  # 30
BUDGET = 1000.0  # ``paper_results.AGN_BUDGET``
REAL = "1a9u"  # p38alpha with SB203580: its coverage exponents are the medians over the eight targets
#: its two CVs as the SI figures name the axes of a real plane (ligand RMSD to the crystal 1A9U in angstrom, number of
#: contacts N_c between ligand and pocket), and the factors that carry the stored values to the printed units
REAL_AXES = ("$s_1$ (Å)", "$s_2$", 1.0, 1.0)

# ---------------------------------------------------------------------------------------------------------------------
# the elementary example
#: cell: (gamma of the bias, or None for independent draws; cost kappa of one round in independent rounds)
CELLS = {"iid": (None, 1.0), "mild": (2.0, 0.5), "strong": (12.0, 0.5), "mild_costly": (2.0, 2.0), "strong_costly": (12.0, 2.0)}
KAPPA = {m: k for m, (_g, k) in CELLS.items()}
WALKERS = 128
X_END = 3000.0  # every cell of the example runs to this compute
PHI_DECADES = 2.0  # the refreshed share phi of a move is log-uniform on [10^-PHI_DECADES, 1]
START = (38.0, 40.0)  # every walker starts at the minimum of well 1
SEED = 20261129
SEEDS_CHECK = tuple(range(200, 216))  # other seeds, for the stability of the front of panel G (``--seed-check``)
SHOW = ("iid", "strong")  # the cells of panel B
SHOW_X = (10.0, 100.0, 1000.0)  # the computes of panel B
PIECES = ("strong", 4)  # the cell and its scored round (index) that panels D and E take apart


def toy_model():
    from scripts.paper.si_figures import states_and_paths as ST

    return ST


def walk(rounds: int, gamma: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, float]:
    """``WALKERS`` walkers for ``rounds`` rounds under V = (1 - 1/gamma) ln p: positions (rounds, walkers, 2), the
    log weights V of the samples, and the share of accepted moves."""
    ST = toy_model()
    comps = ST.toy_components()
    mean = np.array([m for m, _c, _w in comps])
    chol = np.array([np.linalg.cholesky(c) for _m, c, _w in comps])
    icov = np.array([np.linalg.inv(c) for _m, c, _w in comps])
    lognorm = np.array([np.log(w) - np.log(2 * np.pi) - 0.5 * np.log(np.linalg.det(c)) for _m, c, w in comps])

    def parts(s):
        d = s[None, :, :] - mean[:, None, :]
        return lognorm[:, None] - 0.5 * np.einsum("kni,kij,knj->kn", d, icov, d)  # ln of w_k N_k(s)

    s = np.tile(np.array(START, dtype=float), (WALKERS, 1))
    lp = parts(s)
    out = np.empty((rounds, WALKERS, 2))
    lw = np.empty((rounds, WALKERS))
    accepted = 0
    for r in range(rounds):
        logp = np.logaddexp.reduce(lp, axis=0)
        resp = np.exp(lp - logp[None, :])
        k = (rng.random(WALKERS)[None, :] > np.cumsum(resp, axis=0)).sum(0).clip(max=len(comps) - 1)
        phi = 10.0 ** (-PHI_DECADES * rng.random(WALKERS))
        n = np.einsum("nij,nj->ni", chol[k], rng.normal(size=(WALKERS, 2)))
        new = mean[k] + np.sqrt(1.0 - phi)[:, None] * (s - mean[k]) + np.sqrt(phi)[:, None] * n
        lp_new = parts(new)
        logp_new = np.logaddexp.reduce(lp_new, axis=0)
        ok = np.log(rng.random(WALKERS)) < -(1.0 - 1.0 / gamma) * (logp_new - logp)
        s = np.where(ok[:, None], new, s)
        lp = np.where(ok[None, :], lp_new, lp)
        accepted += int(ok.sum())
        out[r] = s
        lw[r] = (1.0 - 1.0 / gamma) * np.logaddexp.reduce(lp, axis=0)
    return out, lw, accepted / (rounds * WALKERS)


def toy_samples() -> dict:
    """The five cells of the example: CVs, log weights, round and replica index of every sample."""
    ST = toy_model()
    cells = {}
    for i, (m, (gamma, kappa)) in enumerate(CELLS.items()):
        rng = np.random.default_rng(SEED + 1000 * i)
        rounds = int(round(X_END / kappa))
        step = np.repeat(np.arange(1, rounds + 1), WALKERS)
        if gamma is None:
            cv, lw, acc = ST.toy_sample(rounds * WALKERS, rng), np.zeros(rounds * WALKERS), None
        else:
            cv, lw, acc = walk(rounds, gamma, rng)
            cv, lw = cv.reshape(-1, 2), lw.ravel()
        cells[m] = {"cv": cv, "lw": lw, "step": step, "ridx": np.zeros(step.size, dtype=np.int64), "rounds": rounds,
                    "acceptance": acc}
    return cells


def toy_extent(cells: dict) -> tuple[np.ndarray, np.ndarray]:
    """Extent of the grid as a basin map sets it (``basin_structures.reference_density``): the 0.5% to 99.5% quantiles
    of the samples of every cell, widened by 8% on each side."""
    lo = np.array([min(np.quantile(c["cv"][:, k], QUANTILES[0]) for c in cells.values()) for k in range(2)])
    hi = np.array([max(np.quantile(c["cv"][:, k], QUANTILES[1]) for c in cells.values()) for k in range(2)])
    pad = PAD * (hi - lo)
    return lo - pad, hi + pad


def gather_toy(cells: dict, lo: np.ndarray, hi: np.ndarray) -> dict:
    """The example in the layout of ``frontier_absolute.gather`` (its lines for one cell, with the weights of the
    example in place of the loader's): final and per-round histograms on the fine grid, effective samples per bin,
    first visit of every bin and the compute of every scored round."""
    G: dict = {"u": 1.0, "cells": {}}  # one independent round costs one unit of compute
    for m, c in cells.items():
        cv, step, ridx, lw_all = c["cv"], c["step"], c["ridx"], c["lw"]
        fx_ = np.floor((cv[:, 0] - lo[0]) / (hi[0] - lo[0]) * NB).astype(int)
        fy_ = np.floor((cv[:, 1] - lo[1]) / (hi[1] - lo[1]) * NB).astype(int)
        inside = (fx_ >= 0) & (fx_ < NB) & (fy_ >= 0) & (fy_ < NB)
        flat = np.where(inside, fx_ * NB + fy_, -1)
        d = {"flat": flat}
        r_end = int(step.max())
        keep = CB.burnin_mask(step, ridx, r_end, BURNIN)
        final, bin_ess, _ = FA.bins_of(d, keep, NB, lw_all[keep])
        w = np.exp(lw_all[keep] - lw_all[keep].max())
        f = flat[keep]
        h = np.bincount(f[f >= 0], weights=w[f >= 0], minlength=NB * NB)
        rounds = np.unique(np.geomspace(3, r_end, FA.N_POINTS).astype(int))
        first = np.full(NB * NB, np.iinfo(np.int64).max)
        ok = (flat >= 0) & (step <= r_end)
        np.minimum.at(first, flat[ok], step[ok])
        gh = KAPPA[m] * rounds.astype(float)  # G(t), in the compute of one independent round
        H, BE = np.full((len(rounds), NB * NB), np.nan), np.zeros((len(rounds), NB * NB))
        for i, r in enumerate(rounds):
            kr = CB.burnin_mask(step, ridx, int(r), BURNIN)
            if kr.sum() >= 50:
                H[i], BE[i], _ = FA.bins_of(d, kr, NB, lw_all[kr])
        G["cells"][m] = {"final": final, "bin_ess": bin_ess, "raw": h / h.sum(), "rounds": rounds, "gh": gh, "first": first,
                         "H": H, "BE": BE, "r_end": r_end, "estimator": "snis",
                         "kish": float(w.sum() ** 2 / (w ** 2).sum() / w.size), "kept": int(keep.sum())}
    return G


# ---------------------------------------------------------------------------------------------------------------------
# the scores and their pieces


def score(t: str, G: dict) -> dict:
    """``frontier_absolute.score_target`` without its progress lines."""
    with contextlib.redirect_stdout(io.StringIO()):
        return FA.score_target(t, G)


def pooled_surface(G: dict) -> dict:
    """The lines of ``score_target`` that build the pooled surface, the support and the part of the domain every cell
    holds."""
    C = G["cells"]
    bin_ess = {m: c["bin_ess"] for m, c in C.items()}
    pooled = FA.pool({m: c["raw"] for m, c in C.items()}, bin_ess)
    with np.errstate(divide="ignore"):
        F_pool = -np.log(pooled / pooled.max())
    support = (pooled > 0) & (F_pool <= FA.THRESHOLD)
    core = support.copy()
    for m in C:
        core &= bin_ess[m] >= FA.MIN_CELL
    return {"pooled": pooled, "F": F_pool, "support": support, "core": core, "bin_ess": bin_ess}


def pieces(G: dict, m: str, i: int | None = None) -> dict:
    """The lines of ``score_target`` for cell ``m`` (at its scored round ``i``): reference, domain, the cell's surface,
    the bins that hold an estimate, the offset, the deviation of every bin and the error."""
    P = pooled_surface(G)
    C, bin_ess, support = G["cells"], P["bin_ess"], P["support"]
    others = [k for k in C if k != m]
    ref = FA.pool({k: C[k]["final"] for k in others},
                  {k: FA.smooth(bin_ess[k].reshape(NB, NB), norm=False).ravel() for k in others})
    n_ref = sum(bin_ess[k] for k in others)
    ref = ref / ref.sum()
    resolved = support & (ref > 0) & (n_ref >= FA.MIN_REF)
    with np.errstate(divide="ignore"):
        f_ref = -np.log(ref)
    domain = P["core"] & resolved
    out = {**P, "ref": ref, "f_ref": f_ref, "n_ref": n_ref, "domain": domain, "resolved": resolved, "others": others}
    if i is None:
        return out
    h = C[m]["H"][i]
    with np.errstate(divide="ignore", invalid="ignore"):
        fx = -np.log(h)
    seen = domain & np.isfinite(fx)
    s_ = seen[domain]
    with np.errstate(invalid="ignore"):
        dev = (fx - f_ref)[domain]
    c_x = float(np.mean(dev[s_]))
    dev = np.where(s_, dev - c_x, FA.CAP)
    err = float(np.sqrt(np.mean(np.minimum(dev ** 2, FA.CAP ** 2))))
    full = np.full(NB * NB, np.nan)
    full[domain] = dev
    out.update({"fx": fx, "seen": seen, "c_x": c_x, "dev": full, "error": err, "round": int(C[m]["rounds"][i]),
                "n_seen": int(seen.sum()), "n_capped": int((np.abs(dev[s_]) >= FA.CAP).sum()),
                "visited": C[m]["first"] <= C[m]["rounds"][i]})
    return out


def error_against(G: dict, m: str, f_other: np.ndarray) -> list:
    """The error of cell ``m`` at its scored rounds by the lines of ``score_target``, with the surface ``f_other`` in
    place of the reference (the domain stays that of the cell)."""
    P = pieces(G, m)
    domain, out = P["domain"], []
    for h in G["cells"][m]["H"]:
        with np.errstate(divide="ignore", invalid="ignore"):
            fx = -np.log(h)
        seen = domain & np.isfinite(fx)
        if not np.isfinite(h).any() or seen.sum() < 3:
            out.append(None)
            continue
        s_ = seen[domain]
        with np.errstate(invalid="ignore"):
            dev = (fx - f_other)[domain]
        dev = np.where(s_, dev - np.mean(dev[s_]), FA.CAP)
        out.append(float(np.sqrt(np.mean(np.minimum(dev ** 2, FA.CAP ** 2)))))
    return out


def exponents(doc: dict) -> dict:
    """Local exponents of every cell: ``scaling_exponents.slope`` of ln C and ln eps against ln x over x >= 30."""
    out = {}
    for m, c in doc["cells"].items():
        x, cov, err = SE.arr(c["x"]), SE.arr(c["coverage"]), SE.arr(c["error"])
        sc, se = SE.slope(x, cov, X_MIN), SE.slope(x, err, X_MIN)
        out[m] = {"coverage": sc[0] if sc else None, "error": se[0] if se else None, "n_cov": sc[2] if sc else 0,
                  "n_err": se[2] if se else 0}
    return out


def fit_line(x, y, lo: float = X_MIN) -> tuple[np.ndarray, np.ndarray]:
    """The least-squares line of ``scaling_exponents.slope`` over its own points, for drawing."""
    x, y = SE.arr(x), SE.arr(y)
    ok = np.isfinite(x) & np.isfinite(y) & (x >= lo) & (y > 0)
    a, b = np.polyfit(np.log(x[ok]), np.log(y[ok]), 1)
    xs = np.array([x[ok].min(), x[ok].max()])
    return xs, np.exp(b) * xs ** a


def front_of(points: dict) -> list:
    """The methods no other method dominates (``tradeoff_figure.draw``): at least its coverage, at most its error."""
    return [m for m, p in points.items() if not any(q[0] >= p[0] and q[1] <= p[1] and q != p
                                                    for k, q in points.items() if k != m)]


def staircase(points: dict, front: list, x0: float, y1: float) -> tuple[list, list]:
    """The staircase of ``tradeoff_figure.draw`` through the points of the front, from the left edge to the bottom."""
    fr = sorted((points[m] for m in front), key=lambda p: p[0])
    xs, ys = [x0], [fr[0][1]]
    for i, (fx, _fy) in enumerate(fr):
        xs += [fx, fx]
        ys += [ys[-1], fr[i + 1][1] if i + 1 < len(fr) else y1]
    return xs, ys


@contextlib.contextmanager
def gathered_as(G: dict):
    """``coverage_law_check.pooled_support`` reads a target from the cache; here it reads ``G``."""
    saved = FA.load_gathered
    FA.load_gathered = lambda _t: G
    try:
        yield
    finally:
        FA.load_gathered = saved


def coverage_law(G: dict, walkers: int, rounds: np.ndarray) -> np.ndarray:
    """The coverage law of independent generation as ``coverage_law_check.main`` evaluates it: p_b of the support bins
    from the pooled surface, N = walkers x rounds, C = mean of 1 - e^(-N p_b)."""
    with gathered_as(G):
        p, _F = CL.pooled_support("example")
    return np.array([float(np.mean(1.0 - np.exp(-walkers * r * p))) for r in rounds])


# ---------------------------------------------------------------------------------------------------------------------
# objects of the two rows


def toy_objects() -> dict:
    cells = toy_samples()
    lo, hi = toy_extent(cells)
    G = gather_toy(cells, lo, hi)
    doc = score("example", G)
    T = {"G": G, "doc": doc, "lo": lo, "hi": hi, "exponents": exponents(doc),
         "acceptance": {m: c["acceptance"] for m, c in cells.items()},
         "rounds": {m: c["rounds"] for m, c in cells.items()}}
    # for the record, the error of every cell against the exact landscape of the mixture (density at the bin centres,
    # smoothed by the kernel of the scores), which the targets of the paper do not have
    ST = toy_model()
    xc = lo[0] + (np.arange(NB) + 0.5) * (hi[0] - lo[0]) / NB
    yc = lo[1] + (np.arange(NB) + 0.5) * (hi[1] - lo[1]) / NB
    XX, YY = np.meshgrid(xc, yc, indexing="ij")
    dens = np.exp(ST.toy_logp(np.column_stack([XX.ravel(), YY.ravel()]))).reshape(NB, NB)
    with np.errstate(divide="ignore"):
        f_exact = -np.log(FA.smooth(dens).ravel())
    T["error_against_exact"] = {m: error_against(G, m, f_exact) for m in G["cells"]}
    for m in G["cells"]:  # the same lines with the reference of the cell return the error of ``score_target``
        again = error_against(G, m, pieces(G, m)["f_ref"])
        assert np.allclose(SE.arr(again), SE.arr(doc["cells"][m]["error"]), rtol=0, atol=1e-12, equal_nan=True), m
    T["xc"], T["yc"] = xc, yc
    return T


def real_objects() -> dict:
    from scripts.progress_report.fes2d import campaign_yaml_for, fes_spec_from_campaign

    G = FA.load_gathered(REAL)
    if G is None:
        raise SystemExit(f"no frontier cache for {REAL} (outputs/analysis/frontier_absolute/cache)")
    doc = score(REAL, G)
    stored = json.loads((FA.OUT / f"{REAL}.json").read_text())
    for m, c in stored["cells"].items():
        for k in ("x", "coverage", "error"):
            assert np.allclose(SE.arr(c[k]), SE.arr(doc["cells"][m][k]), rtol=0, atol=1e-12, equal_nan=True), (m, k)
    burn = {m: float(fes_spec_from_campaign(campaign_yaml_for(REAL, m)).burnin) for m in doc["cells"]}
    assert set(burn.values()) == {BURNIN}, burn
    docs = {t: json.loads((FA.OUT / f"{t}.json").read_text()) for t in FA.TARGETS if (FA.OUT / f"{t}.json").is_file()}
    S = json.loads(FA.SEL.read_text())[REAL]
    return {"G": G, "doc": doc, "docs": docs, "exponents": exponents(doc), "x": S["x"], "y": S["y"],
            "cv": (S["cv_x"], S["cv_y"])}


def seed_check() -> dict:
    """The front of the example at the budget for ``SEEDS_CHECK``: how often each composition occurs."""
    global SEED
    saved, out = SEED, {}
    try:
        for seed in SEEDS_CHECK:
            SEED = seed
            cells = toy_samples()
            lo, hi = toy_extent(cells)
            doc = score("example", gather_toy(cells, lo, hi))
            pts = {m: (FA.at(c, "coverage", BUDGET), FA.at(c, "error", BUDGET)) for m, c in doc["cells"].items()}
            out[seed] = {"points": pts, "front": front_of(pts)}
    finally:
        SEED = saved
    return out


# ---------------------------------------------------------------------------------------------------------------------
# drawing

DASH = (0, (3.2, 1.6))
TOY_STYLE = {"iid": ("IID", "-"), "mild": ("OPES", "-"), "strong": ("OPES", DASH), "mild_costly": ("COMP", "-"),
             "strong_costly": ("COMP", DASH)}
REAL_STYLE = {"iid": ("IID", "-"), "opes_metad": ("OPES", "-"), "opes_explore": ("OPES", DASH),
              "composite_metad": ("COMP", "-"), "composite_explore": ("COMP", DASH)}
FES = ["#24305a", "#3f5a92", "#5f8fa8", "#8dba8f", "#c9dcaa", "#f1efd9"]  # the colour map of the case figures (draw_row)
OUTSIDE = "#cfcfcf"  # visited bins beyond the threshold of the support
SUPPORT = "#dbe3ec"  # the support in the maps of visited bins
MISSING = "#3a3a3a"  # bins of the domain without an estimate
SHADE = "#eeeeee"  # compute below the window of the fits
LIMITS_K = (0.0, 1.18, -0.012, 0.25)  # ``tradeoff_figure.LIMITS_C``


def tint(colour: str, share: float):
    import matplotlib.colors as mc

    return tuple(1 - share * (1 - v) for v in mc.to_rgb(colour))


def overlaps(fig) -> list[str]:
    """Pairs of drawn texts whose boxes meet, and texts that leave the page (none expected)."""
    import matplotlib.text

    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    hidden = set()
    for ax in fig.axes:
        for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                shown = min(lim) - 1e-9 <= tick.get_loc() <= max(lim) + 1e-9
                for lab, on in ((tick.label1, tick.label1.get_visible()), (tick.label2, tick.label2.get_visible())):
                    if not (shown and on):
                        hidden.add(id(lab))
    boxes = []
    for t in fig.findobj(matplotlib.text.Text):
        if id(t) in hidden or not t.get_visible() or not t.get_text().strip():
            continue
        b = t.get_window_extent(r)
        if b.width > 0 and b.height > 0:
            boxes.append((t.get_text(), b))
    out = []
    for i, (ta, ba) in enumerate(boxes):
        if ba.x0 < -0.5 or ba.y0 < -0.5 or ba.x1 > fig.bbox.x1 + 0.5 or ba.y1 > fig.bbox.y1 + 0.5:
            out.append(f"off the page: {ta!r}")
        for tb, bb in boxes[i + 1:]:
            if ba.overlaps(bb):
                out.append(f"text on text: {ta!r} / {tb!r}")
    return sorted(set(out))


def figure(plt, SP, T: dict, RL: dict, out: Path, numbers: dict) -> Path:
    import matplotlib.patheffects as pe
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap
    from matplotlib.lines import Line2D

    FS, LW, INK, GREY = SP.FS, SP.LW, SP.INK, SP.GREY
    COL = {"IID": SP.IID, "OPES": SP.OPES, "COMP": SP.COMP}
    SOFT = "#555555"
    fes = LinearSegmentedColormap.from_list("fes_soft", FES)
    fes.set_over(OUTSIDE)  # visited bins beyond the threshold of the support
    dev_map = LinearSegmentedColormap.from_list("dev", [SP.DOWN, "#ffffff", SP.UP])
    halo = [pe.withStroke(linewidth=2.2, foreground="white")]
    H = 6.74
    pg = SP.Page(plt, H)
    W = SP.W
    cap = FA.CAP

    def colour(style, m):
        return COL[style[m][0]], style[m][1]

    def key(y, entries):
        """One line of line samples and names, centred on the page."""
        pg.fig.canvas.draw()
        texts = [pg.fig.text(0, y / H, name, fontsize=FS["note"], ha="left", va="center", color=INK) for _c, _l, name in entries]
        width = [t.get_window_extent().width / pg.fig.dpi for t in texts]
        hand, gap = 0.30, 0.30
        x = 0.5 * (W - sum(hand + 0.06 + w for w in width) - gap * (len(texts) - 1))
        for (c, ls, _n), t, w in zip(entries, texts, width):
            pg.fig.add_artist(Line2D([x / W, (x + hand) / W], [y / H, y / H], color=c, ls=ls, lw=LW["line"]))
            t.set_x((x + hand + 0.06) / W)
            x += hand + 0.06 + w + gap

    def log_x(ax, lo, hi):
        ax.set_xscale("log")
        ax.set_xlim(lo, hi)
        ax.set_xticks([1, 10, 100, 1000], ["$1$", "$10$", "$10^2$", "$10^3$"])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.tick_params(which="minor", length=1.8, width=0.5)
        ax.axvspan(lo, X_MIN, color=SHADE, lw=0, zorder=0)
        ax.axvline(BUDGET, color=GREY, lw=0.8, ls=(0, (1, 1.6)), zorder=1)
        ax.set_xlabel("$x$", labelpad=1)

    def rings(ax, x, y):
        """The coverage law at the scored rounds of the independent cell."""
        ax.plot(x, y, ls="none", marker="o", ms=5.6, mfc="none", mec=INK, mew=0.9, zorder=6)

    def curves(ax, doc, style, key_, show, ex, where):
        """Every cell's curve at its scored rounds; for the cells in ``show`` the least-squares line over x >= 30 and
        its slope, printed at ``where[m]`` (axes fraction)."""
        for m, c in doc["cells"].items():
            col, ls = colour(style, m)
            x, y = SE.arr(c["x"]), SE.arr(c[key_])
            ok = np.isfinite(x) & np.isfinite(y) & (y > 0)
            ax.plot(x[ok], y[ok], color=col, ls=ls, lw=LW["line"], zorder=3)
            ax.plot(x[ok], y[ok], ls="none", marker="o", ms=2.7, mfc=col, mec="none", zorder=3.2)
        for m in show:
            c = doc["cells"][m]
            xs, ys = fit_line(c["x"], c[key_])
            ax.plot(xs, ys, color=INK, lw=0.9, zorder=5)
            ax.text(*where[m], f"${ex[m][key_]:.2f}$".replace("-", "{-}"), transform=ax.transAxes, color=colour(style, m)[0],
                    fontsize=FS["note"], ha="center", va="center", zorder=6, path_effects=halo)

    def plane(ax, pts, style, lims, front, size=34.0):
        """Coverage against error: the staircase of ``tradeoff_figure`` through the front and what it dominates."""
        x0, x1, y0, y1 = lims
        xs, ys = staircase(pts, front, x0, y1)
        ax.fill_between(xs, ys, y1, color="#e9ebe6", lw=0, zorder=0)
        ax.plot(xs, ys, color=INK, lw=1.1, ls=(0, (3, 1.5)), zorder=4.5)
        for m, (cx, ce) in pts.items():
            col, ls = colour(style, m)
            ax.scatter([cx], [ce], s=size, marker="D", facecolor=col if ls == "-" else "white", edgecolor=INK if ls == "-" else col,
                       lw=0.7 if ls == "-" else 1.5, zorder=6)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y1, y0)
        ax.set_xticks([0, 0.5, 1.0], ["0", "0.5", "1"])
        ax.set_xlabel("$C$", labelpad=1)
        ax.set_ylabel(r"$\varepsilon$", labelpad=1)

    # ----------------------------------------------------------------------------------------------- the example
    G, doc, ex = T["G"], T["doc"], T["exponents"]
    lo, hi = T["lo"], T["hi"]
    ext = (lo[0], hi[0], lo[1], hi[1])
    m_p, i_p = PIECES
    P = pieces(G, m_p, i_p)
    assert abs(P["error"] - doc["cells"][m_p]["error"][i_p]) < 1e-12
    sup, dom = P["support"].reshape(NB, NB), P["domain"].reshape(NB, NB)
    Fp = P["F"].reshape(NB, NB)
    xc, yc = T["xc"], T["yc"]

    yk1 = H - 0.13
    key(yk1, [(SP.IID, "-", "Independent"), (SP.OPES, "-", rf"$\kappa={KAPPA['mild']:g}$"), (SP.COMP, "-", rf"$\kappa={KAPPA['mild_costly']:g}$"),
              (SOFT, "-", rf"$\gamma={CELLS['mild'][0]:g}$"), (SOFT, DASH, rf"$\gamma={CELLS['strong'][0]:g}$")])

    top1, h1 = H - 0.52, 1.26
    b1 = top1 - h1
    aspect = (hi[0] - lo[0]) / (hi[1] - lo[1])

    # A: the pooled surface, the support and the shared domain
    wA = 1.45
    hA = wA / aspect
    ax = pg.ax(0.50, b1, wA, hA)
    im = ax.imshow(np.where(P["pooled"].reshape(NB, NB) > 0, Fp, np.nan).T, origin="lower", extent=ext, aspect="auto", cmap=fes,
                   vmin=0, vmax=FA.THRESHOLD, interpolation="nearest")
    ax.contour(xc, yc, dom.T.astype(float), levels=[0.5], colors=[INK], linewidths=1.0)
    ax.set_xticks([0, 100])
    ax.set_yticks([0, 100])
    ax.set_xlabel("$u_1$", labelpad=-7)
    ax.set_ylabel("$u_2$", labelpad=-9)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(True)
    ax.annotate(r"$\Omega$", xy=(84, 103), xytext=(132, 128), fontsize=FS["label"], ha="center", va="center",
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.8, shrinkA=1, shrinkB=0))
    ax.annotate(r"$\mathcal{S}$", xy=(22, 0), xytext=(-42, -24), fontsize=FS["label"], ha="center", va="center",
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.8, shrinkA=1, shrinkB=0))
    cax = pg.ax(0.50 + wA + 0.07, b1 + 0.02, 0.075, hA - 0.26)
    cb = pg.fig.colorbar(im, cax=cax, extend="max", extendfrac=0.14, extendrect=True)
    cb.set_ticks([0, FA.THRESHOLD], labels=["0", f"{FA.THRESHOLD:g}"])
    cb.ax.tick_params(labelsize=FS["tick"], length=2.0, pad=1.5)
    cb.outline.set_linewidth(0.5)
    pg.fig.text((0.50 + wA + 0.07 + 0.10) / W, (b1 + hA + 0.01) / H, "$F_\\theta$", fontsize=FS["label"], ha="center", va="top")
    pg.letter(0.06, top1 + 0.10, "A")

    # B: bins visited at three computes by the independent cell and by one walk
    wB = 0.58
    hB = wB / aspect
    xB = 0.50 + wA + 0.07 + 0.075 + 0.42
    gx, gy = 0.05, 0.19
    visited = {}
    for r, m in enumerate(SHOW):
        col, _ls = colour(TOY_STYLE, m)
        first = G["cells"][m]["first"].reshape(NB, NB)
        for k, x in enumerate(SHOW_X):
            t = x / KAPPA[m]
            assert t == int(t)
            vis = first <= int(t)
            visited[(m, x)] = {"round": int(t), "coverage": float(vis[sup].mean()), "bins_in_support": int((vis & sup).sum()),
                               "bins_outside": int((vis & ~sup).sum())}
            a = pg.ax(xB + k * (wB + gx), top1 - 0.19 - hB - r * (hB + gy), wB, hB)
            img = np.ones((NB, NB, 3))
            img[sup] = tint(SUPPORT, 1.0)
            img[vis & ~sup] = tint(col, 0.35)
            img[vis & sup] = tint(col, 1.0)
            a.imshow(np.transpose(img, (1, 0, 2)), origin="lower", extent=ext, aspect="auto", interpolation="nearest")
            a.set_xticks([])
            a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(True)
                sp.set_linewidth(0.5)
            a.text(0.5, 1.04, f"$t={int(t):,}$".replace(",", "{,}"), transform=a.transAxes, ha="center", va="bottom",
                   fontsize=FS["note"], color=col)
            if r == 0:
                a.text(0.5, 1.04 + 0.17 / hB, f"$x={int(x):,}$".replace(",", "{,}"), transform=a.transAxes, ha="center", va="bottom",
                       fontsize=FS["note"], color=INK)
    pg.letter(xB - 0.42, top1 + 0.10, "B")

    # C: coverage against compute, the coverage law and the local exponents
    xC = xB + 3 * wB + 2 * gx + 0.58
    wC = W - 0.08 - xC
    ax = pg.ax(xC, b1, wC, h1)
    log_x(ax, 1.0, 4000.0)
    ax.set_yscale("log")
    ax.set_ylim(0.015, 1.4)
    ax.set_yticks([0.1, 1.0], ["0.1", "1"])
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_ylabel("$C$", labelpad=1)
    tt = np.array(doc["cells"]["iid"]["rounds"], dtype=float)
    law = coverage_law(G, WALKERS, tt)
    curves(ax, doc, TOY_STYLE, "coverage", SHOW, ex, {"iid": (0.80, 0.50), "strong": (0.50, 0.90)})
    rings(ax, SE.arr(doc["cells"]["iid"]["x"]), law)
    pg.letter(xC - 0.56, top1 + 0.10, "C")

    # D: one row of bins, the surface of the cell, the reference, the offset and the cap
    top2 = b1 - 0.74
    hD1, hD2, gD = 0.96, 0.46, 0.07
    b2 = top2 - hD1 - gD - hD2
    seen, fx, fr = P["seen"].reshape(NB, NB), P["fx"].reshape(NB, NB), P["f_ref"].reshape(NB, NB)
    j0 = int(np.unravel_index(np.argmin(np.where(dom, fr, np.inf)), (NB, NB))[1])
    rows = [j for j in range(j0 - 3, j0 + 4)]
    jr = max(rows, key=lambda j: (int((dom[:, j] & ~seen[:, j]).sum()), -abs(j - j0)))
    d_r, s_r = dom[:, jr], seen[:, jr]
    with np.errstate(invalid="ignore"):
        raw = fx[:, jr] - fr[:, jr] - P["c_x"]
    ii = np.flatnonzero(d_r)
    span = (xc[ii.min()] - 6.0, xc[ii.max()] + 6.0)
    xD, wD = 0.52, 1.40
    ax = pg.ax(xD, b2 + hD2 + gD, wD, hD1)
    col_p = colour(TOY_STYLE, m_p)[0]
    base = float(fr[d_r, jr].min())
    fin = np.isfinite(fx[:, jr])
    ax.plot(xc[fin], fx[fin, jr] - base, color=col_p, lw=LW["line"], zorder=3)
    ref_line = np.where(d_r, fr[:, jr] - base, np.nan)
    ax.plot(xc, ref_line, color=GREY, lw=LW["thin"], ls=(0, (1, 1.2)), zorder=2)
    ax.plot(xc, ref_line + P["c_x"], color=INK, lw=LW["thin"], ls=(0, (3.2, 1.6)), zorder=4)
    ax.set_xlim(*span)
    ax.set_ylim(-1.2, 18.0)
    ax.set_yticks([0, 5, 10])
    ax.tick_params(labelbottom=False)
    ax.set_ylabel("$F_\\theta$", labelpad=1)
    ax.legend(handles=[Line2D([], [], color=col_p, lw=LW["line"], label=r"$\hat F_x$"),
                       Line2D([], [], color=GREY, lw=LW["thin"], ls=(0, (1, 1.2)), label=r"$F_{\rm ref}$"),
                       Line2D([], [], color=INK, lw=LW["thin"], ls=(0, (3.2, 1.6)), label=r"$F_{\rm ref}+c_x$")],
              loc="upper center", bbox_to_anchor=(0.47, 1.07), frameon=False, fontsize=FS["note"], handlelength=1.5,
              handletextpad=0.4, labelspacing=0.12, borderaxespad=0.0)
    pg.letter(0.06, top2 + 0.10, "D")

    ax = pg.ax(xD, b2, wD, hD2)
    for v in (-cap, cap):
        ax.axhline(v, color=GREY, lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.axhline(0, color=GREY, lw=0.6, zorder=1)
    est = d_r & s_r
    inside = est & (np.abs(np.nan_to_num(raw)) < cap)
    over = est & ~inside
    miss = d_r & ~s_r
    ax.scatter(xc[inside], raw[inside], s=9, c=raw[inside], cmap=dev_map, vmin=-cap, vmax=cap, edgecolors=INK, linewidths=0.5, zorder=3)
    ax.scatter(xc[over], np.sign(raw[over]) * cap, s=17, marker="^", facecolor=SP.UP, edgecolors=INK, linewidths=0.5, zorder=4,
               clip_on=False)
    ax.scatter(xc[miss], np.full(int(miss.sum()), cap), s=13, marker="s", facecolor=MISSING, edgecolors="none", zorder=4, clip_on=False)
    ax.set_xlim(*span)
    ax.set_ylim(-cap - 1.6, cap + 1.6)
    ax.set_yticks([-cap, 0, cap], [r"$-\Delta$", "0", r"$\Delta$"])
    ax.set_xticks([0, 50, 100])
    ax.set_xlabel("$u_1$", labelpad=1)
    ax.set_ylabel(r"$\delta$", labelpad=1)

    # E: the deviation of every bin of the domain
    di, dj = np.nonzero(dom)
    pad = 4
    i0, i1, j0_, j1 = di.min() - pad, di.max() + pad, dj.min() - pad, dj.max() + pad
    dxb, dyb = (hi[0] - lo[0]) / NB, (hi[1] - lo[1]) / NB
    extE = (lo[0] + i0 * dxb, lo[0] + (i1 + 1) * dxb, lo[1] + j0_ * dyb, lo[1] + (j1 + 1) * dyb)
    wE = 1.15
    hE = wE * (extE[3] - extE[2]) / (extE[1] - extE[0])
    xE = xD + wD + 0.22
    ax = pg.ax(xE, top2 - hE, wE, hE)
    dev = P["dev"].reshape(NB, NB)
    shown = np.where(dom & seen, np.clip(dev, -cap, cap), np.nan)
    imE = ax.imshow(shown[i0:i1 + 1, j0_:j1 + 1].T, origin="lower", extent=extE, aspect="auto", cmap=dev_map, vmin=-cap, vmax=cap,
                    interpolation="nearest")
    ax.imshow(np.where(dom & ~seen, 1.0, np.nan)[i0:i1 + 1, j0_:j1 + 1].T, origin="lower", extent=extE, aspect="auto",
              cmap=ListedColormap([MISSING]), interpolation="nearest")
    ax.contour(xc, yc, dom.T.astype(float), levels=[0.5], colors=[INK], linewidths=0.9)
    ax.set_xlim(extE[0], extE[1])
    ax.set_ylim(extE[2], extE[3])
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
    for xm, mk in ((extE[0], ">"), (extE[1], "<")):
        ax.plot([xm], [yc[jr]], marker=mk, ms=5.0, mfc=INK, mec="none", clip_on=False, zorder=8)
    mi, mj = np.nonzero(dom & ~seen)
    k_ = int(np.argmin(mi + 0.5 * mj))  # the missing bin nearest the upper left of the panel, for the leader of the label
    ax.annotate(r"$\Omega\setminus\Omega_x$", xy=(xc[mi[k_]] + 2 * dxb, yc[mj[np.argmax(mj)]] - 3 * dyb), xytext=(0.04, 0.90),
                textcoords="axes fraction", fontsize=FS["note"], ha="left", va="center", color=INK,
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.8, shrinkA=1.5, shrinkB=0))
    cax = pg.ax(xE + 0.5 * (wE - 0.95), b2 + 0.02, 0.95, 0.075)
    cb = pg.fig.colorbar(imE, cax=cax, orientation="horizontal")
    cb.set_ticks([-cap, 0, cap], labels=[r"$-\Delta$", "0", r"$\Delta$"])
    cb.ax.tick_params(labelsize=FS["tick"], length=2.0, pad=1.5)
    cb.outline.set_linewidth(0.5)
    pg.fig.text((xE + 0.5 * (wE - 0.95) - 0.07) / W, (b2 + 0.055) / H, r"$\delta$", fontsize=FS["label"], ha="right", va="center")
    pg.letter(xE - 0.04, top2 + 0.10, "E")

    # F: error against compute and the local exponents
    xF = xE + wE + 0.62
    wG = 0.95
    xG = W - 0.08 - wG
    wF = xG - 0.56 - xF
    hF = hD1 + gD + hD2
    ax = pg.ax(xF, b2, wF, hF)
    log_x(ax, 1.0, 4000.0)
    ax.set_yscale("log")
    ax.set_ylim(0.04, 9.0)
    ax.set_yticks([0.1, 1.0], ["0.1", "1"])
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_ylabel(r"$\varepsilon$", labelpad=1)
    ax.axhline(cap, color=GREY, lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.text(0.97, cap * 1.12, r"$\Delta$", transform=ax.get_yaxis_transform(), fontsize=FS["note"], ha="right", va="bottom", color=INK)
    curves(ax, doc, TOY_STYLE, "error", SHOW, ex, {"iid": (0.44, 0.30), "strong": (0.80, 0.80)})
    c = doc["cells"][m_p]
    ax.plot([c["x"][i_p]], [c["error"][i_p]], marker="o", ms=7.5, mfc="none", mec=INK, mew=1.0, zorder=7)
    pg.letter(xF - 0.56, top2 + 0.10, "F")

    # G: coverage against error at the budget, and the front
    ax = pg.ax(xG, b2, wG, hF)
    pts = {m: (FA.at(c, "coverage", BUDGET), FA.at(c, "error", BUDGET)) for m, c in doc["cells"].items()}
    front = front_of(pts)
    plane(ax, pts, TOY_STYLE, (0.0, 1.12, -0.03, 0.62), front)
    ax.set_yticks([0, 0.2, 0.4, 0.6], ["0", "0.2", "0.4", "0.6"])
    pg.letter(xG - 0.52, top2 + 0.10, "G")

    # ------------------------------------------------------------------------------------------- the real target
    Gr, docr, exr = RL["G"], RL["doc"], RL["exponents"]
    Pr = pieces(Gr, "iid")
    supr, domr = Pr["support"].reshape(NB, NB), Pr["domain"].reshape(NB, NB)
    yk2 = b2 - 0.60
    key(yk2, [(SP.IID, "-", "Independent"), (SP.OPES, "-", "OPES"), (SP.COMP, "-", "Composite"), (SOFT, "-", "MetaD"),
              (SOFT, DASH, "Explore")])
    top3 = yk2 - 0.34
    b3 = 0.47
    h3 = top3 - b3

    # H: its pooled surface, support and shared domain
    fxu, fyu = REAL_AXES[2], REAL_AXES[3]
    extr = (RL["x"][0] * fxu, RL["x"][1] * fxu, RL["y"][0] * fyu, RL["y"][1] * fyu)
    xH, wH = 0.62, 1.00
    ax = pg.ax(xH, b3, wH, h3)
    ax.imshow(np.where(Pr["pooled"].reshape(NB, NB) > 0, Pr["F"].reshape(NB, NB), np.nan).T, origin="lower", extent=extr,
              aspect="auto", cmap=fes, vmin=0, vmax=FA.THRESHOLD, interpolation="nearest")
    xr = extr[0] + (np.arange(NB) + 0.5) * (extr[1] - extr[0]) / NB
    yr = extr[2] + (np.arange(NB) + 0.5) * (extr[3] - extr[2]) / NB
    ax.contour(xr, yr, domr.T.astype(float), levels=[0.5], colors=[INK], linewidths=1.0)
    ax.set_xlabel(REAL_AXES[0], labelpad=1)
    ax.set_ylabel(REAL_AXES[1], labelpad=1)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(True)
    pg.letter(0.06, top3 + 0.10, "H")

    # I, J: coverage and error against compute
    wK = 0.95
    xK = W - 0.08 - wK
    wI = 0.5 * (xK - 0.56 - (xH + wH) - 0.60 - 0.60)
    xI = xH + wH + 0.60
    xJ = xI + wI + 0.60
    show_r = ("iid", "opes_metad")
    ax = pg.ax(xI, b3, wI, h3)
    log_x(ax, 0.6, 7000.0)
    ax.set_yscale("log")
    ax.set_ylim(0.004, 1.4)
    ax.set_yticks([0.01, 0.1, 1.0], ["0.01", "0.1", "1"])
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_ylabel("$C$", labelpad=1)
    ci = docr["cells"]["iid"]
    law_r = coverage_law(Gr, CL.WALKERS[REAL], np.array(ci["rounds"], dtype=float))
    curves(ax, docr, REAL_STYLE, "coverage", show_r, exr, {"iid": (0.80, 0.50), "opes_metad": (0.50, 0.92)})
    rings(ax, SE.arr(ci["x"]), law_r)
    pg.letter(xI - 0.58, top3 + 0.10, "I")

    ax = pg.ax(xJ, b3, wI, h3)
    log_x(ax, 0.6, 7000.0)
    ax.set_yscale("log")
    ax.set_ylim(0.03, 9.0)
    ax.set_yticks([0.1, 1.0], ["0.1", "1"])
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_ylabel(r"$\varepsilon$", labelpad=1)
    ax.axhline(cap, color=GREY, lw=0.8, ls=(0, (3, 2)), zorder=1)
    curves(ax, docr, REAL_STYLE, "error", show_r, exr, {"iid": (0.45, 0.22), "opes_metad": (0.80, 0.66)})
    pg.letter(xJ - 0.58, top3 + 0.10, "J")

    # K: every target at the budget, the medians and their front
    ax = pg.ax(xK, b3, wK, h3)
    docs = RL["docs"]
    per = {}
    for m in REAL_STYLE:
        rows_ = [(FA.at(d["cells"][m], "coverage", BUDGET), FA.at(d["cells"][m], "error", BUDGET), t) for t, d in docs.items()
                 if m in d["cells"]]
        per[m] = [r for r in rows_ if r[0] is not None and r[1] is not None and r[1] > 0]
    med = {m: (float(np.median([r[0] for r in v])), float(np.median([r[1] for r in v]))) for m, v in per.items()}
    front_r = front_of(med)
    for m, v in per.items():
        col, ls = colour(REAL_STYLE, m)
        for cx, ce, t in v:
            mine = t == REAL
            ax.scatter([cx], [ce], s=24 if mine else 13, marker="o", facecolor=col if ls == "-" else "white",
                       edgecolor=col, lw=1.1, alpha=1.0 if mine else 0.38, zorder=5 if mine else 2)
    plane(ax, med, REAL_STYLE, LIMITS_K, front_r, size=40.0)
    ax.set_yticks([0, 0.1, 0.2], ["0", "0.1", "0.2"])
    pg.letter(xK - 0.52, top3 + 0.10, "K")

    numbers["figure"] = {"height_in": H, "row_of_panel_D": jr, "u2_of_row": float(yc[jr])}
    numbers["panel_B"] = {f"{m}@x={x:g}": v for (m, x), v in visited.items()}
    numbers["panel_D_E"] = {"cell": m_p, "scored_round": P["round"], "x": doc["cells"][m_p]["x"][i_p], "error": P["error"],
                            "c_x": P["c_x"], "domain_bins": int(dom.sum()), "bins_with_estimate": P["n_seen"],
                            "bins_without_estimate": int(dom.sum()) - P["n_seen"], "bins_at_or_over_cap": P["n_capped"],
                            "row": {"domain_bins": int(d_r.sum()), "estimated_within_cap": int(inside.sum()),
                                    "estimated_over_cap": int(over.sum()), "without_estimate": int(miss.sum())}}
    numbers["panel_G"] = {"points": pts, "front": front}
    numbers["panel_K"] = {"medians": med, "front": front_r, "n": {m: len(v) for m, v in per.items()},
                          "this_target": {m: [r[:2] for r in v if r[2] == REAL][0] for m, v in per.items()},
                          "below_frame": {m: int(sum(r[1] > LIMITS_K[3] for r in v)) for m, v in per.items()}}
    cov_i, cov_r = SE.arr(doc["cells"]["iid"]["coverage"]), SE.arr(ci["coverage"])
    numbers["coverage_law"] = {"example": {"rounds": tt.tolist(), "law": law.tolist(), "walkers": WALKERS,
                                           "law_over_measured": [float((law / cov_i).min()), float((law / cov_i).max())]},
                               REAL: {"rounds": ci["rounds"], "law": law_r.tolist(), "walkers": CL.WALKERS[REAL],
                                      "law_over_measured": [float((law_r / cov_r).min()), float((law_r / cov_r).max())]}}
    numbers["overlaps"] = overlaps(pg.fig)
    path = out / "fig_si_scores.pdf"
    pg.save(path)
    return path


def collect(T: dict, RL: dict) -> dict:
    """The numbers behind the figure, from the objects of the two rows."""
    n: dict = {"parameters": {"grid": NB, "smoothing_bins": 1.5, "threshold_support": FA.THRESHOLD, "cap": FA.CAP,
                              "min_cell_ess": FA.MIN_CELL, "min_reference_ess": FA.MIN_REF, "burnin": BURNIN,
                              "scored_rounds": FA.N_POINTS, "x_min": X_MIN, "budget": BUDGET},
               "example": {"cells": {m: {"gamma": g, "kappa": k} for m, (g, k) in CELLS.items()}, "walkers": WALKERS,
                           "x_end": X_END, "phi_decades": PHI_DECADES, "start": START, "seed": SEED,
                           "extent": [T["lo"].tolist(), T["hi"].tolist()]}}
    for name, O in (("example", T), (REAL, RL)):
        doc = O["doc"]
        n.setdefault(name, {}).update({"n_support": doc["n_support"], "n_core": doc["n_core"], "scores": {}})
        for m, c in doc["cells"].items():
            x = SE.arr(c["x"])
            r = np.array(c["rounds"], dtype=float)
            win = x >= X_MIN
            n[name]["scores"][m] = {"n_domain": c["n_domain"], "rounds": c["rounds"], "x": c["x"], "coverage": c["coverage"],
                                    "error": c["error"], "exponent_coverage": O["exponents"][m]["coverage"],
                                    "exponent_error": O["exponents"][m]["error"], "points_in_window": O["exponents"][m]["n_cov"],
                                    "kappa_in_window": [float((x / r)[win].min()), float((x / r)[win].max())],
                                    "first_round_in_window": int(r[win].min()),
                                    "at_budget": [FA.at(c, "coverage", BUDGET), FA.at(c, "error", BUDGET)]}
    n["example"]["error_against_exact"] = T["error_against_exact"]
    n["example"]["acceptance"] = T["acceptance"]
    n["example"]["kish"] = {m: c["kish"] for m, c in T["G"]["cells"].items()}
    n["example"]["kept_samples"] = {m: c["kept"] for m, c in T["G"]["cells"].items()}
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--seed-check", action="store_true", help="also rerun the example for SEEDS_CHECK (about a minute)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    T = toy_objects()
    RL = real_objects()
    numbers = collect(T, RL)
    seeds = a.out / "seed_check.json"
    if a.seed_check:
        seeds.write_text(json.dumps({"settings": {"cells": CELLS, "walkers": WALKERS, "phi_decades": PHI_DECADES, "x_end": X_END},
                                     "seeds": seed_check()}, indent=1, default=float) + "\n")
    if seeds.is_file():
        sc = json.loads(seeds.read_text())["seeds"]
        comp: dict = {}
        for v in sc.values():
            comp["+".join(v["front"])] = comp.get("+".join(v["front"]), 0) + 1
        numbers["example"]["front_in_other_seeds"] = {"seeds": [int(k) for k in sc], "compositions": comp}
    from scripts.paper.si_figures import sampling_pedagogy as SP

    plt = SP.setup()
    path = figure(plt, SP, T, RL, a.out, numbers)
    (a.out / "numbers.json").write_text(json.dumps(numbers, indent=1, default=float) + "\n")
    print(f"wrote {path}")
    print("overlaps:", numbers["overlaps"] or "none")


if __name__ == "__main__":
    main()
