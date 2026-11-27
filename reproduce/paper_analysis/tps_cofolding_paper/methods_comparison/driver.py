"""The numbers of the paper's comparison of methods, step by step, with :mod:`tps_cofolding.analysis`.

``scores``  For every target, the histories of its cells on the scoring grid (read from the run folders once and
            stored, :mod:`~tps_cofolding_paper.methods_comparison.histories`) and from them the coverage and the
            error of every cell at its scoring rounds: ``scores/<target>.json``.
``laws``    From the scores and the histories: the local exponents (``exponents.json``); the coverage law of
            independent generation against its measured curve (``coverage_law.json``); the stationary law of a
            converged bias against the biased cells, with the parameters the paper used and with those of the
            campaigns (``stationary_law.json``); the two parts of the local exponent (``exponent_parts.json``);
            the filled heights (``filled_heights.json``); the medians over targets, the guides and the front of
            the trade-off figure (``trade_off.json``); and the closed forms the text inserts numbers into
            (``closed_forms.json``).
``walks``   From the sample tables of the cells listed in ``walks.tsv``: the occupation identity per bin
            (``occupation_walk.json``, ``blocks/<target>__<method>.csv``), the error of the walk
            (``error_curves.json``), the height walk (``height_walk.json``), the memory time (``memory_time.json``),
            the counts in one to three dimensions (``count_dimensions.json``) and the numbers quoted from them
            (``walk_summary.json``).
``model``   The runs of the Gaussian model of the shooting move (``model_<analysis>.json``).

Everything is written to ``methods_comparison/`` below the root of the analysis products
(:attr:`~tps_cofolding_paper.settings.PaperPaths.methods_comparison_dir`); targets and cells carry the names of the
stored products there.

    python -m tps_cofolding_paper.methods_comparison --runs RUNS --analysis ANALYSIS [steps]

``--runs``, ``--analysis`` and ``--reproduce`` default to the environment variables ``TPS_PAPER_RUNS``,
``TPS_PAPER_ANALYSIS`` and ``TPS_PAPER_REPRODUCE``; the reproduction inputs default to those of this checkout.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from tps_cofolding.analysis import first_passage as fp
from tps_cofolding.analysis import scaling as sc
from tps_cofolding.analysis import walk_model
from tps_cofolding.analysis.accuracy import (
    TargetScores,
    band_over_targets,
    curve_on_grid,
    domain_of,
    score_target,
    trade_off,
)
from tps_cofolding.analysis.cell import read_sample_table
from tps_cofolding.analysis.coverage import (
    CellHistory,
    cloud_radius,
    filled_height,
    grid_index,
    pooled_landscape,
    smooth_density,
    support,
)
from tps_cofolding.analysis.settings import ComparisonSettings, ScalingSettings, WalkSettings
from tps_cofolding_paper.methods_comparison.histories import gather_target
from tps_cofolding_paper.methods_comparison.tables import (
    METHODS,
    ComparisonTarget,
    campaign_parameters,
    comparison_targets,
    law_parameters,
    model_runs,
    walk_cells,
)
from tps_cofolding_paper.settings import PaperPaths, add_root_options

__all__ = [
    "closed_forms",
    "laws",
    "main",
    "model",
    "read_scores",
    "sample_table",
    "scores",
    "stationary_laws",
    "trade_off_numbers",
    "walk_summary",
    "walks",
]

#: Methods whose filled heights are tabulated, and whose cells enter the counts in three dimensions.
SINGLE_REPLICA = ("iid", "opes_metad", "opes_explore")
#: Rounds at which the filled heights are tabulated, as (first, last, points) of a geometric sequence.
HEIGHT_ROUNDS = (3, 6000, 60)
#: Number of samples at which the closed forms of the coverage exponent are evaluated (the samples of the fit).
FIT_SAMPLES = 5e4


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _write(path: Path, doc: Any, indent: int | None = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=indent) + "\n", encoding="utf-8")


def _plain(doc: Any) -> Any:
    """A document as JSON holds it (tuples as lists, integer keys as text)."""
    return json.loads(json.dumps(doc))


# ------------------------------------------------------------------------------------------------ scores
def scores(
    paths: PaperPaths,
    targets: Mapping[str, ComparisonTarget],
    settings: ComparisonSettings = ComparisonSettings(),
    *,
    overwrite: bool = False,
) -> tuple[dict[str, TargetScores], dict[str, dict[str, CellHistory]]]:
    """Histories and scores of every target; writes ``scores/<target>.json``. Both come keyed by the name of the
    stored products."""
    out, histories = {}, {}
    for t in targets.values():
        cells = gather_target(paths, t, settings, overwrite=overwrite)
        if "iid" not in cells:
            _log(f"{t.name}: no independent generation, not scored")
            continue
        s = score_target(t.stored_name, cells, t.unit_hours, settings)
        _write(paths.methods_comparison_dir / "scores" / f"{t.stored_name}.json", s.as_dict(), indent=None)
        out[t.stored_name], histories[t.stored_name] = s, cells
        for m, c in s.cells.items():
            _log(f"{t.stored_name:12s} {m:18s} coverage {c.coverage[-1]:.2f} error "
                 f"{c.error[-1] if c.error[-1] is not None else float('nan'):.2f} (support {s.n_support}, domain "
                 f"{c.n_domain})")
    return out, histories


def read_scores(paths: PaperPaths, targets: Mapping[str, ComparisonTarget]) -> dict[str, TargetScores]:
    """The stored scores of the targets that have them, by the name of the stored products."""
    out = {}
    for t in targets.values():
        path = paths.methods_comparison_dir / "scores" / f"{t.stored_name}.json"
        if path.is_file():
            out[t.stored_name] = TargetScores.from_dict(json.loads(path.read_text(encoding="utf-8")))
    return out


# ------------------------------------------------------------------------------------------------ laws
def _pooled(cells: Mapping[str, CellHistory], settings: ComparisonSettings):
    pooled, landscape = pooled_landscape(cells)
    return pooled, landscape, support(pooled, landscape, settings.threshold)


def stationary_laws(
    targets: Mapping[str, ComparisonTarget],
    all_scores: Mapping[str, TargetScores],
    histories: Mapping[str, Mapping[str, CellHistory]],
    parameters: Mapping[tuple[str, str], Any],
    settings: ComparisonSettings = ComparisonSettings(),
    scaling: ScalingSettings = ScalingSettings(),
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The stationary law of every biased cell, and the two parts of its local exponent, for one set of law
    parameters (``(target, method) -> walkers and barrier``)."""
    law: dict[str, Any] = {}
    parts: dict[str, Any] = {"x_fit": scaling.x_min, "cells": {}}
    for t in targets.values():
        if t.stored_name not in all_scores:
            continue
        pooled, landscape, in_support = _pooled(histories[t.stored_name], settings)
        law[t.stored_name] = {}
        parts["cells"][t.stored_name] = {"n_support": int(in_support.sum())}
        for m in METHODS[1:]:
            c = all_scores[t.stored_name].cells.get(m)
            if not c:
                continue
            p = parameters[(t.name, m)]
            barrier = p.barrier_kj_mol / scaling.kt_kj_mol
            law[t.stored_name][m] = sc.stationary_law_report(
                c.rounds, c.coverage, landscape[in_support], pooled[in_support] / pooled.sum(), p.walkers, barrier,
                scaling)
            parts["cells"][t.stored_name][m] = sc.exponent_parts(
                c.rounds, c.x, c.coverage, landscape[in_support], p.walkers, barrier, scaling).as_dict()
    # medians over the targets with broad maps, per method, of the parts at fixed compute and of the chords
    broad = [t.stored_name for t in targets.values() if t.broad_map and t.stored_name in parts["cells"]]
    parts["broad_medians"] = {}
    for m in METHODS[1:]:
        rows = [parts["cells"][t][m] for t in broad if m in parts["cells"][t]]
        if not rows:
            continue
        med: dict[str, Any] = {"n": len(rows), "chord": {k: float(np.median([r["chord"][k] for r in rows]))
                                                         for k in ("measured", "ceiling", "catchup")}, "at": {}}
        for xq in scaling.marks:
            key = f"{xq:g}"
            med["at"][key] = {k: {"median": float(np.median([r["at"][key][k] for r in rows])),
                                  "min": float(np.min([r["at"][key][k] for r in rows])),
                                  "max": float(np.max([r["at"][key][k] for r in rows]))}
                              for k in ("measured", "ceiling", "flat", "catchup", "rho", "u")}
        parts["broad_medians"][m] = med
    return law, parts


def trade_off_numbers(
    all_scores: Mapping[str, TargetScores],
    coverage_law: Mapping[str, Any],
    scaling: ScalingSettings = ScalingSettings(),
) -> dict[str, Any]:
    """What the trade-off figure draws: per method the median and the quartiles over targets of coverage and
    error on a compute grid, the coverage law of independent generation on the same grid, the two guides with
    their fitted prefactors, and every cell at the budget with the medians and their front."""
    grid = np.geomspace(*scaling.grid)
    out: dict[str, Any] = {"targets": list(all_scores), "budget": scaling.budget, "grid": grid.tolist(), "curves": {}}
    medians: dict[str, dict[str, np.ndarray]] = {"coverage": {}, "error": {}}
    methods = [m for m in METHODS if any(m in s.cells for s in all_scores.values())]
    for key, log in (("coverage", False), ("error", True)):
        out["curves"][key] = {}
        for m in methods:
            curves = np.array([curve_on_grid(s.cells[m].x, getattr(s.cells[m], key), grid, log=log)
                               for s in all_scores.values() if m in s.cells])
            q1, med, q3, ok = band_over_targets(curves)
            medians[key][m] = np.where(ok, med, np.nan)
            out["curves"][key][m] = {"lower": np.where(ok, q1, np.nan).tolist(), "median": medians[key][m].tolist(),
                                     "upper": np.where(ok, q3, np.nan).tolist()}
    # the coverage law of independent generation: per target on the compute of its cell, then the median
    rows = []
    for t, s in all_scores.items():
        c, law = s.cells.get("iid"), coverage_law.get(t)
        if c is None or law is None:
            continue
        x = np.array([np.nan if v is None else v for v in c.x], dtype=float)
        ok = np.isfinite(x) & (x > 0)
        rows.append(np.interp(np.log(grid), np.log(x[ok]), np.array(law["predicted"], dtype=float)[ok],
                              left=np.nan, right=np.nan))
    if rows:
        y = np.array(rows)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # grid points beyond the compute of every target
            out["coverage_law_iid"] = np.where(np.isfinite(y).all(0), np.nanmedian(y, axis=0), np.nan).tolist()
    biased = [m for m in methods if m != "iid"]
    if biased:
        out["coverage_guide"] = sc.fit_prefactor(grid, np.array([medians["coverage"][m] for m in biased]),
                                                 sc.kinetic_exponent(scaling.biased_dimensions), scaling.coverage_window)
    guide = sc.fit_prefactor(grid, np.array([medians["error"][m] for m in methods]), -0.5, scaling.error_window)
    out["error_guide"] = {"exponent": guide["exponent"], "prefactor": guide["prefactor"]}
    at = trade_off(all_scores, methods, scaling.budget)
    out["medians"] = {m: {"coverage": at.medians[m][0], "error": at.medians[m][1], "n": int(len(at.points[m])),
                          "coverage_quartiles": [at.lower[m][0], at.upper[m][0]],
                          "error_quartiles": [at.lower[m][1], at.upper[m][1]], "points": at.points[m].tolist()}
                      for m in at.medians}
    out["front"] = at.front
    return out


def closed_forms(
    targets: Mapping[str, ComparisonTarget],
    all_scores: Mapping[str, TargetScores],
    histories: Mapping[str, Mapping[str, CellHistory]],
    exponents: Mapping[str, Any],
    settings: ComparisonSettings = ComparisonSettings(),
    scaling: ScalingSettings = ScalingSettings(),
) -> dict[str, Any]:
    """The closed forms the text inserts numbers into, per target, beside the fitted values.

    Coverage of independent generation at :data:`FIT_SAMPLES` samples: the exact exponent of the coverage law and
    the harmonic form ``d_s / [2 ln(N p_0)]``, with ``p_0`` the largest bin probability of the pooled landscape.
    Error of independent generation: the two-term law fitted to its error curve over the fit window, with
    ``N = walkers x rounds``, its floor, and the least-squares slope of the fitted law over the same points.
    """
    parameters = law_parameters()
    out: dict[str, Any] = {"n_samples": FIT_SAMPLES, "targets": {}}
    for t in targets.values():
        s = all_scores.get(t.stored_name)
        if s is None or "iid" not in s.cells:
            continue
        pooled, _, in_support = _pooled(histories[t.stored_name], settings)
        p = pooled[in_support] / pooled.sum()
        c = s.cells["iid"]
        x = np.array([np.nan if v is None else v for v in c.x], dtype=float)
        err = np.array([np.nan if v is None else v for v in c.error], dtype=float)
        n = parameters[(t.name, "iid")].walkers * np.array(c.rounds, dtype=float)
        fit = np.isfinite(x) & (x >= scaling.x_min) & np.isfinite(err) & (err > 0)
        row: dict[str, Any] = {
            "exact_exponent": float(sc.coverage_law_exponent([FIT_SAMPLES], p)[0]),
            "harmonic_exponent": sc.harmonic_coverage_exponent(FIT_SAMPLES, float(p.max()), scaling.biased_dimensions),
            "p_max": float(p.max()),
            "fitted_coverage_exponent": (exponents["cells"][t.stored_name]["iid"]["cov_exp"] or [None])[0],
            "fitted_error_exponent": (exponents["cells"][t.stored_name]["iid"]["err_exp"] or [None])[0],
        }
        if fit.sum() >= 3:
            a2, floor = sc.fit_error_floor(n[fit], err[fit])
            slope = sc.power_law_slope(n[fit], sc.error_law(a2, n[fit], floor), 0.0)
            row.update(error_law_A2=a2, error_floor=floor, error_law_exponent=None if slope is None else slope[0])
        out["targets"][t.stored_name] = row
    return out


def laws(
    paths: PaperPaths,
    targets: Mapping[str, ComparisonTarget],
    all_scores: Mapping[str, TargetScores],
    histories: Mapping[str, Mapping[str, CellHistory]],
    settings: ComparisonSettings = ComparisonSettings(),
    scaling: ScalingSettings = ScalingSettings(),
) -> dict[str, Any]:
    """The scaling laws against the scores; writes one document per law and returns them by file name."""
    out_dir = paths.methods_comparison_dir
    by_stored = {t.stored_name: t for t in targets.values()}
    narrow = [t.stored_name for t in targets.values() if t.narrow_domain]
    docs: dict[str, Any] = {}
    docs["exponents"] = sc.local_exponents(all_scores, METHODS, narrow=narrow, settings=scaling)
    used = law_parameters()
    coverage: dict[str, Any] = {}
    for name, s in all_scores.items():
        pooled, _, in_support = _pooled(histories[name], settings)
        c = s.cells["iid"]
        coverage[name] = sc.coverage_law_report(
            c.rounds, c.coverage, pooled[in_support] / pooled.sum(), used[(by_stored[name].name, "iid")].walkers,
            own=histories[name]["iid"].histogram[in_support], settings=scaling)
    docs["coverage_law"] = coverage
    present = {t.name: t for t in targets.values() if t.stored_name in all_scores}
    law, parts = stationary_laws(present, all_scores, histories, used, settings, scaling)
    # the farthest occupied bin of the support from the pooled minimum, at every scoring round
    n = settings.n_bins
    parts["spread"] = {}
    for t in present.values():
        if not t.broad_map:
            continue
        _, landscape, in_support = _pooled(histories[t.stored_name], settings)
        parts["spread"][t.stored_name] = {}
        for m, c in histories[t.stored_name].items():
            radius = [cloud_radius(landscape.reshape(n, n), in_support.reshape(n, n), c.densities[k].reshape(n, n) > 0)
                      for k in range(len(c.rounds))]
            parts["spread"][t.stored_name][m] = {"rounds": np.asarray(c.rounds, float).tolist(), "R_max": radius,
                                                 "R_0": float(radius[0])}
    docs["stationary_law"], docs["exponent_parts"] = law, parts
    campaign = {(t.name, m): campaign_parameters(paths.reproduce, t.name, m)
                for t in present.values() for m in t.methods if m != "iid"}
    docs["stationary_law_campaign_parameters"], docs["exponent_parts_campaign_parameters"] = stationary_laws(
        present, all_scores, histories, campaign, settings, scaling)
    rounds = np.geomspace(*HEIGHT_ROUNDS)
    heights: dict[str, Any] = {"rounds": rounds.tolist(), "cells": {}}
    for t in present.values():
        if not t.broad_map:
            continue
        _, landscape, in_support = _pooled(histories[t.stored_name], settings)
        for m in SINGLE_REPLICA:
            if m in histories[t.stored_name]:
                heights["cells"][f"{t.stored_name}:{m}"] = filled_height(
                    landscape[in_support], histories[t.stored_name][m].first[in_support], rounds)
    heights["law"] = sc.diffusive_height(rounds, scaling.height_diffusion).tolist()
    biased = [np.interp(np.log(100), np.log(rounds), v) for k, v in heights["cells"].items() if not k.endswith(":iid")]
    heights["at_100_rounds"] = {"law": float(sc.diffusive_height(100, scaling.height_diffusion)),
                                "biased_cells_median": float(np.median(biased)) if biased else None}
    docs["filled_heights"] = heights
    docs["trade_off"] = trade_off_numbers(all_scores, coverage, scaling)
    docs["closed_forms"] = closed_forms(present, all_scores, histories, docs["exponents"], settings, scaling)
    for name, doc in docs.items():
        _write(out_dir / f"{name}.json", doc)
    return docs


# ------------------------------------------------------------------------------------------------ walks
def sample_table(paths: PaperPaths, target: ComparisonTarget, method: str, columns: Sequence[str]) -> dict[str, np.ndarray]:
    """Columns of the sample table of one cell (``samples.csv`` of its run folder)."""
    return read_sample_table(paths.run_dir(target.cell(method).archived_run) / "samples.csv", columns)


def _count(paths: PaperPaths, target: ComparisonTarget, methods: Sequence[str],
           in_support: np.ndarray, settings: ComparisonSettings, walk: WalkSettings) -> dict[str, Any]:
    """Counts in one to three dimensions for every tracked CV of a target (the cells of ``methods``)."""
    out = {}
    last, points = walk.count_rounds
    for tracked in target.tracked:
        names = {"b1": target.plane[0], "b2": target.plane[1], "u": tracked}
        data = {}
        for m in methods:
            table = sample_table(paths, target, m, ["mc_step", *names.values()])
            ok = np.isfinite(np.column_stack([table[v] for v in names.values()])).all(1)
            table = {k: v[ok] for k, v in table.items()}
            flat = grid_index(table[names["b1"]], table[names["b2"]], target.x_range, target.y_range, settings.n_bins)
            keep = np.zeros(len(flat), dtype=bool)
            keep[flat >= 0] = in_support[flat[flat >= 0]]  # only the samples inside the support of the two CVs
            data[m] = {k: v[keep] for k, v in table.items()}
        independent = data["iid"]
        spreads = {k: float(np.std(independent[v], ddof=1)) for k, v in names.items()}
        corr = float(np.abs(np.corrcoef(np.c_[independent[names["b1"]], independent[names["b2"]]].T,
                                        independent[names["u"]])[2, :2]).max())
        out[f"{target.stored_name}:{tracked}"] = {
            "cvs": names, "iid_sd": spreads, "max_abs_corr_u_with_biased_iid": corr,
            "cells": {m: sc.count_exponents(d["mc_step"], {k: d[v] for k, v in names.items()}, spreads, walk)
                      for m, d in data.items()},
        }
    return out


def walks(
    paths: PaperPaths,
    targets: Mapping[str, ComparisonTarget],
    all_scores: Mapping[str, TargetScores],
    histories: Mapping[str, Mapping[str, CellHistory]],
    settings: ComparisonSettings = ComparisonSettings(),
    walk: WalkSettings = WalkSettings(),
    scaling: ScalingSettings = ScalingSettings(),
) -> dict[str, Any]:
    """The walk of the walkers of the cells of ``walks.tsv``; writes one document per analysis and returns them."""
    out_dir = paths.methods_comparison_dir
    n = settings.n_bins
    docs: dict[str, Any] = {k: {} for k in ("occupation_walk", "error_curves", "height_walk", "memory_time")}
    count_cells: dict[str, list[str]] = {}
    for name, method, analyses in walk_cells():
        if name not in targets:
            continue
        t = targets[name]
        if "count" in analyses:
            count_cells.setdefault(name, []).append(method)
        if not analyses - {"count"} or t.stored_name not in all_scores:
            continue
        key = f"{t.stored_name}:{method}"
        cells = histories[t.stored_name]
        table = sample_table(paths, t, method, ["mc_step", *t.plane])
        x, y = fp.walker_table(table["mc_step"], table[t.plane[0]], table[t.plane[1]])
        gx, gy = fp.grid_position(x, t.x_range, n), fp.grid_position(y, t.y_range, n)
        blocks = fp.block_index(gx, gy, n, walk.block)
        domain = domain_of(cells, method, settings)[0]
        in_domain = fp.domain_blocks(domain, n, walk.block, walk.block_share)
        summary, per_bin = fp.occupation_walk(blocks, in_domain, walk)
        if "occupation" in analyses:
            docs["occupation_walk"][key] = {"n_domain_fine": int(domain.sum()),
                                            "r_end": int(cells[method].last_round), **summary}
            columns = list(per_bin)
            path = out_dir / "blocks" / f"{t.stored_name}__{method}.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8") as fh:
                fh.write(",".join(columns) + "\n")
                for i in range(len(per_bin["b"])):
                    fh.write(",".join(repr(per_bin[c][i].item()) for c in columns) + "\n")
        if "error" in analyses:
            c = all_scores[t.stored_name].cells[method]
            docs["error_curves"][key] = fp.error_from_walk(blocks, in_domain, c.rounds, c.x, c.error, walk)
        if "memory" in analyses:
            excess = per_bin["E_tau"] - (per_bin["inv_pi"] - 1)
            docs["memory_time"][key] = fp.memory_time(gx, gy, in_domain, excess, n, walk)
        if "height" in analyses:
            pooled, _ = pooled_landscape(cells)
            smooth = smooth_density(pooled.reshape(n, n), walk.height_sigma)
            with np.errstate(divide="ignore"):
                surface = -np.log(smooth / smooth.max())
            flat = fp.block_index(gx, gy, n, 1)
            heights = np.where(flat >= 0, surface.ravel()[np.clip(flat, 0, n * n - 1)], np.nan)
            docs["height_walk"][key] = fp.height_walk(heights, walk, scaling)
        _log(f"walk of {key}: {', '.join(sorted(analyses))}")
    last, points = walk.count_rounds
    counts: dict[str, Any] = {"rounds": np.unique(np.round(np.geomspace(1, last, points)).astype(int)).tolist(),
                              "windows": [list(w) for w in walk.count_windows], "cases": {}}
    for name, methods in count_cells.items():
        t = targets[name]
        if "iid" not in methods or len(methods) < 2 or t.stored_name not in histories:
            continue
        in_support = _pooled(histories[t.stored_name], settings)[2]
        counts["cases"].update(_count(paths, t, methods, in_support, settings, walk))
        _log(f"counts of {t.stored_name}: {', '.join(methods)}")
    docs["count_dimensions"] = counts
    docs["walk_summary"] = walk_summary(docs, scaling, walk)
    for name, doc in docs.items():
        _write(out_dir / f"{name}.json", doc)
    return docs


def walk_summary(docs: Mapping[str, Any], scaling: ScalingSettings = ScalingSettings(),
                 walk: WalkSettings = WalkSettings()) -> dict[str, Any]:
    """The numbers the text quotes from the walks: the identity per cell, the first-passage and memory times, the
    floors of the references, the comparison with the measured error over the last decade of compute of the OPES
    cells, and the exponents of the counts."""
    occupation, curves, memory = docs["occupation_walk"], docs["error_curves"], docs["memory_time"]
    heights, counts = docs["height_walk"], docs["count_dimensions"]
    floors = {}
    for key, r in curves.items():
        if not key.endswith(":iid"):
            continue
        c = [q for q in r["curve"] if q["eps_measured"] and q["round"] >= scaling.floor_from_round]
        floors[key.split(":")[0]] = sc.fit_error_floor([q["N"] for q in c], [q["eps_measured"] for q in c])[1]
    ratio, ratio_memoryless = [], []
    for key, r in curves.items():
        t, m = key.split(":")
        if m == "iid" or t not in floors:
            continue
        x_end = max(q["x"] for q in r["curve"])
        for q in r["curve"]:
            if q["x"] < x_end / 10 or not q["eps_measured"]:
                continue
            ratio.append(float(np.hypot(q["eps_fp_trace"], floors[t])) / q["eps_measured"])
            ratio_memoryless.append(float(np.hypot(q["eps_memoryless"], floors[t])) / q["eps_measured"])
    ratio, ratio_memoryless = np.array(ratio), np.array(ratio_memoryless)
    biased = {k: v for k, v in occupation.items() if not k.endswith(":iid")}
    gamma, d_u = scaling.biasfactor, scaling.height_diffusion
    summary: dict[str, Any] = {
        "identity_median_ratio": {k: v["ratio_fp_over_walkers_median"] for k, v in occupation.items()},
        "E_tau_rounds": {k: v["mean_E_tau"] for k, v in occupation.items()},
        "memoryless_first_passage_rounds": {k: v["mean_inv_pi"] - 1 for k, v in occupation.items()},
        "A2_first_passage": {k: v["mean_v_fp"] for k, v in occupation.items()},
        "A2_walkers": {k: v["mean_v_walkers"] for k, v in occupation.items()},
        "censored_max": max((v["mean_censored"] for v in occupation.values()), default=None),
        "walk_on_domain": {k: {"A2": v["A2_trace"], "memoryless": v["A2_trace_memoryless"],
                               "share_of_rounds": v["pi_domain"],
                               "E_tau": 0.5 * (v["A2_trace"] + v["A2_trace_memoryless"])} for k, v in curves.items()},
        "floors_iid": floors,
        "closed_form_range_u_0_to_8": [sc.height_passage_closed_form(u, gamma, d_u) for u in (0.0, 6.93, 8.0)],
        "memory_time": {k: {"gaussian_closure": r["T_gaussian_closure"], "return_counts": r["T_from_return_ratio"],
                            "excess_first_passage": r["excess_mean"], "excess_sd_over_mean": r["excess_sd_over_mean"],
                            "tau_int_cv": r["tau_int_cv"],
                            "A2_closure": occupation[k]["mean_inv_pi"] - 1 + 2 * r["T_gaussian_closure"],
                            "A2_walkers": occupation[k]["mean_v_walkers"]} for k, r in memory.items()},
        "tau_c_estimate": sc.relaxation_rounds(gamma, d_u),
        "height_diffusion_lag1": {k: r["D_u"][1] for k, r in heights.items()},
    }
    if biased:
        summary["E_tau_opes_range"] = [min(v["mean_E_tau"] for v in biased.values()),
                                       max(v["mean_E_tau"] for v in biased.values())]
        summary["memoryless_opes_range"] = [min(v["mean_inv_pi"] for v in biased.values()),
                                            max(v["mean_inv_pi"] for v in biased.values())]
    waits = [q["measured"] for r in heights.values() for a, q in r["levels"].items()
             if float(a) <= 6 and q["censored"] <= 0.5]
    if waits:
        summary["height_passage_measured_range_u_le_6"] = [float(min(waits)), float(max(waits))]
    if ratio.size:
        summary["error_last_decade"] = {
            "n": int(ratio.size), "median_ratio": float(np.median(ratio)),
            "median_abs_dev": float(np.median(abs(ratio - 1))), "within_25pct": int((abs(ratio - 1) <= 0.25).sum()),
            "min": float(ratio.min()), "max": float(ratio.max()),
            "memoryless_median_ratio": float(np.median(ratio_memoryless)),
            "memoryless_range": [float(ratio_memoryless.min()), float(ratio_memoryless.max())],
        }
    # exponents of the counts over the first window, for the first tracked CV of each target
    rows: dict[str, dict[str, list[float]]] = {g: {"1b": [], "2b": [], "2b1u": []} for g in ("OPES", "iid")}
    seen: set[str] = set()
    h = f"h={walk.count_widths[-1]}"
    for case, c in counts["cases"].items():
        t = case.split(":")[0]
        if t in seen:
            continue
        seen.add(t)
        for m, r in c["cells"].items():
            g = rows["iid" if m == "iid" else "OPES"]
            first = lambda k: r[h][k]["exp"][0]  # noqa: E731
            g["1b"].append(0.5 * (first("b1") + first("b2")))
            g["2b"].append(first("b1+b2"))
            g["2b1u"].append(first("b1+b2+u"))
    if seen:
        summary["count_exponents"] = {g: {k: float(np.median(v)) for k, v in d.items()} for g, d in rows.items()}
        summary["count_cells"] = {g: len(d["2b"]) for g, d in rows.items()}
    return summary


# ------------------------------------------------------------------------------------------------ model
def model(paths: PaperPaths | None = None, analyses: Sequence[str] = ("coverage", "first_passage", "levels",
                                                                      "memory", "capture")) -> dict[str, Any]:
    """The runs of the Gaussian model listed in ``model_runs.tsv``; writes ``model_<analysis>.json`` when
    ``paths`` is given. The first-passage check scores the half plane the paper's numbers were computed on."""
    run = {
        "coverage": walk_model.simulate_coverage,
        "first_passage": lambda s: walk_model.model_first_passage(s, half_plane=True),
        "levels": walk_model.model_levels,
        "memory": walk_model.model_memory_time,
        "capture": walk_model.model_narrow_capture,
    }
    docs: dict[str, Any] = {}
    for analysis in analyses:
        runs = model_runs(analysis)
        results = {}
        for name, settings in runs.items():
            results[name] = run[analysis](settings)
            _log(f"model {analysis} {name}")
        docs[analysis] = results if analysis in ("coverage", "levels") else list(results.values())
        if paths is not None:
            _write(paths.methods_comparison_dir / f"model_{analysis}.json", docs[analysis])
    return docs


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="*", default=["scores", "laws"],
                    help="scores, laws, walks, model (default: scores laws)")
    add_root_options(ap)
    ap.add_argument("--targets", nargs="*", default=None, help="targets of the index (default: all eight)")
    ap.add_argument("--overwrite", action="store_true", help="read the run folders again")
    a = ap.parse_args(argv)
    paths = PaperPaths.from_options(a)
    targets = comparison_targets(paths.reproduce)
    if a.targets:
        targets = {k: v for k, v in targets.items() if k in a.targets}
    all_scores: dict[str, TargetScores] = {}
    histories: dict[str, dict[str, CellHistory]] = {}
    if {"scores", "laws", "walks"} & set(a.steps):
        all_scores, histories = scores(paths, targets, overwrite=a.overwrite and "scores" in a.steps)
    if "laws" in a.steps:
        laws(paths, targets, all_scores, histories)
    if "walks" in a.steps:
        walks(paths, targets, all_scores, histories)
    if "model" in a.steps:
        model(paths)
