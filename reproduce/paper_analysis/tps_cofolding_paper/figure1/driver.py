"""The numbers behind the sampling panels of the paper's first figure, with :mod:`tps_cofolding.analysis`.

The panels show one target (EF-Tu) sampled four ways. This module computes what they draw; the drawing is not
part of the package.

``visits``            the range of the plane's first CV that the samples of each cell visit, without weights (a
                      histogram over all stored samples, of every replica);
``ladder``            the ladder of the composite cell: the score scale and the walkers of every replica, the
                      acceptance of the exchanges between neighbours, and per replica the histograms of the two
                      CVs over the second half of the rounds;
``landscapes``        the landscape on the grid of the cells of independent generation and of OPES, each with the
                      burn-in of its campaign: uniform weights for the first, epoch MBAR for the second;
``ladder_landscape``  the landscape of the composite cell from MBAR over all the replicas of its ladder with their
                      final biases (:mod:`tps_cofolding.analysis.ladder`). Every kept sample is credited to biases
                      that were still moving when it was drawn, so this curve is biased by their drift; the
                      landscapes of the case studies read a ladder from its untempered replica instead;
``bias_build_up``     the OPES bias along the valley of its landscape at successive rounds, rebuilt by replaying
                      the deposit journal.

Stages that read the biases need the restart state of the run next to its CV dump. One file of arrays per stage and
``figure1.json`` are written to ``figure1/`` below the root of the analysis products
(:attr:`~tps_cofolding_paper.settings.PaperPaths.figure1_dir`).

    python -m tps_cofolding_paper.figure1 --runs RUNS --analysis ANALYSIS [stages]

``--runs``, ``--analysis`` and ``--reproduce`` default to the environment variables ``TPS_PAPER_RUNS``,
``TPS_PAPER_ANALYSIS`` and ``TPS_PAPER_REPRODUCE``; the reproduction inputs default to those of this checkout.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np

from tps_cofolding.analysis.cell import newest_cv_dump, plane_columns, plane_spec, read_campaign, read_cv_dump
from tps_cofolding.analysis.ladder import exchange_statistics, load_ladder_cell
from tps_cofolding.analysis.weights import CellSamples, load_cell
from tps_cofolding_paper.landscapes.targets import PaperTarget, paper_targets
from tps_cofolding_paper.settings import PaperPaths, add_root_options

__all__ = [
    "Figure1",
    "bias_build_up",
    "figure1",
    "ladder",
    "ladder_landscape",
    "landscape_on_grid",
    "landscapes",
    "main",
    "marginal",
    "numbers",
    "valley",
    "visits",
]


@dataclass(frozen=True)
class Figure1:
    """The cells and the grid of the figure (``figure1.tsv``); ``grid_x`` and ``grid_y`` are the edges."""

    target: PaperTarget
    ladder_cell: str
    bias_cell: str
    landscape_cells: tuple[str, ...]
    visit_cells: tuple[str, ...]
    grid_x: np.ndarray
    grid_y: np.ndarray
    bias_rounds: tuple[int, ...]

    def run(self, paths: PaperPaths, method: str) -> tuple[Path, Path]:
        """Run folder and campaign file of one of the cells."""
        cell = self.target.cell(method)
        return paths.run_dir(cell.archived_run), paths.indexed(cell.campaign)


def figure1(reproduce: Path | str) -> Figure1:
    """The table beside this module, with the target's cells from the table of the landscapes."""
    with (resources.files("tps_cofolding_paper.figure1") / "figure1.tsv").open(encoding="utf-8") as fh:
        rows = {r["item"]: r["value"] for r in csv.DictReader((x for x in fh if not x.startswith("#")), delimiter="\t")}

    def edges(text: str) -> np.ndarray:
        first, last, n = text.split(",")
        return np.linspace(float(first), float(last), int(n))

    return Figure1(
        target=paper_targets(reproduce)[rows["target"]], ladder_cell=rows["ladder_cell"], bias_cell=rows["bias_cell"],
        landscape_cells=tuple(rows["landscape_cells"].split(",")), visit_cells=tuple(rows["visit_cells"].split(",")),
        grid_x=edges(rows["grid_x"]), grid_y=edges(rows["grid_y"]),
        bias_rounds=tuple(int(v) for v in rows["bias_rounds"].split(",")),
    )


def _dump_arrays(run_dir: Path, campaign: Path) -> dict[str, np.ndarray]:
    """Round, replica and the two plane CVs of every stored sample of a run (single precision, as stored)."""
    dump = read_cv_dump(newest_cv_dump(run_dir))
    ix, iy, _, _ = plane_columns(dump.cv_names, plane_spec(read_campaign(campaign)))
    cv = np.asarray([r.cv for r in dump.rows], dtype=np.float32)
    return {"round": np.fromiter((r.mc_step for r in dump.rows), dtype=np.int32, count=len(dump.rows)),
            "replica": np.fromiter((r.replica_idx for r in dump.rows), dtype=np.int32, count=len(dump.rows)),
            "x": cv[:, ix], "y": cv[:, iy]}


def visits(paths: PaperPaths, spec: Figure1) -> dict[str, np.ndarray]:
    """Per cell, the histogram of the first plane CV over all its stored samples (``h_<method>``) and their
    number (``n_<method>``), on the edges ``ex``."""
    out: dict[str, np.ndarray] = {"ex": spec.grid_x}
    for m in spec.visit_cells:
        d = _dump_arrays(*spec.run(paths, m))
        out[f"h_{m}"] = np.histogram(d["x"], bins=spec.grid_x)[0].astype(np.float64)
        out[f"n_{m}"] = np.array(len(d["round"]))
    return out


def ladder(paths: PaperPaths, spec: Figure1) -> dict[str, np.ndarray]:
    """The ladder of the composite cell: score scales, walkers, exchange acceptance of every neighbouring pair,
    and per replica the histograms of the two CVs over the second half of the rounds."""
    run_dir, campaign = spec.run(paths, spec.ladder_cell)
    d = _dump_arrays(run_dir, campaign)
    stats = exchange_statistics(newest_cv_dump(run_dir).parent / "rank_000" / "state.pt")
    n = len(stats.score_scale)
    last = int(d["round"].max())
    keep = d["round"] > last // 2
    hx = np.zeros((n, len(spec.grid_x) - 1))
    hy = np.zeros((n, len(spec.grid_y) - 1))
    for r in range(n):
        sel = keep & (d["replica"] == r)
        hx[r] = np.histogram(d["x"][sel], bins=spec.grid_x)[0]
        hy[r] = np.histogram(d["y"][sel], bins=spec.grid_y)[0]
    return {"gamma": stats.score_scale, "walkers": stats.walkers, "hx": hx, "hy": hy, "ex": spec.grid_x,
            "ey": spec.grid_y, "swap_acc": stats.acceptance, "swap_tried": stats.tried,
            "rounds_used": np.array([last // 2 + 1, last])}


def landscape_on_grid(samples: CellSamples, grid_x: np.ndarray, grid_y: np.ndarray) -> np.ndarray:
    """The landscape ``F[y, x]`` of weighted samples on the grid, zero at its lowest bin and infinite in empty
    bins: ``-ln`` of the weighted histogram normalised over the grid."""
    xy = samples.on_plane()
    h = np.histogram2d(xy[:, 1], xy[:, 0], bins=[grid_y, grid_x], weights=samples.weights)[0]
    with np.errstate(divide="ignore"):
        f = -np.log(h / h.sum())
    f -= np.nanmin(f[np.isfinite(f)])
    return f


def marginal(landscape: np.ndarray) -> np.ndarray:
    """The landscape along the first CV: ``-ln`` of ``exp(-F)`` summed over the second, zero at its minimum."""
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.nansum(np.where(np.isfinite(landscape), np.exp(-landscape), 0.0), axis=0)
        f = -np.log(p)
    return f - np.nanmin(f[np.isfinite(f)])


def landscapes(paths: PaperPaths, spec: Figure1) -> dict[str, np.ndarray]:
    """Per landscape cell: the landscape on the grid (``f_<method>``), the number of kept samples, the effective
    sample size as a fraction of it, and the estimator used."""
    out: dict[str, np.ndarray] = {"gx": spec.grid_x, "gy": spec.grid_y}
    for m in spec.landscape_cells:
        run_dir, campaign = spec.run(paths, m)
        data = read_campaign(campaign)
        if spec.target.cell(m).independent:
            samples = load_cell(run_dir, data, estimator="uniform", finite_plane=True,
                                burnin_fraction=plane_spec(data).burnin_fraction)
        else:
            samples = load_cell(run_dir, data, estimator="epoch_mbar", finite_plane=True)
        out[f"f_{m}"] = landscape_on_grid(samples, spec.grid_x, spec.grid_y)
        out[f"n_{m}"] = np.array(samples.n)
        out[f"ess_{m}"] = np.array(samples.ess_fraction)
        out[f"estimator_{m}"] = np.array(samples.estimator)
    return out


def ladder_landscape(paths: PaperPaths, spec: Figure1, *, device: str = "cpu") -> dict[str, np.ndarray]:
    """The landscape of the composite cell from MBAR over the replicas of its ladder, on the grid."""
    samples = load_ladder_cell(*spec.run(paths, spec.ladder_cell), device=device)
    return {"gx": spec.grid_x, "gy": spec.grid_y, "f": landscape_on_grid(samples, spec.grid_x, spec.grid_y),
            "n": np.array(samples.n), "ess": np.array(samples.ess_fraction), "estimator": np.array(samples.estimator),
            "share_kept_before_freeze": np.array(samples.info["final_biases"]["share_kept_before_freeze"])}


def valley(landscape: np.ndarray, grid_x: np.ndarray, grid_y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The valley of a landscape on the grid: for every column that holds an estimate, the centre of the column,
    the centre of its lowest bin, and the landscape there."""
    xc, yc = 0.5 * (grid_x[1:] + grid_x[:-1]), 0.5 * (grid_y[1:] + grid_y[:-1])
    cols = [i for i in range(len(xc)) if np.isfinite(landscape[:, i]).any()]
    lowest = np.array([int(np.nanargmin(np.where(np.isfinite(landscape[:, i]), landscape[:, i], np.nan)))
                       for i in cols])
    return xc[cols], yc[lowest], landscape[lowest, cols]


def bias_build_up(paths: PaperPaths, spec: Figure1, landscape: np.ndarray) -> dict[str, np.ndarray]:
    """The bias of the OPES cell along the valley of ``landscape`` at successive rounds, as ``V_t + barrier`` in
    ``kT`` (zero where nothing has been deposited).

    The journal is replayed to the rounds of the table and to the last depositing round; the bias at those rounds
    is evaluated on the points of the grid and interpolated to the valley. The biases at the middle rounds of the
    epochs of epoch MBAR are evaluated on the valley itself.
    """
    from scipy.interpolate import RegularGridInterpolator

    from tps_cofolding.analysis.weights import find_live_bank, opes_epoch_states
    from tps_cofolding.reweighting.epoch_mbar import evaluate_bank_kbt, load_journal_records, replay_journal

    run_dir, campaign = spec.run(paths, spec.bias_cell)
    dump_path = newest_cv_dump(run_dir)
    generation = dump_path.parent
    live, _ = find_live_bank(generation, run_dir)
    records = load_journal_records(generation / "rank_000" / "deposit_journal.jsonl", max_step=10 ** 9, replica_idx=0)
    journal_rounds = sorted({int(r.mc_step) for r in records})
    last_deposit = journal_rounds[-1] if live.update_until is None else min(journal_rounds[-1], int(live.update_until))
    rounds = [*spec.bias_rounds, last_deposit]
    replay = replay_journal(records, live, snapshot_steps=rounds)
    xx, yy = np.meshgrid(spec.grid_x, spec.grid_y)
    points = np.column_stack([xx.ravel(), yy.ravel()])
    on_grid = np.stack([evaluate_bank_kbt(replay.banks[r], points).reshape(len(spec.grid_y), len(spec.grid_x))
                        for r in rounds])
    barrier = float(live.barrier) / float(live.kbt)
    vx, vy, fv = valley(landscape, spec.grid_x, spec.grid_y)
    curves: dict[int, np.ndarray] = {}
    for r, v in zip(rounds, on_grid):
        interpolate = RegularGridInterpolator((spec.grid_y, spec.grid_x), v, bounds_error=False, fill_value=None)
        curves[int(r)] = interpolate(np.column_stack([vy, vx])) + barrier
    dump = read_cv_dump(dump_path)
    rows = [r for r in dump.rows if int(r.replica_idx) == 0]
    states = opes_epoch_states(rows, generation=generation, run_dir=run_dir)
    along = np.column_stack([vx, vy])
    for r, bank in zip(states.rounds, states.table.banks):
        curves[int(r)] = evaluate_bank_kbt(bank, along) + barrier
    ordered = np.array(sorted(curves))
    return {"x": vx, "y": vy, "f": fv, "rounds": ordered, "v": np.stack([curves[int(r)] for r in ordered]),
            "barrier_kbt": np.array(barrier), "biasfactor": np.array(float(live.biasfactor)),
            "grid_rounds": np.array(rounds), "v_grid": on_grid,
            "replay_max_err_kbt": np.array(replay.max_abs_err_kbt)}


def numbers(products: dict[str, dict[str, np.ndarray]], spec: Figure1) -> dict[str, Any]:
    """The numbers the figure prints and the curves it draws, from the products of the stages that were run."""
    out: dict[str, Any] = {"target": spec.target.name}
    if "ladder" in products:
        lad = products["ladder"]
        out["ladder"] = {"n_replicas": int(len(lad["gamma"])), "score_scale_first": float(lad["gamma"][0]),
                         "score_scale_last": float(lad["gamma"][-1]),
                         "exchange_acceptance_median": float(np.median(lad["swap_acc"])),
                         "exchange_acceptance_min": float(np.nanmin(lad["swap_acc"])),
                         "exchanges_tried": int(lad["swap_tried"].sum()),
                         "walkers_untempered": int(lad["walkers"][0])}
    if "visits" in products:
        v = products["visits"]
        edges = v["ex"]
        out["visits"] = {m: {"n": int(v[f"n_{m}"]),
                             "largest_visited": float(edges[1:][v[f"h_{m}"] > 0].max()) if (v[f"h_{m}"] > 0).any() else None}
                         for m in spec.visit_cells}
    curves = {}
    if "landscapes" in products:
        for m in spec.landscape_cells:
            curves[m] = marginal(products["landscapes"][f"f_{m}"])
            out.setdefault("landscapes", {})[m] = {
                "n": int(products["landscapes"][f"n_{m}"]), "ess_fraction": float(products["landscapes"][f"ess_{m}"]),
                "estimator": str(products["landscapes"][f"estimator_{m}"])}
    if "ladder_landscape" in products:
        p = products["ladder_landscape"]
        curves[f"{spec.ladder_cell} (ladder MBAR)"] = marginal(p["f"])
        out["ladder_landscape"] = {"n": int(p["n"]), "ess_fraction": float(p["ess"]),
                                   "share_kept_before_freeze": float(p["share_kept_before_freeze"])}
    if curves:
        centres = 0.5 * (spec.grid_x[1:] + spec.grid_x[:-1])
        out["marginal"] = {"x": centres.tolist(),
                           **{m: [None if not np.isfinite(v) else float(v) for v in f] for m, f in curves.items()}}
    if "bias_build_up" in products:
        b = products["bias_build_up"]
        out["bias_build_up"] = {"rounds": b["rounds"].tolist(), "barrier_kbt": float(b["barrier_kbt"]),
                                "biasfactor": float(b["biasfactor"])}
    return out


STAGES = ("visits", "ladder", "landscapes", "ladder_landscape", "bias_build_up")


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stages", nargs="*", default=list(STAGES), help=f"any of {', '.join(STAGES)} (default: all)")
    add_root_options(ap)
    ap.add_argument("--device", default="cpu", help="where the biases of the ladder are evaluated")
    a = ap.parse_args(argv)
    paths = PaperPaths.from_options(a)
    spec = figure1(paths.reproduce)
    out = paths.figure1_dir
    out.mkdir(parents=True, exist_ok=True)
    products: dict[str, dict[str, np.ndarray]] = {}
    for stage in STAGES:
        if stage not in a.stages:
            continue
        if stage == "visits":
            products[stage] = visits(paths, spec)
        elif stage == "ladder":
            products[stage] = ladder(paths, spec)
        elif stage == "landscapes":
            products[stage] = landscapes(paths, spec)
        elif stage == "ladder_landscape":
            products[stage] = ladder_landscape(paths, spec, device=a.device)
        else:
            if "landscapes" not in products:
                products["landscapes"] = landscapes(paths, spec)
            products[stage] = bias_build_up(paths, spec, products["landscapes"][f"f_{spec.bias_cell}"])
        np.savez_compressed(out / f"{stage}.npz", **products[stage])
        print(f"wrote {out / (stage + '.npz')}", flush=True)
    (out / "figure1.json").write_text(json.dumps(numbers(products, spec), indent=1) + "\n", encoding="utf-8")
