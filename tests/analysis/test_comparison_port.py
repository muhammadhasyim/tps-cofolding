"""The ported comparison of methods reproduces what the original scripts return.

``tests/analysis/reference/comparison/`` holds what the original functions returned (computed once with
the research code, which is not part of this repository; these tests do not need it):

* on the mock runs of ``mock_runs.py``, made again here once per session: every stored sample with its weights at
  two rounds, the five golden runs gathered and scored as one target, the chances of basins over rounds, the
  reduced potentials and MBAR weights of the ladders, and the stages of the first figure;
* on made-up walkers (``comparison_cases.py``): the four analyses of the walk of the walkers;
* short runs of the Gaussian model, which consume the same random stream as the original;
* from the real cells of the paper, in compact form: the stored scores of the eight targets with the exponents,
  bands, guides and front computed from them, and the support of two targets with the laws evaluated on it.

Tolerances. Masks, indices, counts, rounds and names must be equal. Everything else must agree to ``RTOL = 1e-10``
relative (``ATOL = 1e-12`` for values that are zero); in practice the port is equal to the last bit, since it keeps
the order of the floating-point operations and of the random draws. The record of the comparisons on the real
cells, port against original against stored product and against the numbers printed in the paper, is in
``reference/comparison/real_data_comparison.json``.
"""
from __future__ import annotations

import json
import os
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.analysis import comparison_cases as cases
from tests.analysis import mock_runs
from tps_cofolding.analysis import first_passage as fp
from tps_cofolding.analysis import ladder as lad
from tps_cofolding.analysis import scaling as sc
from tps_cofolding.analysis import walk_model
from tps_cofolding.analysis.accuracy import (
    TargetScores,
    band_over_targets,
    basin_convergence,
    curve_on_grid,
    domain_of,
    map_bins,
    score_target,
    trade_off,
)
from tps_cofolding.analysis.cell import newest_cv_dump, read_cv_dump
from tps_cofolding.analysis.compute import cumulative_hours, unit_hours
from tps_cofolding.analysis.coverage import NEVER, cell_history, filled_height, grid_index, pooled_landscape, smooth_density
from tps_cofolding.analysis.populations import labels_of_samples
from tps_cofolding.analysis.settings import ScalingSettings
from tps_cofolding.analysis.weights import burnin_mask, load_cell_rows
from tps_cofolding.reweighting.epoch_mbar import ReplayMismatchError
from tps_cofolding_paper.figure1 import driver as figure1
from tps_cofolding_paper.landscapes.targets import PaperCell, PaperTarget
from tps_cofolding_paper.methods_comparison.histories import load_rows_for_comparison
from tps_cofolding_paper.settings import PaperPaths

REFERENCE = Path(__file__).parent / "reference" / "comparison"
RTOL, ATOL = 1e-10, 1e-12
METHODS = ("iid", "opes_metad", "opes_explore", "composite_metad", "composite_explore")
#: the eight targets of the paper's comparison, under the names of the stored products
TARGETS = ("chignolin", "mek1", "1a9u", "kinase", "cryptic", "p38_gg5", "p38_sb2_gg5", "p38_apo")


def arrays(name: str) -> dict[str, np.ndarray]:
    with np.load(REFERENCE / f"{name}.npz") as z:
        return {k: z[k] for k in z.files}


def document(name: str) -> Any:
    return json.loads((REFERENCE / f"{name}.json").read_text())


def plain(doc: Any) -> Any:
    return json.loads(json.dumps(doc))


def close(got, want) -> None:
    np.testing.assert_allclose(np.asarray(got, dtype=float), np.asarray(want, dtype=float), rtol=RTOL, atol=ATOL,
                               equal_nan=True)


def same_tree(got: Any, want: Any, path: str = "") -> None:
    """Two documents agree: the same keys and lengths, numbers to ``RTOL``, everything else equal."""
    if isinstance(want, dict):
        assert isinstance(got, dict) and set(map(str, got)) == set(map(str, want)), path
        other = {str(k): v for k, v in got.items()}
        for k, v in want.items():
            same_tree(other[str(k)], v, f"{path}/{k}")
    elif isinstance(want, (list, tuple)):
        assert len(got) == len(want), path
        for i, (a, b) in enumerate(zip(got, want)):
            same_tree(a, b, f"{path}[{i}]")
    elif want is None or isinstance(want, (str, bool)):
        assert got == want, path
    elif isinstance(want, int) and isinstance(got, int):
        assert got == want, path
    else:
        np.testing.assert_allclose(float(got), float(want), rtol=RTOL, atol=ATOL, equal_nan=True, err_msg=path)


# ------------------------------------------------------------------------------------------------ mock runs
@pytest.mark.slow
@pytest.mark.parametrize("key", sorted(document("mock_rows")))
def test_every_stored_sample_and_its_weights_at_two_rounds(runs, key):
    name, estimator = key.split("/")
    run_dir, campaign = runs[name]
    ref, A = document("mock_rows")[key], arrays("mock_rows")
    if "error" in ref:
        with pytest.raises(ReplayMismatchError):
            load_cell_rows(run_dir, campaign, estimator=estimator)
        return
    rows = load_cell_rows(run_dir, campaign, estimator=estimator)
    assert rows.estimator == ref["estimator_used"] and rows.n == ref["n"] and rows.burnin_fraction == ref["burnin"]
    assert np.array_equal(rows.valid, A[f"{key}/valid"])
    for cut in ref["cuts"]:
        mask = burnin_mask(rows.round, rows.replica, rows.burnin_fraction, last_round=cut) & rows.valid
        assert np.array_equal(mask, A[f"{key}/mask_{cut}"])
        close(rows.log_weights_of(mask), A[f"{key}/log_weights_{cut}"])
    if not rows.valid.all():
        with pytest.raises(ValueError, match="without a finite weight"):
            rows.log_weights_of(np.ones(rows.n, dtype=bool))


@pytest.fixture(scope="module")
def mock_histories(runs):
    """The five golden runs on the scoring grid of the mock target, with the paper's weights."""
    out = {}
    for i, m in enumerate(mock_runs.GOLDEN):
        rows = load_rows_for_comparison(*runs[m])
        flat = grid_index(rows.column(cases.MOCK_PLANE[0]), rows.column(cases.MOCK_PLANE[1]), cases.MOCK_X, cases.MOCK_Y,
                          cases.MOCK_SETTINGS.n_bins)
        times = cases.mock_round_seconds(i)
        out[m] = cell_history(flat, rows.round, rows.replica, rows.valid, rows.log_weights_of, rows.burnin_fraction,
                              last_round=cases.MOCK_LAST_ROUND[m], estimator=rows.estimator,
                              compute_of=lambda r, t=times: cumulative_hours(t, r)[0], settings=cases.MOCK_SETTINGS)
    return out


@pytest.mark.slow
def test_the_golden_runs_gathered_as_one_target(mock_histories):
    A, ref = arrays("mock_target"), document("mock_target")
    names = {"density": "final", "bin_ess": "bin_ess", "histogram": "raw", "densities": "H",
             "bin_ess_rounds": "BE", "compute": "gh"}
    assert list(mock_histories) == list(mock_runs.GOLDEN)
    for m, h in mock_histories.items():
        assert h.estimator == ref["estimator"][m] and h.last_round == int(A[f"{m}/r_end"]) == cases.MOCK_LAST_ROUND[m]
        assert np.array_equal(h.rounds, A[f"{m}/rounds"]) and np.array_equal(h.first, A[f"{m}/first"])
        for mine, theirs in names.items():
            close(getattr(h, mine), A[f"{m}/{theirs}"])
    # one OPES run falls back to importance sampling (its replay does not reproduce the recorded bias), the
    # other is weighted by epoch MBAR, solved again at every scoring round
    assert ref["estimator"] == {"iid": "snis", "opes_metad": "snis", "opes_explore": "epoch_mbar",
                                "composite_metad": "snis", "composite_explore": "snis"}


@pytest.mark.slow
def test_the_golden_runs_scored_as_one_target(mock_histories):
    ref = document("mock_target")
    unit = unit_hours(cases.mock_round_seconds(0))
    assert unit == ref["unit"]
    got = score_target("mock", mock_histories, unit, cases.MOCK_SETTINGS).as_dict()
    want = ref["scores"]
    for c in want["cells"].values():
        c["estimator"] = {"mbar": "epoch_mbar"}.get(c["estimator"], c["estimator"])
    same_tree(got, want)
    assert all(c["n_domain"] > 0 and c["error"][-1] is not None for c in got["cells"].values())


@pytest.mark.slow
@pytest.mark.parametrize("name", tuple(mock_runs.RUNS) + tuple(mock_runs.COPIES))
def test_chances_of_basins_over_the_rounds_of_a_mock_run(runs, name):
    ref = document("mock_basins")[name]
    rows = load_rows_for_comparison(*runs[name])
    labels = cases.mock_basin_labels()
    ex = np.linspace(*cases.MOCK_X, cases.MOCK_MAP_BINS + 1)
    ey = np.linspace(*cases.MOCK_Y, cases.MOCK_MAP_BINS + 1)
    xy = np.column_stack([rows.column(cases.MOCK_PLANE[0]), rows.column(cases.MOCK_PLANE[1])])
    got = basin_convergence(labels_of_samples(xy, labels, ex, ey, outside="none"), map_bins(xy, ex, ey), rows.round,
                            rows.replica, rows.valid, rows.log_weights_of, rows.burnin_fraction, labels.reshape(-1),
                            cases.MOCK_BASINS).as_dict()
    hours = ref.pop("gpu_hours")
    same_tree(got, ref)  # the bootstrap bands included: the port draws from the same stream
    close(cumulative_hours(cases.mock_round_seconds(0), np.array(got["rounds"]))[0], hours)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["composite_metad", "composite_explore"])
def test_mbar_over_the_ladder_of_a_composite_run(runs, name):
    A, ref = arrays("mock_ladder"), document("mock_ladder")[name]
    run_dir, campaign = runs[name]
    dump_path = newest_cv_dump(run_dir)
    dump = read_cv_dump(dump_path)
    u_kn, own_w, own_bias, bias_cvs = lad.ladder_reduced_potentials(dump_path.parent / "rank_000" / "state.pt",
                                                                    dump.rows, dump.replica_ladder)
    close(u_kn, A[f"{name}/u_kn"])
    close(own_w, A[f"{name}/own_log_path_weight"])
    close(own_bias, A[f"{name}/own_bias"])
    assert bias_cvs == ref["bias_cvs"]
    # the loader: every replica, the campaign's burn-in, MBAR over the replicas with their final biases
    samples = lad.load_ladder_cell(run_dir, campaign)
    assert samples.estimator == "ladder_mbar" and samples.n == ref["loader"]["n"]
    assert np.array_equal(samples.on_plane(), A[f"{name}/loader/cv"])
    close(samples.weights, A[f"{name}/loader/w"])
    close(samples.ess_fraction, ref["loader"]["ess_over_n"])
    status = dict(ref["final_biases"])
    status["biases_frozen"] = status.pop("banks_frozen")
    assert samples.info["final_biases"] == status and status["share_kept_before_freeze"] == 1.0
    # replicas added one cut at a time
    states = lad.ladder_states(dump.rows, dump, dump_path.parent)
    step = np.array([r.mc_step for r in dump.rows])
    keep = burnin_mask(step, states.replica, 0.4)
    assert np.array_equal(keep, A[f"{name}/keep"]) and lad.replica_cuts(states.n_replicas) == ref["cuts"]
    for k in ref["cuts"][1:]:
        close(lad.ladder_mbar_log_weights(states, keep, max_replica=k)[0], A[f"{name}/cut_{k}/log_weights"])
    # the untempered replica alone is importance sampling with its final bias and its path weight (the original
    # takes these weights with the opposite sign at this one cut, so there is no reference for it)
    alone = keep & (states.replica == 0)
    log_w = lad.ladder_mbar_log_weights(states, keep, max_replica=0)[0]
    snis = (own_w + own_bias)[alone]  # the factor on the bias is one for every replica of these runs
    close(log_w - log_w.max(), snis - snis.max())
    assert lad.prefix_ess_fraction(A[f"{name}/snis_log_weights"], states.replica, states.n_replicas) == ref["prefix_ess"]


@pytest.mark.slow
def test_the_stages_of_the_first_figure_on_the_mock_runs(runs, tmp_path):
    A, fig = arrays("mock_figure1"), cases.MOCK_FIGURE
    root = runs["iid"][0].parent
    cells = tuple(PaperCell(target="mock", method=m, campaign=f"{m}.campaign.yaml", stored_target="mock",
                            stored_method=m, archived_run=m, analysed_round=cases.MOCK_ROUNDS, n_samples=0)
                  for m in mock_runs.GOLDEN)
    spec = figure1.Figure1(target=PaperTarget(name="mock", stored_name="mock", cells=cells),
                           ladder_cell=fig["ladder_cell"], bias_cell=fig["bias_cell"],
                           landscape_cells=fig["landscape_cells"], visit_cells=fig["visit_cells"],
                           grid_x=np.linspace(*fig["grid_x"]), grid_y=np.linspace(*fig["grid_y"]),
                           bias_rounds=fig["bias_rounds"])
    paths = PaperPaths(runs=root, analysis=tmp_path, reproduce=root / "reproduce")

    def same_stage(got: dict, stage: str, names: dict[str, str] | None = None) -> None:
        keys = [k.split("/", 1)[1] for k in A if k.startswith(f"{stage}/")]
        assert keys
        for k in keys:
            mine = got[(names or {}).get(k, k)]
            want = A[f"{stage}/{k}"]
            if want.dtype.kind in "iub":
                assert np.array_equal(mine, want), (stage, k)
            else:
                close(mine, want)

    visits = figure1.visits(paths, spec)
    same_stage(visits, "visits")
    ladder = figure1.ladder(paths, spec)
    same_stage(ladder, "ladder")
    landscapes = figure1.landscapes(paths, spec)
    same_stage(landscapes, "landscapes")
    assert [str(landscapes[f"estimator_{m}"]) for m in spec.landscape_cells] == ["uniform", "epoch_mbar"]
    of_ladder = figure1.ladder_landscape(paths, spec)
    same_stage(of_ladder, "ladder_landscape")
    build_up = figure1.bias_build_up(paths, spec, landscapes[f"f_{spec.bias_cell}"])
    # the bias on the points of the grid at the replayed rounds
    assert np.array_equal(build_up["grid_rounds"], A["bias/rounds"])
    for theirs, mine in (("v_kbt", "v_grid"), ("barrier_kbt", "barrier_kbt"), ("biasfactor", "biasfactor"),
                         ("replay_max_err_kbt", "replay_max_err_kbt")):
        close(build_up[mine], A[f"bias/{theirs}"])
    # along the valley: the original, run without its cache of epoch biases, holds the replayed rounds only
    at = np.isin(build_up["rounds"], A["build_up/rounds"])
    assert np.array_equal(build_up["rounds"][at], A["build_up/rounds"]) and at.sum() < len(at)
    for k in ("x", "y", "f"):
        close(build_up[k], A[f"build_up/{k}"])
    close(build_up["v"][at], A["build_up/v"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        numbers = figure1.numbers({"visits": visits, "ladder": ladder, "landscapes": landscapes,
                                   "ladder_landscape": of_ladder, "bias_build_up": build_up}, spec)
    assert numbers["ladder"]["n_replicas"] == 4 and numbers["ladder"]["exchanges_tried"] == 60
    assert numbers["ladder_landscape"]["share_kept_before_freeze"] == 1.0
    assert set(numbers["marginal"]) == {"x", "iid", "opes_explore", "composite_explore (ladder MBAR)"}


# ------------------------------------------------------------------------------------------------ made-up walkers
@pytest.fixture(scope="module")
def synthetic():
    tables = cases.synthetic_walkers()
    cells, unit = cases.synthetic_target(tables)
    return tables, cells, score_target("syn", cells, unit, cases.SYNTHETIC_SETTINGS)


def test_the_made_up_walkers_scored_as_one_target(synthetic):
    _, _, scores = synthetic
    same_tree(scores.as_dict(), document("synthetic_walk")["scores"])
    assert scores.n_core > 100 and all(c.error[-1] is not None for c in scores.cells.values())


@pytest.mark.parametrize("method", list(cases.SYNTHETIC_METHODS))
def test_the_walk_of_made_up_walkers(synthetic, method):
    tables, cells, scores = synthetic
    ref = document("synthetic_walk")[method]
    st, walk = cases.SYNTHETIC_SETTINGS, cases.SYNTHETIC_WALK
    n = st.n_bins
    table = tables[method]
    x, y = fp.walker_table(table["mc_step"], table["cx"], table["cy"])
    gx, gy = fp.grid_position(x, cases.SYNTHETIC_RANGE, n), fp.grid_position(y, cases.SYNTHETIC_RANGE, n)
    blocks = fp.block_index(gx, gy, n, walk.block)
    domain = domain_of(cells, method, st)[0]
    in_domain = fp.domain_blocks(domain, n, walk.block, walk.block_share)
    # the two sides of the occupation identity, bin by bin
    summary, per_bin = fp.occupation_walk(blocks, in_domain, walk)
    want = {k: v for k, v in ref["occupation"].items() if k not in ("target", "method", "n_domain_fine", "r_end")}
    assert ref["occupation"]["n_domain_fine"] == int(domain.sum()) and summary["blocks_scored"] >= 10
    same_tree(summary, want)
    assert per_bin["b"].tolist() == ref["blocks"]["b"]
    for k, v in ref["blocks"].items():
        close(per_bin[k], v)
    # the error of the walk at the rounds of the error curve
    c = scores.cells[method]
    error = plain(fp.error_from_walk(blocks, in_domain, c.rounds, c.x, c.error, walk))
    want = {k: v for k, v in ref["error"].items() if k not in ("target", "method")}
    want["curve"] = [{("eps_measured" if k == "eps_paper" else k): v for k, v in q.items()} for q in want["curve"]]
    same_tree(error, want)
    assert len(error["curve"]) >= 6
    # the memory time
    memory = plain(fp.memory_time(gx, gy, in_domain, per_bin["E_tau"] - (per_bin["inv_pi"] - 1), n, walk))
    same_tree(memory, {k: v for k, v in ref["memory"].items() if k not in ("target", "method")})
    # the height walk on the smoothed pooled landscape
    pooled, _ = pooled_landscape(cells)
    smooth = smooth_density(pooled.reshape(n, n), walk.height_sigma)
    with np.errstate(divide="ignore"):
        surface = -np.log(smooth / smooth.max())
    flat = fp.block_index(gx, gy, n, 1)
    heights = np.where(flat >= 0, surface.ravel()[np.clip(flat, 0, n * n - 1)], np.nan)
    got = plain(fp.height_walk(heights, walk))
    same_tree(got, {k: v for k, v in ref["height"].items() if k not in ("target", "method")})
    assert got["walkers_used"] == cases.SYNTHETIC_WALKERS


def test_memory_shows_in_the_made_up_walkers(synthetic):
    """Not a comparison with the original: the walkers with memory are what they were made to be."""
    ref = document("synthetic_walk")
    assert ref["iid"]["memory"]["T_gaussian_closure"] < 1 < ref["walk"]["memory"]["T_gaussian_closure"] < ref["slow"]["memory"]["T_gaussian_closure"]
    ratio = {m: ref[m]["occupation"]["median_v_fp"] / (ref[m]["occupation"]["median_inv_pi"] - 1) for m in ref if m != "scores"}
    assert ratio["iid"] == pytest.approx(1.0, abs=0.3) and ratio["slow"] > ratio["walk"] > 3


# ------------------------------------------------------------------------------------------------ the model
MODEL = {"coverage": walk_model.simulate_coverage,
         "first_passage": lambda s: walk_model.model_first_passage(s, half_plane=True),
         "levels": walk_model.model_levels, "memory": walk_model.model_memory_time,
         "capture": walk_model.model_narrow_capture}


@pytest.mark.parametrize("analysis,name", [(a, n) for a, runs_ in cases.MODEL_RUNS.items() for n in runs_])
def test_short_runs_of_the_gaussian_model(analysis, name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a level no walker crosses in a short run
        got = plain(MODEL[analysis](cases.MODEL_RUNS[analysis][name]))
    same_tree(got, document("model")[analysis][name])


# ------------------------------------------------------------------------------------------------ real cells
@pytest.fixture(scope="module")
def real_scores() -> dict[str, TargetScores]:
    stored = document("real_scores")
    return {t: TargetScores.from_dict(stored[t]) for t in TARGETS}  # in the order they are pooled and tabulated


def test_local_exponents_of_the_eight_targets(real_scores):
    got = plain(sc.local_exponents(real_scores, METHODS, narrow=("chignolin", "p38_gg5")))
    same_tree(got, document("real_laws")["exponents"])
    # the exponents the text quotes for independent generation on the five targets with broad maps
    broad = ("mek1", "1a9u", "kinase", "cryptic", "p38_apo")
    coverage = [got["cells"][t]["iid"]["cov_exp"][0] for t in broad]
    error = [got["cells"][t]["iid"]["err_exp"][0] for t in broad]
    assert (round(min(coverage), 2), round(max(coverage), 2)) == (0.15, 0.21)
    assert (round(min(error), 2), round(max(error), 2)) == (-0.47, -0.35)


def test_the_medians_the_guides_and_the_front_of_the_trade_off(real_scores):
    ref, bands, st = document("real_laws")["trade_off"], arrays("real_bands"), ScalingSettings()
    grid = np.geomspace(*st.grid)
    close(grid, bands["grid"])
    medians = {"coverage": {}, "error": {}}
    for key, log in (("coverage", False), ("error", True)):
        for m in METHODS:
            curves = np.array([curve_on_grid(s.cells[m].x, getattr(s.cells[m], key), grid, log=log)
                               for s in real_scores.values() if m in s.cells])
            q1, med, q3, ok = band_over_targets(curves)
            close(np.where(ok, np.stack([q1, med, q3]), np.nan), bands[f"{key}/{m}"])
            medians[key][m] = np.where(ok, med, np.nan)
    guide = sc.fit_prefactor(grid, np.array([medians["coverage"][m] for m in METHODS[1:]]), sc.kinetic_exponent(2),
                             st.coverage_window)
    same_tree(guide, ref["coverage_guide"])
    assert round(guide["free_exponent"], 2) == 0.53
    guide = sc.fit_prefactor(grid, np.array([medians["error"][m] for m in METHODS]), -0.5, st.error_window)
    same_tree({k: guide[k] for k in ("exponent", "prefactor")}, ref["error_guide"])
    at = trade_off(real_scores, METHODS, ref["budget"])
    same_tree({m: {"coverage": at.medians[m][0], "error": at.medians[m][1], "n": len(at.points[m])} for m in at.medians},
              ref["medians"])
    assert at.front == ref["front"] == ["iid", "opes_metad", "opes_explore"] and st.budget == ref["budget"] == 1000.0


@pytest.mark.parametrize("target", ["chignolin", "mek1"])
def test_the_coverage_laws_on_the_support_of_a_real_target(real_scores, target):
    S, ref = arrays("real_supports"), document("real_laws")
    p, landscape, own = S[f"{target}/p"], S[f"{target}/landscape"], S[f"{target}/own"]
    cells = real_scores[target].cells
    assert len(p) == real_scores[target].n_support
    walkers = ref["walkers"][target]
    got = plain(sc.coverage_law_report(cells["iid"].rounds, cells["iid"].coverage, p, walkers, own=own))
    same_tree(got, ref["coverage_law"][target])
    st = ScalingSettings()
    for m in METHODS[1:]:
        w = ref["composite_walkers"] if m.startswith("composite") else walkers
        barrier = ref["barrier_kj_mol"][target][m] / st.kt_kj_mol
        got = plain(sc.stationary_law_report(cells[m].rounds, cells[m].coverage, landscape, p, w, barrier))
        same_tree(got, ref["stationary_law"][target][m])
        parts = plain(sc.exponent_parts(cells[m].rounds, cells[m].x, cells[m].coverage, landscape, w, barrier).as_dict())
        same_tree(parts, ref["exponent_parts"][target][m])
    assert ref["exponent_parts"][target]["n_support"] == len(p)
    # the coverage of every cell is the share of the support it has visited
    for m, c in cells.items():
        first = S[f"{target}/first/{m}"].astype(np.int64)
        first = np.where(first < 0, NEVER, first)
        assert c.coverage == [float((first <= r).mean()) for r in c.rounds]
    if target == "mek1":
        heights = ref["filled_heights"]
        for m in ("iid", "opes_metad", "opes_explore"):
            first = S[f"{target}/first/{m}"].astype(np.int64)
            close(filled_height(landscape, np.where(first < 0, NEVER, first), heights["rounds"]), heights["cells"][f"mek1:{m}"])


@pytest.mark.slow
def test_the_last_round_of_the_chignolin_cells_from_their_cell_files():
    """The cell files of the landscapes hold the samples each cell kept at its last round, with their weights. On
    the scoring grid they give the density and the effective samples of the stored histories. The files are not
    part of the repository: the test runs where ``LANDSCAPE_CELLS`` names their folder."""
    folder = os.environ.get("LANDSCAPE_CELLS")
    if not folder:
        pytest.skip("set LANDSCAPE_CELLS to the folder of cell files")
    from tps_cofolding.analysis.coverage import bin_statistics
    from tps_cofolding.analysis.settings import ComparisonSettings
    from tps_cofolding_paper.methods_comparison import comparison_targets

    target = comparison_targets(Path(__file__).resolve().parents[2] / "reproduce")["chignolin"]
    A, st = arrays("real_chignolin"), ComparisonSettings()
    for c in target.cells:
        path = Path(folder) / f"chignolin__{c.stored_method}.npz"
        if not path.is_file():
            pytest.skip(f"no cell file of chignolin {c.method} in {folder}")
        with np.load(path) as z:
            names = [str(x) for x in z["names"]]
            cv, lw, step = z["cv"].astype(np.float64), z["lw"], z["step"]
        # the file of independent generation holds every draw; the comparison drops the campaign's burn-in
        keep = burnin_mask(step, np.zeros(len(step), dtype=np.int64), 0.4) if c.independent else np.ones(len(step), dtype=bool)
        flat = grid_index(cv[keep, names.index(target.plane[0])], cv[keep, names.index(target.plane[1])], target.x_range,
                          target.y_range, st.n_bins)
        density, bin_ess, _ = bin_statistics(flat, lw[keep], st.n_bins, st.sigma)
        close(bin_ess, A[f"{c.method}/bin_ess"])
        w = np.exp(lw[keep] - lw[keep].max())
        h = np.bincount(flat[flat >= 0], weights=w[flat >= 0], minlength=st.n_bins ** 2)
        close(h / h.sum(), A[f"{c.method}/histogram"])
        # the smoothed density is the histogram under the kernel
        close(density, smooth_density(A[f"{c.method}/histogram"].reshape(st.n_bins, st.n_bins), st.sigma).ravel())
