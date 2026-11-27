"""Exploitation on cases with known answers: the reference and the domain of a cell, the error and its cap, reading
curves, the front of the methods, and the chances of basins over rounds."""
from __future__ import annotations

import math

import numpy as np
import pytest

from tps_cofolding.analysis.accuracy import (
    band_over_targets,
    basin_convergence,
    convergence_time,
    curve_on_grid,
    domain_of,
    map_bins,
    pareto_front,
    quartiles,
    score_target,
    trade_off,
    value_at,
)
from tps_cofolding.analysis.coverage import NEVER, CellHistory, cell_history, grid_index
from tps_cofolding.analysis.populations import labels_of_samples
from tps_cofolding.analysis.settings import ComparisonSettings, ConvergenceSettings

ST = ComparisonSettings(n_bins=12, min_reference=20, min_cell=5, n_points=8)


def gaussian_cell(seed: int, walkers: int = 40, rounds: int = 400, shift: float = 0.0, cost: float = 1.0) -> CellHistory:
    """Independent draws from one Gaussian on the plane, as a cell with uniform weights."""
    rng = np.random.default_rng(seed)
    xy = rng.standard_normal((walkers * rounds, 2)) + shift
    step = np.repeat(np.arange(1, rounds + 1), walkers)
    flat = grid_index(xy[:, 0], xy[:, 1], (-3, 3), (-3, 3), ST.n_bins)
    return cell_history(flat, step, np.zeros(len(step), dtype=int), np.ones(len(step), dtype=bool),
                        lambda mask: np.zeros(int(mask.sum())), 0.4, compute_of=lambda r: cost * r, settings=ST)


@pytest.fixture(scope="module")
def target() -> dict[str, CellHistory]:
    return {"a": gaussian_cell(1), "b": gaussian_cell(2, cost=0.5), "c": gaussian_cell(3), "shifted": gaussian_cell(4, shift=0.35)}


def test_no_cell_is_scored_against_itself_and_the_domain_is_shared(target):
    scores = score_target("made up", target, unit=1.0, settings=ST)
    assert 0 < scores.n_core <= scores.n_support <= ST.n_bins ** 2
    for m, c in scores.cells.items():
        assert m not in c.reference and sorted(c.reference + [m]) == sorted(target)
        assert c.n_domain <= scores.n_core <= scores.n_support and c.n_domain <= c.n_resolved
    domains = {m: domain_of(target, m, ST)[0] for m in target}
    in_support = domain_of(target, "a", ST)[1]
    assert all(np.all(in_support[d]) for d in domains.values())
    # every domain lies in the bins all cells hold; which of those a reference resolves depends on the cell left
    # out of it, so two domains can differ by a few bins
    core = in_support.copy()
    for c in target.values():
        core &= c.bin_ess >= ST.min_cell
    assert all(np.all(core[d]) for d in domains.values()) and int(core.sum()) == scores.n_core
    assert max(int(d.sum()) for d in domains.values()) - min(int(d.sum()) for d in domains.values()) <= 3


def test_the_error_falls_as_the_inverse_root_of_the_samples_and_sees_a_wrong_landscape(target):
    same = {k: target[k] for k in ("a", "b", "c")}
    scores = score_target("made up", same, unit=1.0, settings=ST)
    a = scores.cells["a"]
    assert a.rounds[-1] == 400 and a.x[-1] == 400.0 and scores.cells["b"].x[-1] == 200.0
    assert a.coverage[-1] > a.coverage[0] and all(np.diff(a.coverage) >= 0)
    # three cells drawn from one density: over two decades of samples the error falls by about their square root
    rounds = np.array(a.rounds, dtype=float)
    late = rounds >= 6
    lx = np.tile(np.log(rounds[late]), 3)
    ly = np.log(np.concatenate([np.array(c.error, dtype=float)[late] for c in scores.cells.values()]))
    assert -0.7 < np.polyfit(lx, ly, 1)[0] < -0.3
    # a cell drawn from a shifted density converges to a wrong landscape
    with_shifted = score_target("made up", target, unit=1.0, settings=ST)
    assert with_shifted.cells["shifted"].error[-1] > 2 * max(with_shifted.cells[m].error[-1] for m in same)


def test_a_cell_equal_to_its_reference_has_no_error_and_a_missing_bin_counts_the_cap():
    n = 16
    density = np.linspace(1.0, 4.0, n)
    density /= density.sum()
    ess = np.full(n, 100.0)

    def cell(d: np.ndarray, first: int = 1) -> CellHistory:
        return CellHistory(density=d, bin_ess=ess, histogram=d, rounds=np.array([10]), first=np.full(n, first),
                           densities=d[None], bin_ess_rounds=ess[None], last_round=10, estimator="uniform")

    st = ComparisonSettings(n_bins=4, sigma=1e-6, min_reference=20, min_cell=5)
    same = score_target("t", {"a": cell(density), "b": cell(density), "c": cell(3.0 * density)}, settings=st)
    assert same.n_support == same.n_core == n
    assert [c.error[0] for c in same.cells.values()] == pytest.approx([0.0, 0.0, 0.0], abs=1e-12)
    assert same.cells["a"].x == [None] and same.cells["a"].coverage == [1.0]
    # one bin of the domain without an estimate at the scored round: it counts the cap, the others still agree
    holed = density.copy()
    holed[5] = 0.0
    c = cell(density)
    c = CellHistory(**{**c.__dict__, "densities": holed[None]})
    scored = score_target("t", {"a": c, "b": cell(density), "c": cell(density)}, settings=st)
    assert scored.cells["a"].error[0] == pytest.approx(math.sqrt(st.cap ** 2 / n))
    # a cell that never visited anything covers nothing
    empty = cell(density, first=NEVER)
    assert score_target("t", {"a": empty, "b": cell(density)}, settings=st).cells["a"].coverage == [0.0]


def test_scores_keep_their_plain_form():
    target = {"a": gaussian_cell(1, rounds=60), "b": gaussian_cell(2, rounds=60)}
    scores = score_target("t", target, unit=2.0, settings=ST)
    doc = scores.as_dict()
    assert doc["iid_round_gpu_h"] == 2.0 and doc["cells"]["a"]["r_end"] == 60
    assert type(scores).from_dict(doc).as_dict() == doc


def test_reading_a_curve_at_a_compute():
    x, y = [1.0, 10.0, None, 100.0], [0.1, 0.4, 0.5, None]
    assert value_at(x, y, 5.5) == pytest.approx(0.25) and value_at(x, y, 0.5) is None and value_at(x, y, 11.0) is None
    grid = np.array([0.5, 1.0, np.sqrt(10.0), 10.0, 20.0])
    on = curve_on_grid(x, y, grid)
    assert np.isnan(on[[0, 4]]).all() and on[1:4].tolist() == pytest.approx([0.1, 0.25, 0.4])
    assert curve_on_grid(x, y, grid, log=True)[2] == pytest.approx(0.2)  # the geometric mean of 0.1 and 0.4
    assert np.isnan(curve_on_grid([1.0], [1.0], grid)).all()


def test_bands_over_targets_and_quartiles():
    curves = np.array([[1.0, 2.0, np.nan], [3.0, 4.0, 5.0], [5.0, 9.0, 7.0]])
    q1, med, q3, ok = band_over_targets(curves)
    assert ok.tolist() == [True, True, False] and med.tolist() == [3.0, 4.0, 6.0] and q1[0] == 2.0 and q3[0] == 4.0
    q = quartiles([1.0, 2.0, 3.0, 10.0])
    assert q["median"] == 2.5 and q["q1"] == 1.75 and q["q3"] == 4.75 and q["n"] == 4


def test_the_front_holds_the_methods_no_other_beats_on_both_scores():
    points = {"slow": (0.2, 0.05), "balanced": (0.6, 0.06), "wide": (0.9, 0.09), "beaten": (0.5, 0.08), "worst": (0.1, 0.2)}
    assert pareto_front(points) == ["slow", "balanced", "wide"]
    assert pareto_front({"a": (0.5, 0.1), "b": (0.5, 0.1)}) == ["a", "b"]  # equal points do not beat each other


def test_the_trade_off_reads_every_cell_at_one_compute(target):
    scores = {"t1": score_target("t1", target, 1.0, ST), "t2": score_target("t2", {k: target[k] for k in ("a", "b", "c")}, 1.0, ST)}
    at = trade_off(scores, ["a", "b", "shifted"], 150.0)
    assert {m: len(p) for m, p in at.points.items()} == {"a": 2, "b": 2, "shifted": 1}
    assert at.medians["a"][0] == pytest.approx(np.median(at.points["a"][:, 0]))
    assert at.lower["a"][1] <= at.medians["a"][1] <= at.upper["a"][1]
    assert set(at.front) <= {"a", "b", "shifted"} and "shifted" not in at.front
    assert trade_off(scores, ["b"], 300.0).points == {}  # b has run for 200 equivalent rounds only
    logged = trade_off(scores, ["a"], 150.0, log_error=True)
    assert logged.points["a"][:, 1] == pytest.approx(np.log10(at.points["a"][:, 1]))


def test_chances_of_basins_converge_to_the_populations_they_are_drawn_from():
    rng = np.random.default_rng(5)
    walkers, rounds = 50, 200
    p = np.array([0.6, 0.3, 0.1])
    labels = np.array([[1, 1], [2, 3]])  # a 2 x 2 map: the left column is basin 1
    basin = rng.choice(3, size=walkers * rounds, p=p)
    x = np.where(basin == 0, 0.25, 0.75)
    y = np.where(basin == 0, rng.uniform(0, 1, basin.size), np.where(basin == 1, 0.25, 0.75))
    xy = np.column_stack([x, y])
    edges = np.array([0.0, 0.5, 1.0])
    step = np.repeat(np.arange(1, rounds + 1), walkers)
    lab = labels_of_samples(xy, labels, edges, edges, outside="none")
    flat = map_bins(xy, edges, edges)
    assert set(flat.tolist()) == {0, 1, 2, 3} and np.array_equal(lab == 1, flat < 2)
    res = basin_convergence(lab, flat, step, np.zeros(len(step), dtype=int), np.ones(len(step), dtype=bool),
                            lambda mask: np.zeros(int(mask.sum())), 0.4, labels.reshape(-1), 3,
                            ConvergenceSettings(n_points=20))
    assert res.rounds[-1] == rounds and res.coverage[-1] == 1.0 and res.basins_found[-1] == 3
    assert res.first_basin_round == [1, 1, 1] and res.n_samples == 6000
    assert res.chance == pytest.approx(p, abs=0.02)
    for k, expected in ((2, -math.log(0.3 / 0.6)), (3, -math.log(0.1 / 0.6))):
        assert res.difference[k][-1] == pytest.approx(expected, abs=0.1)
        assert res.lower[k][-1] < res.difference[k][-1] < res.upper[k][-1]
    # independent draws are worth about one sample each
    assert all(0.3 * 6000 < n < 3 * 6000 for n in res.n_effective)
    assert res.ess_fraction == pytest.approx(1.0)
    assert res.as_dict()["dF"]["2"] == res.difference[2]


def test_convergence_time_is_the_start_of_the_last_stretch_within_tolerance():
    hours = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert convergence_time(hours, [3.0, 1.2, 2.0, 1.4, 1.1], 1.0, 0.5) == 4.0
    assert convergence_time(hours, [1.0, 1.0, None, 1.0, 1.9], 1.0, 0.5) is None
    assert convergence_time(hours, [1.0] * 5, 1.0, 0.5) == 1.0
