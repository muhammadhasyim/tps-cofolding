"""Exploration on cases with known answers: the scoring grid, first visits, coverage, the pooled landscape and its
support, the history of a cell. Counts and masks must be exact; simulated averages are compared with their
expectation within a few standard errors."""
from __future__ import annotations

import numpy as np
import pytest

from tps_cofolding.analysis.coverage import (
    NEVER,
    CellHistory,
    bin_statistics,
    cell_history,
    cloud_radius,
    coverage_curve,
    distinct_cells,
    filled_height,
    first_visits,
    grid_index,
    pool_by_bin,
    pooled_landscape,
    scoring_rounds,
    smooth_density,
    support,
)
from tps_cofolding.analysis.scaling import coverage_law
from tps_cofolding.analysis.settings import ComparisonSettings


def test_grid_index_puts_a_lower_edge_in_its_cell_and_the_upper_end_off_the_grid():
    x = np.array([0.0, 0.999, 1.0, 3.999, 4.0, -0.001, np.nan, 2.5])
    y = np.array([0.0, 0.0, 1.5, 1.999, 1.0, 1.0, 1.0, np.inf])
    flat = grid_index(x, y, (0.0, 4.0), (0.0, 2.0), 4)
    #                 cell (0,0) (0,0) (1,3) (3,3)  off  off  off  off
    assert flat.tolist() == [0, 0, 1 * 4 + 3, 3 * 4 + 3, -1, -1, -1, -1]


def test_first_visits_and_coverage_count_every_sample_once():
    flat = np.array([2, 2, 0, -1, 3, 0, 1])
    rounds = np.array([5, 3, 4, 1, 9, 2, 9])
    first = first_visits(flat, rounds, 5)
    assert first.tolist() == [2, 9, 3, 9, NEVER]
    assert first_visits(flat, rounds, 5, last_round=4).tolist() == [2, NEVER, 3, NEVER, NEVER]
    in_support = np.array([True, True, True, False, True])
    assert coverage_curve(first, in_support, [1, 2, 3, 9]) == [0.0, 0.25, 0.5, 0.75]


def test_scoring_rounds_are_geometric_whole_and_unique():
    r = scoring_rounds(10000)
    assert r[0] == 3 and r[-1] == 10000 and len(r) == 14 and np.all(np.diff(r) > 0)
    assert scoring_rounds(5).tolist() == [3, 4, 5]  # 14 points between 3 and 5 collapse onto three rounds


def test_coverage_of_a_uniform_sampler_matches_its_expectation_and_the_coverage_law():
    rng = np.random.default_rng(3)
    k, walkers, rounds, repeats = 400, 20, 60, 200
    marks = [1, 5, 20, 60]
    got = np.zeros((repeats, len(marks)))
    for i in range(repeats):
        flat = rng.integers(0, k, size=walkers * rounds)
        first = first_visits(flat, np.repeat(np.arange(1, rounds + 1), walkers), k)
        got[i] = coverage_curve(first, np.ones(k, dtype=bool), marks)
    n = walkers * np.array(marks)
    exact = 1 - (1 - 1 / k) ** n
    standard_error = got.std(0, ddof=1) / np.sqrt(repeats)
    assert np.all(np.abs(got.mean(0) - exact) < 4 * standard_error + 1e-12)
    # the law replaces ln(1 - p) by -p: a relative change of the exponent of order p
    assert np.allclose(coverage_law(n, np.full(k, 1 / k)), exact, rtol=2e-3)


def test_bin_statistics_count_effective_samples_in_each_bin():
    flat = np.array([0, 0, 0, 5, 5, -1])
    log_w = np.log(np.array([1.0, 1.0, 1.0, 3.0, 1.0, 100.0]))
    density, bin_ess, ess = bin_statistics(flat, log_w, n_bins=3, sigma=0.5)
    assert bin_ess[0] == pytest.approx(3.0) and bin_ess[5] == pytest.approx(16 / 10) and bin_ess[[1, 2, 3, 4, 6, 7, 8]].sum() == 0
    assert density.sum() == pytest.approx(1.0) and np.all(density >= 0)
    w = np.exp(log_w - log_w.max())
    assert ess == pytest.approx(w.sum() ** 2 / (w ** 2).sum())
    # without smoothing the density is the weighted histogram of the samples on the grid
    plain, _, _ = bin_statistics(flat, log_w, n_bins=3, sigma=1e-6)
    assert plain[0] == pytest.approx(3 / 7) and plain[5] == pytest.approx(4 / 7)


def test_smoothing_keeps_the_mass_that_stays_on_the_grid_and_can_skip_the_normalisation():
    h = np.zeros((9, 9))
    h[4, 4] = 2.0
    assert smooth_density(h, 1.0).sum() == pytest.approx(1.0)
    assert smooth_density(h, 1.0, normalise=False).sum() == pytest.approx(2.0, rel=1e-3)
    assert smooth_density(np.zeros((3, 3)), 1.0).sum() == 0.0


def test_pooling_weights_every_cell_by_its_effective_samples_in_the_bin():
    a, b = np.array([0.5, 0.5, 0.0, 0.0]), np.array([0.1, 0.1, 0.8, 0.0])
    wa, wb = np.array([10.0, 0.0, 0.0, 0.0]), np.array([30.0, 5.0, 2.0, 0.0])
    pooled = pool_by_bin({"a": a, "b": b}, {"a": wa, "b": wb})
    assert pooled.tolist() == pytest.approx([(10 * 0.5 + 30 * 0.1) / 40, 0.1, 0.8, 0.0])


def _history(histogram: np.ndarray, bin_ess: np.ndarray, first: np.ndarray | None = None) -> CellHistory:
    n = histogram.size
    return CellHistory(density=histogram, bin_ess=bin_ess, histogram=histogram, rounds=np.array([1]),
                       first=np.full(n, NEVER) if first is None else first, densities=histogram[None],
                       bin_ess_rounds=bin_ess[None], last_round=1, estimator="uniform")


def test_the_support_holds_the_visited_bins_within_the_threshold_of_the_pooled_minimum():
    h = np.array([1.0, np.exp(-3.0), np.exp(-30.0), 0.0])
    cells = {"a": _history(h / h.sum(), np.array([50.0, 5.0, 1.0, 0.0]))}
    pooled, landscape = pooled_landscape(cells)
    assert landscape[:3].tolist() == pytest.approx([0.0, 3.0, 30.0]) and np.isinf(landscape[3])
    assert support(pooled, landscape, 25.0).tolist() == [True, True, False, False]
    assert support(pooled, landscape, 40.0).tolist() == [True, True, True, False]


def test_filled_height_is_the_level_up_to_which_the_visited_bins_would_fill_the_support():
    landscape = np.array([4.0, 0.0, 2.0, 1.0, 3.0])
    first = np.array([NEVER, 1, 7, 2, 7])  # the two lowest bins by round 2, two more by round 7
    assert filled_height(landscape, first, [1, 2, 6, 7]) == [0.0, 1.0, 1.0, 3.0]


def test_cloud_radius_measures_from_the_pooled_minimum():
    landscape = np.full((5, 5), 9.0)
    landscape[1, 1] = 0.0
    in_support = np.ones((5, 5), dtype=bool)
    occupied = np.zeros((5, 5), dtype=bool)
    assert np.isnan(cloud_radius(landscape, in_support, occupied))
    occupied[1, 1] = occupied[4, 5 - 1] = True
    assert cloud_radius(landscape, in_support, occupied) == pytest.approx(np.hypot(3, 3))


def test_distinct_cells_counts_in_any_number_of_dimensions():
    rounds = np.array([1, 1, 2, 2, 3, 3])
    a = np.array([0, 0, 1, 1, 0, 2])
    b = np.array([5, 5, 5, 6, 6, 5])
    marks = np.array([1, 2, 3])
    assert distinct_cells(rounds, [a], marks).tolist() == [1, 2, 3]
    assert distinct_cells(rounds, [b], marks).tolist() == [1, 2, 2]
    assert distinct_cells(rounds, [a, b], marks).tolist() == [1, 3, 5]


def test_the_history_of_a_cell_keeps_what_was_kept_at_every_round():
    rng = np.random.default_rng(0)
    walkers, rounds = 10, 60
    st = ComparisonSettings(n_bins=6, n_points=5, min_samples=30)
    step = np.repeat(np.arange(1, rounds + 1), walkers)
    xy = rng.uniform(0, 1, size=(walkers * rounds, 2))
    flat = grid_index(xy[:, 0], xy[:, 1], (0, 1), (0, 1), st.n_bins)
    asked: list[int] = []

    def log_weights_of(mask: np.ndarray) -> np.ndarray:
        asked.append(int(mask.sum()))
        return np.zeros(int(mask.sum()))

    h = cell_history(flat, step, np.zeros(len(step), dtype=int), np.ones(len(step), dtype=bool), log_weights_of, 0.4,
                     last_round=50, compute_of=lambda r: 2.0 * r, settings=st)
    assert h.last_round == 50 and h.rounds.tolist() == scoring_rounds(50, 5).tolist() == [3, 6, 12, 24, 50]
    assert h.compute.tolist() == [6.0, 12.0, 24.0, 48.0, 100.0]
    # at round r the first 40 % of the samples up to r are dropped: 0.6 r walkers remain
    assert asked == [300, 36, 72, 144, 300]
    assert np.isnan(h.densities[0]).all() and h.bin_ess_rounds[0].sum() == 0  # round 3: 18 kept, too few
    assert h.bin_ess_rounds[-1].sum() == pytest.approx(300) and h.bin_ess.tolist() == h.bin_ess_rounds[-1].tolist()
    assert h.histogram.sum() == pytest.approx(1.0) and h.densities[-1].tolist() == h.density.tolist()
    assert h.first.min() == 1 and (h.first <= 50).all()  # 500 samples on 36 bins: every bin is visited
    # a cell with too few kept samples has no history
    assert cell_history(flat[:40], step[:40], np.zeros(40, dtype=int), np.ones(40, dtype=bool), log_weights_of, 0.4,
                        settings=st) is None
    # arrays and back
    again = CellHistory.from_arrays(h.to_arrays())
    assert again.estimator == h.estimator and again.last_round == 50
    assert np.array_equal(again.densities, h.densities, equal_nan=True) and np.array_equal(again.compute, h.compute)
