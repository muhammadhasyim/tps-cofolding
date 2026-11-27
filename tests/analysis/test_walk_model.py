"""The Gaussian model of the shooting move: its ladder, its stationary distribution, its random stream and the
cells it scores."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from tps_cofolding.analysis import walk_model as wm
from tps_cofolding.analysis.settings import WalkModelSettings

SMALL = WalkModelSettings(walkers=40, rounds=1500, burn=500, n_levels=40, n_cells=200)


def test_the_ladder_and_the_amplitudes_of_its_components():
    levels = wm.noise_levels()
    assert len(levels) == 200 and levels[0] == pytest.approx(160.0) and levels[-1] == pytest.approx(0.0064)
    assert np.all(np.diff(levels) < 0)
    a = wm.component_amplitudes(levels, 4.0)
    assert (a ** 2).sum() == pytest.approx(1.0) and np.all(a >= 0)
    # the part undecided at noise level sigma is sigma^2 / (v + sigma^2): the components below level k hold it
    k = 120
    assert (a[k:] ** 2).sum() == pytest.approx(levels[k] ** 2 / (4.0 + levels[k] ** 2) / (levels[0] ** 2 / (4.0 + levels[0] ** 2)))


def test_the_flattened_height():
    u = np.array([0.0, 5.0, 10.0, 12.0])
    assert wm.flattened_height(u, 10.0, 9.0).tolist() == pytest.approx([0.0, 0.5, 1.0, 3.0])  # saturates at 10
    assert wm.flattened_height(u, 1.0 + 1e-12, 1e9) == pytest.approx(u)


@pytest.mark.parametrize("biasfactor,expected", [(1.0 + 1e-9, 1.0), (3.0, 3.0)])
def test_the_stationary_walk_samples_the_flattened_distribution(biasfactor, expected):
    # exp(-u / gamma) in two dimensions: the height is exponential with mean gamma
    s = replace(SMALL, biasfactor=biasfactor, barrier=1e6)
    positions, heights, diffusion = wm.simulate_stationary(s)
    assert positions.shape == (1000, 40, 2) and heights == pytest.approx((positions ** 2).sum(-1) / 2)
    assert heights.mean() == pytest.approx(expected, rel=0.2) and diffusion > 0
    assert np.median(heights) == pytest.approx(expected * np.log(2), rel=0.25)


def test_one_seed_one_walk():
    a = wm.simulate_coverage(replace(SMALL, rounds=60))
    b = wm.simulate_coverage(replace(SMALL, rounds=60))
    c = wm.simulate_coverage(replace(SMALL, rounds=60, seed=1))
    assert a == b and a["coverage"] != c["coverage"]
    assert a["rounds"][0] == 1 and a["rounds"][-1] == 60 and np.all(np.diff(a["coverage"]) >= 0)
    assert 0 < a["coverage"][-1] <= 1 and np.all(np.diff(a["u_max"]) >= 0) and all(0 <= v <= 1 for v in a["acc"])
    # refreshing everything every move is independent generation: every move of the unbiased model is accepted
    free = wm.simulate_coverage(replace(SMALL, rounds=30, mode="single", biasfactor=1.0 + 1e-9, barrier=1e6))
    assert free["acc"] == pytest.approx([1.0] * len(free["acc"]))


def test_the_bias_makes_the_walk_cover_more():
    biased = wm.simulate_coverage(replace(SMALL, rounds=300))
    unbiased = wm.simulate_coverage(replace(SMALL, rounds=300, biasfactor=1.0 + 1e-9, barrier=1e6))
    assert biased["coverage"][-1] > 1.5 * unbiased["coverage"][-1] and biased["u_mean"][-1] > unbiased["u_mean"][-1]
    assert biased["n_support"] == unbiased["n_support"]


def test_scored_cells_and_the_half_plane():
    cells = np.array([[[0, 0]], [[-1, -1]], [[1, -2]], [[-3, 2]], [[9, 9]]])
    keys = wm.cell_keys(cells)
    assert keys.ravel().tolist() == [0, -1001, 998, -2998, 9009]
    scored = wm.scored_cells(keys, 0.5, 3.0)
    centres = {k: h for k, h in scored}
    assert set(centres) == {0, -1001, 998, -2998}  # the far cell is beyond the domain
    assert centres[0] == pytest.approx(0.0625) and centres[-2998] == pytest.approx((1.25 ** 2 + 1.25 ** 2) / 2)
    # taken apart by floor division, a cell with a negative second index lands far away and is not scored
    assert [k for k, _ in wm.scored_cells(keys, 0.5, 3.0, half_plane=True)] == [-2998, 0]
    assert wm.cell_keys(np.array([[[4]], [[-2]]])).ravel().tolist() == [4, -2]
    assert wm.scored_cells(np.array([4, -2]), 0.5, 3.0, dimensions=1) == [(-2, pytest.approx(0.28125)), (4, pytest.approx(2.53125))]


def test_the_checks_on_the_model_agree_with_one_another():
    s = replace(SMALL, rounds=4000, burn=1000, walkers=30)
    whole = wm.model_first_passage(s)
    half = wm.model_first_passage(s, half_plane=True)
    assert 0 < half["n_bins"] < whole["n_bins"] and whole["D_u"] == half["D_u"]
    # the identity: first-passage side against the variance across walkers
    assert whole["A2_fp"] == pytest.approx(whole["A2_walkers"], rel=0.35)
    assert whole["A2_fp"] > 2 * (whole["mean_inv_pi"] - 1)  # memory: more than draws without memory would give
    levels = wm.model_levels(replace(s, barrier=100.0), levels=(1.0, 3.0))
    assert set(levels["levels"]) == {1.0, 3.0} and levels["D_u_accepted_steps"] > 0
    for row in levels["levels"].values():
        assert row["measured"] == pytest.approx(row["quadrature"], rel=0.6)
    with pytest.raises(ValueError, match="two collective variables"):
        wm.model_memory_time(replace(s, dimensions=3))
