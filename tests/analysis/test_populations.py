"""Chances of basins and of regions against analytic masses.

Tolerances. A chance counted over ``n`` independent draws must agree with the analytic mass within four of its
own binomial errors ``sqrt(p (1 - p) / n)``; a chance summed over a surface within ``0.01`` (the kernel moves
mass across the basin boundary); formulas are exact.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from tps_cofolding.analysis import (
    INDEPENDENT,
    LandscapeSettings,
    basin_chances,
    basin_mass,
    block_bootstrap_chances,
    count_chance,
    full_extent,
    interval,
    labels_of_samples,
    plane_cell,
    read_landscape,
    weighted_chance,
    weighted_populations,
)

WEIGHTS, CENTRES, WIDTHS = (0.7, 0.3), ((0.0, 0.0), (4.0, 1.0)), (0.5, 0.6)


def two_wells(n: int, seed: int) -> np.ndarray:
    """Independent draws from a mixture of two well-separated Gaussians."""
    rng = np.random.default_rng(seed)
    k = (rng.random(n) >= WEIGHTS[0]).astype(int)
    return np.array(CENTRES)[k] + np.array(WIDTHS)[k, None] * rng.normal(size=(n, 2))


@pytest.fixture(scope="module")
def reading():
    xy = two_wells(40000, 3)
    cell = plane_cell(INDEPENDENT, xy, np.zeros(len(xy)), np.arange(len(xy)) // 100)
    settings = LandscapeSettings().with_overrides(min_ess=0.3, min_state_ess=3.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return cell, read_landscape([cell], full_extent([cell]), settings=settings)


def test_count_chance_and_its_error():
    c = count_chance(37, 1_480_000)
    assert c.p == 37 / 1_480_000 and c.sigma == math.sqrt(c.p * (1 - c.p) / c.n) and c.upper_95 is None
    assert c.minus_ln_p == pytest.approx(10.6, abs=0.05) and c.minus_ln_odds == pytest.approx(-math.log(c.p / (1 - c.p)))
    half = count_chance(50, 100)
    assert half.sigma == 1 / (2 * math.sqrt(100))  # the bound 1 / (2 sqrt n) is reached at p = 1 / 2
    assert count_chance(7, 100).sigma < half.sigma
    none = count_chance(0, 300)
    assert none.p == 0.0 and none.upper_95 == 0.01 and none.minus_ln_p == math.inf and none.minus_ln_odds is None
    assert count_chance(300, 300).minus_ln_odds is None


def test_labels_of_samples_and_cuts():
    labels = np.array([[1, 1, 2], [3, 0, 2]])
    xe, ye = np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 2.0, 3.0])
    xy = np.array([[0.5, 0.5], [1.5, 2.5], [1.5, 1.5], [1.0, 2.0], [-4.0, 0.5], [9.0, 9.0], [np.nan, 0.5]])
    # a sample on an edge belongs to the bin below it; outside the grid, to the nearest edge bin
    assert labels_of_samples(xy, labels, xe, ye).tolist() == [1, 2, 0, 1, 1, 2, 3]
    assert labels_of_samples(xy, labels, xe, ye, outside="none").tolist() == [1, 2, 0, 1, 0, 0, 0]
    with pytest.raises(ValueError):
        labels_of_samples(xy, labels, xe, ye, outside="wrap")
    assert interval(np.array([1.0, 2.0, 3.0, np.nan]), 2.0, 3.0).tolist() == [False, True, False, False]
    assert interval(np.array([1.0, 2.0]), high=2.0).tolist() == [True, False]


def test_states_of_two_wells_and_their_heights(reading):
    _cell, r = reading
    states = r.document.states
    assert len(states) == 2
    S = r.surface
    for s, centre in zip(states, CENTRES):
        # the bottom of a well seven bins wide is flat within the error over a few bins
        assert np.hypot(*(S.bin_coordinates(s.xy) - S.bin_coordinates(centre))) < 3.0
    # heights: -ln of the peak densities, each Gaussian widened by the kernel (sigma bins on either axis)
    kx, ky = (2.0 * (S.xe[1] - S.xe[0])) ** 2, (2.0 * (S.ye[1] - S.ye[0])) ** 2
    peak = [w / math.sqrt((s * s + kx) * (s * s + ky)) for w, s in zip(WEIGHTS, WIDTHS)]
    expected = math.log(peak[0] / peak[1])
    error = math.hypot(states[0].err, states[1].err)
    assert states[1].F - states[0].F == pytest.approx(expected, abs=4 * error + 0.03)


def test_chances_of_basins_equal_the_masses_of_the_wells(reading):
    cell, r = reading
    states, S = r.document.states, r.surface
    chances = basin_chances(cell.xy, S.labels, S.xe, S.ye, [s.id for s in states])
    for s, mass in zip(states, WEIGHTS):
        c = chances[s.id]
        assert c.n == cell.n and c.n_in == s.iid_count  # the count the reading stores
        assert abs(c.p - mass) < 4 * c.sigma  # counting error, sqrt(0.21 / 40000) = 0.0023
        assert s.population_pooled == pytest.approx(mass, abs=0.01)  # the sum over the surface
    # a draw in a bin outside the support is in no basin, so the chances of the states need not add up to one
    assert 0.9995 * cell.n < sum(c.n_in for c in chances.values()) <= cell.n


def test_basin_mass_forms_agree(reading):
    _cell, r = reading
    S = r.surface
    ids = [s.id for s in r.document.states]
    plain_form = basin_mass(S.F, S.sup, S.labels, ids)
    shifted = basin_mass(S.F + 7.0, S.sup, S.labels, ids, from_minimum=True)
    assert [plain_form[k] for k in ids] == pytest.approx([shifted[k] for k in ids], rel=1e-12)
    assert sum(plain_form.values()) == pytest.approx(1.0, abs=1e-12)
    w = np.where(S.sup, np.exp(-np.where(S.sup, S.F, 0.0)), 0.0)
    assert plain_form[ids[0]] == pytest.approx(w[S.labels == ids[0]].sum() / w.sum(), rel=1e-12)


def test_weighted_chance_is_the_share_of_the_weight():
    w = np.array([1.0, 3.0, 2.0, 4.0])
    c = weighted_chance(np.array([True, True, False, False]), w)
    assert c.p == 0.4 and c.n_in == 2 and c.ess == pytest.approx(16.0 / 10.0)
    assert weighted_chance(np.zeros(4, dtype=bool), w) == type(c)(p=0.0, n_in=0, ess=0.0)
    assert weighted_populations(w, np.array([1, 2, 2, 0]), 2).tolist() == [1.0, 5.0]


def test_block_bootstrap_of_reweighted_chances():
    """Samples drawn from a proposal and reweighted exactly: the chances come out, and their bootstrap spread is
    the error of a share of weights."""
    rng = np.random.default_rng(5)
    n = 40000
    x = rng.normal(0.0, 1.5, n)  # proposal N(0, 1.5^2), target N(0, 1)
    w = np.exp(-x * x / 2 + x * x / (2 * 1.5 ** 2))
    labels = np.where(x < 0.5, 1, 2)
    p_true = 0.5 * (1 + math.erf(0.5 / math.sqrt(2)))  # mass of the target below 0.5
    round_ = np.arange(n) // 100
    boot = block_bootstrap_chances(w, labels, round_, 2, seed=7)
    assert boot.shape == (300, 2) and np.allclose(boot.sum(1), 1.0)
    assert np.array_equal(boot, block_bootstrap_chances(w, labels, round_, 2, seed=7))
    p = weighted_populations(w, labels, 2) / w.sum()
    # delta-method error of a ratio of weighted sums from independent samples
    sigma = math.sqrt(np.sum((w * ((labels == 1) - p[0])) ** 2)) / w.sum()
    assert abs(p[0] - p_true) < 4 * sigma
    assert boot[:, 0].mean() == pytest.approx(p[0], abs=4 * sigma / math.sqrt(300) + sigma / 20 ** 0.5)
    assert 0.6 * sigma < boot[:, 0].std() < 1.6 * sigma  # 20 blocks give the error to about 16 %
