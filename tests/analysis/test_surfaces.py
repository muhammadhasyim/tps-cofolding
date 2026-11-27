"""Landscapes, axis ranges and bootstrap errors (``tps_cofolding.analysis.surfaces``) on inputs small enough to
check by hand."""
from __future__ import annotations

import numpy as np
import pytest

from tps_cofolding.analysis import (
    bin_edges,
    bootstrap_error,
    extent_range,
    mass_range,
    round_blocks,
    surface,
    weighted_quantile,
)

EDGES = np.array([0.0, 1.0, 2.0])  # two bins per axis


def test_surface_of_a_known_weighted_histogram() -> None:
    #             bin (0,0)   bin (0,0)   bin (0,1)   bin (1,1)   outside
    cv = np.array([[0.2, 0.3], [0.8, 0.9], [0.5, 1.5], [1.5, 1.5], [5.0, 5.0]])
    w = np.array([1.0, 3.0, 2.0, 1.0, 1.0])
    s = surface(cv, w, EDGES, EDGES)
    # weights per bin: [[4, 2], [0, 1]]; p_max is the 4
    np.testing.assert_allclose(s.landscape, [[0.0, np.log(2.0)], [np.nan, np.log(4.0)]], rtol=1e-15)
    np.testing.assert_allclose(s.marginal_x, [0.0, np.log(6.0)], rtol=1e-15)  # x marginal: 6 and 1
    assert s.inside == pytest.approx(7.0 / 8.0)
    capped = surface(cv, w, EDGES, EDGES, cap=1.0)
    assert np.isnan(capped.landscape[1, 1]) and capped.landscape[0, 1] == pytest.approx(np.log(2.0))
    np.testing.assert_array_equal(capped.marginal_x, s.marginal_x)  # the marginal is not capped
    np.testing.assert_array_equal(surface(cv, 10.0 * w, EDGES, EDGES).landscape, s.landscape)  # scale-free


def test_weighted_quantile() -> None:
    x = np.array([3.0, 1.0, 2.0, 4.0])
    w = np.array([1.0, 1.0, 1.0, 1.0])
    assert weighted_quantile(x, w, 0.5) == 2.0  # the first sample at which half of the weight is reached
    assert weighted_quantile(x, w, 0.51) == 3.0
    assert weighted_quantile(x, np.array([1.0, 1.0, 1.0, 97.0]), 0.5) == 4.0  # the heavy sample holds the median
    assert weighted_quantile(x, w, 0.0) == 1.0 and weighted_quantile(x, w, 1.0) == 4.0


def test_axis_ranges() -> None:
    a = np.column_stack([np.linspace(0.0, 1.0, 101), np.linspace(10.0, 20.0, 101)])
    b = a + [1.0, 0.0]
    low, high = mass_range([a, b], [np.ones(101), np.ones(101)], q=0.0, pad=0.1)
    np.testing.assert_allclose(low, [0.0 - 0.2, 10.0 - 1.0])  # x spans 0..2 over the two runs, widened by 10%
    np.testing.assert_allclose(high, [2.0 + 0.2, 20.0 + 1.0])
    heavy = np.zeros(101)
    heavy[50] = 1.0  # all the weight on one sample: the mass range collapses onto it
    low, high = mass_range([a], [heavy])
    np.testing.assert_allclose([low[0], high[0]], [0.5, 0.5])
    low, high = extent_range([a, b], q=0.0, pad=0.0)  # where the samplers went, whatever the weights
    np.testing.assert_allclose([low, high], [[0.0, 10.0], [2.0, 20.0]])
    np.testing.assert_allclose(bin_edges(0.0, 1.0, 4), [0.0, 0.25, 0.5, 0.75, 1.0])
    assert bin_edges(0.0, 1.0).shape == (89,)


def test_round_blocks() -> None:
    rounds = np.repeat(np.arange(1, 21), 3)  # 20 rounds, three walkers each
    blocks = round_blocks(rounds, 10)
    assert blocks.min() == 0 and blocks.max() == 9
    assert np.all(np.diff(blocks) >= 0)  # consecutive stretches of rounds
    for r in range(1, 21):
        assert np.unique(blocks[rounds == r]).size == 1  # a round is never split
    assert np.bincount(blocks).tolist() == [6] * 10


def test_bootstrap_error_is_zero_for_identical_blocks() -> None:
    """Ten blocks with the same weighted samples: every resample gives the same landscape."""
    one = np.array([[0.5, 0.5], [0.5, 0.5], [0.5, 1.5], [1.5, 1.5]])
    cv = np.tile(one, (10, 1))
    w = np.tile([1.0, 2.0, 1.5, 0.5], 10)
    blocks = np.repeat(np.arange(10), 4)
    err = bootstrap_error(cv, w, blocks, EDGES, EDGES, rng=np.random.default_rng(1), n_boot=50)
    np.testing.assert_allclose(err.sigma, [[0.0, 0.0], [np.nan, 0.0]], atol=1e-12)
    np.testing.assert_allclose(err.sigma_x, [0.0, 0.0], atol=1e-12)
    # effective samples per bin, (sum w)^2 / sum w^2: bin (0,0) holds ten times the weights 1 and 2
    np.testing.assert_allclose(err.n_eff, [[10 * 9.0 / 5.0, 10.0], [0.0, 10.0]], rtol=1e-12)


def test_bootstrap_error_of_blocks_that_differ() -> None:
    """Two bins, the second filled by one block only: its F is missing from the resamples that leave the block
    out, (9/10)^10 = 35% of them, and where present its spread is that of ln(multiplicity)."""
    cv = np.array([[0.5, 0.5]] * 10 + [[1.5, 0.5]])
    w = np.ones(11)
    blocks = np.array(list(range(10)) + [0])
    err = bootstrap_error(cv, w, blocks, EDGES, EDGES, rng=np.random.default_rng(3), n_boot=4000)
    assert err.sigma[0, 0] == 0.0 and np.isnan(err.sigma[0, 1])
    k = np.arange(1, 11)  # multiplicity of block 0, binomial(10, 1/10) given that it is drawn at all
    from math import comb
    p = np.array([comb(10, int(i)) * 0.1 ** i * 0.9 ** (10 - i) for i in k])
    p /= p.sum()
    mean = (p * np.log(k)).sum()
    expected = np.sqrt((p * (np.log(k) - mean) ** 2).sum())
    assert err.sigma[1, 0] == pytest.approx(expected, rel=0.1)
    rare = bootstrap_error(cv, w, np.array(list(range(10)) + [0]), EDGES, EDGES, rng=np.random.default_rng(3),
                           n_boot=50)
    assert rare.sigma.shape == (2, 2) and rare.sigma_x.shape == (2,)


def test_bootstrap_error_of_independent_draws() -> None:
    """Independent draws resampled one by one: for counts n_1 and n_2 in two bins the error of
    F_2 - F_1 = -ln(n_2 / n_1) is sqrt(1/n_1 + 1/n_2) to leading order."""
    n1, n2 = 600, 200
    cv = np.array([[0.5, 0.5]] * n1 + [[1.5, 1.5]] * n2)
    err = bootstrap_error(cv, np.ones(n1 + n2), None, EDGES, EDGES, rng=np.random.default_rng(5), n_boot=400)
    assert err.sigma[0, 0] == 0.0  # the reference bin
    assert err.sigma[1, 1] == pytest.approx(np.sqrt(1.0 / n1 + 1.0 / n2), rel=0.15)
    assert np.isnan(err.sigma[0, 1]) and np.isnan(err.sigma[1, 0])
    np.testing.assert_allclose(err.n_eff, [[n1, 0.0], [0.0, n2]])
    same = bootstrap_error(np.array([[0.5, 0.5]] * 20), np.ones(20), None, EDGES, EDGES,
                           rng=np.random.default_rng(5), n_boot=20)
    assert same.sigma[0, 0] == 0.0  # every draw in one bin: nothing to vary
