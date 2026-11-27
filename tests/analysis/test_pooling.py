"""The pooled surface of several cells: kernel, effective sample numbers, weighted mean, precedence of independent
draws, support and bootstrap, on made-up cells with known weights.

Tolerances. What the module defines by a formula is recomputed here from the formula and must agree to ``1e-12``
relative; masks must be equal; statements about sampled data hold with margins stated at each assertion.
"""
from __future__ import annotations

import numpy as np
import pytest

from tps_cofolding.analysis import (
    INDEPENDENT,
    PoolingSettings,
    bootstrap_surfaces,
    core_extent,
    full_extent,
    plane_cell,
    pooled_surface,
    raw_pooled,
    resample_cell,
)

S = PoolingSettings()
EXTENT = (np.array([-6.0, -6.0]), np.array([6.0, 6.0]))


def normal_cell(method: str, n: int, seed: int, *, width: float = 1.0, target_width: float = 1.0, walkers: int = 50,
                shift_right: float = 0.0):
    """Draws from a Gaussian of ``width`` reweighted to one of ``target_width`` (exact weights), with rounds.

    ``shift_right`` adds a constant to the log-weights of the samples with ``x > 0.5``: a wrong bias there.
    """
    rng = np.random.default_rng(seed)
    xy = rng.normal(0.0, width, size=(n, 2))
    r2 = (xy ** 2).sum(1)
    lw = -r2 / (2 * target_width ** 2) + r2 / (2 * width ** 2) + shift_right * (xy[:, 0] > 0.5)
    return plane_cell(method, xy, lw, np.arange(n) // walkers)


def kernel_sum(cell, xe, ye, bins, sigma: float, power: int = 1) -> np.ndarray:
    """``sum_i w_i^power k(b - b_i)`` at the given bins, with the discrete Gaussian of the smoothing filter:
    ``exp(-d^2 / 2 sigma^2)`` out to ``int(4 sigma + 0.5)`` bins, normalised to sum one on each axis."""
    radius = int(4.0 * sigma + 0.5)
    k1 = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    k1 /= k1.sum()
    i = np.searchsorted(xe, cell.xy[:, 0], side="right") - 1
    j = np.searchsorted(ye, cell.xy[:, 1], side="right") - 1
    w = cell.w ** power
    out = []
    for bi, bj in bins:
        di, dj = bi - i, bj - j
        ok = (np.abs(di) <= radius) & (np.abs(dj) <= radius) & (i >= 0) & (i < len(xe) - 1) & (j >= 0) & (j < len(ye) - 1)
        out.append(np.sum(w[ok] * k1[di[ok] + radius] * k1[dj[ok] + radius]))
    return np.array(out)


def test_plane_cell_drops_what_has_no_weight_and_normalises():
    c = plane_cell("a", np.arange(8.0).reshape(4, 2), np.array([0.0, -np.inf, np.log(3.0), np.nan]), np.arange(4))
    assert c.n == 2 and c.xy.tolist() == [[0.0, 1.0], [4.0, 5.0]] and c.round.tolist() == [0, 2]
    assert c.w == pytest.approx([0.25, 0.75]) and c.ess == pytest.approx(1.0 / (0.25 ** 2 + 0.75 ** 2))
    assert not c.independent and plane_cell(INDEPENDENT, c.xy, np.zeros(2), np.arange(2)).independent


def test_density_and_effective_samples_follow_the_kernel_formulas():
    rng = np.random.default_rng(1)
    xy = rng.normal(0.0, 1.6, size=(4000, 2))
    cell = plane_cell("a", xy, 2.0 * rng.normal(size=4000), np.arange(4000) // 50)  # weights over many decades
    raw = raw_pooled([cell], EXTENT, S)
    bins = [(60, 60), (63, 58), (70, 66), (75, 52), (48, 71)]
    area = (raw.xe[1] - raw.xe[0]) * (raw.ye[1] - raw.ye[0])
    p = kernel_sum(cell, raw.xe, raw.ye, bins, S.sigma) / area
    assert [raw.lnp["a"][b] for b in bins] == pytest.approx(np.log(p), rel=1e-12)
    # n_eff = (sum w k)^2 / sum w^2 k^2 with k one at its centre: the filter's kernels times 2 pi sigma^2 and
    # pi sigma^2 (the squared kernel has width sigma / sqrt 2), capped at the kernel-weighted count sum k
    rel = type(cell)(method="a", xy=cell.xy, w=cell.w / cell.w.max(), round=cell.round, ess=cell.ess)
    ones = type(cell)(method="a", xy=cell.xy, w=np.ones(cell.n), round=cell.round, ess=cell.ess)
    num = kernel_sum(rel, raw.xe, raw.ye, bins, S.sigma) * 2 * np.pi * S.sigma ** 2
    den = kernel_sum(rel, raw.xe, raw.ye, bins, S.sigma / np.sqrt(2.0), power=2) * np.pi * S.sigma ** 2
    count = kernel_sum(ones, raw.xe, raw.ye, bins, S.sigma) * 2 * np.pi * S.sigma ** 2
    assert (num ** 2 / den < count).all()  # uneven weights: far fewer effective samples than samples
    assert [raw.ess_by_method["a"][b] for b in bins] == pytest.approx(num ** 2 / den, rel=1e-12)
    assert [raw.ess[b] for b in bins] == pytest.approx(num ** 2 / den, rel=1e-12)


def test_effective_samples_of_equal_weights_are_the_kernel_weighted_count():
    """For equal weights the formula gives twice the kernel-weighted count on a smooth density, so the cap holds:
    the effective number of independent draws in a bin is ``sum_i k_i``."""
    cell = normal_cell(INDEPENDENT, 20000, 9)
    raw = raw_pooled([cell], EXTENT, S)
    bins = [(60, 60), (64, 57), (70, 66)]
    ones = type(cell)(method="a", xy=cell.xy, w=np.ones(cell.n), round=cell.round, ess=cell.ess)
    count = kernel_sum(ones, raw.xe, raw.ye, bins, S.sigma) * 2 * np.pi * S.sigma ** 2
    squares = kernel_sum(ones, raw.xe, raw.ye, bins, S.sigma / np.sqrt(2.0)) * np.pi * S.sigma ** 2
    assert count ** 2 / squares == pytest.approx(2 * count, rel=0.1)  # the uncapped formula
    assert [raw.ess[b] for b in bins] == pytest.approx(count, rel=1e-12)


def test_effective_samples_of_one_bin_are_kish_and_at_most_the_count():
    xy = np.full((50, 2), 0.05)  # every sample in one bin
    equal = raw_pooled([plane_cell("a", xy, np.zeros(50), np.arange(50))], EXTENT, S)
    b = np.unravel_index(np.argmax(equal.ess), equal.ess.shape)
    assert equal.ess[b] == pytest.approx(50.0, rel=1e-3)  # equal weights: all of them count
    lw = np.zeros(50)
    lw[0] = np.log(49.0)  # one sample as heavy as all the others together: Kish (2 * 49)^2 / (49^2 + 49) = 3.92
    assert raw_pooled([plane_cell("a", xy, lw, np.arange(50))], EXTENT, S).ess[b] == pytest.approx(3.92, rel=1e-3)


def test_pooled_surface_is_the_mean_weighted_by_effective_samples():
    a, b = normal_cell("a", 6000, 2, width=1.5), normal_cell("b", 3000, 3, width=2.0)
    raw = raw_pooled([a, b], EXTENT, S)
    la, lb, na, nb = raw.lnp["a"], raw.lnp["b"], raw.ess_by_method["a"], raw.ess_by_method["b"]
    both = np.isfinite(la) & np.isfinite(lb) & (na > 0) & (nb > 0)
    assert both.sum() > 1000
    assert raw.F[both] == pytest.approx(-(na * la + nb * lb)[both] / (na + nb)[both], rel=1e-12)
    assert raw.ess[both] == pytest.approx((na + nb)[both], rel=1e-12)
    only_a = np.isfinite(la) & (na > 0) & ~(np.isfinite(lb) & (nb > 0))
    assert raw.F[only_a] == pytest.approx(-la[only_a], rel=1e-12)  # where one cell is alone, its own value
    # method spread: half the range of the cells' own values where both hold method_ess samples
    seen = (na >= S.method_ess) & (nb >= S.method_ess)
    assert raw.spread[seen] == pytest.approx(0.5 * np.abs(la - lb)[seen], rel=1e-12) and (raw.spread[~seen] == 0).all()
    assert np.array_equal(raw.n_meth, (na >= S.method_ess).astype(int) + (nb >= S.method_ess))


def test_two_copies_of_a_cell_pool_to_the_cell_itself():
    a = normal_cell("a", 5000, 4, width=1.5)
    twin = type(a)(method="b", xy=a.xy, w=a.w, round=a.round, ess=a.ess)
    one, two = raw_pooled([a], EXTENT, S), raw_pooled([a, twin], EXTENT, S)
    ok = np.isfinite(one.F)
    assert two.F[ok] == pytest.approx(one.F[ok], rel=1e-12) and two.ess[ok] == pytest.approx(2 * one.ess[ok], rel=1e-12)
    assert (two.spread == 0).all()


def test_precedence_of_independent_draws_switches_a_wrong_biased_cell_off():
    iid = normal_cell(INDEPENDENT, 30000, 5)
    good = normal_cell("good", 20000, 6, width=1.6)
    bad = normal_cell("bad", 20000, 7, width=1.6, shift_right=3.0)  # reads -ln p three too low at x > 0.5
    raw = raw_pooled([iid, good, bad], EXTENT, S)
    alone = {c.method: raw_pooled([c], EXTENT, S) for c in (iid, good, bad)}
    ni, li = alone[INDEPENDENT].ess, alone[INDEPENDENT].lnp[INDEPENDENT]
    assert np.array_equal(raw.iid_ok, ni >= S.iid_min)
    xc = 0.5 * (raw.xe[1:] + raw.xe[:-1])
    left = np.zeros(raw.F.shape, dtype=bool)
    left[xc < 0.0] = True  # away from the step of the wrong weights (the kernel is 0.2 wide)
    right = np.zeros(raw.F.shape, dtype=bool)
    right[xc > 1.0] = True

    def tested(m, at_least=S.method_ess):
        return raw.iid_ok & (ni >= max(S.iid_verify, at_least)) & (alone[m].ess >= at_least)

    # weights e^3 too heavy on the right make the self-normalised cell read ln p 1.07 too high there and 1.93 too
    # low on the left. Where both cells hold 40 effective samples that is more than 3 standard errors
    # (sqrt(2 / 40) = 0.22) and more than 0.5: the wrong cell is switched off on either side
    for side in (left, right):
        sure = tested("bad", 40.0) & side
        assert sure.sum() > 300 and (raw.ess_by_method["bad"][sure] == 0).all()
    # where few samples make the difference insignificant, it stays in (the test is one of significance)
    assert (raw.ess_by_method["bad"][tested("bad") & right] > 0).any()
    # the correct cell passes almost everywhere it was tested (3 standard errors or 0.5)
    kept = (raw.ess_by_method["good"][tested("good")] > 0).mean()
    assert kept > 0.97
    assert (raw.ess_by_method["bad"][tested("bad")] > 0).mean() < 0.5
    # a biased cell that was not tested inside the reach of the independent draws is off too
    untested = raw.iid_ok & (ni < S.iid_verify)
    assert untested.any() and (raw.ess_by_method["good"][untested] == 0).all()
    # ... so there the pooled surface is that of the independent draws alone
    assert raw.F[untested] == pytest.approx(-li[untested], rel=1e-12)
    # outside their reach the biased cells pool among themselves, untouched
    outside = ~raw.iid_ok
    assert np.array_equal(raw.ess_by_method["good"][outside], alone["good"].ess[outside])
    assert np.array_equal(raw.ess_by_method["bad"][outside], alone["bad"].ess[outside])


def test_support_error_and_zero_of_the_analysed_surface():
    iid = normal_cell(INDEPENDENT, 30000, 5)
    a, b = normal_cell("a", 20000, 6, width=1.6), normal_cell("b", 20000, 8, width=1.8)
    reps = bootstrap_surfaces([iid, a, b], EXTENT, S)
    assert len(reps) == S.n_boot
    surf = pooled_surface([iid, a, b], EXTENT, reps, S)
    assert np.nanmin(surf.F) == 0.0 and np.array_equal(np.isfinite(surf.F), surf.sup)
    assert np.array_equal(np.isfinite(surf.err), surf.sup) and (surf.err[surf.sup] <= S.max_unc).all()
    assert (surf.err[surf.sup] >= 1.0 / np.sqrt(surf.ess[surf.sup]) - 1e-15).all()  # at least 1 / sqrt(n_eff)
    assert 0.0 <= surf.dropped_uncertain < 0.5
    assert (surf.sup & surf.iid_ok).sum() > 100 and (surf.sup & ~surf.iid_ok).sum() > 100  # both layers exist
    # with several cells a bin that one biased method alone sees is left out: without the second biased cell the
    # layer beyond the reach of the independent draws is empty
    two = pooled_surface([iid, a], EXTENT, bootstrap_surfaces([iid, a], EXTENT, S), S)
    assert not (two.sup & ~two.iid_ok).any()
    # the landscape of a unit Gaussian: F = r^2 / 2, widened by the kernel (0.2 on a variance of 1)
    xc = 0.5 * (surf.xe[1:] + surf.xe[:-1])
    X, Y = np.meshgrid(xc, xc, indexing="ij")
    inner = surf.sup & (X ** 2 + Y ** 2 < 4.0)
    assert np.abs(surf.F - (X ** 2 + Y ** 2) / (2 * 1.04))[inner].max() < 0.25


def test_arrays_of_a_surface_round_trip():
    a, b = normal_cell("a", 3000, 2, width=1.5), normal_cell("b", 3000, 3, width=1.5)
    surf = pooled_surface([a, b], EXTENT, None, S)
    arrays = surf.to_arrays()
    assert set(arrays) == {"F", "ess", "err", "spread", "xe", "ye", "labels", "sup", "iid_ok", "F_a", "F_b"}
    back = type(surf).from_arrays(arrays)
    assert np.array_equal(back.F, surf.F, equal_nan=True) and np.array_equal(back.sup, surf.sup)
    assert set(back.per_method) == {"a", "b"}
    assert surf.bin_coordinates(surf.centre([3.0, 7.5])) == pytest.approx([3.0, 7.5])


def test_bootstrap_is_reproducible_and_consumes_one_stream_in_cell_order():
    iid, a = normal_cell(INDEPENDENT, 5000, 5), normal_cell("a", 4000, 6, width=1.6)
    s = PoolingSettings(n_boot=3)
    first = bootstrap_surfaces([iid, a], EXTENT, s)
    again = bootstrap_surfaces([iid, a], EXTENT, s)
    assert all(np.array_equal(x, y, equal_nan=True) for x, y in zip(first, again))
    rng = np.random.default_rng(s.boot_seed)
    for copy in first:  # the same stream, drawn by hand: the cells in turn within each copy
        cells = [resample_cell(iid, rng, s), resample_cell(a, rng, s)]
        raw = raw_pooled(cells, EXTENT, s)
        expect = np.where(((raw.ess >= s.min_ess) | raw.iid_ok) & np.isfinite(raw.F), raw.F, np.nan)
        assert np.array_equal(copy, expect, equal_nan=True)
    other = bootstrap_surfaces([iid, a], EXTENT, PoolingSettings(n_boot=3, boot_seed=8))
    assert not np.array_equal(first[0], other[0], equal_nan=True)


def test_resampling_draws_single_independent_draws_and_whole_blocks_of_a_biased_cell():
    iid, a = normal_cell(INDEPENDENT, 2000, 5), normal_cell("a", 2000, 6, width=1.6, walkers=10)
    r = resample_cell(iid, np.random.default_rng(0), S)
    assert r.n == iid.n and r.w.sum() == pytest.approx(1.0)
    assert np.array_equal(r.xy, iid.xy[np.random.default_rng(0).integers(0, iid.n, iid.n)])
    r = resample_cell(a, np.random.default_rng(0), S)
    picks = np.random.default_rng(0).integers(0, S.n_blocks, S.n_blocks)
    # 200 rounds of 10 samples in 20 blocks of 10 rounds: block k holds rounds 10 k .. 10 k + 9
    assert np.array_equal(np.unique(r.round // 10), np.unique(picks))
    assert np.array_equal(r.round, np.concatenate([a.round[(a.round // 10) == k] for k in picks]))
    assert r.w.sum() == pytest.approx(1.0)


def test_extents():
    a, b = normal_cell("a", 20000, 2, width=1.0), normal_cell("b", 20000, 3, width=2.0)
    lo, hi = full_extent([a, b], S)
    q = np.array([np.quantile(c.xy, [S.extent_q, 1 - S.extent_q], axis=0) for c in (a, b)])
    assert lo == pytest.approx(q[:, 0].min(0) - S.pad * (q[:, 1].max(0) - q[:, 0].min(0)))
    assert hi == pytest.approx(q[:, 1].max(0) + S.pad * (q[:, 1].max(0) - q[:, 0].min(0)))
    clo, chi = core_extent([a, b], S)
    assert (clo >= lo).all() and (chi <= hi).all() and (chi - clo < hi - lo).all()
    assert (chi - clo >= (hi - lo) / S.core_zoom - 1e-12).all()  # at most core_zoom times finer than the full grid
    # a narrow bulk in a wide extent: the core view is grown to a quarter of the full one
    spike = plane_cell("s", np.concatenate([np.random.default_rng(1).normal(0, 0.01, (5000, 2)), [[-50, -50], [50, 50]]]),
                       np.zeros(5002), np.arange(5002))
    flo, fhi = full_extent([spike], S)
    clo, chi = core_extent([spike], S)
    assert chi - clo == pytest.approx((fhi - flo) / S.core_zoom)
