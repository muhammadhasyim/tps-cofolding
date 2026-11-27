"""States, basins, strings and transition states on analytic landscapes with known minima and saddles.

Tolerances. Positions must agree with the true stationary points within a quarter of a bin, heights of ``F``
within ``5e-3`` (the spline of a smooth function on these grids is much better than that), and labels, counts and
the reasons of rejections exactly.
"""
from __future__ import annotations

import numpy as np
import pytest
from tests.analysis import analytic_landscapes as L

from tps_cofolding.analysis import (
    LandscapeSettings,
    NoRoute,
    SplineField,
    bottleneck_level,
    classify_profile,
    fd_hessian,
    free_string,
    hollow_persistence,
    minimax_level,
    neighbours,
    prominence,
    relax_string,
    resample_equal_arc,
    valley_route,
    watershed,
)

POSITION_BINS, HEIGHT = 0.25, 5e-3


def bins_apart(surface, xy, truth) -> float:
    return float(np.hypot(*(surface.bin_coordinates(xy) - surface.bin_coordinates(truth))))


@pytest.fixture(scope="module")
def double_well():
    f = L.double_well()
    xe, ye, X, Y = L.grid(80, (-2.03, 1.99), (-1.52, 1.47))
    return f, L.reading_of(L.surface_of(f(np.array([X, Y])), xe, ye))


def test_double_well_states_at_the_minima_with_the_right_heights(double_well):
    f, r = double_well
    low, saddle, high = (L.stationary_point(f, s) for s in ((-1.0, 0.0), (0.0, 0.0), (1.0, 0.0)))
    states = r.document.states
    assert [s.id for s in states] == [1, 2] and not r.document.rejected_minima
    assert bins_apart(r.surface, states[0].xy, low) < POSITION_BINS
    assert bins_apart(r.surface, states[1].xy, high) < POSITION_BINS
    assert states[1].F - states[0].F == pytest.approx(f(high) - f(low), abs=HEIGHT)
    # the deepest minimum has nothing deeper to join; the other lies below the saddle by its barrier
    assert states[0].depth == float("inf")
    assert states[1].depth == pytest.approx(f(saddle) - f(high), abs=0.02)  # read on the grid: one bin's worth
    assert all(s.persistence == 1.0 and (np.array(s.eig) > 0).all() and (np.array(s.eig_fd) > 0).all() for s in states)


def test_double_well_basins_meet_on_the_ridge(double_well):
    f, r = double_well
    saddle = L.stationary_point(f, (0.0, 0.0))
    lab, S = r.surface.labels, r.surface
    centres = 0.5 * (S.xe[1:] + S.xe[:-1])
    assert set(np.unique(lab)) == {1, 2}
    assert (lab[centres < saddle[0] - 0.1] == 1).all() and (lab[centres > saddle[0] + 0.1] == 2).all()
    pairs = neighbours(np.where(S.sup, S.F, np.nan), lab)
    assert list(pairs) == [(1, 2)]
    level, where = pairs[(1, 2)]
    assert level == pytest.approx(f(saddle) - f(L.stationary_point(f, (-1.0, 0.0))), abs=0.02)
    assert abs(S.centre(where)[1]) < 0.05  # the lowest crossing of the ridge is at the saddle


def test_double_well_string_passes_the_saddle_with_one_negative_curvature(double_well):
    f, r = double_well
    low, saddle, high = (L.stationary_point(f, s) for s in ((-1.0, 0.0), (0.0, 0.0), (1.0, 0.0)))
    (edge,) = r.document.edges
    assert edge.valid and edge.string_converged and (edge.start, edge.end) == (1, 2)
    path = np.array(edge.string_xy)
    assert np.hypot(*(path - saddle).T).min() < 0.02  # the string passes the saddle
    assert np.max(edge.F) - np.min(edge.F) == pytest.approx(f(saddle) - f(low), abs=0.02)
    (ts,) = edge.transition_states
    assert not edge.rejected_maxima
    assert bins_apart(r.surface, ts.xy, saddle) < POSITION_BINS
    assert ts.eig[0] < 0 < ts.eig[1] and ts.eig_fd[0] < 0 < ts.eig_fd[1]
    assert ts.cos_neg_to_tangent > 0.99 and ts.persistence == 1.0
    assert ts.height_above["1"] == pytest.approx(f(saddle) - f(low), abs=HEIGHT)
    assert ts.height_above["2"] == pytest.approx(f(saddle) - f(high), abs=HEIGHT)
    # curvatures in bins: the true Hessian eigenvalues times the bin sizes squared
    dx = r.surface.xe[1] - r.surface.xe[0]
    assert ts.eig[0] == pytest.approx(L.curvatures(f, saddle)[0] * dx * dx, rel=0.02)


def test_merge_rule():
    """A second minimum less than ``max(merge, 3 err)`` below the level joining the deeper one is not a state."""
    xe, ye, X, Y = L.grid(80, (-2.03, 1.99), (-1.52, 1.47))

    def read(barrier, err=L.ERR):
        f = L.double_well(barrier=barrier, tilt=0.0)
        return L.reading_of(L.surface_of(f(np.array([X, Y])), xe, ye, err=err)).document

    shallow = read(0.6)  # 0.6 < merge = 1
    assert len(shallow.states) == 1 and not shallow.edges
    (merged,) = shallow.rejected_minima
    assert merged.why == "only 0.60 below the level joining a deeper minimum (merged; err 0.05)"
    assert len(read(1.5).states) == 2  # 1.5 >= merge and >= 3 err
    noisy = read(1.5, err=0.6)  # 1.5 < 3 * 0.6
    assert len(noisy.states) == 1
    assert noisy.rejected_minima[0].why == "only 1.50 below the level joining a deeper minimum (merged; err 0.60)"


def test_prominence_rule_and_error_rule():
    """A bump below ``prom`` on a string is not marked; a barrier within twice its error is rejected."""
    xe, ye, X, Y = L.grid(80, (-2.03, 1.99), (-1.52, 1.47))
    base = L.double_well(tilt=0.0)

    def dented(p):  # a dent on the slope of the right well: a dip about 0.43 deep and a bump as high beside it
        return base(p) - 2.0 * np.exp(-((p[0] - 0.45) ** 2 + p[1] ** 2) / (2 * 0.12 ** 2))

    d = L.reading_of(L.surface_of(dented(np.array([X, Y])), xe, ye)).document
    assert len(d.states) == 2
    (dip,) = d.rejected_minima  # the dip is a minimum, 0.43 deep on the grid: merged into the right well
    assert 0.3 < dip.depth < 0.5 and "below the level joining a deeper minimum (merged" in dip.why
    (edge,) = d.edges
    assert len(edge.transition_states) == 1 and abs(edge.transition_states[0].xy[0]) < 0.02  # the main barrier only
    assert not edge.rejected_maxima  # the bump is below the prominence threshold: not even a candidate
    assert any(abs(i.xy[0] - 0.50) < 0.03 for i in edge.intermediates)  # the dip is an intermediate

    low = L.double_well(barrier=1.5, tilt=0.0)
    err = np.where(np.abs(X) < 0.4, 0.9, L.ERR)  # a large error at the saddle only: prominence 1.5 < 2 * 0.9
    d = L.reading_of(L.surface_of(low(np.array([X, Y])), xe, ye, err=err)).document
    (edge,) = d.edges
    assert len(d.states) == 2 and not edge.transition_states
    assert edge.rejected_maxima[0].why == "no resolved negative curvature (-0.0152 against err 0.90, prominence 1.50)"


@pytest.fixture(scope="module")
def three_wells():
    xe, ye, X, Y = L.grid(96, (-3.23, 2.81), (-1.63, 5.21))
    return L.reading_of(L.surface_of(L.three_wells(np.array([X, Y])), xe, ye, cap=14.0))


def test_three_wells_low_and_high_pass(three_wells):
    r, f = three_wells, L.three_wells
    A, B, C = (L.stationary_point(f, m) for m, _s, _a in L.THREE_WELLS)
    low_pass, high_pass = L.stationary_point(f, (-0.2, 0.0)), L.stationary_point(f, (1.2, 1.8))
    assert (L.curvatures(f, low_pass)[0] < 0 < L.curvatures(f, low_pass)[1]
            and L.curvatures(f, high_pass)[0] < 0 < L.curvatures(f, high_pass)[1])
    states = r.document.states
    assert len(states) == 3 and not r.document.rejected_minima
    for s, truth in zip(states, (A, B, C)):  # numbered from the deepest
        assert bins_apart(r.surface, s.xy, truth) < POSITION_BINS
        assert s.F - states[0].F == pytest.approx(f(truth) - f(A), abs=HEIGHT)
    edges = {(e.start, e.end): e for e in r.document.edges}
    assert list(edges) == [(1, 2), (2, 3), (1, 3)]  # from the lowest boundary up
    for pair, saddle in (((1, 2), low_pass), ((2, 3), high_pass)):
        (ts,) = edges[pair].transition_states
        assert bins_apart(r.surface, ts.xy, saddle) < POSITION_BINS
        assert ts.F - states[0].F == pytest.approx(f(saddle) - f(A), abs=HEIGHT)
        assert ts.eig[0] < 0 < ts.eig[1] and ts.cos_neg_to_tangent > 0.99
    assert edges[(1, 2)].transition_states[0].F < edges[(2, 3)].transition_states[0].F
    # A and C touch only high up, and the least-cost way between them leads through B: no string of their own
    far = edges[(1, 3)]
    assert far.valid is False and far.why == "the string passes through basin [2]" and not far.transition_states


def test_three_wells_basin_masses_are_the_weights_of_the_wells(three_wells):
    weights = np.array([a * s * s for _m, s, a in L.THREE_WELLS])
    masses = [s.population_pooled for s in three_wells.document.states]
    assert masses == pytest.approx(weights / weights.sum(), abs=2e-3)
    assert sum(masses) == pytest.approx(1.0, abs=1e-12)


def test_flat_shelf_is_a_plateau_and_not_a_transition_state():
    xe, ye, X, Y = L.grid(96, (-2.05, 14.02), (-2.03, 1.98))
    d = L.reading_of(L.surface_of(L.shelf(np.array([X, Y])), xe, ye)).document
    assert len(d.states) == 2  # the two wells; nothing on the shelf is a state
    assert sorted(round(s.xy[0]) for s in d.states) == [0, 12]
    (edge,) = d.edges
    assert edge.valid and not edge.transition_states
    (plateau,) = edge.plateaus
    path = np.array(edge.string_xy)
    lo, hi = sorted((path[plateau.k0, 0], path[plateau.k1, 0]))
    assert lo < 3.6 and hi > 8.4  # it spans the shelf
    assert plateau.F_mean == pytest.approx(4.0, abs=0.1)  # 3 above the left well, 4 above the right one (the zero)
    assert plateau.length_bins > 6.0


def test_a_ridge_without_a_saddle_and_a_hill_are_rejected():
    """A maximum of the profile is a transition state only at a stationary point with one negative curvature."""
    xe, ye, X, Y = L.grid(80, (-3.03, 2.99), (-3.02, 2.97))
    for f, y0, why in ((L.sloping_ridge, 0.31, "no stationary point within 2 bins"),
                       (L.hill, 0.0, "a hill, not a saddle: both curvatures significantly negative")):
        S = L.surface_of(f(np.array([X, Y])), xe, ye)
        fld = SplineField(S.F, S.sup)
        phi = resample_equal_arc(np.array([S.bin_coordinates((-2.5, y0)), S.bin_coordinates((2.5, y0))]), 60)
        fv = fld.values(phi)
        k = int(np.argmax(fv))
        assert prominence(fv, k) > 3.0  # a clear maximum along the path
        profile = classify_profile(S.err, fld, phi, fv, [S.F])
        assert not profile.transition_states
        (rejected,) = profile.rejected_maxima
        assert rejected.why.startswith(why)


# ---------------------------------------------------------------------------------------- building blocks
def test_prominence_of_a_profile():
    fv = np.array([0.0, 2.0, 1.5, 3.0, 0.5, 1.0, 0.2])
    assert prominence(fv, 3) == pytest.approx(2.8)  # highest: down to the higher of the two ends' lows (0.0, 0.2)
    assert prominence(fv, 1) == pytest.approx(0.5)  # blocked by the higher peak on its right: low 1.5
    assert prominence(fv, 5) == pytest.approx(0.5)  # low 0.5 towards the higher peak, 0.2 towards the end


def test_resample_equal_arc():
    out = resample_equal_arc(np.array([[0.0, 0.0], [3.0, 0.0], [3.0, 4.0]]), 8)
    assert np.allclose(np.hypot(*np.diff(out, axis=0).T), 1.0) and np.allclose(out[[0, -1]], [[0, 0], [3, 4]])


def test_levels_routes_and_watershed_on_a_small_grid():
    inf = np.inf
    F = np.array([[0.0, 5.0, 1.0, 9.0],
                  [9.0, 9.0, 9.0, 9.0],
                  [0.5, 3.0, 2.0, 9.0]])
    sup = F < 9
    Fn = np.where(sup, F, np.nan)
    # (0, 0) and (0, 2) connect over the 5; (0, 0) and (2, 0) not at all (the wall of 9 is unsupported)
    assert minimax_level(F, sup, (0, 0), {(0, 2)}) == 5.0 and bottleneck_level(Fn, (0, 0), (0, 2)) == 5.0
    assert minimax_level(F, sup, (0, 0), {(2, 0)}) == inf and bottleneck_level(Fn, (0, 0), (2, 0)) == inf
    assert valley_route(Fn, (0, 0), (0, 2), 5.0) == [(0, 0), (0, 1), (0, 2)]
    with pytest.raises(NoRoute):
        valley_route(Fn, (0, 0), (0, 2), 4.0)  # the 5 is more than slack above the level allowed
    lab = watershed(Fn, sup, [(1, (0, 0)), (2, (0, 2)), (3, (2, 0))])
    # the 5 joins both seeds at level 5 and goes to the lower one, which reaches it first
    assert lab.tolist() == [[1, 1, 2, 0], [0, 0, 0, 0], [3, 3, 3, 0]]
    assert neighbours(Fn, lab) == {(1, 2): (5.0, (0, 1))}


def test_hollow_persistence_counts_the_copies_that_keep_the_hollow():
    xe, ye, X, Y = L.grid(40, (-2.03, 1.99), (-1.52, 1.47))
    S = L.surface_of(L.double_well(tilt=0.0)(np.array([X, Y])), xe, ye)
    b = tuple(int(v) for v in np.round(S.bin_coordinates((1.0, 0.0))))
    filled = S.F.copy()
    filled[X > 0] = np.maximum(filled[X > 0], 4.5)  # a copy in which the right well is filled up to above its rim
    copies = [S.F, S.F, filled, np.full(S.F.shape, np.nan)]  # two with the hollow, one without, one not covering it
    assert hollow_persistence(copies, b, S.sup, S.F) == 0.5
    assert hollow_persistence(copies, b, S.sup) == 0.5  # the disk-and-ring form, without the surface


def test_fd_hessian_of_a_quadratic():
    i, j = np.indices((9, 9)).astype(float)
    F = 0.5 * (2.0 * i * i + 0.5 * j * j) + 0.3 * i * j
    assert fd_hessian(F, (4.0, 4.0)) == pytest.approx(np.array([[2.0, 0.3], [0.3, 0.5]]))


def test_free_string_settles_into_the_two_minima():
    f = L.double_well(tilt=0.0)
    xe, ye, X, Y = L.grid(80, (-2.03, 1.99), (-1.52, 1.47))
    S = L.surface_of(f(np.array([X, Y])), xe, ye)
    a, b = S.bin_coordinates((-0.6, 0.4)), S.bin_coordinates((0.6, -0.3))  # a route that starts off the minima
    phi, fv, _it = free_string(S.F, [a, b])
    assert bins_apart(S, S.centre(phi[0]), (-1.0, 0.0)) < 0.6 and bins_apart(S, S.centre(phi[-1]), (1.0, 0.0)) < 0.6
    assert fv.max() == pytest.approx(4.0, abs=0.02)  # it crosses at the saddle


def test_string_with_held_ends_keeps_them(double_well):
    _f, r = double_well
    S = r.surface
    fld = SplineField(np.where(S.sup, S.F, np.nan), S.sup)
    s1, s2 = r.document.states
    phi, fv, _it, conv = relax_string(fld, [S.bin_coordinates((0.0, 0.03))], (s1.u, s2.u))
    assert conv and np.array_equal(phi[0], s1.u) and np.array_equal(phi[-1], s2.u)
    assert fv[0] == pytest.approx(s1.F) and fv[-1] == pytest.approx(s2.F)


def test_settings_overrides_and_document_names():
    s = LandscapeSettings().with_overrides(min_ess=0.3, min_state_ess=3.0)
    assert (s.pooling.min_ess, s.states.min_state_ess, s.pooling.sigma) == (0.3, 3.0, 2.0)
    assert LandscapeSettings().as_document() == {
        "SIGMA": 2.0, "MIN_ESS": 5.0, "METHOD_ESS": 3.0, "MAX_UNC": 2.0, "IID_MIN": 0.5, "IID_VERIFY": 5.0, "IID_Z": 3.0,
        "IID_DELTA": 0.5, "MIN_STATE_ESS": 5.0, "MERGE": 1.0, "PROM": 1.0, "ALIGN": 0.7, "CURV_Z": 2.0, "FD_RATIO": 2.0,
        "FLAT_BAND": 0.5, "FLAT_LEN": 6.0, "N_BOOT": 20, "PERSIST": 0.8}
