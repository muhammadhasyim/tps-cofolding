"""The scaling laws on cases with known answers: exact power laws, landscapes with a known density of bins,
closed forms against quadrature and against simulation."""
from __future__ import annotations

import math

import numpy as np
import pytest

from tps_cofolding.analysis import scaling as sc
from tps_cofolding.analysis.accuracy import CellScores, TargetScores
from tps_cofolding.analysis.settings import ScalingSettings, WalkSettings


def test_the_slope_of_an_exact_power_law_is_its_exponent():
    x = np.geomspace(1, 1000, 25)
    slope, se, n = sc.power_law_slope(x, 3.0 * x ** 0.37, 30.0)
    assert slope == pytest.approx(0.37, abs=1e-12) and se < 1e-12 and n == int((x >= 30).sum())
    assert sc.power_law_slope(x, 3.0 * x ** 0.37, 30.0, 100.0)[2] == int(((x >= 30) & (x <= 100)).sum())
    assert sc.power_law_slope(x, x, 900.0) is None  # fewer than three points
    y = x.copy()
    y[3], y[7] = 0.0, np.nan  # points that are not positive or not finite are left out
    assert sc.power_law_slope(x, y, 1.0) == pytest.approx((1.0, 0.0, 23), abs=1e-12)
    assert sc.chord(np.log(x), np.log(x ** -0.5), x >= 10) == pytest.approx(-0.5)
    assert math.isnan(sc.chord(np.log(x), np.log(x), x > 900))


def test_local_slope_and_interpolation():
    lx = np.array([0.0, 1.0, 3.0, 4.0])
    ly = lx ** 2
    assert sc.local_slope(lx, ly).tolist() == [1.0, 3.0, 5.0, 7.0]  # one-sided at the ends, central between
    assert sc.interpolate_at(10.0, np.array([1.0, 100.0]), np.array([0.0, 4.0])) == pytest.approx(2.0)
    assert math.isnan(sc.interpolate_at(10.0, np.array([1.0, 100.0]), np.array([np.nan, 4.0])))


def scores_with_exponents(coverage: float, error: float, n_targets: int = 3) -> dict[str, TargetScores]:
    x = np.geomspace(3, 3000, 14)
    out = {}
    for i in range(n_targets):
        cell = CellScores(rounds=[int(v) for v in x], x=x.tolist(), coverage=(0.01 * (i + 1) * x ** coverage).tolist(),
                          error=((i + 1) * x ** error).tolist(), reference=[], n_resolved=1, n_domain=1,
                          last_round=3000, estimator="uniform")
        out[f"t{i}"] = TargetScores(target=f"t{i}", threshold=25.0, n_support=1, n_core=1, unit=1.0, cells={"m": cell})
    return out


def test_local_exponents_recover_the_exponents_of_made_up_curves():
    res = sc.local_exponents(scores_with_exponents(0.25, -0.5), ["m", "absent"], narrow=["t2"])
    for t in ("t0", "t1", "t2"):
        c = res["cells"][t]["m"]
        assert c["cov_exp"][0] == pytest.approx(0.25) and c["err_exp"][0] == pytest.approx(-0.5)
        assert c["r2_power"] == pytest.approx(1.0) and c["r2_loglog"] < 1.0 and c["x_end"] == pytest.approx(3000.0)
    assert res["medians"]["cov_exp"]["m"]["median"] == pytest.approx(0.25) and res["medians"]["cov_exp"]["m"]["n"] == 3
    assert res["medians"]["err_exp_broad"]["m"]["n"] == 2 and res["medians"]["err_exp"]["m"]["n"] == 3
    assert set(res["window_sensitivity"]["coverage"]) == {"x>=30", "x>=100", "x>=300", "last decade"}
    assert res["window_sensitivity"]["error"]["last decade"]["m"]["median"] == pytest.approx(-0.5)
    assert res["window_sensitivity"]["coverage"]["x>=30"]["absent"] is None and res["medians"]["cov_exp"]["absent"] is None


def test_the_prefactor_of_a_guide_is_fitted_with_its_exponent_fixed():
    grid = np.geomspace(1, 3000, 100)
    curves = np.array([0.02 * grid ** 0.5, 0.08 * grid ** 0.5])
    fit = sc.fit_prefactor(grid, curves, 0.5, (30.0, 300.0))
    assert fit["prefactor"] == pytest.approx(0.04) and fit["free_exponent"] == pytest.approx(0.5)
    curves[0, grid > 200] = np.nan  # grid points where a curve has no value are left out for all
    assert sc.fit_prefactor(grid, curves, 0.5, (30.0, 300.0))["prefactor"] == pytest.approx(0.04)


def test_the_exact_exponent_is_the_logarithmic_derivative_of_the_coverage_law():
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.full(500, 0.3))
    n = np.geomspace(10, 1e5, 400)
    numeric = np.gradient(np.log(sc.coverage_law(n, p)), np.log(n))
    assert sc.coverage_law_exponent(n, p)[5:-5] == pytest.approx(numeric[5:-5], rel=2e-3)
    assert sc.coverage_law([0.0, 1e9], np.full(50, 0.02)).tolist() == pytest.approx([0.0, 1.0])


def test_a_support_whose_bins_multiply_exponentially_with_height_gives_a_power_law():
    # nu(f) = A exp(alpha f): the coverage is A Gamma(1 - alpha) N^alpha exactly, for any N in the middle range
    alpha = 0.4
    heights = np.log(np.arange(1, 200001) / 200000.0) / alpha + 30.0  # the fraction below f grows as exp(alpha f)
    p = np.exp(-heights)
    n = np.array([1e5, 1e6, 1e7])
    expected = np.exp(-alpha * 30.0) * math.gamma(1 - alpha) * n ** alpha
    assert sc.coverage_law(n, p) == pytest.approx(expected, rel=2e-2)
    assert sc.coverage_law_exponent(n, p) == pytest.approx([alpha] * 3, rel=2e-2)


def test_the_harmonic_form_of_the_exponent_on_a_harmonic_basin():
    g = (np.arange(400) + 0.5) / 400 * 16 - 8
    f = 0.5 * (g[:, None] ** 2 + g[None, :] ** 2)
    p = np.exp(-f).ravel()
    p /= p.sum()
    for n in (1e7, 1e9):  # the form holds once the most populated bin holds many samples
        exact = float(sc.coverage_law_exponent([n], p)[0])
        assert sc.harmonic_coverage_exponent(n, p.max(), 2) == pytest.approx(exact, rel=0.25)
    assert sc.kinetic_exponent(2) == 0.5 and sc.kinetic_exponent(3) == 0.75


def test_the_density_of_a_converged_bias():
    f = np.array([3.0, 4.0, 8.0, 30.0, 31.0])
    q = sc.biased_density(f, biasfactor=10.0, barrier=9.0)  # saturates 10 above the lowest bin
    assert q.sum() == pytest.approx(1.0)
    assert q[1] / q[0] == pytest.approx(math.exp(-1.0 / 10)) and q[2] / q[0] == pytest.approx(math.exp(-5.0 / 10))
    assert q[4] / q[3] == pytest.approx(math.exp(-1.0)) and q[3] / q[0] == pytest.approx(math.exp(-27.0 + 9.0))
    # without a bias factor the density is the model's own
    assert sc.biased_density(f, 1.0 + 1e-12, 1e9) == pytest.approx(np.exp(-(f - 3.0)) / np.exp(-(f - 3.0)).sum(), rel=1e-6)


def test_the_ceiling_its_exponent_and_the_effective_draws():
    rng = np.random.default_rng(1)
    q = rng.dirichlet(np.ones(300))
    n = np.geomspace(5, 5e4, 30)
    c, eps = sc.ceiling(n, q)
    assert c == pytest.approx(sc.coverage_law(n, q)) and eps == pytest.approx(sc.coverage_law_exponent(n, q))
    assert sc.effective_draws(c[:-3], q) == pytest.approx(n[:-3], rel=1e-6)
    assert np.isnan(sc.effective_draws(np.array([0.0, 1.5]), q)).all()


def test_the_parts_of_an_exponent_add_up():
    rng = np.random.default_rng(2)
    landscape = rng.exponential(4.0, size=800)
    rounds = np.unique(np.geomspace(3, 5000, 14).astype(int)).astype(float)
    x = 0.42 * rounds
    walkers, barrier = 100, 16.0
    q = sc.biased_density(landscape, 10.0, barrier)
    share = 0.2 * (rounds / rounds[-1]) ** 0.3 + 0.5
    measured = share * sc.coverage_law(walkers * rounds, q)
    parts = sc.exponent_parts(rounds, x, measured, landscape, walkers, barrier)
    assert parts.share == pytest.approx(share) and parts.x_per_round == pytest.approx(0.42)
    assert parts.eps_measured == pytest.approx(parts.eps_catchup + sc.local_slope(np.log(x), np.log(parts.ceiling)))
    # the least-squares chords are linear in ln C, so they add exactly
    assert parts.chord["measured"] == pytest.approx(parts.chord["ceiling"] + parts.chord["catchup"], abs=1e-10)
    assert np.all(parts.effective_draws <= parts.n_draws + 1e-6)
    assert parts.eps_flat == pytest.approx(parts.u / np.expm1(parts.u)) and set(parts.at) == {"3", "10", "30", "100", "300", "1000"}
    doc = parts.as_dict()
    assert doc["rho"] == parts.share.tolist() and doc["eta"] == pytest.approx(parts.effective_draws / parts.n_draws)


def test_reports_of_the_two_coverage_laws():
    rng = np.random.default_rng(3)
    p = rng.dirichlet(np.full(400, 0.5)) * 0.97  # the support holds 97 % of the pooled mass
    rounds = [3, 10, 30, 100, 300, 1000]
    walkers = 50
    measured = sc.coverage_law(walkers * np.array(rounds), p) * 1.02
    report = sc.coverage_law_report(rounds, measured.tolist(), p, walkers, own=p)
    assert report["ratio_pred_over_meas"]["median"] == pytest.approx(1 / 1.02) and report["support"] == 400
    assert report["support_mass_share"] == pytest.approx(0.97) and report["predicted_own_landscape"] == report["predicted"]
    assert 0 < report["law_exponent_at_x30_to_end"][1] < report["law_exponent_at_x30_to_end"][0] < 1
    landscape = -np.log(p / p.max())
    biased = sc.stationary_law_report(rounds, [0.5 * v for v in report["predicted"]], landscape, p, walkers, 16.0)
    assert biased["law_biased"][0] > biased["law_iid_same_N"][0]  # a flattened density covers faster
    assert biased["meas_over_law"]["min"] <= biased["meas_over_law"]["end"] < 1.0
    assert biased["rounds_to_reach_90pct_of_law"] is None and biased["gamma"] == 10.0


def test_the_mean_height_of_a_freely_diffusing_walker():
    rng = np.random.default_rng(4)
    d, t, walkers = 0.3, 400, 20000
    u = np.abs(np.sqrt(2 * d) * rng.standard_normal((t, walkers)).sum(0))  # reflected at the minimum
    assert u.mean() == pytest.approx(float(sc.diffusive_height(t, d)), rel=0.03)
    assert sc.relaxation_rounds(10.0, 0.3) == pytest.approx(666.67, rel=1e-4)


def test_the_error_law_its_exponent_and_the_fit_of_its_floor():
    a2, floor = 400.0, 0.04
    n = np.geomspace(1e3, 1e7, 40)
    eps = sc.error_law(a2, n, floor)
    assert sc.error_law_exponent(a2, n, floor)[3:-3] == pytest.approx(np.gradient(np.log(eps), np.log(n))[3:-3], rel=1e-2)
    assert sc.error_law_exponent(a2, 1.0, floor) == pytest.approx(-0.5, abs=1e-5) and sc.error_law_exponent(a2, 1e12, floor) > -1e-3
    assert sc.fit_error_floor(n, eps) == pytest.approx((a2, floor), rel=1e-8)
    assert sc.fit_error_floor(n, np.sqrt(a2 / n)) == pytest.approx((a2, 0.0), abs=1e-6)
    assert sc.occupation_variance(np.array([9.0]), np.array([0.1])) == pytest.approx([2 * 9 + 1 - 10])


def test_the_first_passage_time_of_the_height_against_its_closed_form():
    gamma, d = 10.0, 0.3
    width = 0.01
    grid = (np.arange(int(200 / width)) + 0.5) * width
    density = np.exp(-grid / gamma)
    for level in (1.0, 5.0, 12.0):
        assert sc.height_passage_time(density, width, level, d) == pytest.approx(
            sc.height_passage_closed_form(level, gamma, d), rel=5e-3)
    assert sc.height_passage_closed_form(0.0, gamma, d) == pytest.approx(gamma ** 2 / d)


def test_the_memory_time_of_gaussian_collective_variables():
    tau = 200.0
    lags = np.arange(1, 6000)
    corr = np.exp(-lags / tau)
    ratio = sc.return_ratio_gaussian(np.column_stack([corr, corr]))
    assert ratio == pytest.approx(1 / (1 - corr ** 2))
    exact = float((ratio - 1).sum())
    assert sc.sum_over_lags(lags, ratio - 1) == pytest.approx(exact)
    coarse = np.unique(np.round(np.geomspace(1, 5999, 80)).astype(int))
    assert sc.sum_over_lags(coarse, 1 / (1 - np.exp(-2 * coarse / tau)) - 1) == pytest.approx(exact, rel=0.02)
    assert sc.ou_memory_time(tau) == pytest.approx(exact, rel=0.01)
    assert sc.return_ratio_gaussian(np.array([[1.0, 0.0]]))[0] == pytest.approx(1e9 ** 0.5)  # clipped, not infinite


def test_narrow_capture_obeys_the_occupation_identity():
    tau, v = sc.narrow_capture(0.25, np.array([0.01, 0.05]), np.array([0.5, 0.8]), np.array([0.01, 0.02]))
    assert v == pytest.approx(sc.occupation_variance(tau, np.array([0.01, 0.02])))
    # a walker that moves every round and diffuses fast is memoryless: tau = 1 / pi
    assert sc.narrow_capture(0.25, 1e6, 1.0, 0.01)[0] == pytest.approx(100.0)


def test_counts_of_distinct_cells_and_their_exponents():
    # walkers that fill a line at constant speed: the count grows linearly along b1 and does not grow along u
    rounds = np.repeat(np.arange(1, 701), 4)
    b1 = rounds * 1.0 + np.tile(np.arange(4) * 0.25, 700)
    columns = {"b1": b1, "b2": np.zeros(len(rounds)), "u": np.zeros(len(rounds))}
    res = sc.count_exponents(rounds, columns, {"b1": 1.0, "b2": 1.0, "u": 1.0}, WalkSettings(count_rounds=(700, 40)))
    assert set(res) == {"h=1.0", "h=0.5"}
    r = res["h=1.0"]
    assert r["b1"]["exp"] == pytest.approx([1.0, 1.0], abs=0.05) and r["b1+b2+u"]["n"] == r["b1"]["n"]
    assert r["b2"]["n"][-1] == 1 and r["m=3D/2D"]["n"][-1] == 1.0 and r["samples_per_3D_cell"] == pytest.approx(4.0, rel=0.01)
    assert res["h=0.5"]["b1"]["n"][-1] == pytest.approx(2 * r["b1"]["n"][-1], abs=2)
    assert ScalingSettings().budget == 1000.0
