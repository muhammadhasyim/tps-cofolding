"""The walk out and back on a two-dimensional double well.

    U(x, y) = (y^2 - 1)^2 + a x y,     collective variable s = x

With x held, y sits in one of two wells (y near +1 or -1) while |a x| < 8 / (3 sqrt 3) = 1.54, and in the single
remaining well beyond: there is one branch of constrained minima outside the bistable range and two inside it. A
system dragged from far left to far right stays on its branch until that branch ends, so the two legs agree where
there is one branch and differ where there are two (hysteresis).
"""
from __future__ import annotations

import numpy as np
import pytest

from tps_cofolding.adiabatic_mapping.drag import drag, drag_structure, lower_leg, refine, subsample
from tps_cofolding.adiabatic_mapping.report import work

SLOPE = 1.0
X_END = 8.0 / (3.0 * np.sqrt(3.0)) / SLOPE  # the branch with y > 0 ends at x = +X_END, the other at -X_END
PATH = np.linspace(-2.4, 2.4, 49)[:, None]
KW = {"k": 50.0, "tol_cv": 1e-6, "gtol": 1e-7}


def energy(q):
    x, y = q
    return (y * y - 1.0) ** 2 + SLOPE * x * y, np.array([SLOPE * y, 4.0 * y * (y * y - 1.0) + SLOPE * x])


def cvs(q):
    return np.array([q[0]]), np.array([[1.0, 0.0]])


def branch_energy(x: float, sign: float) -> float:
    """Energy of the well with y of the given sign at fixed x (the real root of 4 y^3 - 4 y + a x = 0 there)."""
    roots = np.roots([4.0, 0.0, -4.0, SLOPE * x])
    ys = [r.real for r in roots if abs(r.imag) < 1e-9 and 12.0 * r.real ** 2 - 4.0 > 0 and np.sign(r.real) == sign]
    assert len(ys) == 1
    return energy(np.array([x, ys[0]]))[0]


@pytest.fixture(scope="module")
def records():
    return drag(energy, cvs, PATH, np.array([-2.4, 1.2]), observe=lambda q: {"y": q[1]}, **KW)


def legs(rec):
    return rec[rec["leg"] == 0], rec[rec["leg"] == 1][::-1]


def test_records_cover_the_round_trip(records):
    assert len(records) == 2 * len(PATH)
    np.testing.assert_array_equal(records["index"], list(range(len(PATH))) + list(range(len(PATH) - 1, -1, -1)))
    assert records["converged"].all()
    assert records["viol"].max() <= 1e-6
    np.testing.assert_allclose(records["s"][:, 0], PATH[records["index"], 0], atol=1e-6)
    np.testing.assert_allclose(records["x"][:, 1], records["y"])  # the observed quantity is stored with the record


def test_legs_agree_where_there_is_one_branch(records):
    out, back = legs(records)
    one = np.abs(PATH[:, 0]) > X_END + 0.05
    assert one.sum() >= 10
    np.testing.assert_allclose(out["u"][one], back["u"][one], atol=2e-5)
    np.testing.assert_allclose(out["y"][one], back["y"][one], atol=1e-5)


def test_hysteresis_where_there_are_two_branches(records):
    out, back = legs(records)
    x = PATH[:, 0]
    two = (np.abs(x) < X_END - 0.05) & (np.abs(x) > 0.2)
    assert two.sum() >= 10
    # going out the system keeps y > 0 until that well disappears; coming back it keeps y < 0
    assert (out["y"][two] > 0).all() and (back["y"][two] < 0).all()
    assert (np.abs(out["u"][two] - back["u"][two]) > 0.2).all()
    for i in np.nonzero(two)[0]:
        assert out["u"][i] == pytest.approx(branch_energy(x[i], +1.0), abs=2e-5)
        assert back["u"][i] == pytest.approx(branch_energy(x[i], -1.0), abs=2e-5)


def test_multipliers_are_the_slope_of_the_energy_along_a_branch(records):
    """lam = dE*/ds; here dE*/dx = a y on a branch (the envelope theorem), and the work of the holding force
    equals the energy difference as long as the system stays on one branch."""
    out, _ = legs(records)
    np.testing.assert_allclose(out["lam"][:, 0], SLOPE * out["y"], atol=1e-5)
    before = PATH[:, 0] < X_END - 0.05  # the out leg has not jumped yet
    w = work(out["lam"][None], out["s"][None])[0]
    np.testing.assert_allclose(w[before], (out["u"] - out["u"][0])[before], atol=2e-3)
    assert abs(w[-1] - (out["u"][-1] - out["u"][0])) > 0.2  # the jump dissipates energy that the work does not see


def test_refinement_finds_the_lower_branch_everywhere(records):
    x_low, u_low, lam_low = lower_leg(records)
    out, back = legs(records)
    np.testing.assert_array_equal(u_low, np.minimum(out["u"], back["u"]))
    rx, ru, rlam, rs, changed = refine(energy, cvs, PATH, x_low, u_low, lam_low, gain=1e-6, **KW)
    assert changed[-1] == 0
    x = PATH[:, 0]
    lowest = [min(branch_energy(v, s) for s in (+1.0, -1.0) if abs(v) < X_END or np.sign(v) == -s) for v in x]
    np.testing.assert_allclose(ru, lowest, atol=2e-5)
    np.testing.assert_allclose(rs[:, 0], x, atol=1e-6)
    # the lower branch has y > 0 for x < 0 and y < 0 for x > 0
    assert (np.sign(rx[np.abs(x) > 0.05, 1]) == -np.sign(x[np.abs(x) > 0.05])).all()


def test_refinement_repairs_a_start_on_the_wrong_branch(records):
    """Started from the out leg alone (the upper branch for 0 < x < X_END), sweeping back and forth lowers
    exactly those points."""
    out, _ = legs(records)
    rx, ru, _, _, changed = refine(energy, cvs, PATH, out["x"], out["u"], out["lam"], gain=1e-6, **KW)
    upper = (PATH[:, 0] > 1e-9) & (PATH[:, 0] < X_END)
    assert changed[0] == upper.sum() and changed[-1] == 0
    assert (ru[upper] < out["u"][upper] - 1e-6).all()
    np.testing.assert_allclose(ru[~upper], out["u"][~upper], atol=2e-5)


def test_subsample_keeps_the_last_point():
    path = np.arange(22.0).reshape(11, 2)
    np.testing.assert_array_equal(subsample(path, 1), path)
    np.testing.assert_array_equal(subsample(path, 5), path[[0, 5, 10]])
    np.testing.assert_array_equal(subsample(path, 4), path[[0, 4, 8, 10]])


class TwoAtomEnergy:
    """An energy function in the package's interface: model atom 0 is force-field atom 1, atom 1 is atom 0, and
    force-field atom 2 is one the model does not have (a hydrogen, say) tied to atom 0 by a spring."""

    name = "toy"

    def __init__(self, xh0):
        self.heavy = np.array([1, 0])
        self.x0 = np.vstack([xh0[1], xh0[0], xh0[1] + [0.0, 0.0, 1.0]])

    def energy_grad(self, x):
        d, h = x[1] - x[0], x[2] - x[0] - np.array([0.0, 0.0, 1.0])
        r = np.linalg.norm(d)
        u = (r * r - 1.0) ** 2 + 0.5 * (h @ h)
        g = np.zeros((3, 3))
        g[1] = 4.0 * (r * r - 1.0) * d
        g[0] = -g[1] - h
        g[2] = h
        return u, g


def test_drag_structure_maps_between_model_and_force_field_atoms():
    xh0 = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])

    def cv(xh):  # the distance between the two model atoms
        d = xh[1] - xh[0]
        r = np.linalg.norm(d)
        return np.array([r]), np.stack([-d / r, d / r])[None]

    path = np.linspace(1.0, 1.6, 7)[:, None]
    res = drag_structure(TwoAtomEnergy(xh0), cv, path, xh0, observe=lambda xh: {"r": np.linalg.norm(xh[1] - xh[0])},
                         sweeps=2, k=50.0, tol_cv=1e-6, gtol=1e-7)
    assert res["xh"].shape == (14, 2, 3) and res["xh"].dtype == np.float32
    np.testing.assert_allclose(res["r"], res["s"][:, 0], atol=1e-6)
    np.testing.assert_allclose(res["u"][:7], (path[:, 0] ** 2 - 1.0) ** 2, atol=2e-5)  # the spring is relaxed
    np.testing.assert_allclose(res["lam"][:7, 0], 4.0 * path[:, 0] * (path[:, 0] ** 2 - 1.0), atol=1e-4)
    np.testing.assert_allclose(res["u"][7:][::-1], res["u"][:7], atol=2e-5)  # one branch: no hysteresis
    assert res["ref_u"].shape == (7,) and res["ref_xh"].shape == (7, 2, 3)
    assert res["ref_changed"].tolist() == [0]
    np.testing.assert_allclose(res["ref_r"], path[:, 0], atol=1e-6)
