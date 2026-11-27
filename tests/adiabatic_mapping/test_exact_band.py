"""A piecewise-constant score held in a band, on a toy problem with a known answer.

Three "atoms". The score counts how many of five thresholds the x coordinate q of atom 0 has passed,
c = #{i : q > theta_i} / 5 with theta = 1, 2, 3, 4, 5, so c is constant on each interval between thresholds, as the
pocket coverage of a ligand is constant until a residue crosses the cutoff. The smooth variable y is the z
coordinate of atom 2. The energy is a harmonic well centred where c = 0.8.
"""
from __future__ import annotations

import numpy as np
import pytest

from tps_cofolding.adiabatic_mapping.exact_band import (
    BandResult,
    band_minimize,
    drag_band,
    refine_band,
    relax_holding_atoms,
)

THETA = np.arange(1.0, 6.0)
KAPPA = 10.0  # kcal/mol/Å^2
CENTRE = np.array([[4.6, 0.3, -0.2], [1.0, 1.0, 1.0], [0.5, -0.5, 0.2]])


class StepScore:
    """The interface :func:`band_minimize` asks for (``BandScore``)."""

    width = 0.05  # narrow against the spacing of the thresholds: the estimated gradient vanishes inside a level

    def __init__(self):
        self.n_eval = 0

    def pocket(self, x):
        return x[0, 0] > THETA

    def value(self, x, refs=None):
        self.n_eval += 1
        return float(self.pocket(x).mean()), 0

    def normal(self, x, k):
        s = 1.0 / (1.0 + np.exp(-(x[0, 0] - THETA) / self.width))  # each step softened by a logistic
        g = np.zeros_like(x)
        g[0, 0] = (s * (1.0 - s)).sum() / self.width / len(THETA)
        return g

    def watch(self, x, reach=7.5):
        w = np.zeros_like(x)
        w[0] = 1.0
        return w

    def hold_penalty(self, x, hold, *, k=1000.0, margin=0.05):
        v, g = 0.0, np.zeros_like(x)
        for i, sgn in hold.items():
            viol = (THETA[i] + margin - x[0, 0]) if sgn > 0 else (x[0, 0] - (THETA[i] - margin))
            if viol > 0:
                v += 0.5 * k * viol * viol
                g[0, 0] += -k * viol if sgn > 0 else k * viol
        return v, g


def energy(r):
    d = r - CENTRE.ravel()
    return 0.5 * KAPPA * float(d @ d), KAPPA * d


def ycv(xh):
    g = np.zeros_like(xh)
    g[2, 2] = 1.0
    return float(xh[2, 2]), g


def to_heavy(r):
    return r.reshape(3, 3)


def from_heavy_grad(g):
    return np.asarray(g).ravel()


def start(q: float) -> np.ndarray:
    x = CENTRE.copy()
    x[0, 0] = q
    return x.ravel()


def solve(q0: float, target, **kw):
    return band_minimize(energy, ycv, StepScore(), to_heavy, from_heavy_grad, start(q0), target, eps=1e-3, **kw)


def test_holds_the_level_it_is_on_against_the_energy():
    """Started at c = 0.4 (2 < q < 3) and asked to stay there, the system moves toward the well only as far as
    the next threshold (held 0.05 inside it by the working set), while y takes its target and the rest relaxes."""
    r = solve(2.5, (0.4, 1.0))
    xh = to_heavy(r.x)
    assert r.converged
    assert r.s[0] == pytest.approx(0.4) and r.s[1] == pytest.approx(1.0, abs=0.01)
    assert 2.9 < xh[0, 0] < 3.0
    np.testing.assert_allclose(xh[1], CENTRE[1], atol=0.02)
    expected = 0.5 * KAPPA * ((xh[0, 0] - CENTRE[0, 0]) ** 2 + (1.0 - CENTRE[2, 2]) ** 2)
    assert r.u == pytest.approx(expected, abs=0.05)
    # the multiplier of y is the slope of the energy along y: dE*/dy = kappa (y* - centre)
    assert r.lam[1] == pytest.approx(KAPPA * (1.0 - CENTRE[2, 2]), abs=0.5)


def test_moves_to_a_target_level_and_relaxes_inside_it():
    """Asked for c = 0.8 from c = 0.4, the system crosses two thresholds and ends near the bottom of the well,
    which lies inside the target level."""
    r = solve(2.5, (0.8, 0.2))
    assert r.converged and r.viol <= 1.0
    assert r.s[0] == pytest.approx(0.8)
    assert to_heavy(r.x)[0, 0] == pytest.approx(CENTRE[0, 0], abs=0.1)
    assert r.u == pytest.approx(0.0, abs=0.05)


def test_a_target_between_two_levels_settles_on_the_nearer_one():
    """No structure has c = 0.47; the violation is least on the level 0.4, and the result says that the band
    was not met (viol is the violation in units of the half-width)."""
    r = solve(2.5, (0.47, 0.2))
    assert r.converged  # a stationary point of the penalty problem
    assert r.s[0] == pytest.approx(0.4)
    assert r.viol == pytest.approx((0.07 - 1e-3) / 1e-3, rel=1e-6)


def test_relax_holding_atoms_has_its_closed_form():
    """Harmonic well of stiffness kappa centred at c, atom 0 held at its start x0 with stiffness k: the held
    atom ends at (kappa c + k x0) / (kappa + k), the others at the centre."""
    r0 = start(2.5) + 0.3
    x = to_heavy(relax_holding_atoms(energy, to_heavy, from_heavy_grad, np.array([0]), r0, k=50.0, gtol=1e-8))
    np.testing.assert_allclose(x[0], (KAPPA * CENTRE[0] + 50.0 * to_heavy(r0)[0]) / (KAPPA + 50.0), atol=1e-6)
    np.testing.assert_allclose(x[1:], CENTRE[1:], atol=1e-6)


def test_drag_band_records_the_walk_out_and_back():
    score = StepScore()

    def point(r, target, lam0):
        return band_minimize(energy, ycv, score, to_heavy, from_heavy_grad, r, target, eps=1e-3, lam0=lam0)

    path = np.array([[0.4, 0.2], [0.6, 0.2], [0.8, 0.2]])
    rec = drag_band(point, path, start(2.5), observe=lambda r: {"q": r[0]})
    assert rec["leg"].tolist() == [0, 0, 0, 1, 1, 1] and rec["index"].tolist() == [0, 1, 2, 2, 1, 0]
    assert rec["s"].shape == (6, 2) and rec["lam"].shape == (6, 2) and rec["x"].shape == (6, 9)
    np.testing.assert_allclose(rec["x"][:, 0], rec["q"])
    np.testing.assert_allclose(rec["s"][:, 1], 0.2, atol=0.01)
    assert rec["s"][0, 0] == pytest.approx(0.4) and rec["s"][1, 0] == pytest.approx(0.6)
    assert (np.diff(rec["u"][:4]) < 0).all()  # each step toward the well lowers the energy
    assert set(np.round(rec["s"][:, 0], 6)) <= {0.4, 0.6, 0.8}  # the score only ever sits on its levels
    # wherever the band was not met, viol says so
    missed = np.abs(rec["s"][:, 0] - path[rec["index"], 0]) > 1e-3
    assert ((rec["viol"] > 1.0) == missed).all()


def test_refine_band_keeps_converged_results_that_are_lower():
    """With a ``point`` whose answer depends on the target alone, every point stored too high is replaced,
    and a result that did not converge never is."""
    path = np.array([[0.2, 0.0], [0.4, 0.0], [0.6, 0.0], [0.8, 0.0]])
    true_u = {0.2: 3.0, 0.4: 1.0, 0.6: 2.0, 0.8: 0.5}

    def point(r, target, lam0):
        c = float(target[0])
        return BandResult(x=np.full(3, c), u=true_u[c], s=np.array(target, dtype=float), lam=np.array([c, 0.0]), viol=0.0,
                          gmax=0.0, n_eval=1, converged=c != 0.6, ref=0, outer=1)

    u0 = np.array([3.0, 1.5, 2.7, 0.5])  # points 1 and 2 stored too high; point 2 does not converge
    x, u, lam, s, changed = refine_band(point, path, np.zeros((4, 3)), u0, np.zeros((4, 2)), path.copy(), max_sweeps=3)
    assert changed == [1, 0]
    np.testing.assert_allclose(u, [3.0, 1.0, 2.7, 0.5])
    np.testing.assert_allclose(x[1], 0.4)
    np.testing.assert_allclose(lam[1], [0.4, 0.0])
    np.testing.assert_allclose(x[2], 0.0)
