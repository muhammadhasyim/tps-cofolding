"""The band minimizer of scripts/paper/string_drag/exact_band.py on a staircase with a known answer."""
import numpy as np

from scripts.paper.string_drag.exact_band import band_minimize


class Staircase:
    """c(x) = x[0, 0] rounded to 0.1: piecewise constant, as the exact Runs N' Poses score."""

    lig_idx = np.array([0])

    def __init__(self):
        self.n_eval = 0

    def value(self, x, refs=None):
        self.n_eval += 1
        return float(np.round(x[0, 0], 1)), 0

    def normal(self, x, k, h=0.1):
        g = np.zeros_like(x)  # a forward difference over 0.1, as for the real score
        xp = x.copy()
        xp[0, 0] += h
        g[0, 0] = (np.round(xp[0, 0], 1) - np.round(x[0, 0], 1)) / h
        return g

    def watch(self, x, reach=7.5):
        w = np.zeros_like(x)  # the score depends on atom 0 only; atom 1 is "the rest of the protein"
        w[0] = 1.0
        return w

    def pocket(self, x):
        return np.zeros(0, dtype=bool)

    def hold_penalty(self, x, hold, **kw):
        return 0.0, np.zeros_like(x)


def run(target, eps):
    x0 = np.array([[0.6, 0.0, 0.0], [1.0, 1.0, 1.0]])

    def energy(rf):
        return 0.5 * float(rf @ rf), rf.copy()

    def ycv(xh):
        g = np.zeros_like(xh)
        g[0, 1] = 1.0
        return float(xh[0, 1]), g

    return band_minimize(energy, ycv, Staircase(), lambda rf: rf.reshape(2, 3), lambda G: np.asarray(G).ravel(), x0.ravel(),
                         target, eps=eps, gtol=1e-6, tol_u=1e-4, max_outer=60)


def test_target_between_levels_settles_on_the_nearer_level_at_its_lowest_energy():
    r = run((0.33, 0.5), 1e-3)
    x = r.x.reshape(2, 3)
    assert r.s[0] == 0.3  # the nearer level; 0.33 itself is not reachable
    assert abs(x[0, 0] - 0.25) < 0.02  # lowest energy on that level: its lower edge (round(0.25) = 0.3 at the edge)
    assert abs(r.s[1] - 0.5) < 0.01 and r.converged
    assert np.allclose(x[1], 0.0, atol=1e-3)  # the free atom relaxes fully


def test_target_within_a_band_of_a_level_holds_it():
    r = run((0.31, 0.5), 0.02)
    assert r.s[0] == 0.3 and r.viol <= 1.0 and r.converged
