"""The constrained minimizer on energies and collective variables with known answers."""
from __future__ import annotations

import numpy as np
import pytest

from tps_cofolding.adiabatic_mapping.minimizer import constrained_minimize

A = np.array([[4.0, 1.0, 0.0], [1.0, 3.0, 0.5], [0.0, 0.5, 2.0]])
B = np.array([1.0, -2.0, 0.5])
C = np.array([1.0, 2.0, -1.0])


def bowl(x):
    """U = x.A.x / 2 - b.x."""
    return 0.5 * x @ A @ x - B @ x, A @ x - B


def linear(x):
    return np.array([C @ x]), C[None, :]


def bowl_on_plane(t: float):
    """Closed form of min U subject to c.x = t: x = A^-1 (b + lam c), lam = (t - c.A^-1 b) / (c.A^-1 c)."""
    ainv = np.linalg.inv(A)
    lam = (t - C @ ainv @ B) / (C @ ainv @ C)
    x = ainv @ (B + lam * C)
    return x, bowl(x)[0], lam


@pytest.mark.parametrize("t", [-1.5, 0.0, 2.0])
def test_quadratic_bowl_with_a_linear_constraint_has_its_closed_form(t):
    x, u, lam = bowl_on_plane(t)
    r = constrained_minimize(bowl, linear, np.zeros(3), [t], k=50.0, tol_cv=1e-7, gtol=1e-7)
    assert r.converged
    assert r.viol <= 1e-7
    np.testing.assert_allclose(r.x, x, atol=1e-6)
    assert r.u == pytest.approx(u, abs=1e-6)
    np.testing.assert_allclose(r.lam, [lam], atol=1e-5)
    np.testing.assert_allclose(r.s, [t], atol=1e-7)


def test_multiplier_is_the_derivative_of_the_constrained_minimum():
    """lam = dE*/ds*: here against the analytic E*(t), whose derivative is lam(t)."""
    h = 1e-4
    slope = (bowl_on_plane(0.7 + h)[1] - bowl_on_plane(0.7 - h)[1]) / (2 * h)
    r = constrained_minimize(bowl, linear, np.zeros(3), [0.7], tol_cv=1e-7, gtol=1e-7)
    assert r.lam[0] == pytest.approx(slope, abs=1e-5)


def ring(x):
    """A tilted trough: U = (|x|^2 - 4)^2 / 4 + x_0; on the circle |x| = s it is lowest at x = (-s, 0)."""
    r2 = x @ x
    return 0.25 * (r2 - 4.0) ** 2 + x[0], (r2 - 4.0) * x + np.array([1.0, 0.0])


def radius(x):
    r = np.linalg.norm(x)
    return np.array([r]), (x / r)[None, :]


def test_nonlinear_constraint_and_its_multiplier():
    """With the radius held at s the minimum is at (-s, 0) and E*(s) = (s^2 - 4)^2 / 4 - s, so
    dE*/ds = s (s^2 - 4) - 1."""
    for s in (1.5, 2.0, 2.6):
        r = constrained_minimize(ring, radius, np.array([-1.0, 0.3]), [s], tol_cv=1e-7, gtol=1e-7)
        assert r.converged
        np.testing.assert_allclose(r.x, [-s, 0.0], atol=1e-5)
        assert r.u == pytest.approx(0.25 * (s * s - 4.0) ** 2 - s, abs=1e-5)
        assert r.lam[0] == pytest.approx(s * (s * s - 4.0) - 1.0, abs=1e-4)


def test_two_constraints_at_once():
    def cvs(x):
        return np.array([x[0] + x[1], x[2]]), np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])

    target = np.array([0.3, -0.4])
    r = constrained_minimize(bowl, cvs, np.ones(3), target, tol_cv=1e-7, gtol=1e-7)
    # stationarity: grad U = sum_i lam_i grad s_i
    np.testing.assert_allclose(bowl(r.x)[1], r.lam @ cvs(r.x)[1], atol=1e-6)
    np.testing.assert_allclose(r.s, target, atol=1e-7)
    # and the answer from the linear system [A  -J^T; J  0] [x; lam] = [b; target]
    J = cvs(r.x)[1]
    sol = np.linalg.solve(np.block([[A, -J.T], [J, np.zeros((2, 2))]]), np.concatenate([B, target]))
    np.testing.assert_allclose(r.x, sol[:3], atol=1e-6)
    np.testing.assert_allclose(r.lam, sol[3:], atol=1e-5)


def test_multipliers_of_a_neighbouring_target_save_work():
    cold = constrained_minimize(bowl, linear, np.zeros(3), [1.0], tol_cv=1e-7, gtol=1e-7)
    warm = constrained_minimize(bowl, linear, cold.x, [1.01], lam0=cold.lam, tol_cv=1e-7, gtol=1e-7)
    again = constrained_minimize(bowl, linear, np.zeros(3), [1.01], tol_cv=1e-7, gtol=1e-7)
    np.testing.assert_allclose(warm.x, again.x, atol=1e-6)
    assert warm.n_eval < again.n_eval


def test_a_soft_spring_is_stiffened_until_the_target_is_met():
    """One multiplier update per outer iteration cannot meet a tight tolerance with a weak spring on a stiff
    energy; the spring constant is then raised."""
    def stiff(x):
        return 500.0 * x @ x, 1000.0 * x

    r = constrained_minimize(stiff, lambda x: (np.array([x[0]]), np.array([[1.0, 0.0]])), np.zeros(2), [1.0],
                             k=1.0, tol_cv=1e-6, gtol=1e-9, max_outer=30)
    assert r.k > 1.0
    assert r.viol <= 1e-6
    assert r.lam[0] == pytest.approx(1000.0, rel=1e-4)  # dE*/ds = 1000 s at s = 1


def test_reports_failure_when_the_outer_loop_is_cut_short():
    r = constrained_minimize(bowl, linear, np.zeros(3), [5.0], k=0.01, tol_cv=1e-10, gtol=1e-10, max_outer=1, k_max=0.01)
    assert not r.converged
    assert r.viol > 1e-10
