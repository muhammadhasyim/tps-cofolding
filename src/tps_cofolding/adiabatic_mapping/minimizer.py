"""Minimum of an energy with collective variables held at target values: the augmented Lagrangian.

With energy U(x), collective variables s_i(x) and targets s_i*, each outer iteration minimizes

    L(x) = U(x) - sum_i lam_i (s_i(x) - s_i*) + (k / 2) sum_i (s_i(x) - s_i*)^2

over x (L-BFGS-B) and then updates the multipliers,

    lam_i <- lam_i - k (s_i(x) - s_i*).

At convergence the spring term vanishes, grad U = sum_i lam_i grad s_i, and lam_i = dE*/ds_i*, the derivative of
the constrained minimum energy E* with respect to the target: the force that holds the system there. Nothing here
knows about molecules: ``energy`` maps a flat coordinate vector to (U, gradient), ``cvs`` maps it to (values,
Jacobian). Units are those of the two callables (kcal/mol and Å in the rest of this package, so k is in kcal/mol
per squared CV unit).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

Energy = Callable[[np.ndarray], tuple[float, np.ndarray]]
CVs = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


@dataclass
class ConstrainedMinimum:
    """Result of :func:`constrained_minimize`."""

    x: np.ndarray  # minimizer (flat)
    u: float  # energy without the constraint terms
    s: np.ndarray  # CV values reached
    lam: np.ndarray  # Lagrange multipliers (holding forces)
    k: float  # spring constant at exit
    n_eval: int  # evaluations of the energy
    converged: bool  # CVs within tol_cv and the inner minimization within 10 gtol
    viol: float  # max |s - target|
    gmax: float  # max |grad L|


def constrained_minimize(energy: Energy, cvs: CVs, x0: np.ndarray, target: np.ndarray, *,
                         lam0: np.ndarray | None = None, k: float = 50.0, tol_cv: float = 0.01, gtol: float = 0.05,
                         max_outer: int = 30, max_inner: int = 5000, k_max: float = 1.0e5) -> ConstrainedMinimum:
    """Minimize ``energy`` from ``x0`` with ``cvs`` held at ``target``.

    Parameters
    ----------
    energy
        ``x (n,) -> (U, dU/dx (n,))``.
    cvs
        ``x (n,) -> (s (m,), ds/dx (m, n))``.
    x0, target
        Starting point (any shape, flattened) and the m target values.
    lam0
        Starting multipliers (zeros by default); those of a neighbouring target are a good start.
    k
        Spring constant. It is multiplied by 4 (up to ``k_max``) after an outer iteration that did not reduce the
        largest violation to a quarter of the previous one.
    tol_cv
        The outer loop stops when max |s - target| is below it.
    gtol
        Projected-gradient tolerance of each inner L-BFGS-B minimization (20 correction pairs, no stop on the
        decrease of the function), at most ``max_inner`` iterations and four times as many evaluations.
    max_outer
        Limit on multiplier updates.
    """
    target = np.asarray(target, dtype=float)
    lam = np.zeros_like(target) if lam0 is None else np.array(lam0, dtype=float)
    x = np.array(x0, dtype=float).ravel()
    n_eval = 0
    last: dict = {}

    def lag(xf, lam, k):
        nonlocal n_eval
        n_eval += 1
        u, g = energy(xf)
        s, jac = cvs(xf)
        c = s - target
        last.update(u=float(u), s=s, g=g, jac=jac)
        return float(u) - lam @ c + 0.5 * k * (c @ c), np.asarray(g, dtype=float).ravel() + jac.T @ (k * c - lam)

    viol_prev = np.inf
    ok_inner = False
    gmax = np.inf
    for _ in range(max_outer):
        res = minimize(lag, x, args=(lam, k), jac=True, method="L-BFGS-B",
                       options={"maxiter": max_inner, "maxfun": 4 * max_inner, "gtol": gtol, "ftol": 0.0, "maxcor": 20})
        x = res.x
        _, grad = lag(x, lam, k)  # refresh ``last`` at the returned point
        gmax = float(np.abs(grad).max())
        ok_inner = gmax <= 10.0 * gtol
        c = last["s"] - target
        viol = float(np.abs(c).max())
        lam = lam - k * c
        if viol <= tol_cv:
            break
        if viol > 0.25 * viol_prev and k < k_max:
            k *= 4.0
        viol_prev = viol
    return ConstrainedMinimum(x=x, u=last["u"], s=np.array(last["s"], dtype=float), lam=lam, k=k, n_eval=n_eval,
                              converged=bool(viol <= tol_cv and ok_inner), viol=viol, gmax=gmax)
