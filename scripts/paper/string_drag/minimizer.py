"""Minimum of an energy with two (or more) collective variables held at target values: augmented Lagrangian.

    L(x) = U(x) - sum_i lam_i (s_i(x) - s_i*) + (k / 2) sum_i (s_i(x) - s_i*)^2,    lam_i <- lam_i - k (s_i(x) - s_i*)

At convergence the spring term vanishes, grad U = sum_i lam_i grad s_i, and lam_i = dE*/ds_i* is the force that
holds the system at the target. Nothing here knows about molecules: ``energy`` maps a flat coordinate vector to
(U, gradient), ``cvs`` maps it to (values, Jacobian).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass
class Result:
    x: np.ndarray  # minimizer (flat)
    u: float  # energy without the constraint terms
    s: np.ndarray  # CV values reached
    lam: np.ndarray  # Lagrange multipliers (holding forces)
    k: float  # spring constant at exit
    n_eval: int
    converged: bool
    viol: float  # max |s - target|
    gmax: float  # max |grad L|


def constrained_minimize(energy, cvs, x0, target, *, lam0=None, k=50.0, tol_cv=0.01, gtol=0.05, max_outer=30,
                         max_inner=5000, k_max=1.0e5) -> Result:
    target = np.asarray(target, dtype=float)
    lam = np.zeros_like(target) if lam0 is None else np.array(lam0, dtype=float)
    x = np.array(x0, dtype=float).ravel()
    n_eval = 0
    last = {}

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
    return Result(x=x, u=last["u"], s=np.array(last["s"], dtype=float), lam=lam, k=k, n_eval=n_eval,
                  converged=bool(viol <= tol_cv and ok_inner), viol=viol, gmax=gmax)
