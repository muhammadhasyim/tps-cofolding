#!/usr/bin/env python
"""Predicted laws of coverage and free-energy error, and the per-method constants (paper, Supplementary Text S6).

Coverage law (independent sampling). With ``nu(f)`` the fraction of the support whose free energy lies below
``f`` (in kBT, normalized so that ``exp(-F_b)`` are bin probabilities), ``n`` independent samples visit

    C(n) = E_Z[ nu(ln n + Z) ],            Z ~ standard Gumbel,

exactly for a Poisson number of samples and to ``O(n p_b^2)`` for a fixed one.

Error law (independent sampling). On the bins ``Omega`` that the reference resolves, with
``v_b = sum_j K_bj^2 c_j / (sum_j K_bj c_j)^2`` from the ``N_ref`` reference counts ``c_j`` smoothed by ``K``,

    eps^2(n) = mean_Omega(v_b) * (N_ref / n + 1).

Two-term law (any sampler with a spectral gap, after its bias is frozen):

    eps^2(n) = A1 / n^2 + A2 / n + eps_ref^2,

fitted by non-negative least squares; ``A2 / (mean(v_b) N_ref)`` is the variance inflation of a method relative to
independent sampling.

This module holds the laws and the fits; ``main`` applies them to the outputs of ``convergence_agnostic``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _normalized(f: np.ndarray) -> np.ndarray:
    """Shift free energies so that ``sum(exp(-f)) == 1``."""
    from scipy.special import logsumexp

    return f + logsumexp(-f)


def density_of_states(free_energy: np.ndarray) -> np.ndarray:
    """Sorted free energies of the support (kBT); ``nu(f)`` is ``searchsorted(sorted, f) / len``."""
    f = np.asarray(free_energy, dtype=float).ravel()
    f = f[np.isfinite(f)]
    if f.size == 0:
        raise ValueError("empty support")
    return np.sort(f)


def coverage_law(free_energy: np.ndarray, n: np.ndarray | float, *, normalize: bool = True) -> np.ndarray:
    """``C(n) = E_Z[nu(ln n + Z)]`` for the support bins with free energies ``free_energy`` (kBT).

    With ``normalize`` the free energies are shifted so that ``sum exp(-F_b) = 1`` (bin probabilities). The
    Gumbel expectation is exact: bin ``b`` is visited with probability ``1 - exp(-n exp(-F_b))``, and ``C`` is
    the mean of that over the support.
    """
    f = np.asarray(free_energy, dtype=float).ravel()
    f = f[np.isfinite(f)]
    if normalize:
        f = _normalized(f)
    n_arr = np.atleast_1d(np.asarray(n, dtype=float))
    p = np.exp(-f)
    out = np.array([float(np.mean(-np.expm1(-m * p))) for m in n_arr])
    return out if np.ndim(n) else out[:1].reshape(())


def coverage_law_gumbel(free_energy: np.ndarray, n: np.ndarray | float, *, n_quad: int = 4001) -> np.ndarray:
    """``E_Z[nu(ln n + Z)]`` evaluated by quadrature over the Gumbel density (a check on :func:`coverage_law`)."""
    f = _normalized(density_of_states(free_energy))
    z = np.linspace(-6.0, 30.0, n_quad)
    dens = np.exp(-(z + np.exp(-z)))
    dz = z[1] - z[0]
    n_arr = np.atleast_1d(np.asarray(n, dtype=float))
    out = []
    for m in n_arr:
        nu = np.searchsorted(f, np.log(m) + z, side="left") / f.size
        out.append(float(np.sum(nu * dens) * dz))
    out = np.asarray(out)
    return out if np.ndim(n) else out[:1].reshape(())


def effective_exponent(n: np.ndarray, coverage: np.ndarray) -> np.ndarray:
    """Local exponent ``d ln C / d ln n`` (central differences on a log grid)."""
    ln_n = np.log(np.asarray(n, dtype=float))
    ln_c = np.log(np.clip(np.asarray(coverage, dtype=float), 1e-300, None))
    return np.gradient(ln_c, ln_n)


def smoothed_log_variance(counts: np.ndarray, sigma_bins: float) -> np.ndarray:
    """``v_b = sum_j K_bj^2 c_j / (sum_j K_bj c_j)^2`` on a 2-D grid with a Gaussian kernel of ``sigma_bins``.

    The kernel is the discrete one of ``scipy.ndimage.gaussian_filter`` (``truncate=4``, ``mode='constant'``), the
    smoothing of the error metric, so ``v_b`` is the delta-method variance of ``ln h_b`` for Poisson counts.
    """
    from scipy.ndimage import correlate1d

    c = np.asarray(counts, dtype=float)
    radius = int(4.0 * float(sigma_bins) + 0.5)
    x = np.arange(-radius, radius + 1, dtype=float)
    phi = np.exp(-0.5 * x ** 2 / float(sigma_bins) ** 2)
    phi /= phi.sum()
    k1, k2 = c, c
    for axis in range(c.ndim):
        k1 = correlate1d(k1, phi, axis=axis, mode="constant")
        k2 = correlate1d(k2, phi ** 2, axis=axis, mode="constant")
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(k1 > 0, k2 / k1 ** 2, np.inf)


def error_law(v_mean: float, n_ref: float, n: np.ndarray | float) -> np.ndarray:
    """``eps(n) = sqrt(v_mean * (n_ref / n + 1))`` (kBT)."""
    n_arr = np.asarray(n, dtype=float)
    return np.sqrt(v_mean * (n_ref / n_arr + 1.0))


@dataclass(frozen=True)
class TwoTermFit:
    a1: float
    a2: float
    floor: float
    rss: float

    def predict(self, n: np.ndarray) -> np.ndarray:
        n = np.asarray(n, dtype=float)
        return np.sqrt(self.a1 / n ** 2 + self.a2 / n + self.floor)


def fit_two_term(n: np.ndarray, eps: np.ndarray, *, floor: float | None = None) -> TwoTermFit:
    """Non-negative least squares for ``eps^2 = A1/n^2 + A2/n + floor`` (``floor`` fixed when given).

    The squared errors are fitted with weights ``1/eps^2``, i.e. in relative terms, so that the late, small
    errors that carry ``A2`` are not swamped by the transient.
    """
    from scipy.optimize import nnls

    n = np.asarray(n, dtype=float)
    e2 = np.asarray(eps, dtype=float) ** 2
    ok = np.isfinite(n) & np.isfinite(e2) & (n > 0) & (e2 > 0)
    n, e2 = n[ok], e2[ok]
    if n.size < 3:
        raise ValueError("need at least three points")
    w = 1.0 / e2
    cols = [1.0 / n ** 2, 1.0 / n]
    target = e2.copy()
    if floor is None:
        cols.append(np.ones_like(n))
    else:
        target = target - float(floor)
    a = np.stack(cols, axis=1) * w[:, None]
    coef, _ = nnls(a, target * w)
    fl = float(coef[2]) if floor is None else float(floor)
    resid = (np.stack(cols, axis=1) @ coef - target) * w
    return TwoTermFit(a1=float(coef[0]), a2=float(coef[1]), floor=fl, rss=float(resid @ resid))


def variance_inflation(fit: TwoTermFit, v_mean: float, n_ref: float) -> float:
    """``A2`` relative to independent sampling, whose ``A2`` is ``v_mean * n_ref`` by the error law."""
    return fit.a2 / (v_mean * n_ref)


def biased_coverage_limits(free_energy: np.ndarray, n: np.ndarray, *, biasfactor: float,
                           barrier_kbt: float) -> np.ndarray:
    """Stationary coverage of a converged well-tempered bias (Supplementary Text S6).

    Below the saturation level ``barrier / (1 - 1/gamma)`` the biased free energy is ``F / gamma``; above it,
    ``F - barrier``. Coverage is the coverage law applied to that surface (renormalized).
    """
    f = _normalized(density_of_states(free_energy))
    kappa = 1.0 - 1.0 / float(biasfactor)
    f_sat = float(barrier_kbt) / kappa
    fb = np.where(f < f_sat, f / float(biasfactor), f - float(barrier_kbt))
    return coverage_law(fb, n)
