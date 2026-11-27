"""What the sampler samples: the terminal distribution of Algorithm 18 on the double well, without Monte Carlo.

A sampler with a finite number of steps does not reproduce the data distribution exactly, even with the exact
score. Along the well coordinate one step of Algorithm 18 is a Markov transition,

    y = s_k + tau_k z,          z ~ N(0, 1),      tau_k^2 = lambda^2 (t_k^2 - sigma_k^2),
    s_{k+1} = g_k(y) = y + eta (t_k - sigma_{k+1}) t_k  d/dy ln p_{t_k}(y),

a convolution with a Gaussian followed by a monotone map, so the density of ``s_k`` can be carried from the Gaussian
start to the last step on a grid: :func:`terminal_density` does that by quadrature. Its result is the reference of
every sampling test on this model, in the sense of the paper: "the terminal distribution of independent paths of
this same sampler". A spectator coordinate stays Gaussian, with the variance of :func:`spectator_variance`.

With the Boltz-2 values (``eta = 1.5``, churn 0.8) the sampled wells are narrower and the barrier higher than those
of the data distribution; :class:`SamplerReference` holds both landscapes.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Sequence

import numpy as np

#: the trapezoidal rule; numpy 2 calls it ``trapezoid``, numpy 1.26 (which Boltz 2.2.1 resolves to) ``trapz``
_trapezoid = getattr(np, "trapezoid", None) or np.trapz

from tps_cofolding.diffusion.params import AF3Params, StepSchedule, af3_schedule
from tps_cofolding.backends.toy.double_well import DoubleWell
from tps_cofolding.backends.toy.sampler_core import sigma_ladder

__all__ = ["SamplerReference", "sampler_reference", "spectator_variance", "terminal_density"]


def _steps(params: AF3Params, n_steps: int | Sequence[StepSchedule]) -> list[StepSchedule]:
    if isinstance(n_steps, (int, np.integer)):
        return af3_schedule(params, sigma_ladder(params, int(n_steps)))
    return list(n_steps)


def spectator_variance(model: DoubleWell, params: AF3Params, n_steps: int | Sequence[StepSchedule]) -> float:
    """Variance of a spectator coordinate after the last step (exact: every step is linear for a Gaussian).

    ``V_{k+1} = kappa_k^2 (V_k + tau_k^2)`` with ``kappa_k = 1 - eta (t_k - sigma_{k+1}) t_k / (w + t_k^2)`` and
    ``V_0 = sigma_0^2``.
    """
    steps = _steps(params, n_steps)
    w = model.spectator_variance
    var = steps[0].sigma_tm ** 2
    for sch in steps:
        kappa = 1.0 - params.eta * (sch.t_hat - sch.sigma_t) * sch.t_hat / (w + sch.t_hat ** 2)
        var = kappa * kappa * (var + sch.noise_var)
    return float(var)


def terminal_density(
    model: DoubleWell,
    params: AF3Params,
    n_steps: int | Sequence[StepSchedule],
    *,
    n_grid: int = 4001,
    reach: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Density of the well coordinate after the last step of the base sampler (no bias, score scale 1).

    Returns ``(grid, density)`` on a uniform grid. Each step convolves the density with the Gaussian of the
    injected noise (a discrete convolution on the grid, spectrally accurate while the grid resolves the noise) and
    pushes it through the step map ``g_k`` (inverted by Newton iterations, the density interpolated by a cubic
    spline). ``reach`` is the half-width of the grid in standard deviations of the noised data distribution beyond
    the wells; ``n_grid`` its number of points. The integral of the returned density differs from 1 by the
    quadrature error, which the caller can check.
    """
    from scipy.interpolate import CubicSpline
    from scipy.signal import fftconvolve

    steps = _steps(params, n_steps)
    a, v = model.a, model.variance

    def half_width(sigma: float) -> float:
        return a + reach * sqrt(v + (params.lambda_ * 1.8 * sigma) ** 2 + sigma ** 2)

    r = half_width(steps[0].sigma_tm)
    x = np.linspace(-r, r, int(n_grid))
    s0 = steps[0].sigma_tm
    p = np.exp(-x * x / (2 * s0 * s0)) / sqrt(2 * np.pi * s0 * s0)
    for sch in steps:
        h = x[1] - x[0]
        tau = sqrt(sch.noise_var)
        if tau > 0.0:
            if tau < 2.0 * h:
                raise ValueError(f"grid spacing {h:.3g} does not resolve the noise {tau:.3g}; raise n_grid")
            m = int(np.ceil(8.0 * tau / h))
            kernel = np.exp(-0.5 * (np.arange(-m, m + 1) * h / tau) ** 2) / sqrt(2 * np.pi * tau * tau)
            p_y = np.clip(fftconvolve(p, kernel), 0.0, None) * h
            y = x[0] + h * (np.arange(len(p_y)) - m)
        else:
            p_y, y = p, x
        t, s_next = sch.t_hat, sch.sigma_t
        c = params.eta * (t - s_next) * t
        q = v + t * t

        def g(u: np.ndarray) -> np.ndarray:
            return u + c * (-u + a * np.tanh(a * u / q)) / q

        def dg(u: np.ndarray) -> np.ndarray:
            return 1.0 - c / q + c * a * a / (q * q * np.cosh(a * u / q) ** 2)

        if np.min(dg(y)) <= 0.0:
            raise NotImplementedError(
                f"the step from sigma={sch.sigma_tm:.4g} is not monotone (eta too large for this ladder); "
                "its terminal density is not computed here",
            )
        r_next = min(half_width(s_next), float(g(y[-1])))
        x_next = np.linspace(-r_next, r_next, int(n_grid))
        u = np.interp(x_next, g(y), y)
        for _ in range(6):
            u = u - (g(u) - x_next) / dg(u)
        p = np.clip(CubicSpline(y, p_y)(u), 0.0, None) / dg(u)
        x = x_next
    return x, p


@dataclass(frozen=True)
class SamplerReference:
    """Terminal distribution of the base sampler on the double well, next to the data distribution.

    ``grid`` and ``density`` describe the well coordinate; ``spectator_variance`` the Gaussian of a spectator.
    """

    model: DoubleWell
    grid: np.ndarray
    density: np.ndarray
    spectator_variance: float

    @property
    def mass(self) -> float:
        """Integral of the density; 1 up to the quadrature error."""
        return float(_trapezoid(self.density, self.grid))

    def cdf(self, s) -> np.ndarray:
        """``Pr[well coordinate <= s]`` under the sampler (antiderivative of a cubic spline through the density)."""
        from scipy.interpolate import CubicSpline

        primitive = CubicSpline(self.grid, self.density).antiderivative()
        total = float(primitive(self.grid[-1]))
        clipped = np.clip(np.asarray(s, dtype=float), self.grid[0], self.grid[-1])
        return primitive(clipped) / total

    def interval_probability(self, low: float, high: float) -> float:
        return float(self.cdf(high) - self.cdf(low))

    def basin_populations(self, dividing_surface: float = 0.0) -> tuple[float, float]:
        """Populations of the left and right basins under the sampler."""
        left = float(self.cdf(dividing_surface))
        return left, 1.0 - left

    def barrier_population(self, half_width: float = 0.4) -> float:
        """``Pr[|s| < half_width]`` under the sampler."""
        return self.interval_probability(-half_width, half_width)

    def moment(self, power: int = 2) -> float:
        return float(_trapezoid(self.density * self.grid ** power, self.grid) / self.mass)

    def _minus_log_density(self):
        """Cubic spline through ``-ln p_L`` where the density is positive, and its minimum."""
        from scipy.interpolate import CubicSpline
        from scipy.optimize import minimize_scalar

        keep = self.density > 1e-280 * self.density.max()
        grid = self.grid[keep]
        spline = CubicSpline(grid, -np.log(self.density[keep] / self.mass))
        i = int(np.argmin(spline(grid)))
        low, high = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
        return spline, float(minimize_scalar(spline, bounds=(low, high), method="bounded",
                                             options={"xatol": 1e-12}).fun), (grid[0], grid[-1])

    def landscape(self, s) -> np.ndarray:
        """Landscape of the sampler along the well coordinate, ``-ln p_L(s)`` with its minimum at zero.

        ``inf`` beyond the range on which the density was carried.
        """
        spline, minimum, (low, high) = self._minus_log_density()
        s = np.asarray(s, dtype=float)
        return np.where((s >= low) & (s <= high), spline(np.clip(s, low, high)) - minimum, np.inf)

    @property
    def barrier(self) -> float:
        """Barrier of the sampler's landscape, ``F(0) - min F``, in kT."""
        return float(self.landscape(0.0))

    def binned_landscape(self, edges, *, axis: str = "well") -> np.ndarray:
        """``-ln`` of the sampler's probability of each bin of ``edges`` along one variable, minimum at zero."""
        edges = np.asarray(edges, dtype=float)
        if axis == "well":
            mass = np.diff(self.cdf(edges))
        elif axis == "spectator":
            from scipy.special import ndtr

            mass = np.diff(ndtr(edges / sqrt(self.spectator_variance)))
        else:
            raise ValueError("axis must be 'well' or 'spectator'")
        with np.errstate(divide="ignore"):
            f = -np.log(mass)
        return f - np.min(f[np.isfinite(f)])

    def binned_plane_landscape(self, well_edges, spectator_edges) -> np.ndarray:
        """Landscape of the sampler on bins of the plane (well, spectator), ``(n_well, n_spectator)``, minimum zero.

        The two variables are independent, so the surface is the sum of the two binned profiles.
        """
        return (self.binned_landscape(well_edges)[:, None]
                + self.binned_landscape(spectator_edges, axis="spectator")[None, :])


def sampler_reference(
    model: DoubleWell,
    params: AF3Params,
    n_steps: int | Sequence[StepSchedule],
    *,
    n_grid: int = 4001,
) -> SamplerReference:
    """The terminal distribution of independent generation with ``params`` and ``n_steps`` steps."""
    steps = _steps(params, n_steps)
    grid, density = terminal_density(model, params, steps, n_grid=n_grid)
    return SamplerReference(model=model, grid=grid, density=density,
                            spectator_variance=spectator_variance(model, params, steps))
