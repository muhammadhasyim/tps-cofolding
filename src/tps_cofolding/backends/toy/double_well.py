"""The analytic double well: a two-Gaussian mixture whose score is known at every noise level.

The model
---------
One coordinate ``s`` carries the double well. Its data distribution is an equal mixture of two Gaussians,

    p(s) = 1/2 N(s; -a, v) + 1/2 N(s; +a, v),

with the wells at ``s = -a`` and ``s = +a`` and the width ``sqrt(v)`` (the paper uses ``a = 2``, ``v = 1/2``).
Adding Gaussian noise of standard deviation ``sigma`` widens each component to the variance ``q = v + sigma^2``
and leaves the form of the density unchanged, so that at every noise level

    p_sigma(s)        = (2 pi q)^(-1/2) exp(-(s^2 + a^2) / 2q) cosh(a s / q),
    d/ds ln p_sigma   = (-s + a tanh(a s / q)) / q                       (the score),
    D(s, sigma)       = s + sigma^2 d/ds ln p_sigma
                      = (v / q) s + (a sigma^2 / q) tanh(a s / q)          (the denoiser, E[data | noised]).

The slope of the score at ``s = 0`` is ``(a^2 - q) / q^2``: one attractor at the origin while ``q > a^2``, two wells
once the noise has dropped below ``sigma^2 = a^2 - v``.

Every other internal coordinate ``y`` is a spectator with the Gaussian data distribution ``N(0, w)`` (``w`` is
``spectator_variance``), for which ``D(y, sigma) = y w / (w + sigma^2)``. Spectators are independent of ``s`` and
of each other; they are there so that a run has a second collective variable and a plane to draw.

All quantities are dimensionless: lengths are in the unit in which ``a`` and ``sqrt(v)`` are given, and the
landscape ``F(s) = -ln p(s)`` is in units of kT of the model, like the landscapes the package reports.

Atoms
-----
The package's sampler moves atoms in three dimensions and removes their centre before every step. The model is
therefore written on ``n_atoms >= 2`` atoms, and its coordinates are the ``3 (n_atoms - 1)`` components of the
orthonormal relative vectors ``u_m = sum_i H[m, i] x_i`` (``H`` is the Helmert matrix; for two atoms
``u_0 = (x_1 - x_0) / sqrt(2)``). The well coordinate is ``s = u_0 . e_x`` and the first spectator is
``y = u_0 . e_y``. The centre of the atoms carries no density: the denoiser returns it unchanged, which makes the
model invariant to translations. Because ``H`` has orthonormal rows, independent noise of variance ``tau^2`` on
every Cartesian component is independent noise of variance ``tau^2`` on every relative component, so along ``s`` the
sampler is exactly the one-dimensional Algorithm 18 of the paper.

The well lies along a fixed axis, so the model is not invariant to rotations and the sampler core of this backend
asks Algorithm 18 for the identity frame in place of the random rotation it draws for a molecule.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import erf, log, pi, sqrt

import numpy as np
import torch

__all__ = ["DoubleWell", "helmert"]


def helmert(n_atoms: int) -> np.ndarray:
    """``(n_atoms - 1, n_atoms)`` matrix with orthonormal rows that are orthogonal to ``(1, ..., 1)``.

    Row ``m`` is the normalised difference between atom ``m + 1`` and the centre of atoms ``0 .. m``; row 0 is
    ``(-1, 1, 0, ...) / sqrt(2)``.
    """
    n = int(n_atoms)
    if n < 2:
        raise ValueError(f"the double well needs at least two atoms (the sampler removes the centre); got {n}")
    h = np.zeros((n - 1, n))
    for m in range(n - 1):
        h[m, : m + 1] = -1.0 / (m + 1)
        h[m, m + 1] = 1.0
        h[m] /= np.linalg.norm(h[m])
    return h


@dataclass(frozen=True)
class DoubleWell:
    """Parameters and closed forms of the two-Gaussian double well.

    ``a`` is half the distance between the wells, ``variance`` the variance ``v`` of each well and
    ``spectator_variance`` the variance ``w`` of every other internal coordinate.
    """

    a: float = 2.0
    variance: float = 0.5
    spectator_variance: float = 0.5
    n_atoms: int = 2

    def __post_init__(self) -> None:
        if self.a < 0 or self.variance <= 0 or self.spectator_variance <= 0:
            raise ValueError("a must be non-negative and both variances positive")
        if int(self.n_atoms) < 2:
            raise ValueError("the double well needs at least two atoms (the sampler removes the centre)")

    # ---- the well coordinate, in closed form (numpy; any array shape) -------------------------------------------

    def log_density(self, s, sigma: float = 0.0) -> np.ndarray:
        """``ln p_sigma(s)`` of the well coordinate at noise level ``sigma`` (the data density at ``sigma = 0``)."""
        s = np.asarray(s, dtype=float)
        q = self.variance + float(sigma) ** 2
        return (np.logaddexp(-((s - self.a) ** 2) / (2 * q), -((s + self.a) ** 2) / (2 * q))
                - log(2.0) - 0.5 * log(2 * pi * q))

    def score(self, s, sigma: float = 0.0) -> np.ndarray:
        """``d/ds ln p_sigma(s) = (-s + a tanh(a s / q)) / q`` with ``q = v + sigma^2``."""
        s = np.asarray(s, dtype=float)
        q = self.variance + float(sigma) ** 2
        return (-s + self.a * np.tanh(self.a * s / q)) / q

    def denoiser(self, s, sigma: float) -> np.ndarray:
        """``D(s, sigma) = s + sigma^2 score = (v / q) s + (a sigma^2 / q) tanh(a s / q)``."""
        s = np.asarray(s, dtype=float)
        q = self.variance + float(sigma) ** 2
        return (self.variance / q) * s + (self.a * float(sigma) ** 2 / q) * np.tanh(self.a * s / q)

    def landscape(self, s, *, zero: str = "minimum") -> np.ndarray:
        """The exact landscape ``F(s) = -ln p(s)`` of the data distribution.

        ``zero="minimum"`` shifts it to zero at its lowest point over the real line (the convention of
        :func:`tps_cofolding.analysis.surface` on its own grid); ``zero="none"`` returns ``-ln p(s)`` as it is.
        """
        f = -self.log_density(s)
        if zero == "none":
            return f
        if zero != "minimum":
            raise ValueError("zero must be 'minimum' or 'none'")
        return f - self.landscape_minimum

    @property
    def well_position(self) -> float:
        """The positive root of ``s = a tanh(a s / v)``: the bottom of the right well (slightly inside ``a``)."""
        s = self.a
        for _ in range(200):
            s = self.a * float(np.tanh(self.a * s / self.variance))
        return s

    @property
    def landscape_minimum(self) -> float:
        """``min_s -ln p(s)``."""
        return float(-self.log_density(self.well_position))

    @property
    def barrier(self) -> float:
        """Height of the barrier, ``F(0) - min F``, in kT."""
        return float(-self.log_density(0.0)) - self.landscape_minimum

    def spectator_landscape(self, y, *, zero: str = "minimum") -> np.ndarray:
        """``-ln N(y; 0, w)`` of one spectator coordinate, zero at ``y = 0`` by default."""
        y = np.asarray(y, dtype=float)
        f = y * y / (2 * self.spectator_variance)
        return f if zero == "minimum" else f + 0.5 * log(2 * pi * self.spectator_variance)

    def plane_landscape(self, s, y) -> np.ndarray:
        """Exact landscape on the plane (well coordinate, first spectator), zero at its minimum."""
        return self.landscape(s) + self.spectator_landscape(y)

    def cdf(self, s) -> np.ndarray:
        """``Pr[well coordinate <= s]`` under the data distribution."""
        s = np.asarray(s, dtype=float)
        z = np.vectorize(lambda t: 0.5 * (1.0 + erf(t / sqrt(2.0))))
        sd = sqrt(self.variance)
        return 0.5 * z((s - self.a) / sd) + 0.5 * z((s + self.a) / sd)

    def interval_probability(self, low: float, high: float) -> float:
        """``Pr[low < s < high]`` under the data distribution."""
        return float(self.cdf(high) - self.cdf(low))

    def basin_populations(self, dividing_surface: float = 0.0) -> tuple[float, float]:
        """Exact populations of the left and right basins, ``(Pr[s < s*], Pr[s > s*])``; ``(1/2, 1/2)`` at 0."""
        left = float(self.cdf(dividing_surface))
        return left, 1.0 - left

    def barrier_population(self, half_width: float = 0.4) -> float:
        """``Pr[|s| < half_width]``: the share of samples on the barrier (the paper uses 0.4)."""
        return self.interval_probability(-half_width, half_width)

    def second_moment(self) -> float:
        """``E[s^2] = a^2 + v``."""
        return self.a ** 2 + self.variance

    # ---- atoms ------------------------------------------------------------------------------------------------------

    def helmert(self, *, dtype: torch.dtype = torch.float64, device: torch.device | str | None = None) -> torch.Tensor:
        return torch.as_tensor(helmert(self.n_atoms), dtype=dtype, device=device)

    def internal(self, x: torch.Tensor) -> torch.Tensor:
        """Relative coordinates ``u = H x`` of atoms ``x`` with shape ``(..., n_atoms, 3)``: ``(..., n_atoms - 1, 3)``."""
        h = self.helmert(dtype=x.dtype, device=x.device)
        return torch.einsum("mi,...id->...md", h, x)

    def atoms_from_internal(self, u: torch.Tensor) -> torch.Tensor:
        """Centred atoms ``x = H^T u`` with relative coordinates ``u``."""
        h = self.helmert(dtype=u.dtype, device=u.device)
        return torch.einsum("mi,...md->...id", h, u)

    def well_coordinate(self, x: torch.Tensor) -> torch.Tensor:
        """``s = u_0 . e_x`` of atoms ``(..., n_atoms, 3)``."""
        return self.internal(x)[..., 0, 0]

    def spectator_coordinate(self, x: torch.Tensor) -> torch.Tensor:
        """``y = u_0 . e_y`` of atoms ``(..., n_atoms, 3)``."""
        return self.internal(x)[..., 0, 1]

    def score_atoms(self, x: torch.Tensor, sigma) -> torch.Tensor:
        """Gradient of ``ln p_sigma`` with respect to the atoms, ``(B, n_atoms, 3)``; ``sigma`` a float or ``(B,)``.

        The gradient has no component along a uniform translation of the atoms.
        """
        b = int(x.shape[0])
        sig = torch.as_tensor(sigma, dtype=x.dtype, device=x.device).reshape(-1)
        if sig.numel() == 1:
            sig = sig.expand(b)
        sig2 = (sig * sig).view(b, 1, 1)
        u = self.internal(x)
        grad = -u / (self.spectator_variance + sig2)
        q = self.variance + sig2[:, 0, 0]
        s = u[:, 0, 0]
        grad_s = (-s + self.a * torch.tanh(self.a * s / q)) / q
        grad = torch.cat([torch.cat([grad_s.view(b, 1, 1), grad[:, :1, 1:]], dim=2), grad[:, 1:]], dim=1)
        return self.atoms_from_internal(grad)

    def denoise_atoms(self, x: torch.Tensor, sigma) -> torch.Tensor:
        """The denoiser on atoms, ``D(x, sigma) = x + sigma^2 grad ln p_sigma(x)``; the centre is returned unchanged."""
        b = int(x.shape[0])
        sig = torch.as_tensor(sigma, dtype=x.dtype, device=x.device).reshape(-1)
        if sig.numel() == 1:
            sig = sig.expand(b)
        return x + (sig * sig).view(b, 1, 1) * self.score_atoms(x, sig)

    def sample_atoms(self, n: int, *, generator: torch.Generator | None = None,
                     dtype: torch.dtype = torch.float64) -> torch.Tensor:
        """``n`` exact draws of the data distribution as centred atoms ``(n, n_atoms, 3)`` (no sampler involved)."""
        u = torch.randn((int(n), self.n_atoms - 1, 3), generator=generator, dtype=dtype) * sqrt(self.spectator_variance)
        sign = torch.where(torch.rand(int(n), generator=generator, dtype=dtype) < 0.5, -1.0, 1.0).to(dtype)
        u[:, 0, 0] = self.a * sign + sqrt(self.variance) * torch.randn(int(n), generator=generator, dtype=dtype)
        return self.atoms_from_internal(u)
