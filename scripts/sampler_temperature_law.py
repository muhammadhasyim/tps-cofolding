#!/usr/bin/env python
"""Harmonic temperature law of the AF3 / Boltz-2 native sampler and our kernels.

One Gaussian mode of the data with variance ``a`` (Å^2) has the exact denoiser
``D(x, sigma) = a x / (a + sigma^2)``, so every sampler below is a linear map on
that mode and its variance obeys an exact recursion. The mode's temperature is
its final variance over the data variance, ``T(a) = V_L / a`` (1 = the sampler
reproduces the data).

Samplers:

``alg18``
    AF3 Algorithm 18, which OpenFold3, the ConforNet paper and Boltz-2 all use
    natively: churn ``t_hat = sigma_k (1 + gamma_k)`` with ``gamma_k = gamma_0``
    while ``sigma_{k+1} > gamma_min``, noise ``N(0, lambda^2 (t_hat^2 - sigma_k^2))``,
    then one Euler step with step scale ``eta``. One step is
    ``x' = m_k (x + eps)``, ``m_k = 1 - eta (t_hat - sigma_{k+1}) t_hat / (a + t_hat^2)``,
    so ``V' = m_k^2 ((1 - s kappa_k)^2 V + c^2 tau_k^2)``. ``c`` (noise scale) and
    ``s`` (mean tilt along the score, ``kappa_k = tau_k^2 / (a + sigma_k^2)``) are
    the two rung knobs that keep path weights exact. Random rotations and
    Boltz-2's rigid alignment leave a Gaussian mode unchanged.
``rsde_euler``
    VE reverse-SDE Euler-Maruyama, the OF3p TPS kernel:
    ``x' = x + h s(x) + sqrt(h) z``, ``h = sigma_k^2 - sigma_{k+1}^2``.
``stochastic_heun``
    The Boltz stochastic-Heun kernel at gamma = 1 (composite base rung).

Results (200 steps): Algorithm 18 at eta = 1.5 is not one temperature -- about
0.47 for >= 10 Å modes, 0.19 at 1 Å, 0.015 at 0.1 Å, 0.002 at 0.01 Å; its
noise shell sits at ``T_shell = lambda^2 (g^2 - 1) m^2 / (1 - m^2)``,
``m = 1 - eta (g - 1) / g``, ``g = 1 + gamma_0`` (0.28 at eta = 1.5). Scaling
the noise by ``c`` gives ``T_c(a) = c^2 T(a)`` for every mode. Stochastic Heun
gives T = 1.000 from 0.1 Å up. The Monte-Carlo check runs the sampler loop
itself on the Gaussian model and agrees with the recursion to < 0.2%.

    pixi run python scripts/sampler_temperature_law.py
    pixi run python scripts/sampler_temperature_law.py --mc-samples 0   # skip MC

Writes ``--out`` (default outputs/analysis/sampler_temperature_law.json) with
the curves and checks; prints the summary tables.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Schedule:
    """Karras/AF3 noise schedule; ``gamma[k]`` is the churn of step k (on sigma_{k+1})."""

    sigma: np.ndarray
    gamma: np.ndarray

    @classmethod
    def af3(
        cls,
        s_min: float,
        n_steps: int = 200,
        s_max: float = 160.0,
        rho: float = 7.0,
        sigma_data: float = 16.0,
        gamma_0: float = 0.8,
        gamma_min: float = 1.0,
    ) -> "Schedule":
        i = np.arange(n_steps + 1)
        sigma = sigma_data * (
            s_max ** (1 / rho) + i / n_steps * (s_min ** (1 / rho) - s_max ** (1 / rho))
        ) ** rho
        gamma = np.where(sigma[1:] > gamma_min, gamma_0, 0.0)
        return cls(sigma=sigma, gamma=gamma)

    @property
    def n_noise_free(self) -> int:
        return int((self.gamma == 0).sum())


#: Native schedules: OpenFold3 (and the ConforNet paper) vs Boltz-2 (sigma_min in units of sigma_data).
SCHEDULES = {"OF3": 4e-4, "Boltz-2": 1e-4}


def alg18_variance(
    a: float, sch: Schedule, *, eta: float = 1.5, lam: float = 1.003, c: float = 1.0, tilt: float = 0.0
) -> float:
    """Final variance of a Gaussian mode under Algorithm 18 with rung knobs (c, tilt)."""
    s, g = sch.sigma, sch.gamma
    v = s[0] ** 2
    for k in range(len(s) - 1):
        th = s[k] * (1.0 + g[k])
        tau2 = lam**2 * (th**2 - s[k] ** 2)
        m = 1.0 - eta * (th - s[k + 1]) * th / (a + th**2)
        kappa = tau2 / (a + s[k] ** 2)
        v = m**2 * ((1.0 - tilt * kappa) ** 2 * v + c**2 * tau2)
    return v


def alg18_monte_carlo(
    a: float,
    sch: Schedule,
    *,
    eta: float = 1.5,
    lam: float = 1.003,
    c: float = 1.0,
    tilt: float = 0.0,
    n: int = 400_000,
    seed: int = 0,
) -> float:
    """Run the Algorithm 18 loop on the Gaussian model with its exact denoiser."""
    rng = np.random.default_rng(seed)
    s, g = sch.sigma, sch.gamma
    x = s[0] * rng.standard_normal(n)
    for k in range(len(s) - 1):
        th = s[k] * (1.0 + g[k])
        tau2 = lam**2 * (th**2 - s[k] ** 2)
        d = -tau2 * x / (a + s[k] ** 2)
        xh = x + tilt * d + c * np.sqrt(tau2) * rng.standard_normal(n)
        denoised = a * xh / (a + th**2)
        x = xh + eta * (s[k + 1] - th) * (xh - denoised) / th
    return float(x.var())


def rsde_euler_variance(a: float, sch: Schedule) -> float:
    """VE reverse-SDE Euler-Maruyama (the OF3p TPS kernel), no final denoise."""
    s = sch.sigma
    v = s[0] ** 2
    for k in range(len(s) - 1):
        h = s[k] ** 2 - s[k + 1] ** 2
        v = (1.0 - h / (a + s[k] ** 2)) ** 2 * v + h
    return v


def stochastic_heun_variance(a: float, sch: Schedule) -> float:
    """Boltz stochastic Heun at gamma = 1 (lambda = 1 drift 2 v_PF, Euler on the last step)."""
    s = sch.sigma
    v = s[0] ** 2
    for k in range(len(s) - 1):
        sg, sn = s[k], s[k + 1]
        h, q = sn - sg, sg * sg - sn * sn
        p0 = 2.0 * sg / (a + sg * sg)
        if sn <= 0.0:
            A, B = 1.0 + h * p0, 1.0
        else:
            p1 = 2.0 * sn / (a + sn * sn)
            A = 1.0 + 0.5 * h * (p0 + p1 * (1.0 + h * p0))
            B = 1.0 + 0.5 * h * p1
        v = A * A * v + B * B * q
    return v


def shell_temperature(eta: float, *, gamma_0: float = 0.8, lam: float = 1.003) -> float:
    """Noise-shell fixed-point temperature of Algorithm 18 for sigma^2 >> a, fine steps."""
    g = 1.0 + gamma_0
    m = 1.0 - eta * (g - 1.0) / g
    return lam**2 * (g * g - 1.0) * m * m / (1.0 - m * m)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=REPO / "outputs/analysis/sampler_temperature_law.json")
    ap.add_argument("--n-steps", type=int, default=200)
    ap.add_argument("--mc-samples", type=int, default=400_000, help="0 skips the Monte-Carlo check")
    args = ap.parse_args(argv)

    sch = {k: Schedule.af3(v, n_steps=args.n_steps) for k, v in SCHEDULES.items()}
    rms = np.logspace(-2, 1.5, 48)
    temp = lambda f: [f(r * r) / (r * r) for r in rms]  # noqa: E731
    of3, b2 = sch["OF3"], sch["Boltz-2"]
    curves = {
        "rms_angstrom": rms.tolist(),
        "alg18_of3_eta1.5": temp(lambda a: alg18_variance(a, of3)),
        "alg18_of3_eta1.0": temp(lambda a: alg18_variance(a, of3, eta=1.0)),
        "alg18_of3_eta1.5_c1.2": temp(lambda a: alg18_variance(a, of3, c=1.2)),
        "alg18_of3_eta1.5_tilt-0.1": temp(lambda a: alg18_variance(a, of3, tilt=-0.1)),
        "alg18_boltz2_eta1.5": temp(lambda a: alg18_variance(a, b2)),
        "rsde_euler_of3": temp(lambda a: rsde_euler_variance(a, of3)),
        "stochastic_heun_boltz2": temp(lambda a: stochastic_heun_variance(a, b2)),
    }
    checks = []
    if args.mc_samples:
        for r in (0.03, 0.3, 1.0, 3.0, 10.0):
            for kw in ({}, {"c": 1.2}, {"tilt": -0.1}, {"eta": 1.0}):
                th = alg18_variance(r * r, of3, **kw) / (r * r)
                mc = alg18_monte_carlo(r * r, of3, n=args.mc_samples, **kw) / (r * r)
                checks.append({"rms": r, **kw, "recursion": th, "monte_carlo": mc})
    out = {
        "n_steps": args.n_steps,
        "noise_free_steps": {k: v.n_noise_free for k, v in sch.items()},
        "shell_temperature": {str(e): shell_temperature(e) for e in (1.0, 1.2, 1.5)},
        "curves": curves,
        "monte_carlo_checks": checks,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))

    print("noise-free steps:", out["noise_free_steps"])
    print("noise-shell T (sigma^2 >> a):", {k: round(v, 3) for k, v in out["shell_temperature"].items()})
    show = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
    idx = [int(np.argmin(abs(rms - x))) for x in show]
    print(f"{'T(a) at rms (Å)':32s}" + "".join(f"{x:>8g}" for x in show))
    for key, vals in curves.items():
        if key != "rms_angstrom":
            print(f"{key:32s}" + "".join(f"{vals[i]:8.3f}" for i in idx))
    if checks:
        worst = max(abs(c["monte_carlo"] / c["recursion"] - 1) for c in checks)
        print(f"Monte-Carlo vs recursion: worst relative deviation {worst:.2%} over {len(checks)} cases")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
