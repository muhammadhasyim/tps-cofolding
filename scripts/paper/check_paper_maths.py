#!/usr/bin/env python
"""Check the equations typeset in ``third_party/boltz-tps-paper`` against the code.

Each check re-implements an equation exactly as the paper writes it and
compares it with the function the campaigns run. CPU only, no model.

    pixi run python scripts/paper/check_paper_maths.py
"""

from __future__ import annotations

import math

import torch

from tps_cofolding.backends.af3.params import AF3Params, af3_schedule, native_sigma_ladder
from tps_cofolding.backends.af3.step import af3_step
from tps_cofolding.core.bridge import kabsch_rmsd_align_measure_torch
from tps_cofolding.evaluation.tps.tempering_theory import harmonic_mode_temperature


def schedule_counts() -> None:
    """Appendix A.1: number of noisy and deterministic steps per model."""
    for name, sigma_min, want in (("Boltz-2", 1e-4, (154, 46)), ("OpenFold3", 4e-4, (159, 41))):
        p = AF3Params(sigma_min=sigma_min)
        sch = af3_schedule(p, native_sigma_ladder(p, 200))
        noisy = sum(1 for s in sch if s.noise_var > 0.0)
        assert (noisy, len(sch) - noisy) == want, (name, noisy)
        print(f"schedule {name}: {noisy} noisy + {len(sch) - noisy} deterministic steps")


def paper_mode_variance(v: float, *, m: float, c: float, params: AF3Params, sigmas: list[float]) -> float:
    """Proposition "Harmonic-mode variance under tempering", as typeset."""
    sch = af3_schedule(params, sigmas)
    big_v = sigmas[0] ** 2
    kappa_prev = t_prev = None
    for k, st in enumerate(sch):
        nu, t_hat = st.noise_var, st.t_hat
        delta = 0.0 if (k == 0 or nu == 0.0) else -nu / ((v + t_prev**2) * kappa_prev)
        kappa = 1.0 - params.eta * (t_hat - st.sigma_t) * t_hat / (v + t_hat**2)
        big_v = kappa**2 * ((1.0 + m * delta) ** 2 * big_v + c * c * nu)
        kappa_prev, t_prev = kappa, t_hat
    return big_v


def mode_recursion() -> None:
    p = AF3Params()
    sigmas = native_sigma_ladder(p, 200)
    for v in (100.0, 1.0, 0.01):
        base = paper_mode_variance(v, m=0.0, c=1.0, params=p, sigmas=sigmas)
        for m, c in ((-0.2, 1.0), (0.0, 1.2)):
            ours = paper_mode_variance(v, m=m, c=c, params=p, sigmas=sigmas) / base
            code = harmonic_mode_temperature(
                sigmas, v, shift=m, noise_scale=c, direction="prefix_velocity", integrator="af3", params=p,
            )
            assert math.isclose(ours, code.temperature, rel_tol=1e-9), (v, m, c, ours, code.temperature)
            assert math.isclose(base / v, code.native_temperature, rel_tol=1e-9)
            if m == 0.0:
                assert math.isclose(ours, c * c, rel_tol=1e-6), (v, ours)
            print(f"mode v={v:g} A^2: base V_L/v={base / v:.4f}  m={m:+.1f} c={c:.1f}  T_rel={ours:.4f}")


def step_and_statistics() -> None:
    """Eq. (af3-step), Eq. (prefix-velocity) and the statistics (E, L, Q) on a linear denoiser."""
    torch.manual_seed(0)
    p = AF3Params()
    sch = af3_schedule(p, native_sigma_ladder(p, 200))[100]
    assert sch.noise_var > 0.0
    b, n, v = 2, 7, 4.0
    x = torch.randn(b, n, 3, dtype=torch.float64) * 3.0
    mask = torch.ones(b, n, dtype=torch.float64)
    mask_3 = mask[..., None]
    count = mask.sum(-1).view(b, 1, 1)
    q, _ = torch.linalg.qr(torch.randn(b, 3, 3, dtype=torch.float64))
    rot = q * torch.sign(torch.linalg.det(q)).view(b, 1, 1)
    trans = torch.randn(b, 1, 3, dtype=torch.float64)
    u_prev = torch.randn(b, n, 3, dtype=torch.float64) * 0.01
    base_eps = math.sqrt(sch.noise_var) * torch.randn(b, n, 3, dtype=torch.float64)
    gamma, c = 0.8, 1.1
    m = c * c * gamma - 1.0

    def denoise(y: torch.Tensor, sigma: float) -> torch.Tensor:
        return v * y / (v + float(sigma) ** 2)

    out = af3_step(
        x, sch, params=p, denoise=denoise, mask=mask, mask_3=mask_3, count=count,
        rotation=rot, translation=trans, base_eps=base_eps, noise_scale=c, score_scale=gamma,
        direction="prefix_velocity", prev_velocity=u_prev, record_tilt=True,
    )
    # as typeset
    nu, t_hat = sch.noise_var, sch.t_hat
    x_tilde = torch.bmm(x - x.mean(dim=1, keepdim=True), rot) + trans
    d_k = nu * torch.bmm(u_prev, rot)
    eps = m * d_k + c * base_eps
    x_hat = x_tilde + eps
    den = denoise(x_hat, t_hat)
    x_next = x_hat + p.eta * (sch.sigma_t - t_hat) * (x_hat - den) / t_hat
    u_k = (den - x_hat) / t_hat**2
    assert torch.allclose(out.x_next, x_next, rtol=1e-10, atol=1e-10)
    assert torch.allclose(out.velocity, u_k, rtol=1e-10, atol=1e-12)
    e_k = (eps * eps).sum((-2, -1)) / nu
    l_k = (eps * d_k).sum((-2, -1)) / nu
    q_k = (d_k * d_k).sum((-2, -1)) / nu
    assert torch.allclose(out.meta["eps_quadratic"], e_k)
    assert torch.allclose(out.meta["score_linear"], l_k)
    assert torch.allclose(out.meta["score_quadratic"], q_k)
    # Proposition "Seed-space Radon-Nikodym weight" against the explicit Gaussian ratio
    dim = 3 * n
    ell = dim * math.log(c) + 0.5 * (c**-2 - 1.0) * e_k - (m / c**2) * l_k + (m * m / (2 * c * c)) * q_k
    log_base = -0.5 * e_k
    log_rung = -0.5 * ((eps - m * d_k) ** 2).sum((-2, -1)) / (c * c * nu) - dim * math.log(c)
    assert torch.allclose(ell, log_base - log_rung, rtol=1e-10, atol=1e-10)
    print("step, prefix velocity, (E, L, Q) and the rung weight match af3_step")


def rmsd_definition() -> None:
    """Metrics: superpose on atom set A, read on atom set M."""
    torch.manual_seed(1)
    n = 40
    ref = torch.randn(1, n, 3, dtype=torch.float64) * 5.0
    align = torch.zeros(1, n, dtype=torch.float64)
    align[:, :25] = 1.0
    measure = torch.zeros(1, n, dtype=torch.float64)
    measure[:, 25:] = 1.0
    q, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))
    q = q * torch.sign(torch.linalg.det(q))
    mobile = ref @ q.T + torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64)
    mobile[:, 25:] += 0.7 * torch.randn(1, 15, 3, dtype=torch.float64)
    code = kabsch_rmsd_align_measure_torch(mobile, ref, align_mask=align, measure_mask=measure)
    # as typeset: (R, t) = argmin sum_{a in A} |R x_a + t - y_a|^2, then RMS over M
    xa, ya = mobile[0, :25], ref[0, :25]
    cx, cy = xa.mean(0), ya.mean(0)
    h = (xa - cx).T @ (ya - cy)
    u, _, vt = torch.linalg.svd(h)
    d = torch.sign(torch.linalg.det(vt.T @ u.T))
    r = vt.T @ torch.diag(torch.tensor([1.0, 1.0, float(d)], dtype=torch.float64)) @ u.T
    moved = (mobile[0] - cx) @ r.T + cy
    ours = ((moved[25:] - ref[0, 25:]) ** 2).sum(-1).mean().sqrt()
    assert math.isclose(float(code), float(ours), rel_tol=1e-9), (float(code), float(ours))
    print(f"RMSD(A -> M) matches kabsch_rmsd_align_measure_torch: {float(ours):.4f}")


def main() -> None:
    schedule_counts()
    mode_recursion()
    step_and_statistics()
    rmsd_definition()
    print("all paper equations agree with the code")


if __name__ == "__main__":
    main()
