#!/usr/bin/env python
"""Teaching figure of the SI section "Adiabatic Mapping" (30 Nov 2026): an elementary example in two dimensions.

The user, on the SI: "it's jarring to me that we don't have the mathematical illustrations to explain the
methodologies and some elementary examples on how these things are being used". The section describes constrained
minimization along a string by an augmented Lagrangian, the dependence of the result on the direction of the mapping
and the refinement sweeps. This figure shows each of them on the potential

    U(x, y) = (y^2 - 1)^2 + (y - x)^2 / 2,      collective variable s(x, y) = x,

which has two valleys in the free coordinate y. A mapping that raises s from -2 stays in the lower valley until that
valley ends at s = 1, a mapping that lowers s from 2 stays in the upper valley until s = -1, and the two valleys
cross in energy at s = 0. The same code path as the paper's method is used in miniature: L-BFGS on the augmented
Lagrangian L = U - lam (s - s_k) + kappa (s - s_k)^2 / 2, multiplier update lam <- lam - kappa (s - s_k), each point
started from the minimized structure of its neighbor, a return leg, and refinement sweeps that keep the lower energy.

    PYTHONPATH=src:. .pixi/envs/default/bin/python -P -m scripts.paper.si_figures.mapping_pedagogy [--out DIR] [--paper-figures DIR]
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from scripts.paper.si_figures import sampling_pedagogy as SP

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "outputs/analysis/si_pedagogy_20261129/mapping"
KAPPA = 5.0  # penalty constant of the example (the paper uses 200 kcal/mol per squared unit)
TOL = 1e-6  # tolerance on the collective variable
FWD, BWD, LOW = "#b5452c", "#2f6f9f", "#222222"


def U(q):
    x, y = q
    return (y * y - 1.0) ** 2 + 0.5 * (y - x) ** 2


def gradU(q):
    x, y = q
    return np.array([-(y - x), 4.0 * y * (y * y - 1.0) + (y - x)])


def constrained_min(q0, sk, lam0=0.0, kappa=KAPPA, updates=True, max_outer=60):
    """Augmented-Lagrangian minimization at one string point; returns q, lam and the violation after each outer step."""
    q, lam, hist = np.array(q0, dtype=float), float(lam0), []
    for _ in range(max_outer):
        L = lambda z: U(z) - lam * (z[0] - sk) + 0.5 * kappa * (z[0] - sk) ** 2
        g = lambda z: gradU(z) - np.array([lam - kappa * (z[0] - sk), 0.0])
        q = minimize(L, q, jac=g, method="L-BFGS-B", options={"gtol": 1e-10, "ftol": 1e-15}).x
        viol = q[0] - sk
        hist.append(abs(viol))
        if not updates:
            continue
        lam -= kappa * viol
        if abs(viol) < TOL:
            break
    return q, lam, hist


def walk(points, q_start):
    qs, lams, q, lam = [], [], np.array(q_start, dtype=float), 0.0
    for sk in points:
        q, lam, _ = constrained_min(q, sk, lam)
        qs.append(q.copy()); lams.append(lam)
    return np.array(qs), np.array(lams)


def sweeps(points, qs, lams, max_sweeps=8, margin=1e-9):
    """Re-minimize every point from the structure of each neighbor, keep the lower energy, until a sweep changes nothing."""
    qs, lams = qs.copy(), lams.copy()
    n_done = 0
    for _ in range(max_sweeps):
        changed = 0
        for order in (range(1, len(points)), range(len(points) - 2, -1, -1)):
            for k in order:
                nb = k - 1 if order.start == 1 else k + 1
                q, lam, _ = constrained_min(qs[nb], points[k], lams[nb])
                if U(q) < U(qs[k]) - margin:
                    qs[k], lams[k] = q, lam
                    changed += 1
        n_done += 1
        if not changed:
            break
    return qs, lams, n_done


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--paper-figures", type=Path, default=None)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    plt = SP.setup()
    FS, LW, GREY, INK = SP.FS, SP.LW, SP.GREY, SP.INK
    pg = SP.Page(plt, 4.95)

    pts = np.linspace(-1.2, 1.2, 49)
    q_f, lam_f = walk(pts, (-1.2, -1.1))  # outward leg from the lower valley
    q_b, lam_b = walk(pts[::-1], (1.2, 1.1))  # the same string mapped from its other end
    q_b, lam_b = q_b[::-1], lam_b[::-1]
    Uf, Ub = np.array([U(q) for q in q_f]), np.array([U(q) for q in q_b])
    # the paper's protocol: outward leg, return leg from its last structure, the lower of the two, then sweeps
    q_r, lam_r = walk(pts[::-1], q_f[-1])
    q_r, lam_r = q_r[::-1], lam_r[::-1]
    Ur = np.array([U(q) for q in q_r])
    keep = Ur < Uf
    q_k, lam_k = np.where(keep[:, None], q_r, q_f), np.where(keep, lam_r, lam_f)
    q_s, lam_s, n_sweeps = sweeps(pts, q_k, lam_k)
    Us = np.array([U(q) for q in q_s])
    Uk = np.array([U(q) for q in q_k])

    # A: the potential with the two branches of constrained minima
    ax = pg.ax(0.72, 3.02, 2.30, 1.50)
    gx, gy = np.meshgrid(np.linspace(-1.6, 1.6, 241), np.linspace(-1.8, 1.8, 201))
    Z = (gy * gy - 1.0) ** 2 + 0.5 * (gy - gx) ** 2
    ax.contourf(gx, gy, Z, levels=np.linspace(0, 4, 17), cmap="Greys", alpha=0.55, extend="max")
    ax.contour(gx, gy, Z, levels=np.linspace(0, 4, 17), colors="#777777", linewidths=0.5)
    for sk in (-1.0, -0.5, 0.0, 0.5, 1.0):
        ax.axvline(sk, color=INK, lw=0.7, ls=(0, (1, 1.6)))
    ax.plot(q_f[:, 0], q_f[:, 1], color=FWD, lw=LW["line"], zorder=4)
    ax.plot(q_b[:, 0], q_b[:, 1], color=BWD, lw=LW["line"], zorder=4)
    for q, col, d in ((q_f, FWD, 1), (q_b, BWD, -1)):
        i = 16 if d == 1 else 32
        ax.annotate("", xy=(q[i + d, 0], q[i + d, 1]), xytext=(q[i - d, 0], q[i - d, 1]),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6, mutation_scale=13), zorder=5)
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.8, 1.8)
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-1, 0, 1])
    ax.set_xlabel("$s=x$", labelpad=2)
    ax.set_ylabel("$y$", labelpad=0)
    pg.letter(0.10, 4.68, "A", "Two branches of constrained minima")

    # B: the mapped energy in both directions and after the sweeps
    ax = pg.ax(3.75, 3.02, 2.60, 1.50)
    ax.plot(pts, Uf - Uf[0], color=FWD, lw=LW["line"], label=r"$s\uparrow$")
    ax.plot(pts, Ub - Uf[0], color=BWD, lw=LW["line"], label=r"$s\downarrow$")
    ax.plot(pts, Us - Us[0], color=LOW, lw=LW["line"], ls=(0, (4, 1.8)), label="lower")
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-0.15, 2.45)
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([0, 1, 2])
    ax.set_xlabel("$s_k$", labelpad=2)
    ax.set_ylabel(r"$\Delta U_k$", labelpad=2)
    ax.legend(loc="upper center", frameon=False, handlelength=1.5, borderaxespad=0.0, labelspacing=0.12, fontsize=FS["legend"],
              bbox_to_anchor=(0.5, 1.05))
    pg.letter(3.08, 4.68, "B", "Dependence on the direction")

    # C: the multiplier against the slope of the mapped energy
    ax = pg.ax(0.72, 0.55, 2.30, 1.55)
    slope = np.gradient(Us, pts)
    ax.plot(pts, slope, color=GREY, lw=2.6, label=r"$\partial U^\ast/\partial s_k$", solid_capstyle="round")
    ax.plot(pts, lam_s, "o", ms=3.6, mfc="white", mec=LOW, mew=1.1, label=r"$\lambda_k$", zorder=4)
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.15, 1.45)
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-1, 0, 1])
    ax.set_xlabel("$s_k$", labelpad=2)
    ax.legend(loc="upper left", frameon=False, handlelength=1.3, borderaxespad=0.0, labelspacing=0.15, fontsize=FS["legend"],
              bbox_to_anchor=(0.0, 1.04))
    pg.letter(0.10, 2.27, "C", "Multiplier as a slope")

    # D: the violation of the constraint with and without the multiplier updates
    ax = pg.ax(3.75, 0.55, 2.60, 1.55)
    k0 = int(np.argmin(np.abs(pts + 0.5)))  # the point s_k = -0.5 on the lower valley
    start = q_f[k0 - 1]
    _, lam_c, h_upd = constrained_min(start, pts[k0], 0.0, updates=True)
    _, _, h_res = constrained_min(start, pts[k0], 0.0, updates=False, max_outer=len(h_upd))
    it = np.arange(1, len(h_upd) + 1)
    ax.semilogy(it, np.maximum(h_res, 1e-12), "s-", color=GREY, ms=4.5, mfc="white", mew=1.1, lw=LW["thin"], label=r"$\lambda=0$")
    ax.semilogy(it, np.maximum(h_upd, 1e-12), "o-", color=LOW, ms=4.5, mfc="white", mew=1.1, lw=LW["thin"], label=r"$\lambda$ updated")
    ax.axhline(abs(lam_c) / KAPPA, color=FWD, lw=0.9, ls=(0, (4, 1.8)))
    ax.text(it[-1], abs(lam_c) / KAPPA * 1.6, r"$|\lambda|/\kappa$", ha="right", va="bottom", fontsize=FS["note"], color=FWD)
    ax.axhline(TOL, color=INK, lw=0.7, ls=(0, (1, 1.6)))
    ax.set_xlim(0.6, len(it) + 0.4)
    ax.set_ylim(1e-8, 3)
    ax.set_xticks(it[:: max(1, len(it) // 6)])
    ax.set_yticks([1e-8, 1e-6, 1e-4, 1e-2, 1])
    ax.set_xlabel("iteration", labelpad=2)
    ax.set_ylabel(r"$|s-s_k|$", labelpad=2)
    ax.legend(loc="lower left", frameon=False, handlelength=1.6, borderaxespad=0.3, labelspacing=0.15, fontsize=FS["legend"])
    pg.letter(3.08, 2.27, "D", "Holding the variable")

    pdf = a.out / "fig_si_mapping.pdf"
    pg.save(pdf)
    jump_f = float(pts[np.argmax(np.diff(q_f[:, 1])) + 1])
    jump_b = float(pts[np.argmax(np.diff(q_b[:, 1]))])
    cross = float(pts[np.argmin(np.abs(Uf - Ub) + 1e3 * (np.abs(pts) > 0.9))])
    mid = (np.abs(pts) > 0.06) & (np.arange(len(pts)) > 0) & (np.arange(len(pts)) < len(pts) - 1)  # away from the crossing
    trap = 0.5 * (lam_s[1:] + lam_s[:-1]) * np.diff(pts)
    tmid = (np.abs(0.5 * (pts[1:] + pts[:-1])) > 0.06)
    numbers = {"potential": "U=(y^2-1)^2+(y-x)^2/2, s=x", "points": len(pts), "kappa": KAPPA, "tolerance": TOL,
               "upward_branch_ends_at": jump_f, "downward_branch_ends_at": jump_b, "branches_cross_at": cross,
               "max_hysteresis": float(np.max(np.abs(Uf - Ub))), "at": float(pts[np.argmax(np.abs(Uf - Ub))]),
               "end_energy_upward": float(Uf[-1] - Uf[0]), "end_energy_after_sweeps": float(Us[-1] - Us[0]),
               "barrier_upward": float(np.max(Uf - Uf[0])), "barrier_after_sweeps": float(np.max(Us - Us[0])),
               "points_replaced_by_return_leg": int(keep.sum()), "sweeps": int(n_sweeps),
               "points_changed_by_sweeps": int(np.sum(np.abs(Us - Uk) > 1e-9)),
               "max_abs_lambda_minus_slope": float(np.max(np.abs(lam_s[mid] - slope[mid]))),
               "max_abs_trapezoid_error": float(np.max(np.abs(trap - np.diff(Us))[tmid])),
               "true_barrier_at_crossing": float(Us[np.argmin(np.abs(pts))] - Us.min()),
               "apparent_barrier_upward": float(Uf.max() - Uf.min()),
               "panel_d": {"s_k": float(pts[k0]), "lambda": float(lam_c), "offset_restraint_alone": float(h_res[-1]),
                           "lambda_over_kappa": float(abs(lam_c) / KAPPA), "outer_minimizations_with_updates": len(h_upd),
                           "violations_with_updates": [float(v) for v in h_upd]}}
    (a.out / "numbers.json").write_text(json.dumps(numbers, indent=1) + "\n")
    print(json.dumps(numbers, indent=1))
    if a.paper_figures:
        shutil.copy2(pdf, a.paper_figures / pdf.name)


if __name__ == "__main__":
    main()
