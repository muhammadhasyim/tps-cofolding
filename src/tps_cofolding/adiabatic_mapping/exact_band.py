"""Constrained minimization with a piecewise-constant constraint: a score held within a band.

Problem at one string point (x*, y*):

    minimize U(r)   subject to   h(r) = y(r) - y* = 0         (y smooth, for instance a ligand RMSD to a crystal pose)
                                 |c(r) - x*| <= eps          (c: a score that is piecewise constant in r)

The score this was written for is the pose-similarity score of Runs N' Poses computed exactly,
c = max_k qcov_k(r) * sucos_shape_k(r) (:class:`ExactScore`). It moves in steps: the pocket coverage changes by one
residue at a time and the shape term on a 0.5 Å voxel grid, so grad c is zero almost everywhere and cannot enter a
Lagrange condition. The method combines standard pieces:

* the smooth equality h by the augmented Lagrangian (method of multipliers; Hestenes 1969, Powell 1969; Nocedal &
  Wright, Numerical Optimization, 2nd ed., ch. 17), as in :mod:`~tps_cofolding.adiabatic_mapping.minimizer`;
* the band by sequential linear models of c (SLP; Fletcher & Sainz de la Maza 1989; Powell's COBYLA 1994 models
  derivative-free constraints the same way): c_lin(r) = c(r_a) + n_a . (r - r_a), with the two inequalities
  x* - eps' <= c_lin <= x* + eps' (eps' = eps / 2, a margin) in the augmented Lagrangian for inequalities
  (Nocedal & Wright ch. 17);
* the normal n_a estimated from values of c only: forward differences of c over the ligand atoms with a step of
  0.1 Å (a smoothed gradient; Kiefer & Wolfowitz 1952, Nesterov & Spokoiny 2017), plus the gradient of the pocket
  coverage with each residue's membership softened by a logistic of width 0.25 Å at the 6 Å cutoff, which tells the
  model which residues are about to cross;
* steps judged by the exact score alone, never by the model, through the l1 exact-penalty merit
  M = L_y + sigma * max(|c - x*| - eps, 0) (Han 1977; Powell 1978; Fletcher, Practical Methods of Optimization, 1987);
  a rejected step shrinks a trust region of Levenberg-Marquardt form on the atoms the score depends on (Conn, Gould &
  Toint, Trust-Region Methods, 2000), an accurate linear model lets it grow. A target between two levels of the score,
  which no nearby structure reaches, settles on the nearer level (the merit minimizes the violation first), and the
  drag crosses the step where the target passes the middle of the gap. Band multipliers are capped at sigma.
* an active set on pocket membership (Nocedal & Wright ch. 16): when a step is rejected because residues crossed
  the 6 Å cutoff, their membership joins a working set of smooth inequalities (the shortest heavy-atom distance to the
  ligand within or beyond 6 Å, 0.05 Å margin), so the rest of the structure relaxes while the level is held; once a
  target is out of reach the subproblem's band is centred on the current level (a restoration step).

A start is first relaxed with the ligand and the residues within 7.5 Å held (:func:`relax_holding_atoms`, a
restrained minimization). At convergence no step lowers the merit by more than ``tol_u`` and h is within ``tol_y``:
a stationary point of the penalty problem, on which the band holds wherever a structure near the path reaches it.

:func:`band_minimize` needs of the score only the methods listed in :class:`BandScore`, so another piecewise-constant
score can be held the same way. Energies in kcal/mol, lengths in Å, the score dimensionless.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from scipy.optimize import minimize

#: a residue is in the pocket when one of its heavy atoms is within this distance of a ligand heavy atom (Å)
POCKET_CUTOFF = 6.0


class BandScore(Protocol):
    """What :func:`band_minimize` asks of a piecewise-constant score of the model's heavy atoms ``x`` (n, 3)."""

    def value(self, x: np.ndarray) -> tuple[float, int]:
        """The score and the index of the reference that gives it."""

    def normal(self, x: np.ndarray, k: int) -> np.ndarray:
        """An estimate (n, 3) of the gradient of the score through reference ``k``."""

    def watch(self, x: np.ndarray) -> np.ndarray:
        """(n, 3), nonzero on the atoms the score depends on near ``x``."""

    def pocket(self, x: np.ndarray) -> np.ndarray:
        """Boolean per residue: the discrete state whose changes make the score jump."""

    def hold_penalty(self, x: np.ndarray, hold: dict) -> tuple[float, np.ndarray]:
        """Smooth penalty (value, gradient (n, 3)) that keeps the residues of ``hold`` on their side."""


class ExactScore:
    """The pose-similarity score of Runs N' Poses for one complex (``sucos_shape_pocket_qcov``, computed exactly
    with RDKit's own calls), from heavy atoms in the model's order.

    c(x) = max over reference ligands k of qcov_k(x) * shape_k(x): qcov_k is the fraction of the pocket residues
    of x (within 6 Å of the ligand) that reference k covers, shape_k the SuCOS shape-and-feature overlap of the
    ligand with reference k after RDKit's shape alignment.

    Parameters
    ----------
    bundle_path
        Reference bundle of the complex (the JSON the sampler's SuCOS collective variable reads).
    template_cif, x_template
        mmCIF of the model and its heavy atoms (n, 3) Å, which fix the atom order.
    fd_step
        Step of the forward differences over ligand coordinates (Å).
    soft_width
        Width of the logistic that softens pocket membership in :meth:`normal` (Å).
    """

    def __init__(self, bundle_path: Path, template_cif: Path, x_template: np.ndarray, *, fd_step: float = 0.1,
                 soft_width: float = 0.25):
        from tps_cofolding.forcefields._optional import require

        Point3D = require("rdkit.Geometry", "the exact pose-similarity score").Point3D

        from tps_cofolding.cvs.sucos import reference as sr
        from tps_cofolding.cvs.live_atoms import LiveAtomTable
        from tps_cofolding.cvs.sucos.rdkit_exact import exact_cpu as E
        from tps_cofolding.cvs.sucos.rdkit_exact import oracle

        self._P3 = Point3D
        self._oracle = oracle
        ev = E.ExactSucosRDKit(sr.load_bundle(str(bundle_path)), LiveAtomTable.from_mmcif(str(template_cif), x_template), workers=1)
        self.ev = ev
        self.lig_idx = ev.lig_idx
        self.query = E._query_mol(ev.query_block)
        self.ref_mols = [r.mol for r in ev.refs]
        self.covered = np.stack([r.covered for r in ev.refs])  # (K, n_res)
        self.res_atom_idx = ev.res_atom_idx
        self.iters = ev.iters
        self.h = fd_step
        self.w = soft_width
        self.n_eval = 0
        self._last: dict[int, float] = {}

    # -- pieces -----------------------------------------------------------------------------------
    def _shape(self, lig: np.ndarray, k: int) -> float:
        conf = self.query.GetConformer()
        for i, p in enumerate(lig):
            conf.SetAtomPosition(i, self._P3(float(p[0]), float(p[1]), float(p[2])))
        self.n_eval += 1
        return float(self._oracle.score_pair_shape(self.query, self.ref_mols[k], max_preiters=self.iters[0],
                                                   max_postiters=self.iters[1]).sucos)

    def _dmin(self, x: np.ndarray):
        """Per residue: shortest heavy-atom distance to the ligand, and the atom pair that realises it."""
        lig = x[self.lig_idx]
        idx = np.where(self.res_atom_idx >= 0, self.res_atom_idx, 0)
        d = np.linalg.norm(x[idx][:, :, None, :] - lig[None, None], axis=-1)
        d[self.res_atom_idx < 0] = np.inf
        flat = d.reshape(len(d), -1).argmin(1)
        a, l = np.unravel_index(flat, d.shape[1:])
        return d.reshape(len(d), -1).min(1), idx[np.arange(len(d)), a], self.lig_idx[l]

    def qcov(self, x: np.ndarray) -> np.ndarray:
        pocket = self._dmin(x)[0] < POCKET_CUTOFF
        n = pocket.sum()
        return (pocket[None] & self.covered).sum(1) / n if n else np.zeros(len(self.covered))

    def pocket(self, x: np.ndarray) -> np.ndarray:
        return self._dmin(x)[0] < POCKET_CUTOFF

    def hold_penalty(self, x: np.ndarray, hold: dict, *, k: float = 1000.0, margin: float = 0.05):
        """Working-set constraints on pocket membership: residue i with hold[i] = +1 kept within 6 - margin Å of the
        ligand, -1 kept beyond 6 + margin Å; a quadratic penalty (k kcal/mol/Å^2) on the shortest heavy-atom distance.
        Returns (value, gradient (n, 3))."""
        g = np.zeros_like(x)
        if not hold:
            return 0.0, g
        lig = x[self.lig_idx]
        v = 0.0
        for i, sgn in hold.items():
            atoms = self.res_atom_idx[i][self.res_atom_idx[i] >= 0]
            d = np.linalg.norm(x[atoms][:, None] - lig[None], axis=-1)
            a, l = np.unravel_index(d.argmin(), d.shape)
            dm = d[a, l]
            viol = (dm - (POCKET_CUTOFF - margin)) if sgn > 0 else ((POCKET_CUTOFF + margin) - dm)
            if viol > 0:
                v += 0.5 * k * viol * viol
                u = (x[atoms[a]] - lig[l]) / max(dm, 1e-9) * (k * viol * (1.0 if sgn > 0 else -1.0))
                g[atoms[a]] += u
                g[self.lig_idx[l]] -= u
        return v, g

    def watch(self, x: np.ndarray, reach: float = 7.5) -> np.ndarray:
        """(n, 3) ones on the atoms the score depends on near x: the ligand's and those of residues within ``reach``."""
        w = np.zeros_like(x)
        w[self.lig_idx] = 1.0
        d = self._dmin(x)[0]
        for i in np.flatnonzero(d < reach):
            w[self.res_atom_idx[i][self.res_atom_idx[i] >= 0]] = 1.0
        return w

    # -- the score ------------------------------------------------------------------------------------
    def value(self, x: np.ndarray, refs=None) -> tuple[float, int]:
        """Exact score and the reference that gives it (all references unless ``refs`` restricts them)."""
        q = self.qcov(x)
        lig = x[self.lig_idx]
        ks = list(range(len(q)) if refs is None else refs)
        # references in order of their last product; one whose bound cannot reach the best is skipped. The bound is
        # q_k (shape <= 1), tightened to q_k * (last shape + 0.1) once a shape is known: nearby structures differ by
        # far less than 0.1 in shape
        ks.sort(key=lambda k: -q[k] * self._last.get(k, 1.0))
        best, kb = -1.0, -1
        for k in ks:
            if q[k] * min(1.0, self._last.get(k, 1.0) + 0.1) <= best:
                continue
            sh = self._shape(lig, k)
            self._last[k] = sh
            v = q[k] * sh
            if v > best:
                best, kb = v, k
        return best, kb

    def normal(self, x: np.ndarray, k: int) -> np.ndarray:
        """Estimated gradient (n, 3) of c through reference k: differences over the ligand atoms, soft pocket
        membership over the protein atoms."""
        g = np.zeros_like(x)
        lig0 = x[self.lig_idx].copy()
        c0 = self.qcov(x)[k] * self._shape(lig0, k)
        for i in range(len(lig0)):  # forward differences: one evaluation per coordinate
            for a in range(3):
                lp = lig0.copy()
                lp[i, a] += self.h
                xp = x.copy()
                xp[self.lig_idx] = lp
                g[self.lig_idx[i], a] = (self.qcov(xp)[k] * self._shape(lp, k) - c0) / self.h
        # soft pocket coverage: Q = sum cov_i s_i / sum s_i, s_i = logistic((6 - dmin_i) / w); gradient on protein atoms
        d, ia, il = self._dmin(x)
        s = 1.0 / (1.0 + np.exp(-(POCKET_CUTOFF - d) / self.w))
        cov = self.covered[k].astype(float)
        S = s.sum()
        Q = (cov * s).sum() / S
        dQ_dd = (cov - Q) / S * (-s * (1 - s) / self.w)
        u = (x[ia] - x[il]) / np.maximum(d, 1e-9)[:, None]
        shape = self._shape(lig0, k)
        np.add.at(g, ia, (shape * dQ_dd)[:, None] * u)
        return g


@dataclass
class BandResult:
    """Result of :func:`band_minimize` at one string point."""

    x: np.ndarray
    u: float
    s: np.ndarray  # (c exact, y)
    lam: np.ndarray  # (band multiplier: holding force along the normal, y multiplier)
    viol: float  # max(band violation / eps, |h| / tol_y) -- <= 1 when satisfied
    gmax: float
    n_eval: int
    converged: bool
    ref: int
    outer: int


def band_minimize(energy: Callable, ycv: Callable, score: BandScore, to_heavy: Callable, from_heavy_grad: Callable,
                  x0: np.ndarray, target, *, eps: float = 1e-3, lam0=None, rho: float = 200.0, rho_b: float = 2.0e6,
                  sigma: float = 1.0e4, mu0: float = 30.0, tol_y: float = 0.01, tol_u: float = 0.05, gtol: float = 0.1,
                  max_inner: int = 600, max_outer: int = 40, log: Callable | None = None) -> BandResult:
    """One string point. ``energy(rf) -> (U, grad)`` on the flat force-field coordinates; ``to_heavy(rf) -> (n, 3)``
    model heavy atoms; ``from_heavy_grad(G (n, 3)) -> flat gradient``; ``ycv(xh) -> (y, dy/dxh)``; ``target``
    (x*, y*); ``lam0`` (band, y) starts the multipliers.

    Each outer iteration solves the subproblem in a trust region of Levenberg-Marquardt form (Conn, Gould & Toint,
    Trust-Region Methods, 2000): a proximal term (mu/2)|r - r_a|^2 on the atoms the score depends on (the ligand and
    the residues within 7.5 Å of it). A step whose exact score fails the band is rejected and mu grows five-fold; an
    accepted step whose linear model predicted the score within eps/4 lets mu shrink three-fold. ``rho_b`` (kcal/mol
    per squared score unit) makes a violation of eps/2 cost 0.25 kcal/mol before the multiplier takes over."""
    xs, ys = float(target[0]), float(target[1])
    lam_y = 0.0 if lam0 is None else float(lam0[1])
    lam_lo = lam_hi = 0.0
    if lam0 is not None:
        lam_hi, lam_lo = max(-lam0[0], 0.0), max(lam0[0], 0.0)
    r = np.array(x0, dtype=float).ravel()
    n_eval = 0
    c, k = score.value(to_heavy(r))
    viol_b = max(abs(c - xs) - eps, 0.0)
    mu = mu0

    def lag_y(rf):
        nonlocal n_eval
        n_eval += 1
        u, g = energy(rf)
        y, gy = ycv(to_heavy(rf))
        h = y - ys
        return u - lam_y * h + 0.5 * rho * h * h, g + from_heavy_grad(gy) * (rho * h - lam_y), u, y

    val_a, _, u_a, y_a = lag_y(r)
    outer, gmax, n_rej, nrm, stationary = 0, np.inf, 0, None, False
    t_sub = xs  # centre of the band in the subproblem: the target, or the current level once the target is out of reach
    goal, restored = xs, False  # the value the merit judges against; after restoration the attained level (elastic mode)
    stall = 0  # consecutive outer iterations that change the merit by less than tol_u, accepted or not
    hold: dict[int, int] = {}  # working set: residues whose pocket membership a rejected step changed, held as they were
    for outer in range(1, max_outer + 1):
        lo, hi = t_sub - eps / 2, t_sub + eps / 2
        xh = to_heavy(r)
        if nrm is None:  # a rejected step keeps the model of its centre
            nrm = from_heavy_grad(score.normal(xh, k))
            wt = from_heavy_grad(score.watch(xh)) > 0
        r_a, c_a = r.copy(), c

        def phi(rf, lam_lo=lam_lo, lam_hi=lam_hi, mu=mu, hold=dict(hold), restored=restored):
            v, g, _, _ = lag_y(rf)
            if hold:
                hv, hg = score.hold_penalty(to_heavy(rf), hold)
                v, g = v + hv, g + from_heavy_grad(hg)
            d = (rf - r_a) * wt
            v += 0.5 * mu * (d @ d)
            g = g + mu * d
            if restored:  # holding the attained level: the exact acceptance keeps the score on it
                return v, g
            cl = c_a + nrm @ (rf - r_a)
            for s_, ds, lam in ((hi - cl, -nrm, lam_hi), (cl - lo, nrm, lam_lo)):
                if s_ - lam / rho_b <= 0:
                    v += -lam * s_ + 0.5 * rho_b * s_ * s_
                    g = g + (-lam + rho_b * s_) * ds
                else:
                    v += -lam * lam / (2 * rho_b)
            return v, g

        res = minimize(phi, r, jac=True, method="L-BFGS-B",
                       options={"maxiter": max_inner, "maxfun": 4 * max_inner, "gtol": gtol, "ftol": 0.0, "maxcor": 20})
        rn = res.x
        cn, kn = score.value(to_heavy(rn))
        vn = max(abs(cn - goal) - eps, 0.0)
        ln, _, un, yn = lag_y(rn)
        cl_n = c_a + nrm @ (rn - r_a)
        # l1 exact-penalty merit (Han 1977; Powell 1978; Fletcher 1987): M = L_y + sigma * band violation;
        # a target that no nearby structure reaches (between two levels of the score) settles on the nearer level
        m_a, m_n = val_a + sigma * viol_b, ln + sigma * vn
        ok = m_n <= m_a + 1e-9
        if not ok and m_n - m_a < tol_u and mu >= 1.0e3:
            stationary = True
            if log:
                log(f"    outer {outer}: no step lowers the merit by {tol_u} (M {m_n - m_a:+.3f}); stationary")
            break
        if not ok:
            pa, pn = score.pocket(to_heavy(r_a)), score.pocket(to_heavy(rn))
            new_hold = {int(i): (1 if pa[i] else -1) for i in np.flatnonzero(pa != pn) if int(i) not in hold}
            if new_hold and not (viol_b > 0.0 and abs(cn - c_a) > 4 * eps and not restored):
                # an active-set step (Nocedal & Wright ch. 16): the residues that crossed the cutoff join the working set
                hold.update(new_hold)
                if log:
                    log(f"    outer {outer}: rejected (score {cn:.5f}); residues {sorted(new_hold)} held "
                        f"{'inside' if list(new_hold.values())[0] > 0 else 'outside'} the cutoff")
                continue
        if not ok and viol_b > 0.0 and abs(cn - c_a) > 4 * eps and not restored:
            # restoration: the subproblem chased a target that only a jump of level reaches, and that jump makes the
            # merit worse. The least violation is the current level; in the elastic mode of SQP (Gill, Murray &
            # Saunders, SNOPT) the constraint is relaxed to it, so from here the score is held within eps of the level
            t_sub, goal, restored, lam_lo, lam_hi, mu = c_a, c_a, True, 0.0, 0.0, mu0
            viol_b = 0.0
            pa, pn = score.pocket(to_heavy(r_a)), score.pocket(to_heavy(rn))
            hold.update({int(i): (1 if pa[i] else -1) for i in np.flatnonzero(pa != pn)})
            if log:
                log(f"    outer {outer}: rejected a jump of level (score {cn:.5f}); the band is held at the current level {c_a:.5f}")
            continue
        if not ok:
            stall = stall + 1 if abs(ln - val_a) < tol_u else 0
            if stall >= 4:  # negligible progress whichever way the trust region moves: stationary
                stationary = True
                if log:
                    log(f"    outer {outer}: four iterations without a change of {tol_u} in the merit; stationary")
                break
            n_rej += 1
            mu *= 5.0
            if log:
                log(f"    outer {outer}: rejected (score {cn:.5f}, model {cl_n:.5f}, L {ln - val_a:+.3f}); mu -> {mu:.3g}")
            if mu > 1.0e7:
                stationary = True
                break
            continue
        drop = m_a - m_n
        stall = stall + 1 if drop < tol_u else 0
        r, c, k, viol_b, val_a, u_a, y_a = rn, cn, kn, vn, ln, un, yn
        if abs(cn - cl_n) < eps / 4:
            mu = max(mu / 3.0, 1.0)
        nrm = None
        h = y_a - ys
        lam_y -= rho * h  # multipliers (Nocedal & Wright ch. 17), the band ones from the linear model
        # capped at sigma: a multiplier above the penalty parameter of the exact merit carries no information, and
        # where the band cannot be reached it would otherwise grow without bound
        lam_hi = min(max(lam_hi - rho_b * (hi - cl_n), 0.0), sigma)
        lam_lo = min(max(lam_lo - rho_b * (cl_n - lo), 0.0), sigma)
        gmax = float(np.abs(res.jac).max())
        if log:
            log(f"    outer {outer}: c {c:.5f} (model {cl_n:.5f}, ref {k}) y {y_a:.4f} U {u_a:.3f} drop {drop:.3f} mu {mu:.3g} "
                f"lam_b {lam_lo - lam_hi:.1f} lam_y {lam_y:.2f} gmax {gmax:.3f} inner {res.nit}")
        if abs(h) > tol_y:
            rho = min(rho * 2.0, 1.0e5)
        val_a = lag_y(r)[0]  # the merit value under the updated multiplier and penalty
        if abs(h) <= tol_y and drop < tol_u:
            if mu <= mu0 or stall >= 4:  # small decrease, the trust region not binding or no progress either way
                stationary = True
                break
            mu = max(mu / 3.0, mu0)  # the region limited the step: widen it before judging convergence
    h = y_a - ys
    viol = max(max(abs(c - xs) - eps, 0.0) / eps, abs(h) / tol_y)
    # converged: a stationary point of the penalty problem with y held; the band may be unreachable (viol > 1 then)
    return BandResult(x=r, u=float(u_a), s=np.array([c, y_a]), lam=np.array([lam_lo - lam_hi, lam_y]), viol=float(viol),
                      gmax=float(gmax), n_eval=n_eval, converged=bool(stationary and abs(h) <= tol_y), ref=int(k), outer=outer)


def relax_holding_atoms(energy: Callable, to_heavy: Callable, from_heavy_grad: Callable, lig_idx: np.ndarray,
                        x0: np.ndarray, *, k: float = 50.0, gtol: float = 0.5, max_iter: int = 3000) -> np.ndarray:
    """Staged start (restrained minimization, as in the preparation of a simulation): relax a generated structure with
    the heavy atoms the score depends on (``lig_idx``: the ligand and the residues near it) held near their places
    (harmonic, k kcal/mol/Å^2), so that the first large forces of the force field do not move the score."""
    r0 = np.array(x0, dtype=float).ravel()
    l0 = to_heavy(r0)[lig_idx]

    def f(rf):
        u, g = energy(rf)
        xh = to_heavy(rf)
        d = xh[lig_idx] - l0
        G = np.zeros_like(xh)
        G[lig_idx] = k * d
        return u + 0.5 * k * float((d * d).sum()), g + from_heavy_grad(G)

    res = minimize(f, r0, jac=True, method="L-BFGS-B", options={"maxiter": max_iter, "maxfun": 4 * max_iter, "gtol": gtol, "ftol": 0.0})
    return res.x


def drag_band(point: Callable, path: np.ndarray, x0: np.ndarray, *, observe: Callable | None = None,
              log: Callable | None = None) -> np.ndarray:
    """Out and back along ``path`` (P, 2); ``point(r, target, lam0) -> BandResult`` is one constrained minimization
    (:func:`band_minimize` with everything but these three arguments bound). Records as in
    :func:`tps_cofolding.adiabatic_mapping.drag.drag`: s = (score, y), lam = (band multiplier, y multiplier)."""
    path = np.asarray(path, dtype=float)
    n_pt = len(path)
    order = [(0, i) for i in range(n_pt)] + [(1, i) for i in range(n_pt - 1, -1, -1)]
    r, lam = np.array(x0, dtype=float).ravel(), None
    rows, keys = [], None
    for leg, i in order:
        res = point(r, path[i], lam)
        r, lam = res.x, res.lam
        ex = dict(observe(r)) if observe else {}
        keys = keys or sorted(ex)
        rows.append((leg, i, res.u, res.s, res.lam, res.viol, res.gmax, res.n_eval, res.converged, r.copy(), *[ex[q] for q in keys]))
        if log:
            log(leg, i, res)
    dt = [("leg", "i4"), ("index", "i4"), ("u", "f8"), ("s", "f8", (2,)), ("lam", "f8", (2,)), ("viol", "f8"), ("gmax", "f8"),
          ("n_eval", "i8"), ("converged", "?"), ("x", "f8", (r.size,))] + [(q, "f8") for q in (keys or [])]
    out = np.zeros(len(rows), dtype=dt)
    for j, row in enumerate(rows):
        out[j] = row
    return out


def refine_band(point: Callable, path: np.ndarray, x: np.ndarray, u: np.ndarray, lam: np.ndarray, s: np.ndarray, *,
                max_sweeps: int = 3, gain: float = 0.05, log: Callable | None = None):
    """As :func:`tps_cofolding.adiabatic_mapping.drag.refine`: sweep both ways, minimizing each point from its
    neighbour's structure, and keep the result where it converged and is lower by more than ``gain``."""
    path = np.asarray(path, dtype=float)
    x, u, lam, s = np.array(x, dtype=float), np.array(u, dtype=float), np.array(lam, dtype=float), np.array(s, dtype=float)
    n_pt, changed = len(path), []
    eps_band = max(float(abs(path[1, 0] - path[0, 0])) / 2.0, 1e-6) if n_pt >= 2 else 1.0
    for sweep in range(max_sweeps):
        n = 0
        for step, order in ((1, range(1, n_pt)), (-1, range(n_pt - 2, -1, -1))):
            for i in order:
                j = i - step
                res = point(x[j], path[i], lam[j])
                cur_viol_x = max(abs(float(s[i, 0]) - float(path[i, 0])) - eps_band, 0.0) / eps_band
                if res.converged and res.viol <= max(1.0, cur_viol_x) and res.u < u[i] - gain:
                    x[i], u[i], lam[i], s[i] = res.x, res.u, res.lam, res.s
                    n += 1
        changed.append(n)
        if log:
            log(sweep, n)
        if n == 0:
            break
    return x, u, lam, s, changed
