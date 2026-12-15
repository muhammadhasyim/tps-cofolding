"""The walk along a string, out and back, and the refinement sweep.

A string is a list of points in the plane of the collective variables (CVs). The system is carried from the first
point to the last and back: at every point the CVs are held at the point's values by Lagrange multipliers while the
energy is minimized over all other degrees of freedom (:func:`~tps_cofolding.adiabatic_mapping.minimizer.constrained_minimize`),
starting from the structure of the previous point. The system therefore follows one continuous branch of constrained
minima. Where there is a single branch the two legs agree; where a branch ends the system drops onto another, and
the two legs differ (hysteresis). The refinement sweep removes most of that dependence on direction.

:func:`drag` and :func:`refine` work on flat coordinates and know nothing about molecules; :func:`drag_structure`
applies them to a model structure and an energy function.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from tps_cofolding.adiabatic_mapping.minimizer import CVs, Energy, constrained_minimize


def drag(energy: Energy, cvs: CVs, path: np.ndarray, x0: np.ndarray, *, observe: Callable | None = None,
         log: Callable | None = None, **kw) -> np.ndarray:
    """Records (structured array) of the round trip along ``path`` (P, m): leg 0 is out, leg 1 is back.

    One record per constrained minimization, 2 P in all, in the order walked: ``leg``, ``index`` (of the path
    point), ``u`` (energy), ``s`` (CVs reached), ``lam`` (multipliers), ``viol`` (largest CV error), ``gmax``,
    ``n_eval``, ``converged``, ``x`` (flat coordinates), and one field per key of ``observe``.

    ``observe(x)`` may return a dict of extra floats to store with each record (geometry checks and the like).
    Keyword arguments go to :func:`constrained_minimize`; the multipliers and the spring constant of one point start
    the next. A spring that was stiffened at one hard point is capped at 16 times its starting value for the
    following point, so it does not stay stiff for the rest of the path.
    """
    path = np.asarray(path, dtype=float)
    n_pt, m = path.shape
    order = [(0, i) for i in range(n_pt)] + [(1, i) for i in range(n_pt - 1, -1, -1)]
    x = np.array(x0, dtype=float).ravel()
    lam = np.zeros(m)
    k0 = kw.pop("k", 50.0)
    k = k0
    rows, extra_keys = [], None
    for leg, i in order:
        r = constrained_minimize(energy, cvs, x, path[i], lam0=lam, k=k, **kw)
        x, lam = r.x, r.lam
        k = min(r.k, 16.0 * k0)  # a spring stiffened at one hard point does not stay stiff for the rest of the path
        ex = dict(observe(x)) if observe else {}
        extra_keys = extra_keys or sorted(ex)
        rows.append((leg, i, r.u, r.s, r.lam, r.viol, r.gmax, r.n_eval, r.converged, x.copy(), *[ex[q] for q in extra_keys]))
        if log:
            log(leg, i, r)
    dt = [("leg", "i4"), ("index", "i4"), ("u", "f8"), ("s", "f8", (m,)), ("lam", "f8", (m,)), ("viol", "f8"),
          ("gmax", "f8"), ("n_eval", "i8"), ("converged", "?"), ("x", "f8", (x.size,))] + [(q, "f8") for q in (extra_keys or [])]
    out = np.zeros(len(rows), dtype=dt)
    for j, row in enumerate(rows):
        out[j] = row
    return out


def refine(energy: Energy, cvs: CVs, path: np.ndarray, x: np.ndarray, u: np.ndarray, lam: np.ndarray, *,
           max_sweeps: int = 8, gain: float = 0.05, log: Callable | None = None, **kw):
    """Remove the dependence on direction: sweep along the path both ways, minimizing each point from its neighbour's
    structure and keeping the result where it is lower by more than ``gain``, until a full sweep changes nothing.

    ``x`` (P, n), ``u`` (P,), ``lam`` (P, m): one structure per point to start from (for instance the lower of the out
    and back legs of :func:`drag`, see :func:`lower_leg`). The targets stay on the path; only which structure sits at
    each point changes. Returns x, u, lam, s (P, m) and the number of points replaced in each sweep.
    """
    path = np.asarray(path, dtype=float)
    x, u, lam = np.array(x, dtype=float), np.array(u, dtype=float), np.array(lam, dtype=float)
    n_pt = len(path)
    s = np.array([cvs(xi)[0] for xi in x])
    k = kw.pop("k", 50.0)
    changed = []
    for sweep in range(max_sweeps):
        n = 0
        for step, order in ((1, range(1, n_pt)), (-1, range(n_pt - 2, -1, -1))):
            for i in order:
                j = i - step
                r = constrained_minimize(energy, cvs, x[j], path[i], lam0=lam[j], k=k, **kw)
                if r.converged and r.u < u[i] - gain:
                    x[i], u[i], lam[i], s[i] = r.x, r.u, r.lam, r.s
                    n += 1
        changed.append(n)
        if log:
            log(sweep, n)
        if n == 0:
            break
    return x, u, lam, s, changed


def subsample(path: np.ndarray, stride: int) -> np.ndarray:
    """Every ``stride``-th point of a path, always ending on its last point."""
    path = np.asarray(path)
    out = path[::stride]
    if stride > 1 and not np.allclose(out[-1], path[-1]):
        out = np.vstack([out, path[-1]])
    return out


def lower_leg(records: np.ndarray, fields: tuple[str, ...] = ("x", "u", "lam")) -> tuple[np.ndarray, ...]:
    """Per path point, the record of the leg with the lower energy (the out leg on a tie).

    ``records`` as returned by :func:`drag`. Returns the requested fields as arrays over the P path points, in the
    order of the path: the starting point of :func:`refine`.
    """
    o, b = records[records["leg"] == 0], records[records["leg"] == 1][::-1]
    names = set(records.dtype.names or ())
    if "converged" in names and "viol" in names:
        o_ok = np.asarray(o["converged"], dtype=bool) & (np.asarray(o["viol"], dtype=float) <= 1.0)
        b_ok = np.asarray(b["converged"], dtype=bool) & (np.asarray(b["viol"], dtype=float) <= 1.0)
        low = np.where(o_ok != b_ok, o_ok, o["u"] <= b["u"])
    elif "converged" in names:
        o_ok = np.asarray(o["converged"], dtype=bool)
        b_ok = np.asarray(b["converged"], dtype=bool)
        low = np.where(o_ok != b_ok, o_ok, o["u"] <= b["u"])
    else:
        low = o["u"] <= b["u"]
    return tuple(np.where(low, o["u"], b["u"]) if q == "u" else np.where(low[:, None], o[q], b[q]) for q in fields)


def drag_structure(energy_function, cv, path: np.ndarray, xh0: np.ndarray, *, observe: Callable | None = None,
                   sweeps: int = 8, k: float = 200.0, tol_cv: float = 0.01, gtol: float = 0.05,
                   max_inner: int = 5000, log: Callable | None = None, refine_log: Callable | None = None) -> dict:
    """Carry one model structure along ``path`` and back with an energy function, then refine.

    Parameters
    ----------
    energy_function
        An :class:`~tps_cofolding.forcefields.energy.EnergyFunction` built on the structure ``xh0``.
    cv
        Collective variables on the model's heavy atoms: ``xh (n_model, 3) -> (s (m,), J (m, n_model, 3))``.
    path
        (P, m) targets, in the units of the CVs.
    xh0
        (n_model, 3) Å, the model's heavy atoms at the start (the structure the energy function was built on).
    observe
        ``xh -> dict of floats`` stored with every record (:class:`~tps_cofolding.adiabatic_mapping.structure_checks.Geometry`).
    sweeps
        Refinement sweeps after the round trip (0: none).
    k, tol_cv, gtol, max_inner
        Spring constant (kcal/mol per squared CV unit), CV tolerance, largest remaining force (kcal/mol/Å) and
        iteration limit of the minimizations.

    Returns
    -------
    dict of arrays, one row per record of the round trip (2 P rows: ``leg``, ``index``, ``u``, ``s``, ``lam``,
    ``viol``, ``gmax``, ``n_eval``, ``converged`` and the observed quantities), ``xh`` (2 P, n_model, 3) the heavy
    atoms of every record in single precision, ``path``, and after refinement ``ref_u``, ``ref_s``, ``ref_lam``,
    ``ref_xh`` (one row per path point), ``ref_changed`` (points replaced per sweep) and ``ref_<observed>``.
    Energies in kcal/mol, lengths in Å.
    """
    from tps_cofolding.adiabatic_mapping.cvs import flat_energy, on_force_field_atoms
    from tps_cofolding.forcefields.energy import ModelAtoms

    n = len(energy_function.x0)
    model = ModelAtoms(energy_function.heavy, xh0)
    energy = flat_energy(energy_function, n)
    cvs = on_force_field_atoms(cv, model, n)
    look = (lambda xf: observe(model(xf.reshape(n, 3)))) if observe else None
    path = np.asarray(path, dtype=float)
    rec = drag(energy, cvs, path, energy_function.x0, observe=look, log=log, k=k, tol_cv=tol_cv, gtol=gtol,
               max_inner=max_inner)
    out = {"xh": np.stack([model(x) for x in rec["x"].reshape(len(rec), n, 3)]).astype(np.float32), "path": path,
           **{q: rec[q] for q in rec.dtype.names if q != "x"}}
    if sweeps > 0:
        x_low, u_low, lam_low = lower_leg(rec)
        rx, ru, rlam, rs, changed = refine(energy, cvs, path, x_low, u_low, lam_low, max_sweeps=sweeps, log=refine_log,
                                           k=k, tol_cv=tol_cv, gtol=gtol, max_inner=max_inner)
        out.update(ref_u=ru, ref_s=rs, ref_lam=rlam, ref_changed=np.array(changed),
                   ref_xh=np.stack([model(x) for x in rx.reshape(len(rx), n, 3)]).astype(np.float32))
        if observe:
            obs = [observe(model(xi.reshape(n, 3))) for xi in rx]
            out.update({"ref_" + q: np.array([ob[q] for ob in obs]) for q in obs[0]})
    return out
