"""Walk a list of CV targets out and back, each constrained minimization starting from the previous structure."""
from __future__ import annotations

import numpy as np

from scripts.paper.string_drag.minimizer import constrained_minimize


def drag(energy, cvs, path, x0, *, observe=None, log=None, **kw) -> np.ndarray:
    """Records (structured array) of the round trip along ``path`` (P, m): leg 0 is out, leg 1 is back.

    ``observe(x)`` may return a dict of extra floats to store with each record (geometry checks and the like).
    Keyword arguments go to :func:`constrained_minimize`; the multipliers and the spring constant of one point seed the next.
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


def refine(energy, cvs, path, x, u, lam, *, max_sweeps=8, gain=0.05, log=None, **kw):
    """Remove the dependence on direction: sweep along the path both ways, minimizing each point from its neighbour's
    structure and keeping the result where it is lower by more than ``gain``, until a full sweep changes nothing.

    ``x`` (P, n), ``u`` (P,), ``lam`` (P, m): one structure per point to start from (for instance the lower of the out
    and back legs of :func:`drag`). The targets stay on the path; only which structure sits at each point changes.
    Returns x, u, lam, s (P, m) and the number of points replaced in each sweep.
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
