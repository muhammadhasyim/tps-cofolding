"""Constrained minimizer and drag driver of scripts.paper.string_drag on energies known on paper."""
import numpy as np
import pytest

from scripts.paper.string_drag.drag import drag, refine
from scripts.paper.string_drag.minimizer import constrained_minimize

C = 1.0  # coupling of the hidden coordinate y to the first CV
A_FOLD = 8.0 / (3.0 * np.sqrt(3.0)) / C  # where a branch of the hidden coordinate ends


def toy_energy(x):
    """U(a, b, y) = (y^2 - 1)^2 - C a y + b^2 / 2: a and b are the CVs, y is hidden and bistable for |a| < A_FOLD."""
    a, b, y = x
    return (y * y - 1.0) ** 2 - C * a * y + 0.5 * b * b, np.array([-C * y, b, 4.0 * y * (y * y - 1.0) - C * a])


def toy_cvs(x):
    return np.array([x[0], x[1]]), np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def branch_y(a, sign):
    """The minimum over y on the branch of the given sign (root of 4y^3 - 4y = C a)."""
    r = np.roots([4.0, 0.0, -4.0, -C * a])
    r = r[np.abs(r.imag) < 1e-9].real
    r = [v for v in r if 12.0 * v * v - 4.0 > 0 and np.sign(v) == sign]
    return r[0]


def test_minimizer_holds_the_cvs_and_returns_the_slope():
    r = constrained_minimize(toy_energy, toy_cvs, np.array([0.3, 0.0, -1.0]), np.array([0.5, 0.7]), tol_cv=1e-6, gtol=1e-8)
    y = branch_y(0.5, -1)
    assert r.converged and np.abs(r.s - [0.5, 0.7]).max() < 1e-6
    assert r.x[2] == pytest.approx(y, abs=1e-5)
    assert r.u == pytest.approx((y * y - 1) ** 2 - C * 0.5 * y + 0.5 * 0.49, abs=1e-6)
    assert r.lam == pytest.approx([-C * y, 0.7], abs=1e-4)  # lambda_i = dE*/ds_i


def test_minimizer_with_a_nonlinear_cv():
    k, d0 = 30.0, 1.5  # two points joined by a spring; the CVs are their distance and the x of the first point

    def energy(x):
        p, q = x[:3], x[3:]
        d = np.linalg.norm(p - q)
        g = k * (d - d0) * (p - q) / d
        return 0.5 * k * (d - d0) ** 2, np.concatenate([g, -g])

    def cvs(x):
        p, q = x[:3], x[3:]
        d = np.linalg.norm(p - q)
        j = np.zeros((2, 6))
        j[0, :3], j[0, 3:], j[1, 0] = (p - q) / d, -(p - q) / d, 1.0
        return np.array([d, p[0]]), j

    r = constrained_minimize(energy, cvs, np.array([0.1, 0.0, 0.0, 1.4, 0.2, 0.0]), np.array([2.0, 0.0]), tol_cv=1e-6, gtol=1e-8)
    assert r.converged and r.s == pytest.approx([2.0, 0.0], abs=1e-6)
    assert r.u == pytest.approx(0.5 * k * 0.25, abs=5e-5) and r.lam[0] == pytest.approx(k * 0.5, abs=1e-3)


def test_drag_follows_a_branch_snaps_where_it_ends_and_shows_it_out_and_back():
    a = np.linspace(-2.0, 2.0, 81)
    path = np.column_stack([a, np.zeros_like(a)])
    rec = drag(toy_energy, toy_cvs, path, np.array([-2.0, 0.0, -1.2]), tol_cv=1e-6, gtol=1e-8)
    out, back = rec[rec["leg"] == 0], rec[rec["leg"] == 1]
    assert list(out["index"]) == list(range(81)) and list(back["index"]) == list(range(80, -1, -1))
    y_out, y_back = out["x"][:, 2], back["x"][:, 2]
    # out: the negative branch survives until a = +A_FOLD, back: the positive branch until a = -A_FOLD
    assert np.all(y_out[a < A_FOLD - 0.06] < 0) and np.all(y_out[a > A_FOLD + 0.06] > 0)
    yb = y_back[::-1]  # in the order of the path
    assert np.all(yb[a > -A_FOLD + 0.06] > 0) and np.all(yb[a < -A_FOLD - 0.06] < 0)
    # on the smooth stretch the energy is the analytic branch energy and equals the work of the holding forces
    i = np.flatnonzero(a < A_FOLD - 0.06)
    exact = np.array([(branch_y(v, -1) ** 2 - 1) ** 2 - C * v * branch_y(v, -1) for v in a[i]])
    assert out["u"][i] == pytest.approx(exact, abs=1e-6)
    lam, s = out["lam"][i], out["s"][i]
    work = np.concatenate([[0.0], np.cumsum(np.einsum("ij,ij->i", 0.5 * (lam[1:] + lam[:-1]), np.diff(s, axis=0)))])
    assert out["u"][i] - out["u"][0] == pytest.approx(work, abs=2e-3)
    # the gap between out and back is the reliability signal, and the round trip closes
    gap = np.abs(out["u"] - back["u"][::-1])
    assert gap[np.abs(a) < A_FOLD - 0.1].max() > 0.5 and gap[np.abs(a) > A_FOLD + 0.1].max() < 1e-6
    assert back["u"][-1] == pytest.approx(out["u"][0], abs=1e-6)


def test_refine_removes_the_dependence_on_direction():
    a = np.linspace(-2.0, 2.0, 81)
    path = np.column_stack([a, np.zeros_like(a)])
    rec = drag(toy_energy, toy_cvs, path, np.array([-2.0, 0.0, -1.2]), tol_cv=1e-6, gtol=1e-8)
    out = rec[rec["leg"] == 0]  # the outward leg alone overshoots on the negative branch up to a = +A_FOLD
    x, u, lam, s, changed = refine(toy_energy, toy_cvs, path, out["x"], out["u"], out["lam"], tol_cv=1e-6, gtol=1e-8, gain=1e-9)
    exact = np.array([min((branch_y(v, sg) ** 2 - 1) ** 2 - C * v * branch_y(v, sg) for sg in (-1, 1)
                          if abs(v) < A_FOLD or np.sign(v) == sg) for v in a])
    assert u == pytest.approx(exact, abs=1e-6)  # the lower of the two branches everywhere
    assert changed[0] > 0 and changed[-1] == 0
    assert np.all(x[a < 0, 2] < 0) and np.all(x[a > 0, 2] > 0)


def test_misplaced_methine_hydrogen_is_put_back():
    """A hydrogen on the same side as the three heavy neighbours of its carbon is moved to the far side; others stay."""
    from types import SimpleNamespace as NS

    from scripts.paper.string_drag.backends import fix_methine_hydrogens

    res = NS(name="ASP", id="268")
    names, els = ["CA", "N", "C", "CB", "HA", "HB"], ["C", "N", "C", "C", "H", "H"]
    atoms = [NS(index=i, name=n, element=NS(symbol=e), residue=res) for i, (n, e) in enumerate(zip(names, els))]
    top = NS(atoms=lambda: iter(atoms), bonds=lambda: iter([(atoms[0], atoms[k]) for k in (1, 2, 3, 4)] + [(atoms[3], atoms[5])]))
    t = 1.0 / np.sqrt(3.0)
    heavy = 1.5 * np.array([[t, t, -t], [t, -t, t], [-t, t, t]])  # three corners of a tetrahedron around the carbon
    right = -heavy.sum(0) / np.linalg.norm(heavy.sum(0)) * 1.09
    hb = heavy[2] + np.array([0.0, 0.0, 1.09])
    good = np.vstack([np.zeros(3), heavy, right, hb])
    assert fix_methine_hydrogens(top, good.copy()) == []
    bad = good.copy()
    bad[4] = -right  # the hydrogen pushed through the plane of the neighbours
    assert fix_methine_hydrogens(top, bad) == ["ASP268:CA"]
    assert np.allclose(bad[4], right, atol=1e-9) and np.allclose(bad[5], hb)


def test_model_atom_without_force_field_atom_is_carried():
    """A model atom the force field lacks rides on its nearest neighbour; a CV that depends on it is refused."""
    from scripts.paper.string_drag.run import ModelAtoms

    xh0 = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [1.5, 1.2, 0.0]])
    m = ModelAtoms(np.array([2, 0, -1]), xh0)  # model atom 2 has no force-field atom; atom 1 (1.2 A away) carries it
    x = np.array([[5.0, 5.0, 5.0], [9.0, 9.0, 9.0], [1.0, 2.0, 3.0]])  # force-field order: atoms 1, extra, 0
    xh = m(x)
    assert np.allclose(xh[0], x[2]) and np.allclose(xh[1], x[0]) and np.allclose(xh[2], x[0] + [0.0, 1.2, 0.0])
    jh = np.zeros((1, 3, 3))
    jh[0, 0] = [1.0, 2.0, 3.0]
    jac = m.jacobian(jh, 3)
    assert np.allclose(jac[0, 2], [1.0, 2.0, 3.0]) and np.allclose(jac[0, :2], 0.0)
    jh[0, 2, 0] = 0.1
    with pytest.raises(ValueError):
        m.jacobian(jh, 3)
