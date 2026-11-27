"""Cross-method MBAR pooling on a synthetic landscape with a known answer."""
from __future__ import annotations

import numpy as np

from tps_cofolding.reweighting.mbar import mbar_log_weights, solve_mbar_free_energies

GRID = np.linspace(-3.0, 3.0, 241)
# three wells; the right one is rare (about 1e-5 of the mass) and is what the biased methods find
F_TRUE = 4.0 * (GRID**2 - 1.0) ** 2 * (GRID < 1.6) + (11.0 - 2.0 * np.exp(-((GRID - 2.3) ** 2) / 0.05)) * (GRID >= 1.6)


def _draw(log_p: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    p = np.exp(log_p - log_p.max())
    return rng.choice(GRID.size, size=n, p=p / p.sum())


def _methods(rng: np.random.Generator):
    """i.i.d. draws, plus two 'biased methods' whose bias grows over epochs (each epoch a static state)."""
    samples, states, biases = [], [], []
    samples.append(_draw(-F_TRUE, 20_000, rng))
    states.append(np.zeros(20_000, dtype=int))
    biases.append(np.zeros(GRID.size))
    k = 1
    for gamma, n_epochs in ((0.9, 5), (0.6, 5)):  # two methods, flattening the landscape progressively
        for e in range(n_epochs):
            v = -(1.0 - (1.0 - gamma) ** (e + 1)) * F_TRUE * gamma  # bias V_e (in kT), not the target's -F
            samples.append(_draw(-F_TRUE - v, 4_000, rng))
            states.append(np.full(4_000, k))
            biases.append(v)
            k += 1
    return np.concatenate(samples), np.concatenate(states), np.stack(biases)


def _pooled(idx, state, bias):
    u = bias[:, idx]  # u_k(x_n) = beta V_k(s_n) for every sample under every state
    n_k = np.bincount(state, minlength=bias.shape[0]).astype(float)
    sol = solve_mbar_free_energies(u, n_k, backend="numpy")
    return mbar_log_weights(u, n_k, sol.free_energies, backend="numpy")


def test_pooled_mbar_recovers_rare_well_that_iid_misses():
    rng = np.random.default_rng(7)
    idx, state, bias = _methods(rng)
    log_w = _pooled(idx, state, bias)
    w = np.exp(log_w - log_w.max())
    p = np.bincount(idx, weights=w, minlength=GRID.size)
    p /= p.sum()
    true = np.exp(-F_TRUE)
    true /= true.sum()
    rare = GRID >= 1.6
    assert abs(np.log(p[rare].sum()) - np.log(true[rare].sum())) < 0.15
    iid = np.bincount(idx[state == 0], minlength=GRID.size)
    assert iid[rare].sum() <= 5  # the i.i.d. draws alone barely see it


def test_pooled_mbar_is_accurate_across_the_landscape():
    """Over the main wells, the median bin is within 0.1 of the true -ln p (pooled normalisation)."""
    rng = np.random.default_rng(11)
    idx, state, bias = _methods(rng)
    log_w = _pooled(idx, state, bias)
    w = np.exp(log_w - log_w.max())
    p_mbar = np.bincount(idx, weights=w, minlength=GRID.size) + 1e-300
    true = np.exp(-F_TRUE)
    sel = (GRID > -1.5) & (GRID < 1.5)
    err_mbar = np.abs(np.log(p_mbar[sel] / p_mbar[sel].sum()) - np.log(true[sel] / true[sel].sum()))
    assert np.median(err_mbar) < 0.1


def test_single_state_and_iid_reductions():
    rng = np.random.default_rng(3)
    idx = _draw(-F_TRUE, 5_000, rng)
    u = np.zeros((1, idx.size))
    lw = mbar_log_weights(u, np.array([idx.size], float), np.zeros(1), backend="numpy")
    assert np.allclose(lw, lw[0])  # i.i.d. only: uniform weights
    v = 0.5 * F_TRUE
    u1 = v[idx][None, :]
    lw1 = mbar_log_weights(u1, np.array([idx.size], float), np.zeros(1), backend="numpy")
    snis = v[idx] - np.log(np.exp(v[idx] - v[idx].max()).sum()) - v[idx].max()
    assert np.allclose(lw1 - lw1.max(), snis - snis.max())  # one biased state: MBAR == SNIS


def _audit_row(**kw):
    row = dict(cls="rejected", why_class="other", open=False, n5=20.0, persistence=2.0, stat_err=0.1, in_sup=True, ess=100.0,
               xy=[1.0, 2.0], F=8.0)
    return {**row, **kw}


def _double_well_surface(nb=60):
    x, y = np.meshgrid(np.arange(float(nb)), np.arange(float(nb)), indexing="ij")
    F = 6.0 - 6.0 * np.exp(-((x - 15) ** 2 + (y - 30) ** 2) / 60) - 3.0 * np.exp(-((x - 38) ** 2 + (y - 30) ** 2) / 60)
    return F - F.min()


def _line(path_id, pts, n=60):
    pts = np.asarray(pts, dtype=np.float64)
    seg = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    t = np.linspace(0.0, seg[-1], n)
    u = np.column_stack([np.interp(t, seg, pts[:, 0]), np.interp(t, seg, pts[:, 1])])
    return {"path_id": path_id, "string_u": u.tolist(), "string_xy": u.tolist(), "F": np.abs(u[:, 0] - 30.0).tolist()}
