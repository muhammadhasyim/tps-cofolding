"""First-passage times and occupation variance in the Gaussian height-diffusion model (10 Nov 2026).

Same walk as kinetic_20261109/height_diffusion_sim.py (proposal reversible w.r.t. p = N(0, I_d), converged
well-tempered target), run at stationarity. Bins are square cells of side H (in standard deviations of the unbiased CV);
the scored bins are those with centre height u <= UDOM. Reports per-sample relative variance of the occupation
(walker-to-walker), the first-passage prediction 2 E[tau] + 1 - 1/pi, and the memoryless value 1/pi - 1.

    PYTHONPATH=. nice pixi run python scripts/paper/error_walk/model_first_passage.py
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "outputs/analysis/scaling_laws/kinetic_20261109"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from height_diffusion_sim import ladder, g
import occupation_walk as ow

HERE = Path(__file__).resolve().parents[3] / "outputs/analysis/scaling_laws/error_walk_20261110"  # outputs


def simulate(d=2, w=143, T=12000, burn=4000, gamma=10.0, dE=16.04, v=4.0, rho=0.8, H=0.5, seed=0, p_mean=-1.2, p_std=1.5,
             sdata=16.0, K=200):
    rng = np.random.default_rng(seed)
    sig = ladder(K); S = sig ** 2 / (v + sig ** 2)
    a2 = S - np.append(S[1:], 0.0); a2 = a2 / a2.sum(); a = np.sqrt(a2)
    logsig = np.log(sig)
    e = rng.standard_normal((w, K, d))
    xi = np.einsum("j,wjd->wd", a, e)
    cells = np.zeros((T - burn, w, d), dtype=np.int16); us = np.zeros((T - burn, w), dtype=np.float32)
    du2 = []
    for t in range(T):
        s = sdata * np.exp(p_mean + p_std * rng.standard_normal(w))
        k = np.abs(np.log(s)[:, None] - logsig[None, :]).argmin(1)
        mask = (np.arange(K)[None, :] >= k[:, None])[:, :, None]
        z = rng.standard_normal((w, K, d))
        e_new = np.where(mask, rho * e + np.sqrt(1 - rho ** 2) * z, e)
        xi_new = np.einsum("j,wjd->wd", a, e_new)
        u, u_new = (xi ** 2).sum(1) / 2, (xi_new ** 2).sum(1) / 2
        logr = -(g(u_new, gamma, dE) - u_new) + (g(u, gamma, dE) - u)
        ok = np.log(rng.random(w)) < logr
        e[ok] = e_new[ok]; xi[ok] = xi_new[ok]
        if t >= burn:
            cells[t - burn] = np.floor(xi / H).astype(np.int16); us[t - burn] = (xi ** 2).sum(1) / 2
            du2.append(np.where(ok, (u_new - u) ** 2, 0.0).mean())
    return cells, us, 0.5 * float(np.mean(du2))


def analyse(udom=3.0, **kw):
    H = kw.get("H", 0.5); d = kw.get("d", 2)
    cells, us, Du = simulate(**kw)
    R, W, _ = cells.shape
    key = cells[..., 0].astype(np.int64) * 1000 + cells[..., 1].astype(np.int64) if d == 2 else cells[..., 0].astype(np.int64)
    rows = []
    for k in np.unique(key):
        c = np.array([k // 1000 if d == 2 else k, (k % 1000 if d == 2 else 0)], float)
        c0 = np.round(c[0]); c1 = k - c0 * 1000 if d == 2 else 0
        centre = (np.array([c0, c1][:d]) + 0.5) * H
        ub = float((centre ** 2).sum() / 2)
        if ub > udom:
            continue
        vis = key == k
        pi = vis.mean()
        tau, cens = ow.first_passage_stationary(vis)
        per_w = vis.mean(0)
        rows.append((ub, pi, R * per_w.var(ddof=1) / pi ** 2, 2 * tau + 1 - 1 / pi, tau, cens))
    A = np.array(rows)
    return {"H": H, "udom": udom, "gamma": kw.get("gamma", 10.0), "dE": kw.get("dE", 16.04), "n_bins": len(A), "D_u": Du,
            "mean_u": float(us.mean()), "mean_inv_pi": float((1 / A[:, 1]).mean()), "A2_walkers": float(A[:, 2].mean()),
            "A2_fp": float(A[:, 3].mean()), "mean_E_tau": float(A[:, 4].mean()), "censored": float(A[:, 5].mean()),
            "g": float((A[:, 2] * A[:, 1]).mean()), "rounds": R, "walkers": W}


if __name__ == "__main__":
    out = []
    for kw in [dict(H=0.5, udom=3.0), dict(H=0.5, udom=3.0, seed=1), dict(H=0.25, udom=3.0), dict(H=1.0, udom=3.0),
               dict(H=0.5, udom=3.0, gamma=30.0), dict(H=0.5, udom=3.0, dE=100.0), dict(H=0.5, udom=6.0)]:
        r = analyse(**kw); out.append(r); print(json.dumps(r), flush=True)
    (HERE / "model_first_passage.json").write_text(json.dumps(out, indent=1))
