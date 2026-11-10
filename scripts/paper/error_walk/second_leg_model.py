"""Time to enter a bin from local step statistics, tested in the Gaussian model (10 Nov 2026).

For a lazy diffusive walk in two CVs the mean first-passage time to a bin b from a stationary start is
E[tau_b] = Z_bb / pi_b with Z_bb = sum_{k>=0} (P^k_bb - pi_b) (fundamental matrix). A walker that sits in b either has
not moved yet (probability (1 - alpha)^k) or has diffused with local coefficient D_b, returning with probability
A_b / (4 pi D_b k) until that falls to pi_b, which gives

    Z_bb ~ 1/alpha + (A_b / (4 pi D_b)) * Lambda_b,   Lambda_b = ln(A_b / (4 pi D_b pi_b)) + gamma_E - 1,

with A_b the bin area, alpha the acceptance, D_b the CV diffusion coefficient per round. On a harmonic basin
D_b = D_u / (2 u_b). The variance factor is v_b = 2 E[tau_b] + 1 - 1/pi_b ~ [(2 - alpha)/alpha + (A_b/(2 pi D_b)) Lambda_b]/pi_b.

    PYTHONPATH=. nice pixi run python scripts/paper/error_walk/second_leg_model.py
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "outputs/analysis/scaling_laws/kinetic_20261109"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from height_diffusion_sim import ladder, g
import occupation_walk as ow

OUT = Path(__file__).resolve().parents[3] / "outputs/analysis/scaling_laws/error_walk_20261110"
EULER = 0.5772156649


def simulate_xy(w=143, T=12000, burn=4000, gamma=10.0, dE=16.04, v=4.0, rho=0.8, seed=0, p_mean=-1.2, p_std=1.5, sdata=16.0, K=200):
    d = 2
    rng = np.random.default_rng(seed)
    sig = ladder(K); S = sig ** 2 / (v + sig ** 2)
    a2 = S - np.append(S[1:], 0.0); a2 = a2 / a2.sum(); a = np.sqrt(a2)
    logsig = np.log(sig)
    e = rng.standard_normal((w, K, d))
    xi = np.einsum("j,wjd->wd", a, e)
    X = np.zeros((T - burn, w, d), dtype=np.float32)
    for t in range(T):
        s = sdata * np.exp(p_mean + p_std * rng.standard_normal(w))
        k = np.abs(np.log(s)[:, None] - logsig[None, :]).argmin(1)
        mask = (np.arange(K)[None, :] >= k[:, None])[:, :, None]
        z = rng.standard_normal((w, K, d))
        e_new = np.where(mask, rho * e + np.sqrt(1 - rho ** 2) * z, e)
        xi_new = np.einsum("j,wjd->wd", a, e_new)
        u, u_new = (xi ** 2).sum(1) / 2, (xi_new ** 2).sum(1) / 2
        ok = np.log(rng.random(w)) < -(g(u_new, gamma, dE) - u_new) + (g(u, gamma, dE) - u)
        e[ok] = e_new[ok]; xi[ok] = xi_new[ok]
        if t >= burn:
            X[t - burn] = xi
    return X


def predict(area, D, alpha, pi):
    c = area / (4 * np.pi * D)
    lam = np.log(np.maximum(c / pi, 1.0001)) + EULER - 1
    Z = 1 / alpha + c * np.maximum(lam, 0.0)
    return Z / pi, (2 * Z - 1) / pi + 1


def analyse(H=0.5, udom=3.0, **kw):
    X = simulate_xy(**kw).astype(float)
    R, W, _ = X.shape
    u = (X ** 2).sum(-1) / 2
    dX = X[1:] - X[:-1]
    moved = (dX ** 2).sum(-1) > 0
    du2 = (u[1:] - u[:-1]) ** 2
    D_u = float(0.5 * du2.mean()); alpha = float(moved.mean())
    cells = np.floor(X / H).astype(np.int64)
    key = cells[..., 0] * 1000 + cells[..., 1]
    rows = []
    for k in np.unique(key):
        c0 = np.round(k / 1000.0); c1 = k - c0 * 1000
        centre = (np.array([c0, c1]) + 0.5) * H
        ub = float((centre ** 2).sum() / 2)
        if ub > udom:
            continue
        vis = key == k
        pi = vis.mean()
        tau, cens = ow.first_passage_stationary(vis)
        here = vis[:-1]
        a_b = float(moved[here].mean())
        D_b = float((dX[here] ** 2).sum(-1).mean() / 4)  # per coordinate, per round (rejections count as zero steps)
        t_loc, v_loc = predict(H * H, D_b, a_b, pi)                       # measured local statistics
        t_har, v_har = predict(H * H, D_u / (2 * max(ub, H * H / 12)), alpha, pi)  # harmonic model: D_b = D_u / (2 u_b)
        rows.append((ub, pi, tau, 2 * tau + 1 - 1 / pi, t_loc, v_loc, t_har, v_har, a_b, D_b, D_u / (2 * max(ub, H * H / 12))))
    A = np.array(rows)
    r = {"H": H, "udom": udom, "gamma": kw.get("gamma", 10.0), "dE": kw.get("dE", 16.04), "n_bins": len(A), "D_u": D_u, "alpha": alpha,
         "E_tau_measured": float(A[:, 2].mean()), "E_tau_local": float(A[:, 4].mean()), "E_tau_harmonic": float(A[:, 6].mean()),
         "A2_measured": float(A[:, 3].mean()), "A2_local": float(A[:, 5].mean()), "A2_harmonic": float(A[:, 7].mean()),
         "memoryless": float((1 / A[:, 1]).mean() - 1),
         "median_ratio_local": float(np.median(A[:, 4] / A[:, 2])), "median_ratio_harmonic": float(np.median(A[:, 6] / A[:, 2])),
         "D_b_over_harmonic_median": float(np.median(A[:, 9] / A[:, 10])), "alpha_bins_mean": float(A[:, 8].mean())}
    return r


if __name__ == "__main__":
    out = []
    for kw in [dict(H=0.5), dict(H=0.25), dict(H=1.0), dict(H=0.5, udom=6.0), dict(H=0.5, gamma=30.0), dict(H=0.5, dE=100.0, T=16000, burn=6000)]:
        r = analyse(**kw); out.append(r)
        print(f"H={r['H']} udom={r['udom']} gamma={r['gamma']} dE={r['dE']} bins={r['n_bins']} D_u={r['D_u']:.3f} alpha={r['alpha']:.2f} (bins {r['alpha_bins_mean']:.2f}) "
              f"D_b/harm={r['D_b_over_harmonic_median']:.2f} | E[tau] measured {r['E_tau_measured']:.0f}  local {r['E_tau_local']:.0f}  harmonic {r['E_tau_harmonic']:.0f}  memoryless {r['memoryless']:.0f} "
              f"| A2 measured {r['A2_measured']:.0f} local {r['A2_local']:.0f} harmonic {r['A2_harmonic']:.0f} | med ratio local {r['median_ratio_local']:.2f} harmonic {r['median_ratio_harmonic']:.2f}", flush=True)
    (OUT / "second_leg_model.json").write_text(json.dumps(out, indent=1))
