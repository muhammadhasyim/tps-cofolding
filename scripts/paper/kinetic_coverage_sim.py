"""Minimal model of coverage (Results, "Exploration vs. exploitation"; appendix Figure on height diffusion).

Minimal model of coverage under a flattening bias with a proposal that is reversible w.r.t. the unbiased model.

CV coordinates xi in R^d with p = N(0, I) (so the height above the minimum is u = |xi|^2 / 2). Each coordinate is a sum
of K scale components, xi = sum_j a_j e_j, e_j ~ N(0, I_d): component j is the part of the terminal CV decided by the
noise injected at ladder step j. For Gaussian data of variance v under a variance-exploding diffusion the part still
undecided at noise level sigma has variance share S(sigma) = sigma^2 / (v + sigma^2); a_j^2 = S(sigma_j) - S(sigma_{j+1}).

A shooting move draws a ladder index k (EDM law, sigma = sigma_data exp(P_mean + P_std Z) snapped in log sigma, or
k = 0 always for the single-scale control) and refreshes the suffix j >= k with correlation rho. It is reversible
w.r.t. p. Target: the converged well-tempered distribution q ~ exp(-g(u)), g = u/gamma below u_sat, u - dE above.
"""
import argparse, json
import numpy as np


def ladder(K=200, smax=160.0, smin=0.0064, rho_k=7.0):
    i = np.arange(K) / (K - 1)
    return (smax ** (1 / rho_k) + i * (smin ** (1 / rho_k) - smax ** (1 / rho_k))) ** rho_k


def g(u, gamma, dE):
    usat = dE / (1 - 1 / gamma)
    return np.where(u < usat, u / gamma, u - dE)


def run(d=2, w=143, T=6000, gamma=10.0, dE=16.04, v=4.0, rho=0.8, mode="edm", cap=25.0, nbins=5000, seed=0,
        p_mean=-1.2, p_std=1.5, sdata=16.0, K=200):
    rng = np.random.default_rng(seed)
    sig = ladder(K)
    S = sig ** 2 / (v + sig ** 2)
    a2 = S - np.append(S[1:], 0.0)
    a2 = a2 / a2.sum()  # the first component carries the share above sigma_max
    a = np.sqrt(a2)
    e = rng.standard_normal((w, K, d))
    xi = np.einsum("j,wjd->wd", a, e)
    # bins: cubic cells of the support {u <= cap}, sized to give about nbins cells
    from math import gamma as G, pi
    vol = pi ** (d / 2) / G(d / 2 + 1) * (2 * cap) ** (d / 2)
    h = (vol / nbins) ** (1 / d)
    visited = set()
    n_support = None
    # exact number of cells whose centre lies in the support
    m = int(np.ceil(np.sqrt(2 * cap) / h)) + 1
    grid = np.stack(np.meshgrid(*[(np.arange(-m, m) + 0.5) * h] * d, indexing="ij"), -1).reshape(-1, d)
    n_support = int(((grid ** 2).sum(1) / 2 <= cap).sum())
    logsig = np.log(sig)
    marks = np.unique(np.round(np.geomspace(1, T, 60)).astype(int))
    out = {"rounds": [], "coverage": [], "u_mean": [], "u_q90": [], "u_max": [], "acc": []}
    acc_win = []
    umax = 0.0
    for t in range(1, T + 1):
        if mode == "edm":
            s = sdata * np.exp(p_mean + p_std * rng.standard_normal(w))
            k = np.abs(np.log(s)[:, None] - logsig[None, :]).argmin(1)
        else:
            k = np.zeros(w, dtype=int)
        mask = (np.arange(K)[None, :] >= k[:, None])[:, :, None]
        z = rng.standard_normal((w, K, d))
        e_new = np.where(mask, rho * e + np.sqrt(1 - rho ** 2) * z, e)
        xi_new = np.einsum("j,wjd->wd", a, e_new)
        u, u_new = (xi ** 2).sum(1) / 2, (xi_new ** 2).sum(1) / 2
        # proposal reversible w.r.t. p, target q: ratio = exp(-(g(u') - u') + (g(u) - u))
        logr = -(g(u_new, gamma, dE) - u_new) + (g(u, gamma, dE) - u)
        ok = np.log(rng.random(w)) < logr
        e[ok] = e_new[ok]
        xi[ok] = xi_new[ok]
        acc_win.append(ok.mean())
        u = (xi ** 2).sum(1) / 2
        umax = max(umax, float(u.max()))
        inside = u <= cap
        for cell in map(tuple, np.floor(xi[inside] / h).astype(int)):
            visited.add(cell)
        if t in marks:
            out["rounds"].append(int(t)); out["coverage"].append(len(visited) / n_support)
            out["u_mean"].append(float(u.mean())); out["u_q90"].append(float(np.quantile(u, 0.9)))
            out["u_max"].append(umax); out["acc"].append(float(np.mean(acc_win))); acc_win = []
    out["n_support"] = n_support
    return out


OUT = __import__("pathlib").Path(__file__).resolve().parents[2] / "outputs/analysis/scaling_laws/kinetic_20261109"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUT / "sim.json"))
    ap.add_argument("--T", type=int, default=6000)
    a = ap.parse_args()
    res = {}
    for name, kw in {
        "edm_d2": dict(d=2), "single_d2": dict(d=2, mode="single"), "edm_d1": dict(d=1, nbins=400),
        "edm_d3": dict(d=3, nbins=20000), "edm_d2_v1": dict(d=2, v=1.0), "edm_d2_v25": dict(d=2, v=25.0),
        "edm_d2_gamma30_dE100": dict(d=2, gamma=30.0, dE=100.0), "edm_d2_dE100": dict(d=2, dE=100.0),
    }.items():
        res[name] = run(T=a.T, **kw)
        r = np.array(res[name]["rounds"]); c = np.array(res[name]["coverage"]); um = np.array(res[name]["u_mean"])
        sel = (r >= 30) & (r <= 1000)
        print(name, "n_support", res[name]["n_support"], "cov exp 30-1000:", round(float(np.polyfit(np.log(r[sel]), np.log(c[sel]), 1)[0]), 3),
              "u_mean exp:", round(float(np.polyfit(np.log(r[sel]), np.log(um[sel]), 1)[0]), 3),
              "cov@30,100,300,1000,end:", [round(float(np.interp(np.log(q), np.log(r), c)), 3) for q in (30, 100, 300, 1000, r[-1])],
              "u_mean@100,1000:", [round(float(np.interp(np.log(q), np.log(r), um)), 2) for q in (100, 1000)],
              "acc@100,1000:", [round(float(np.interp(np.log(q), np.log(r), res[name]["acc"])), 3) for q in (100, 1000)], flush=True)
    json.dump(res, open(a.out, "w"))
