"""Height walk of the real walkers at stationarity (10 Nov 2026): diffusion coefficient of the height u = F - F_0 on the
pooled surface, its stationary density, and the mean first-passage time to a height level from a stationary start,
against the quadrature of the height Fokker-Planck equation with constant D_u,

    E[tau(a)] = (1/D_u) [ int_0^a Pi^2/pi du + int_a^inf (1 - Pi)^2/pi du ]      (Pi: cumulative of the density pi),

which for pi = exp(-u/gamma)/gamma is (gamma^2/D_u)(exp(a/gamma) - 2a/gamma).

    PYTHONPATH=. nice pixi run python scripts/paper/error_walk/height_first_passage.py
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import occupation_walk as ow
from scripts.progress_report import frontier_absolute as fa

HERE = Path(__file__).resolve().parents[3] / "outputs/analysis/scaling_laws/error_walk_20261110"  # outputs
LEVELS = (1.0, 2.0, 3.0, 4.0, 6.0, 8.0)


def level_fp(u, a):
    """Mean wait from a stationary start to the next crossing of level a (rounds x walkers heights)."""
    R, W = u.shape
    side = u >= a
    tot = 0.0; cens = 0
    for w in range(W):
        idx = np.flatnonzero(side[1:, w] != side[:-1, w]) + 1  # rounds at which the walker is first on the other side
        if idx.size == 0:
            tot += R * R; cens += R; continue
        gaps = np.diff(np.r_[idx, idx[0] + R])
        tot += float((gaps * (gaps + 1) / 2).sum())
        cens += int(R - idx[-1])
    return tot / (R * W), cens / (R * W)


def quadrature(pi, du, a, D):
    P = np.cumsum(pi) * du
    P = P / P[-1]; pi = pi / (pi.sum() * du)
    grid = (np.arange(len(pi)) + 0.5) * du
    ok = pi > 0
    below = ok & (grid < a); above = ok & (grid >= a)
    return float(((P[below] ** 2 / pi[below]).sum() + ((1 - P[above]) ** 2 / pi[above]).sum()) * du / D)


def analyse(t, m):
    fx, fy, inside, bias = ow.load(t, m)
    R, W = fx.shape
    G = fa.load_gathered(t); C = G["cells"]
    pooled = fa.pool({k: c["raw"] for k, c in C.items()}, {k: c["bin_ess"] for k, c in C.items()})
    sm = fa.smooth(pooled.reshape(ow.NF, ow.NF), sigma=1.0)
    with np.errstate(divide="ignore"):
        F = -np.log(sm / sm.max())
    u = np.where(inside, F[np.clip(fx, 0, ow.NF - 1), np.clip(fy, 0, ow.NF - 1)], np.nan)
    t0 = R // 3
    u = u[t0:]
    good = np.isfinite(u).all(0)  # walkers that stay on the map
    u = u[:, good]
    res = {"target": t, "method": m, "walkers_used": int(good.sum()), "rounds": int(u.shape[0]), "mean_u": float(u.mean()),
           "q90_u": float(np.quantile(u, 0.9))}
    D = {}
    for k in (1, 10, 50):
        d2 = (u[k:] - u[:-k]) ** 2
        D[k] = float(d2.mean() / (2 * k))
        for lo, hi in ((0, 3), (3, 6), (6, 10), (10, 30)):
            sel = (u[:-k] >= lo) & (u[:-k] < hi)
            if sel.sum() > 1000:
                D[f"{k}_{lo}-{hi}"] = float(d2[sel].mean() / (2 * k))
    res["D_u"] = D
    du = 0.25
    pi = np.histogram(u, bins=np.arange(0, 40 + du, du))[0].astype(float)
    res["levels"] = {}
    for a in LEVELS:
        tau, cens = level_fp(u, a)
        res["levels"][a] = {"measured": tau, "censored": cens, "quad_D0.3": quadrature(pi, du, a, 0.3),
                            "quad_D1": quadrature(pi, du, a, D[1]), "quad_D10": quadrature(pi, du, a, D[10]),
                            "exp_gamma10_D0.3": 100 / 0.3 * (np.exp(a / 10) - 2 * a / 10)}
    return res


if __name__ == "__main__":
    out = {}
    for t, m in [("1a9u", "opes_metad"), ("1a9u", "opes_explore"), ("cryptic", "opes_metad"), ("cryptic", "opes_explore"),
                 ("mek1", "opes_metad")]:
        r = analyse(t, m); out[f"{t}:{m}"] = r
        print(f"== {t}:{m} walkers {r['walkers_used']} rounds {r['rounds']} <u> {r['mean_u']:.1f} q90 {r['q90_u']:.1f}")
        print("   D_u:", {k: round(v, 3) for k, v in r["D_u"].items()})
        for a, q in r["levels"].items():
            print(f"   level {a:4.1f}: measured {q['measured']:7.0f} (cens {q['censored']:.2f})  quadrature D=0.3 {q['quad_D0.3']:7.0f}  D(lag1) {q['quad_D1']:7.0f}  D(lag10) {q['quad_D10']:7.0f}   exp-formula {q['exp_gamma10_D0.3']:6.0f}", flush=True)
    (HERE / "height_first_passage.json").write_text(json.dumps(out, indent=1))
