"""Mean first-passage time to a height level in the Gaussian model against the closed form of the height
Fokker-Planck equation for d_s = 2, E[tau(u)] = (gamma^2/D_u)(exp(u/gamma) - 2u/gamma) (10 Nov 2026).

    PYTHONPATH=. nice pixi run python scripts/paper/error_walk/model_levels.py
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_first_passage import simulate
from height_first_passage import level_fp, quadrature

HERE = Path(__file__).resolve().parents[3] / "outputs/analysis/scaling_laws/error_walk_20261110"  # outputs
out = {}
for name, kw in {"gamma10_nocap": dict(gamma=10.0, dE=100.0, T=16000, burn=6000), "gamma10_cap16": dict(gamma=10.0, dE=16.04),
                 "gamma5_nocap": dict(gamma=5.0, dE=100.0)}.items():
    cells, us, Du = simulate(**kw)
    u = us.astype(float)
    du = 0.25
    pi = np.histogram(u, bins=np.arange(0, 80 + du, du))[0].astype(float)
    g = kw["gamma"]
    rows = {}
    for a in (0.5, 1, 2, 3, 4, 6, 8, 10):
        tau, cens = level_fp(u, a)
        rows[a] = {"measured": tau, "censored": cens, "closed_form": g * g / Du * (np.exp(a / g) - 2 * a / g),
                   "quadrature": quadrature(pi, du, a, Du)}
    k = 10
    out[name] = {"D_u_accepted_steps": Du, "D_u_lag10": float(((u[k:] - u[:-k]) ** 2).mean() / (2 * k)), "mean_u": float(u.mean()), "levels": rows}
    print(name, "D_u", round(Du, 3), "D_u(lag 10)", round(out[name]["D_u_lag10"], 3), "<u>", round(float(u.mean()), 2), flush=True)
    for a, r in rows.items():
        print(f"   level {a:4.1f}: measured {r['measured']:6.0f}  closed form {r['closed_form']:6.0f}  quadrature {r['quadrature']:6.0f}  (cens {r['censored']:.2f})", flush=True)
(HERE / "model_levels.json").write_text(json.dumps(out, indent=1))
