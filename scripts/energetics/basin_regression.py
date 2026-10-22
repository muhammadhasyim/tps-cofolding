#!/usr/bin/env python
"""Basin physics summary: is each basin a physical minimum, and does its -ln p follow energy (depth) or width?

Reads ``physics_{chignolin,protein}.json`` (``basin_physics.py``) and the basin maps (``basin_structures/selection.json``,
``chignolin_states.json``). Per target and basin: the weighted share of structures with protein or ligand clashes,
Ramachandran outliers per 100 residues, cis non-Pro peptides, the heavy-atom RMSD moved on minimisation, and the
weighted mean minimised energy U (amber14/GAFF2 + OBC2, kJ/mol) with a bootstrap standard error.

Depth and width on the model's own map: with f the -ln p of the map's bins, a basin's -ln p splits exactly into its
depth, the lowest f in it, and its width term, -ln sum over its bins of exp(-(f - f_min)) (minus the log of its
effective number of bins), both relative to basin 1.

The comparison with physics regresses -ln(p_k/p_1) on beta (<U>_k - <U>_1) at 300 K through the origin: a slope of 1
would mean the model's weights follow the minimised energy at room temperature.

    python -m scripts.energetics.basin_regression
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs/analysis/energetics/physics"
SEL = REPO / "outputs/analysis/basin_structures/selection.json"
KT = 0.0083144626 * 300.0  # kJ/mol
NAMES = {"chignolin": "Chignolin", "mek1": "MAP2K1–FZC", "cryptic": "EF-Tu", "1a9u": "p38α–SB203580"}
#: measured chignolin unfolding at 300 K (Kührová et al. 2012, two-state CD fit)
CHIG_DH, CHIG_DS = 20.6, 66.9e-3  # kJ/mol, kJ/mol/K


def map_split(target: str) -> dict:
    """Depth and width (relative to basin 1) of each basin of a target's map."""
    S = json.loads(SEL.read_text())[target]
    nb = S["nb"]
    f = np.array([[np.nan if v is None else v for v in r] for r in S["f"]])
    if target == "chignolin":
        D = json.loads((OUT / "chignolin_states.json").read_text())
        ey = np.linspace(*S["y"], nb + 1)
        yc = np.broadcast_to(0.5 * (ey[1:] + ey[:-1]), (nb, nb))
        masks = {1: yc < D["fray_A"], 2: yc >= D["fray_A"]}
    else:
        lab = np.array(S["labels"])
        masks = {k + 1: lab == b["label"] for k, b in enumerate(S["basins"])}
    out = {}
    for k, m in masks.items():
        fk = f[m & np.isfinite(f)]
        fmin = float(fk.min())
        out[k] = {"depth": fmin, "width": float(-np.log(np.exp(-(fk - fmin)).sum())), "n_bins": int(fk.size),
                  "lnp": float(-np.log(np.exp(-fk).sum()))}
    for k in out:
        for key in ("depth", "width", "lnp"):
            out[k][key + "_rel"] = out[k][key] - out[1][key]
    return out


def wmean(x: np.ndarray, w: np.ndarray, rng: np.random.Generator, n_boot: int = 400) -> tuple[float, float]:
    m = float(np.average(x, weights=w))
    if len(x) < 2:
        return m, float("nan")
    bs = [np.average(x[i], weights=w[i]) for i in (rng.integers(0, len(x), len(x)) for _ in range(n_boot)) if w[i].sum() > 0]
    return m, float(np.std(bs))


def summarise() -> dict:
    rows = []
    for name in ("physics_chignolin.json", "physics_protein.json"):
        p = OUT / name
        if p.is_file():
            rows += [r for r in json.loads(p.read_text()) if r.get("ok")]
    rng = np.random.default_rng(0)
    doc: dict = {"kT_kJ": KT, "targets": {}}
    for t in NAMES:
        R = [r for r in rows if r["target"] == t]
        if not R:
            continue
        split = map_split(t)
        basins = {}
        for k in sorted({r["basin_rank"] for r in R}):
            B = [r for r in R if r["basin_rank"] == k]
            w = np.array([r.get("wn", 1.0) for r in B], dtype=float)
            w = w / w.sum()
            u = np.array([r["u_min"] for r in B])
            um, use = wmean(u, w, rng)
            e = {
                "n": len(B), "pop": B[0]["pop"], "label": str(B[0]["basin"]),
                "clash_share": float(np.sum(w * np.array([r["clashes"] > 0 for r in B]))),
                "clashes_mean": float(np.sum(w * np.array([r["clashes"] for r in B]))),
                "clashes_after_mean": float(np.sum(w * np.array([r["clashes_after"] for r in B]))),
                "rama_per100": float(np.sum(w * np.array([100 * len(r["rama_outliers"]) / max(r["n_rama"], 1) for r in B]))),
                "cis_nonpro_mean": float(np.sum(w * np.array([len(r["cis_nonpro"]) for r in B]))),
                "d_residues_mean": float(np.sum(w * np.array([len(r["d_residues"]) for r in B]))),
                "rmsd_min_A": float(np.sum(w * np.array([r["rmsd_min_A"] for r in B]))),
                "drop_kJ": float(np.sum(w * np.array([r["u_start"] - r["u_min"] for r in B]))),
                "u_min": um, "u_min_se": use, "u_sd": float(np.sqrt(np.sum(w * (u - um) ** 2))),
                "map": split.get(k),
            }
            if "interaction" in B[0]:
                for key in ("interaction", "ligand_strain", "lig_clashes", "lig_intra_clashes", "lig_min_dist"):
                    v = np.array([r[key] for r in B], dtype=float)
                    e[key], e[key + "_se"] = wmean(v, w, rng)
                e["lig_stereo_flipped_share"] = float(np.sum(w * np.array([len(r["lig_stereo_flipped"]) > 0 for r in B])))
            basins[k] = e
        for k, e in basins.items():
            e["beta_dU"] = (e["u_min"] - basins[1]["u_min"]) / KT
            e["beta_dU_se"] = float(np.hypot(e["u_min_se"], basins[1]["u_min_se"]) / KT) if k > 1 else 0.0
            e["lnp_rel"] = -np.log(e["pop"] / basins[1]["pop"])
        doc["targets"][t] = basins
    # regression through the origin over the basins beyond the first, weighted by 1/se^2
    pts = [(e["beta_dU"], e["lnp_rel"], e["beta_dU_se"], t, k) for t, B in doc["targets"].items() for k, e in B.items()
           if k > 1 and np.isfinite(e["beta_dU_se"])]
    if pts:
        x = np.array([p[0] for p in pts])
        y = np.array([p[1] for p in pts])
        s = np.array([max(p[2], 0.5) for p in pts])
        # errors are in x; fit x = y / slope -> regress x on y through the origin, then invert
        wx = 1 / s ** 2
        inv = float(np.sum(wx * x * y) / np.sum(wx * y * y))
        inv_se = float(np.sqrt(1 / np.sum(wx * y * y)))
        doc["regression"] = {"points": [{"target": t, "basin": k, "beta_dU": a, "beta_dU_se": c, "lnp_rel": b}
                                        for a, b, c, t, k in pts],
                             "beta_dU_per_lnp": inv, "beta_dU_per_lnp_se": inv_se,
                             "note": "x = beta dU regressed on y = -ln(p_k/p_1) through the origin (errors in x): the "
                                     "minimised energy change per unit of the model's -ln p; 1 = Boltzmann at 300 K"}
    doc["chignolin_experiment"] = {"dH_kJ": CHIG_DH, "beta_dH": CHIG_DH / KT, "minus_TdS_kT": -300 * CHIG_DS / KT,
                                   "dG_kT": (CHIG_DH - 300 * CHIG_DS) / KT}
    return doc


def figure(doc: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for f_ in sorted(Path.home().joinpath(".local/share/fonts/cmu").glob("cmun*.otf")):
        font_manager.fontManager.addfont(str(f_))
    plt.rcParams.update({"font.family": "serif", "font.serif": ["CMU Serif"], "mathtext.fontset": "cm",
                         "axes.formatter.use_mathtext": True, "font.size": 7})
    col = {"chignolin": "#2a78d6", "mek1": "#eb6834", "cryptic": "#1baf7a", "1a9u": "#9b59b6"}
    fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.1), gridspec_kw=dict(wspace=0.55))
    T = doc["targets"]
    labels, xs = [], []
    for t, B in T.items():
        for k, e in B.items():
            labels.append(f"{NAMES[t].split('–')[0]} {e['label'] if t == 'chignolin' else k}")
            xs.append((t, e))
    pos = np.arange(len(xs))
    ax = axs[0]
    ax.bar(pos - 0.2, [e["clash_share"] * 100 for _, e in xs], 0.4, color=[col[t] for t, _ in xs], alpha=0.9)
    ax.bar(pos + 0.2, [e["rama_per100"] for _, e in xs], 0.4, color=[col[t] for t, _ in xs], alpha=0.4)
    ax.set_xticks(pos, labels, rotation=70, fontsize=5.5)
    ax.set_ylabel("% clashing (dark), Rama outliers /100 res (light)", fontsize=6)
    ax.set_title("raw geometry", fontsize=7)
    ax = axs[1]
    ax.bar(pos, [e["rmsd_min_A"] for _, e in xs], 0.6, color=[col[t] for t, _ in xs])
    ax.set_xticks(pos, labels, rotation=70, fontsize=5.5)
    ax.set_ylabel("heavy-atom RMSD on minimisation (Å)", fontsize=6)
    ax.set_title("distance to a minimum", fontsize=7)
    ax = axs[2]
    R = doc.get("regression", {})
    for p in R.get("points", []):
        ax.errorbar(p["lnp_rel"], p["beta_dU"], yerr=p["beta_dU_se"], fmt="o", color=col[p["target"]], ms=3.5, lw=0.8)
    lim = max([abs(p["beta_dU"]) + p["beta_dU_se"] for p in R.get("points", [])] + [12])
    ax.plot([0, 12], [0, 12], color="0.5", lw=0.6, ls=(0, (3, 2)))
    ax.axhline(0, color="0.8", lw=0.5)
    ce = doc["chignolin_experiment"]
    ax.scatter([ce["dG_kT"]], [ce["beta_dH"]], marker="*", s=40, color=col["chignolin"], edgecolor="k", lw=0.4, zorder=5)
    ax.set_xlim(-0.5, 12.5)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel(r"model $-\ln(p_k/p_1)$", fontsize=6.5)
    ax.set_ylabel(r"$\beta\,\Delta\langle U\rangle$ minimised (300 K)", fontsize=6.5)
    ax.set_title("depth: energy vs weight", fontsize=7)
    ax = axs[3]
    for i, (t, e) in enumerate(xs):
        m = e.get("map")
        if not m:
            continue
        ax.bar(i, m["depth_rel"], 0.6, color=col[t])
        ax.bar(i, m["width_rel"], 0.6, bottom=m["depth_rel"] if m["width_rel"] >= 0 else 0, color=col[t], alpha=0.35)
        ax.plot([i - 0.3, i + 0.3], [m["lnp_rel"]] * 2, color="k", lw=0.8)
    ax.set_xticks(pos, labels, rotation=70, fontsize=5.5)
    ax.set_ylabel(r"$-\ln p$ rel. basin 1: depth (dark) + width (light)", fontsize=6)
    ax.set_title("model map: depth vs width", fontsize=7)
    for a in axs:
        a.tick_params(labelsize=5.8, length=2)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.88, bottom=0.33)
    fig.savefig(OUT / "basin_physics.png", dpi=240)
    fig.savefig(OUT / "basin_physics.pdf")


def main() -> None:
    doc = summarise()
    (OUT / "basin_physics_summary.json").write_text(json.dumps(doc, indent=1, default=float))
    figure(doc)
    for t, B in doc["targets"].items():
        for k, e in B.items():
            lig = (f" int {e['interaction']:.0f}±{e['interaction_se']:.0f} strain {e['ligand_strain']:.0f}±{e['ligand_strain_se']:.0f}"
                   if "interaction" in e else "")
            m = e.get("map") or {}
            print(f"{t:10s} {k} ({e['label']:7s}) n {e['n']:3d} -lnp {e['lnp_rel']:5.2f} [depth {m.get('depth_rel', float('nan')):5.2f} "
                  f"width {m.get('width_rel', float('nan')):5.2f}] clash {100 * e['clash_share']:4.0f}% rama {e['rama_per100']:.1f}/100 "
                  f"cis {e['cis_nonpro_mean']:.2f} D {e['d_residues_mean']:.2f} rmsd {e['rmsd_min_A']:.2f} drop {e['drop_kJ']:.0f} "
                  f"bdU {e['beta_dU']:6.1f}±{e['beta_dU_se']:.1f} (sd {e['u_sd'] / KT:.0f} kT){lig}")
    if "regression" in doc:
        r = doc["regression"]
        print(f"beta dU per unit -ln p: {r['beta_dU_per_lnp']:.2f} ± {r['beta_dU_per_lnp_se']:.2f}")


if __name__ == "__main__":
    main()
