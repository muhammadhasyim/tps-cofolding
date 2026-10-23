"""Figures of the energetics of the frozen ensembles, from whatever cells have results (cells without are skipped).

    PYTHONPATH=src:. python -m scripts.progress_report.energetics_figs

Writes ``fig_energetics_{temperature,clashes}.{png,pdf}`` into the energetics folder:

* temperature: (A) AMARO energy of the generated structures; (B) the per-structure ratio |grad U|^2 / laplacian U in kelvin
  from AMBER (all atoms, hydrogens relaxed); (C) the ensemble kT_conf of every cell, raw and without hard-clash outliers;
* clashes: (A) repulsive Lennard-Jones energy per residue of every complex, with the crystal value where scored;
  (B) closest ligand-protein heavy-atom distance; (C) the MAP2K1 side-chain pairs behind its clashes.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / "outputs/analysis/energetics_freeze_20261020"
KB = 0.0083144626  # kJ/(mol K)
#: One colour per system, fixed (Okabe-Ito), in the order of the figures.
SYSTEMS = {
    "kinase": ("Src kinase", "#0072B2"), "cryptic": ("EF-Tu (apo, matrix)", "#009E73"), "p38_apo": ("p38α, ligand-free", "#CC79A7"),
    "mek1": ("MAP2K1 + FZC", "#D55E00"), "1a9u": ("1A9U: p38α + SB2", "#E69F00"), "p38_gg5": ("p38α + 4-FPP", "#56B4E9"),
    "p38_sb2_gg5": ("p38α + SB203580 + 4-FPP", "#222222"),
}
METHOD_NAME = {"iid": "i.i.d.", "composite_metad": "Composite MetaD", "composite_explore": "Composite Explore",
               "opes_metad": "OPES MetaD", "opes_explore": "OPES Explore"}
COMPLEXES = ("mek1", "1a9u", "p38_gg5", "p38_sb2_gg5")
PROTEINS = ("kinase", "cryptic", "p38_apo")
#: Crystal-structure control scored with the same pipeline (energetics_pair_distances / session control, 22 Oct 2026).
CRYSTAL_REP_PER_RES = {"1a9u": 19.0}


def _wq(x, w, qs):
    o = np.argsort(x)
    c = np.cumsum(w[o]) / w.sum()
    return [float(x[o][min(np.searchsorted(c, q), x.size - 1)]) for q in qs]


def _style(plt):
    plt.rcParams.update({"font.size": 8, "font.family": "sans-serif", "axes.linewidth": 0.6, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#444444", "xtick.color": "#444444",
                         "ytick.color": "#444444", "axes.labelcolor": "#222222", "pdf.fonttype": 42, "legend.frameon": False})


def _load(t, m):
    o = OUT / t / m
    if not (o / "selection.npz").is_file():
        return None
    sel = np.load(o / "selection.npz")
    am = np.load(o / "amaro.npz") if (o / "amaro.npz").is_file() else None
    ab = np.load(o / "amber.npz", allow_pickle=True) if (o / "amber.npz").is_file() else None
    rep = json.loads((o / "report.json").read_text()) if (o / "report.json").is_file() else {}
    return {"w": sel["w_est"], "amaro": am, "amber": ab, "report": rep}


def fig_temperature(plt):
    fig = plt.figure(figsize=(8.2, 5.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.2], hspace=0.55, wspace=0.62, width_ratios=[1, 1.25])
    ax_a, ax_b, ax_c = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])

    # A: AMARO energy relative to the weighted median, i.i.d. cells (the rows with an energy)
    for t in PROTEINS + ("p38_gg5",):
        d = _load(t, "iid")
        if d is None or d["amaro"] is None:
            continue
        e, w = d["amaro"]["amaro_energy"], d["w"]
        ok = np.isfinite(e)
        e, w = e[ok], w[ok] / w[ok].sum()
        med = _wq(e, w, [0.5])[0]
        lo, hi = _wq(e - med, w, [0.002, 0.998])
        h, edges = np.histogram(e - med, bins=np.linspace(lo, hi, 60), weights=w)
        ax_a.step(edges[:-1], h / np.diff(edges), where="post", lw=1.2, color=SYSTEMS[t][1], label=SYSTEMS[t][0])
    ax_a.set_xlabel("AMARO energy minus the cell's median (kJ/mol)")
    ax_a.set_ylabel("share of the ensemble per kJ/mol")
    ax_a.set_title("A  Energy spread of generated structures (i.i.d.)", loc="left", fontsize=8, fontweight="bold")
    ax_a.legend(fontsize=6.5, loc="upper right")

    # B: AMBER per-structure ratio as a temperature: one dot per scored structure
    rng = np.random.default_rng(0)
    rows_b, ylab = [], []
    for t in COMPLEXES:
        for m in ("iid", "composite_metad"):
            d = _load(t, m)
            if d is None or d["amber"] is None:
                continue
            f, lap = d["amber"]["force_sq"], d["amber"]["laplacian"]
            ok = np.isfinite(f) & np.isfinite(lap) & (lap > 0)
            if ok.sum() < 10:
                continue
            rows_b.append((t, f[ok] / lap[ok] / KB))
            ylab.append(f"{SYSTEMS[t][0]} · {METHOD_NAME[m]}")
    for k, (t, temp) in enumerate(rows_b):
        on = temp[temp <= 400]
        ax_b.scatter(on, k + rng.uniform(-0.25, 0.25, on.size), s=7, color=SYSTEMS[t][1], alpha=0.75, lw=0)
        ax_b.plot([np.median(temp)] * 2, [k - 0.38, k + 0.38], color="black", lw=1.0, zorder=4)
        off = int((temp > 400).sum())
        if off:
            ax_b.text(404, k, f"+{off} above\n400 K", fontsize=5.5, ha="left", va="center", color="#555555", clip_on=False)
    ax_b.set_yticks(range(len(ylab)), ylab, fontsize=5.8)
    ax_b.invert_yaxis()
    ax_b.set_xlim(100, 400)
    ax_b.axvline(300, color="#888888", lw=0.8, ls=":")
    ax_b.set_xlabel("per-structure |∇U|² / ∇²U (K); bar = median")
    ax_b.set_title("B  Same ratio, structure by structure (AMBER)", loc="left", fontsize=8, fontweight="bold")
    ax_b.tick_params(axis="y", length=0)
    ax_b.spines["left"].set_visible(False)

    # C: ensemble kT_conf per cell: raw and without outliers; AMARO circles, AMBER squares
    labels, y = [], 0
    for t in PROTEINS + COMPLEXES:
        for m in ("iid", "composite_metad", "composite_explore", "opes_metad", "opes_explore"):
            d = _load(t, m)
            if d is None:
                continue
            r = d["report"]
            pts = []
            if r.get("amaro", {}).get("t_conf") and r["amaro"]["t_conf"].get("n", 0) >= 500:
                tc = r["amaro"]["t_conf"]
                pts.append(("o", tc["t_conf_K"], tc["lo"], tc["hi"], True))
                nt = r["amaro"].get("t_conf_without_tail", {})
                if nt.get("t_conf_K"):
                    pts.append(("o", nt["t_conf_K"], nt["lo"], nt["hi"], False))
            if r.get("amber", {}).get("t_conf_allatom"):
                a = r["amber"]
                pts.append(("s", a["t_conf_allatom"]["t_conf_K"], a["t_conf_allatom"]["lo"], a["t_conf_allatom"]["hi"], True))
                if a.get("t_conf_allatom_without_outliers"):
                    ro = a["t_conf_allatom_without_outliers"]
                    pts.append(("s", ro["t_conf_K"], ro["lo"], ro["hi"], False))
            if not pts:
                continue
            col = SYSTEMS[t][1]
            off = [v for _, v, _, _, _ in pts if np.isfinite(v) and v > 1500]
            if off:  # off the scale: arrow at the edge, the values beside it
                ax_c.annotate("", xy=(1480, y), xytext=(1250, y), arrowprops=dict(arrowstyle="->", color=col, lw=0.8))
                ax_c.text(1490, y, " / ".join(f"{v:.0e}" for v in off) + " K", fontsize=5.5, va="center", color="#555555")
            for mk, v, lo, hi, raw in pts:
                if not np.isfinite(v) or v > 1500:
                    continue
                ax_c.errorbar([v], [y + (0.0 if raw else 0.0)], xerr=[[max(v - lo, 0)], [max(hi - v, 0)]], fmt=mk, ms=4.5,
                              mfc=col if not raw else "white", mec=col, ecolor=col, elinewidth=0.8, capsize=1.5, zorder=3)
            labels.append((y, f"{SYSTEMS[t][0]} · {METHOD_NAME[m]}"))
            y += 1
    ax_c.set_yticks([p for p, _ in labels], [n for _, n in labels], fontsize=6.5)
    ax_c.invert_yaxis()
    ax_c.axvline(300, color="#888888", lw=0.8, ls=":")
    ax_c.axvspan(320, 450, color="#EEEEEE", lw=0, zorder=0)
    ax_c.set_ylim(len(labels) - 0.5, -1.3)
    ax_c.text(385, -0.95, "AMARO training range", fontsize=5.5, ha="center", va="center", color="#777777")
    ax_c.set_xlim(0, 1700)
    ax_c.set_xlabel("ensemble kT_conf = ⟨|∇U|²⟩ / ⟨∇²U⟩  (K)")
    ax_c.set_title("C  Configurational temperature of each cell", loc="left", fontsize=8, fontweight="bold", pad=16)
    ax_c.text(0.0, 1.015, "filled: without hard-clash outliers / high-energy tail    open: all structures    "
              "circle: AMARO (protein part)    square: AMBER (all atoms)", transform=ax_c.transAxes, fontsize=6, ha="left",
              va="bottom", color="#444444")
    for p in ("left",):
        ax_c.spines[p].set_visible(False)
    ax_c.tick_params(axis="y", length=0)
    fig.suptitle("Temperature implied by the generated structures", x=0.01, ha="left", fontsize=10, fontweight="bold")
    return fig


def fig_clashes(plt):
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.2), gridspec_kw={"wspace": 0.42})
    ax_a, ax_b, ax_c = axes
    # A: cumulative distribution of the repulsive LJ energy per residue, i.i.d. cells
    for t in COMPLEXES:
        d = _load(t, "iid")
        if d is None or d["amber"] is None:
            continue
        b = d["amber"]
        ok = np.isfinite(b["lj_repulsive"])
        x = np.sort(b["lj_repulsive"][ok] / b["n_res"][ok])
        ax_a.step(x, np.arange(1, x.size + 1) / x.size, where="post", lw=1.3, color=SYSTEMS[t][1], label=SYSTEMS[t][0])
        if t in CRYSTAL_REP_PER_RES:
            ax_a.plot([CRYSTAL_REP_PER_RES[t]], [0.0], marker="^", ms=7, color=SYSTEMS[t][1], mec="black", mew=0.7,
                      clip_on=False, zorder=5, label="1A9U crystal structure, same pipeline")
    ax_a.set_xscale("log")
    ax_a.set_xlabel("repulsive LJ energy per residue (kJ/mol)")
    ax_a.set_ylabel("fraction of structures below")
    ax_a.set_title("A  Steric repulsion", loc="left", fontsize=8, fontweight="bold")
    ax_a.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    # B: closest ligand-protein heavy-atom distance (cumulative)
    for t in COMPLEXES:
        d = _load(t, "iid")
        if d is None or d["amber"] is None:
            continue
        b = d["amber"]
        x = np.sort(b["lig_min_dist"][np.isfinite(b["lig_min_dist"])])
        ax_b.step(x, np.arange(1, x.size + 1) / x.size, where="post", lw=1.3, color=SYSTEMS[t][1])
    ax_b.set_xlabel("closest ligand–protein heavy-atom distance (Å)")
    ax_b.set_ylabel("fraction of structures below")
    ax_b.set_title("B  Ligand contact (colours as in A)", loc="left", fontsize=8, fontweight="bold")
    # C: MAP2K1 side-chain pairs (cumulative)
    p = OUT / "mek1/iid/pair_distances.npz"
    if p.is_file():
        z = np.load(p)
        for name, col in (("ARG225 NH2 - ARG270 NH2", "#D55E00"), ("ARG225 CZ - ARG270 CZ", "#E69F00"),
                          ("ASP247 OD2 - LYS289 NZ", "#0072B2")):
            x = np.sort(z[name])
            ax_c.step(x, np.arange(1, x.size + 1) / x.size, where="post", lw=1.3, color=col, label=name.replace(" - ", " – "))
        ax_c.axvline(3.0, color="#888888", lw=0.8, ls=":")
        ax_c.text(3.08, 0.04, "about a van der Waals\ncontact between N atoms", fontsize=5.5, color="#666666", va="bottom")
        ax_c.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    ax_c.set_xlim(0.8, 6.0)
    ax_c.set_xlabel("distance in the generated structure (Å)")
    ax_c.set_ylabel("fraction of structures below")
    ax_c.set_title("C  MAP2K1: the colliding side chains", loc="left", fontsize=8, fontweight="bold")
    fig.suptitle("Where the generated structures clash (i.i.d. cells, AMBER ff14SB + GAFF 2.11)", x=0.01, ha="left",
                 fontsize=10, fontweight="bold", y=1.03)
    return fig


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    for name, fn in (("temperature", fig_temperature), ("clashes", fig_clashes)):
        fig = fn(plt)
        for ext in ("png", "pdf"):
            fig.savefig(OUT / f"fig_energetics_{name}.{ext}", bbox_inches="tight", dpi=200)
        print("wrote", OUT / f"fig_energetics_{name}.png")


if __name__ == "__main__":
    main()
