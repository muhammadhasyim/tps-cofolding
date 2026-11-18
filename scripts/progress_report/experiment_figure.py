"""Supplementary figure of Part B: the model's motions against the crystals, and its states against the training set.

Panels (a)-(c), per residue along the sequence: the C-alpha displacement between the two crystal states superposed
on the target's rigid core, the displacement between the weighted mean structures of two of the model's states in the
same frame, and the model's weighted RMSF (all from the ``experiment_ensembles`` accumulators of the i.i.d. cell).
(a) EF-Tu, 1EXM -> 1TUI against compact -> open; (b) Src, 2SRC -> 1Y57 against the RMSF of the single basin; (c)
p38alpha, 1A9U -> 3HVC against the 4-FPP ATP-site basin -> lipid-pocket basin, and the RMSF with 4-FPP held in the
lipid pocket (SB203580 + 4-FPP), the lipid-pocket elements shaded. (d) For each protein state of the model, the C-alpha
RMSD of its i.i.d. structures to the nearest training structure (median, q10-q90) against their RMSD to the crystal of
that state (median, q10-q90; none for the half-open EF-Tu intermediate, drawn at its nearest crystal).

    python -m scripts.progress_report.experiment_figure
Writes third_party/boltz-tps-paper/figures/fig_experiment.pdf and outputs/analysis/experiment_check/fig_experiment.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from scripts.progress_report.experiment_basin_table import quantiles  # noqa: E402
from scripts.progress_report.experiment_ensembles import TARGETS, residues  # noqa: E402
from scripts.progress_report.experiment_flexibility import kabsch, moments  # noqa: E402

_REPO = Path(__file__).resolve().parents[2]
ENS = _REPO / "outputs/analysis/experiment_check/ensembles"
TRAIN = _REPO / "outputs/analysis/experiment_check/training"
OUT_PDF = _REPO / "third_party/boltz-tps-paper/figures/fig_experiment.pdf"
OUT_JSON = _REPO / "outputs/analysis/experiment_check/fig_experiment.json"
#: residue offsets to the numbering the paper uses (EF-Tu Thermus = model + 2, Src chicken = model + 81, p38 UniProt =
#: model + 3)
OFFSET = {"cryptic": 2, "kinase": 81, "p38_gg5": 3, "p38_sb2_gg5": 3}
#: label positions of panel (d), in its data coordinates (Angstrom)
LABEL_AT = {"Src basin": (2.6, 0.5), "EF-Tu open": (4.6, 1.8), "EF-Tu compact": (4.8, 5.4),
            "EF-Tu half-open": (7.6, 13.2)}


def profile(target: str, pair: tuple[str, str] | None, rmsf_target: str | None = None) -> dict:
    z = np.load(ENS / f"{target}__iid.npz")
    labels = [str(x) for x in z["labels"]]
    resn = np.asarray(z["resn"])
    states = [k[4:] for k in z.files if k.startswith("ref_")]
    xa, xb = z[f"ref_{states[0]}"], z[f"ref_{states[1]}"]
    ok = z[f"refmask_{states[0]}"].astype(bool) & z[f"refmask_{states[1]}"].astype(bool)
    for s, bad in TARGETS[target].get("bad_ref_residues", {}).items():
        if s in states[:2]:
            ok &= ~np.isin(resn, bad)
    core = ok & np.isin(resn, residues(TARGETS[target]["core"]))
    R, t = kabsch(xb[core], xa[core])
    disp = np.full(len(xa), np.nan)
    disp[ok] = np.linalg.norm(xb[ok] @ R.T + t - xa[ok], axis=1)
    nb = z["S0"].shape[1]
    out = {"resn": resn + OFFSET[target], "crystal": disp, "states": states}
    zr = np.load(ENS / f"{rmsf_target or target}__iid.npz")
    lr = [str(x) for x in zr["labels"]].index("all")
    out["rmsf"] = moments(zr["S0"][lr], zr["S1"][lr], zr["S2"][lr], np.ones(nb))[1]
    if pair:
        ia, ib = labels.index(pair[0]), labels.index(pair[1])
        ma = moments(z["S0"][ia], z["S1"][ia], z["S2"][ia], np.ones(nb))[0]
        mb = moments(z["S0"][ib], z["S1"][ib], z["S2"][ib], np.ones(nb))[0]
        out["model"] = np.linalg.norm(mb - ma, axis=1)
    return out


def state_points() -> list[dict]:
    """(nearest training structure, own crystal) per protein state, both as C-alpha RMSD quantiles."""
    pts = []
    eftu = json.loads((TRAIN / "cryptic.json").read_text())["per_sample"]
    z = np.load(ENS / "cryptic__iid.npz")
    labels = [str(x) for x in z["labels"]]
    own = {"compact": "1EXM", "open": "1TUI", "half_open": "1EXM"}
    for st in ("compact", "half_open", "open"):
        tr = eftu[f"domain_I:{st}"]["nearest_rmsd_A_q10_50_90"]
        i = labels.index(f"region_{st}")
        xt = quantiles(z[f"H_{own[st]}"][i], z["rmsd_bins"])
        pts.append({"label": f"EF-Tu {st.replace('_', '-')}", "train": tr, "crystal": xt,
                    "has_crystal": st != "half_open", "n": int(eftu[f"domain_I:{st}"]["n_structures"])})
    src = json.loads((TRAIN / "kinase.json").read_text()).get("per_sample", {})
    zk = np.load(ENS / "kinase__iid.npz")
    lk = [str(x) for x in zk["labels"]]
    if "alphaC_Aloop:basin1" in src:
        pts.append({"label": "Src basin", "train": src["alphaC_Aloop:basin1"]["nearest_rmsd_A_q10_50_90"],
                    "crystal": quantiles(zk["H_2SRC"][lk.index("basin1")], zk["rmsd_bins"]), "has_crystal": True,
                    "n": int(src["alphaC_Aloop:basin1"]["n_structures"])})
    return pts


def main() -> None:
    plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6, "font.family": "sans-serif"})
    ef = profile("cryptic", ("region_compact", "region_open"))
    sr = profile("kinase", None)
    p3 = profile("p38_gg5", ("basin1", "basin2"), rmsf_target="p38_sb2_gg5")
    pts = state_points()
    fig = plt.figure(figsize=(7.0, 5.2))
    gs = fig.add_gridspec(3, 3, width_ratios=[1, 1, 0.9], hspace=0.55, wspace=0.75)
    axes = [fig.add_subplot(gs[0, :2]), fig.add_subplot(gs[1, :2]), fig.add_subplot(gs[2, :2])]
    c_x, c_m, c_r = "#222222", "#d9480f", "#1971c2"

    def draw(ax, p, title, model_label, rmsf_label, shade=None):
        r = p["resn"]
        if shade:
            for a, b in shade:
                ax.axvspan(a, b, color="#f1f3f5", lw=0)
        ax.plot(r, p["crystal"], color=c_x, lw=0.9, label=f"crystals, {p['states'][0]} $\\to$ {p['states'][1]}")
        if "model" in p:
            ax.plot(r, p["model"], color=c_m, lw=0.9, label=model_label)
        ax2 = ax.twinx()
        ax2.plot(r, p["rmsf"], color=c_r, lw=0.7, alpha=0.9)
        ax2.set_ylabel(rmsf_label, color=c_r, fontsize=6)
        ax2.tick_params(axis="y", colors=c_r, labelsize=6)
        ax.set_ylabel(r"C$\alpha$ displacement ($\AA$)")
        ax.set_title(title, loc="left", fontsize=7, fontweight="bold")
        ax.set_xlim(r.min(), r.max())
        ax.legend(frameon=False, fontsize=6, loc="upper right")
        return ax2

    draw(axes[0], ef, "a  EF-Tu: swing of domain I about domains II-III", "model, compact $\\to$ open (i.i.d.)",
         r"model RMSF ($\AA$)")
    draw(axes[1], sr, "b  Src kinase: inactive (2SRC) to active-like (1Y57)", "", r"model RMSF ($\AA$)")
    lip = [(a + 3, b + 3) for a, b in TARGETS["p38_gg5"]["measure"]]
    draw(axes[2], p3, "c  p38$\\alpha$: lipid pocket, closed (1A9U) and 4-FPP-opened (3HVC)",
         "model, 4-FPP ATP site $\\to$ lipid pocket", "model RMSF, SB203580 + 4-FPP ($\\AA$)", shade=lip)
    axes[2].set_xlabel("residue (Thermus EF-Tu / chicken c-Src / UniProt p38$\\alpha$)")
    ax = fig.add_subplot(gs[:, 2])
    lim = 14
    ax.plot([0, lim], [0, lim], color="#adb5bd", lw=0.6, ls="--")
    for p in pts:
        x, y = p["train"], p["crystal"]
        mk = "o" if p["has_crystal"] else "D"
        ax.errorbar(x[1], y[1], xerr=[[x[1] - x[0]], [x[2] - x[1]]], yerr=[[y[1] - y[0]], [y[2] - y[1]]], fmt=mk,
                    ms=4, color="#d9480f" if not p["has_crystal"] else "#1971c2", ecolor="#868e96", elinewidth=0.6,
                    capsize=0, mfc="white" if not p["has_crystal"] else None)
        # the low corner is crowded: labels at fixed data positions with a leader line
        tx, ty = LABEL_AT.get(p["label"], (x[1] + 0.5, y[1] + 0.5))
        ax.annotate(p["label"], (x[1], y[1]), xytext=(tx, ty), textcoords="data", fontsize=6, ha="left",
                    va="center", arrowprops={"arrowstyle": "-", "lw": 0.4, "color": "#868e96", "shrinkA": 0,
                                             "shrinkB": 2})
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_aspect("equal")
    ax.set_xlabel(r"RMSD to nearest training structure ($\AA$)")
    ax.set_ylabel(r"RMSD to the crystal of the state ($\AA$)")
    ax.set_title("d  training proximity", loc="left", fontsize=7, fontweight="bold")
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_JSON.with_suffix(".png"), dpi=150, bbox_inches="tight")
    OUT_JSON.write_text(json.dumps({"points": pts, "sources": {"ensembles": str(ENS), "training": str(TRAIN)}},
                                   indent=1, default=float))
    print("wrote", OUT_PDF)


if __name__ == "__main__":
    main()
