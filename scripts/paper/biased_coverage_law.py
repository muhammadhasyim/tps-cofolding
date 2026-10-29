#!/usr/bin/env python
"""The stationary coverage law of a well-tempered bias against the measured exploration of the biased cells.

A converged well-tempered OPES bias samples the CV density P^{1/gamma} below the barrier and P e^{beta Delta E}
(renormalised) above it, because the bias saturates at -beta Delta E where F exceeds beta Delta E / (1 - 1/gamma)
(Appendix, "Biased samplers"). Applying the coverage law to this biased landscape, support bin b of landscape value
F_b is visited with probability 1 - exp(-N q_b), where q_b is the bin's probability under the biased density and N
the number of draws of the replica that explores (every walker of an OPES cell; the base replica of a composite
cell). This is a limit for a stationary chain with independent visits: the walkers start in the dominant basin and
are transported while the bias still grows, so the measured curve is expected to lag the law early and approach
it only once the bias has saturated. Per cell: gamma and beta Delta E from the campaign YAML (barrier in kJ/mol over
kbt), walkers per round of the exploring replica, F_b from the pooled landscape of the frontier cache (as in
``coverage_law_check.py``). Writes ``outputs/analysis/scaling_laws/biased_coverage_law.{json,pdf,png}``.

    PYTHONPATH=src:. python -m scripts.paper.biased_coverage_law
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
FA = REPO / "outputs/analysis/frontier_absolute"
OUT = REPO / "outputs/analysis/scaling_laws"
TARGETS = ("chignolin", "mek1", "1a9u", "kinase", "cryptic", "p38_gg5", "p38_sb2_gg5", "p38_apo")
METHODS = ("opes_metad", "opes_explore", "composite_metad", "composite_explore")
TNAME = {"chignolin": "Chignolin", "mek1": "MAP2K1–FZC", "1a9u": "p38α–SB203580", "kinase": "Src kinase",
         "cryptic": "EF-Tu", "p38_gg5": "p38α + 4-FPP", "p38_sb2_gg5": "p38α + SB2 + 4-FPP", "p38_apo": "p38α, no ligand"}
MNAME = {"opes_metad": "OPES MetaD", "opes_explore": "OPES Explore", "composite_metad": "Composite MetaD",
         "composite_explore": "Composite Explore"}
MCOL = {"opes_metad": "#5b2a86", "opes_explore": "#2c6e9b", "composite_metad": "#b8860b", "composite_explore": "#c0392b"}
#: walkers per round of the i.i.d. cell (= every OPES cell's walkers; the composite base replica has 10)
IID_WALKERS = {"chignolin": 148, "mek1": 148, "1a9u": 143, "kinase": 113, "cryptic": 131, "p38_gg5": 143,
               "p38_sb2_gg5": 143, "p38_apo": 143}
COMPOSITE_BASE_WALKERS = 10
KBT_KJ = 2.49434
GAMMA = 10.0
#: barrier (kJ/mol) per cell: 250 on the chignolin and MAP2K1 MetaD cells (OPES and composite), 40 elsewhere
BARRIER_KJ = {(t, m): (250.0 if t in ("chignolin", "mek1") and m.endswith("metad") else 40.0)
              for t in TARGETS for m in METHODS}
THRESHOLD = 25.0


def arr(v) -> np.ndarray:
    return np.array([np.nan if a is None else a for a in v], dtype=float)


def biased_density(F: np.ndarray, gamma: float, bde: float) -> np.ndarray:
    """Probability of each bin under a converged well-tempered bias with the floor at -bde: P^{1/gamma} where the
    bias is unsaturated, P e^{bde} where F exceeds bde / (1 - 1/gamma); normalised over the bins given."""
    F = F - F.min()
    f_sat = bde / (1.0 - 1.0 / gamma)
    logq = np.where(F < f_sat, -F / gamma, -(F - bde))
    q = np.exp(logq - logq.max())
    return q / q.sum()


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    from scripts.progress_report import frontier_absolute as fa

    for f_ in sorted(Path.home().joinpath(".local/share/fonts/cmu").glob("cmun*.otf")):
        font_manager.fontManager.addfont(str(f_))
    plt.rcParams.update({"font.family": "serif", "font.serif": ["CMU Serif"], "mathtext.fontset": "cm", "font.size": 7})

    res: dict = {}
    fig, axs = plt.subplots(2, 4, figsize=(7.0, 3.6), sharey=True)
    for ax, t in zip(axs.ravel(), TARGETS):
        d = json.loads((FA / f"{t}.json").read_text())
        G = fa.load_gathered(t)
        C = G["cells"]
        be = {m: c["bin_ess"] for m, c in C.items()}
        pooled = fa.pool({m: c["raw"] for m, c in C.items()}, be)
        Fp = -np.log(pooled / pooled.max())
        S = (pooled > 0) & (Fp <= THRESHOLD)
        F = Fp[S]
        res[t] = {}
        for m in METHODS:
            c = d["cells"].get(m)
            if not c:
                continue
            rounds, cov = np.array(c["rounds"], dtype=float), arr(c["coverage"])
            w = COMPOSITE_BASE_WALKERS if m.startswith("composite") else IID_WALKERS[t]
            bde = BARRIER_KJ[(t, m)] / KBT_KJ
            q = biased_density(F, GAMMA, bde)
            N = w * rounds
            pred = np.array([float(np.mean(1.0 - np.exp(-n * q))) for n in N])
            # the i.i.d. law with the same N, for the gain the bias adds over independent draws of this replica
            p_iid = pooled[S] / pooled.sum()
            pred_iid = np.array([float(np.mean(1.0 - np.exp(-n * p_iid))) for n in N])
            ok = cov > 0
            ratio = cov[ok] / pred[ok]
            # where the measured curve first reaches 90% of the stationary law
            reach = rounds[ok][np.argmax(ratio >= 0.9)] if (ratio >= 0.9).any() else None
            res[t][m] = {"walkers": w, "gamma": GAMMA, "beta_dE": bde, "rounds": rounds.tolist(), "N": N.tolist(),
                         "measured": cov.tolist(), "law_biased": pred.tolist(), "law_iid_same_N": pred_iid.tolist(),
                         "meas_over_law": {"first": float(ratio[0]), "end": float(ratio[-1]), "min": float(ratio.min())},
                         "rounds_to_reach_90pct_of_law": None if reach is None else float(reach)}
            print(f"{t:12s} {MNAME[m]:18s} w={w:3d} bdE={bde:5.1f}  law: {pred[0]:.2f}->{pred[-1]:.2f}  meas: {cov[0]:.2f}->{cov[-1]:.2f}  "
                  f"meas/law first {ratio[0]:.2f} end {ratio[-1]:.2f}  90% of law at round {reach}", flush=True)
            ax.plot(rounds, cov, "o-", color=MCOL[m], ms=2, lw=0.9, label=MNAME[m] if t == "chignolin" else None)
            ax.plot(rounds, pred, "--", color=MCOL[m], lw=0.8, alpha=0.8)
        ax.set_xscale("log")
        ax.set_title(TNAME[t], fontsize=7)
        ax.tick_params(labelsize=6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    for ax in axs[1]:
        ax.set_xlabel("rounds", fontsize=6.5)
    for ax in axs[:, 0]:
        ax.set_ylabel("coverage of the support", fontsize=6.5)
    h, lab = axs[0, 0].get_legend_handles_labels()
    import matplotlib.lines as ml

    h += [ml.Line2D([], [], color="0.3", lw=0.9, marker="o", ms=2), ml.Line2D([], [], color="0.3", lw=0.8, ls="--")]
    lab += ["measured", "stationary law"]
    fig.legend(h, lab, fontsize=5.5, frameon=False, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "biased_coverage_law.pdf")
    fig.savefig(OUT / "biased_coverage_law.png", dpi=200)
    (OUT / "biased_coverage_law.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
