#!/usr/bin/env python
"""Direct test of the coverage law: predict independent sampling's exploration curve from the pooled landscape alone.

The coverage law (Appendix, eq. coverage-law) says that with N independent draws a support bin b of landscape value
F_b = -ln p_b is visited with probability 1 - exp(-N p_b) = Pr[F_b < ln N + Z] (Z standard Gumbel), so the
expected coverage is C(N) = |S|^-1 sum_b [1 - exp(-N p_b)]. This script reads each target's pooled landscape from
the frontier cache (``frontier_absolute/cache/{t}.npz``: every cell's final reweighted histogram and per-bin
effective samples, pooled bin by bin as in ``frontier_absolute.score_target``), takes p_b on the support
normalised to the support's share of the pooled mass, sets N = walkers x rounds at every point of the measured
i.i.d. curve, and compares the prediction with the measured coverage. Nothing is fitted. A second prediction uses the
i.i.d. cell's own final landscape instead of the pooled one: where the two differ, the pooled tails (which the biased
cells set) differ from what independent sampling found there. Also reports the
asymptotic form: the fraction nu(f) of the support below f, and the local exponent the law implies at each N.

Writes ``outputs/analysis/scaling_laws/coverage_law.json`` and ``coverage_law.pdf/png``.

    PYTHONPATH=src:. python -m scripts.paper.coverage_law_check
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
FA = REPO / "outputs/analysis/frontier_absolute"
OUT = REPO / "outputs/analysis/scaling_laws"
TARGETS = ("chignolin", "mek1", "1a9u", "kinase", "cryptic", "p38_gg5", "p38_sb2_gg5", "p38_apo")
TNAME = {"chignolin": "Chignolin", "mek1": "MAP2K1–FZC", "1a9u": "p38α–SB203580", "kinase": "Src kinase",
         "cryptic": "EF-Tu", "p38_gg5": "p38α + 4-FPP", "p38_sb2_gg5": "p38α + SB2 + 4-FPP", "p38_apo": "p38α, no ligand"}
#: walkers per round of each i.i.d. cell (n_walkers of its campaign YAML)
WALKERS = {"chignolin": 148, "mek1": 148, "1a9u": 143, "kinase": 113, "cryptic": 131, "p38_gg5": 143,
           "p38_sb2_gg5": 143, "p38_apo": 143}
THRESHOLD = 25.0


def arr(v) -> np.ndarray:
    return np.array([np.nan if a is None else a for a in v], dtype=float)


def pooled_support(t: str) -> tuple[np.ndarray, np.ndarray]:
    """Bin probabilities p_b on the support (sum = the support's share of the pooled mass) and the pooled -ln p."""
    from scripts.progress_report import frontier_absolute as fa

    G = fa.load_gathered(t)
    if G is None:
        raise FileNotFoundError(f"no frontier cache for {t}")
    C = G["cells"]
    be = {m: c["bin_ess"] for m, c in C.items()}
    pooled = fa.pool({m: c["raw"] for m, c in C.items()}, be)
    F = -np.log(pooled / pooled.max())
    support = (pooled > 0) & (F <= THRESHOLD)
    p = pooled[support] / pooled.sum()  # share of the whole pooled mass, so the support's total is < 1
    return p, F[support]


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for f_ in sorted(Path.home().joinpath(".local/share/fonts/cmu").glob("cmun*.otf")):
        font_manager.fontManager.addfont(str(f_))
    plt.rcParams.update({"font.family": "serif", "font.serif": ["CMU Serif"], "mathtext.fontset": "cm", "font.size": 7})

    res = {}
    fig, axs = plt.subplots(2, 4, figsize=(7.0, 3.6), sharey=True)
    for ax, t in zip(axs.ravel(), TARGETS):
        d = json.loads((FA / f"{t}.json").read_text())
        c = d["cells"]["iid"]
        rounds, cov = np.array(c["rounds"], dtype=float), arr(c["coverage"])
        p, F = pooled_support(t)
        N = WALKERS[t] * rounds
        pred = np.array([float(np.mean(1.0 - np.exp(-n * p))) for n in N])
        # the law's own local exponent at each N: d ln C / d ln N
        Nf = np.geomspace(N[0], N[-1], 60)
        Cf = np.array([float(np.mean(1.0 - np.exp(-n * p))) for n in Nf])
        expo = np.gradient(np.log(Cf), np.log(Nf))
        ok = cov > 0
        ratio = pred[ok] / cov[ok]
        res[t] = {"support": int(p.size), "walkers": WALKERS[t], "rounds": rounds.tolist(), "N": N.tolist(),
                  "measured": cov.tolist(), "predicted": pred.tolist(),
                  "ratio_pred_over_meas": {"median": float(np.median(ratio)), "min": float(ratio.min()), "max": float(ratio.max())},
                  "law_exponent_at_x30_to_end": [float(expo[np.searchsorted(Nf, WALKERS[t] * 30)]), float(expo[-1])],
                  "support_mass_share": float(p.sum())}
        print(f"{t:12s} support {p.size:5d}  pred/meas median {np.median(ratio):.2f} [{ratio.min():.2f}, {ratio.max():.2f}]  "
              f"end: pred {pred[-1]:.3f} meas {cov[-1]:.3f}  law exponent {res[t]['law_exponent_at_x30_to_end'][0]:.2f}->{res[t]['law_exponent_at_x30_to_end'][1]:.2f}",
              flush=True)
        # the law from the i.i.d. cell's own final landscape: where it departs from the pooled prediction, the
        # pooled tails (set by the biased cells) differ from what the i.i.d. cell found
        from scripts.progress_report import frontier_absolute as fa

        G = fa.load_gathered(t)
        C = G["cells"]
        be = {m: c["bin_ess"] for m, c in C.items()}
        pooled = fa.pool({m: c["raw"] for m, c in C.items()}, be)
        Fp = -np.log(pooled / pooled.max())
        S = (pooled > 0) & (Fp <= THRESHOLD)
        p_own = C["iid"]["raw"][S]
        pred_own = np.array([float(np.mean(1.0 - np.exp(-n * p_own))) for n in N])
        res[t]["predicted_own_landscape"] = pred_own.tolist()
        ax.plot(rounds, cov, "o-", color="#2c6e9b", ms=2.5, lw=1.0, label="measured")
        ax.plot(rounds, pred, "--", color="#c0392b", lw=1.0, label="law, pooled landscape")
        ax.plot(rounds, pred_own, ":", color="#7a7f78", lw=1.0, label="law, i.i.d. landscape")
        ax.set_xscale("log")
        ax.set_title(TNAME[t], fontsize=7)
        ax.tick_params(labelsize=6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    for ax in axs[1]:
        ax.set_xlabel("i.i.d. rounds", fontsize=6.5)
    for ax in axs[:, 0]:
        ax.set_ylabel("coverage of the support", fontsize=6.5)
    axs[0, 0].legend(fontsize=5.5, frameon=False, loc="upper left")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "coverage_law.pdf")
    fig.savefig(OUT / "coverage_law.png", dpi=200)
    (OUT / "coverage_law.json").write_text(json.dumps(res, indent=1))
    r = [res[t]["ratio_pred_over_meas"]["median"] for t in TARGETS]
    print(f"\nmedian pred/meas over targets: {np.median(r):.2f} (range {min(r):.2f}-{max(r):.2f})")


if __name__ == "__main__":
    main()
