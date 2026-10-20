"""EF-Tu switch study: Delta F_switch per condition and method, and the paper's Figure A. Read-only on run data.

    Delta F_switch(c) = -ln[ P(GDP-like | c) / P(GTP-like | c) ]

with GTP-like = within TAU of 1EXM (rmsd_to_gtp_form < TAU) and GDP-like = within TAU of 1TUI (rmsd_to_gdp_form < TAU)
on the bias plane. The two forms are 3.78 nm apart, so the regions are disjoint. Weights and burn-in are those of the
progress page (fes2d.load). The error is a bootstrap over blocks of rounds. With no weight in the GDP-like region the
estimate is a lower bound, ln(ESS * P(GTP-like)): fewer than one effective sample there.

    pixi run -e default python -m scripts.progress_report.eftu_switch_summary [--out outputs/analysis/eftu_switch]

Writes switch.json and fig_eftu_switch.{pdf,png}: (a) the reweighted surface of each condition (rows) and method
(columns) on one set of axes, the two crystal forms marked; (b) Delta F_switch by condition and method, each
condition's expected direction relative to the protein alone marked.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.progress_report.common import EFTU_SWITCH_TARGETS, METHODS, ensure_paths, load_run_sets

ensure_paths()

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scripts.progress_report import fes2d  # noqa: E402
from scripts.progress_report.paper_figures import MCOL, MNAME, rgba_surface  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
TAU = 1.0  # nm
#: the forms on the plane (rmsd_to_gdp_form, rmsd_to_gtp_form), nm
GTP_FORM, GDP_FORM = (3.78, 0.0), (0.0, 3.78)
AXIS = (0.0, 5.0)
NB = 50
CAP = 12.0
N_BLOCKS, N_BOOT = 10, 400
CNAME = {"eftu_apo": "EF-Tu", "eftu_gnp": "+ GppNHp", "eftu_gdp": "+ GDP", "eftu_ternary": "+ GppNHp + Phe-tRNA",
         "eftu_aurodox": "+ GDP + aurodox"}
#: expected sign of Delta F_switch(c) - Delta F_switch(EF-Tu alone) if the model has learned the switch
EXPECT = {"eftu_gnp": +1, "eftu_gdp": -1, "eftu_ternary": +1, "eftu_aurodox": +1}


def _gdp_gtp(c: dict) -> tuple[np.ndarray, np.ndarray]:
    """(rmsd_to_gdp_form, rmsd_to_gtp_form) of each sample, whatever order the dump stored them in."""
    names = [c["cv_x"], c["cv_y"]]
    return c["cv"][:, names.index("rmsd_to_gdp_form")], c["cv"][:, names.index("rmsd_to_gtp_form")]


def switch(c: dict, rng: np.random.Generator) -> dict:
    gdp, gtp = _gdp_gtp(c)
    w = c["w"] / c["w"].sum()
    in_gtp, in_gdp = gtp < TAU, gdp < TAU
    ess = float(c["w"].sum() ** 2 / (c["w"] @ c["w"]))

    def est(sel: np.ndarray) -> tuple[float, bool]:
        p_gtp, p_gdp = float(w[sel & in_gtp].sum()), float(w[sel & in_gdp].sum())
        if p_gtp <= 0:
            return np.nan, False
        if p_gdp <= 0:
            return float(np.log(ess * p_gtp / max(w[sel].sum(), 1e-300))), True
        return float(-np.log(p_gdp / p_gtp)), False

    full = np.ones(len(w), bool)
    value, bound = est(full)
    rounds = np.unique(c["step"])
    blocks = np.array_split(rounds, min(N_BLOCKS, len(rounds)))
    member = [np.isin(c["step"], b) for b in blocks]
    boot = []
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(blocks), len(blocks))
        wb = np.zeros(len(w))
        for k in pick:
            wb += member[k] * w
        p_gtp, p_gdp = float(wb[in_gtp].sum()), float(wb[in_gdp].sum())
        if p_gtp > 0 and p_gdp > 0:
            boot.append(-np.log(p_gdp / p_gtp))
    lo, hi = (np.percentile(boot, [16, 84]).tolist() if len(boot) >= N_BOOT // 2 else [None, None])
    return {"dF": value, "lower_bound": bound, "lo": lo, "hi": hi, "P_gtp": float(w[in_gtp].sum()),
            "P_gdp": float(w[in_gdp].sum()), "ess": round(ess, 1), "n": int(c["n"]), "round": int(c["round"])}


def load_all(roots: list[str] | None = None, estimator: str = "snis", normalization: str = "pooled",
             bias_timing: str | None = None) -> dict[str, dict[str, dict]]:
    roots = roots or list([r for r in load_run_sets() if r.key == "eftu_switch"][0].ablation_roots)
    out: dict[str, dict[str, dict]] = {}
    for t in EFTU_SWITCH_TARGETS:
        for m in METHODS:
            best = None
            for root in roots:
                cdir = (REPO / root / t / m) if not Path(root).is_absolute() else Path(root) / t / m
                try:
                    got = fes2d.load(cdir, t, m, estimator=estimator, normalization=normalization, bias_timing=bias_timing)
                except Exception as exc:  # noqa: BLE001
                    print(f"  skip {t}/{m}: {type(exc).__name__}: {exc}")
                    got = None
                if got is not None and (best is None or got["round"] > best["round"]):
                    best = got
            if best is not None:
                out.setdefault(t, {})[m] = best
    return out


def figure(cells: dict, res: dict, out: Path) -> None:
    edges = np.linspace(*AXIS, NB + 1)
    fig = plt.figure(figsize=(7.0, 4.6))
    outer = fig.add_gridspec(1, 2, width_ratios=[5.0, 2.3], wspace=0.08)
    ga = outer[0].subgridspec(len(EFTU_SWITCH_TARGETS), len(METHODS), wspace=0.06, hspace=0.06)
    for i, t in enumerate(EFTU_SWITCH_TARGETS):
        for j, m in enumerate(METHODS):
            ax = fig.add_subplot(ga[i, j])
            ax.set_box_aspect(1)
            c = cells.get(t, {}).get(m)
            if c is not None:
                gdp, gtp = _gdp_gtp(c)
                h, _, _ = np.histogram2d(gdp, gtp, bins=[edges, edges], weights=c["w"])
                with np.errstate(divide="ignore"):
                    f = -np.log(h.T / h.max())
                f[~np.isfinite(f)] = np.nan
                ax.imshow(rgba_surface(f, cap=CAP), origin="lower", extent=(*AXIS, *AXIS), aspect="auto",
                          interpolation="nearest")
            else:
                ax.text(0.5, 0.5, "pending", ha="center", va="center", transform=ax.transAxes, color="0.6", fontsize=5)
            for (x, y), mk in ((GTP_FORM, "o"), (GDP_FORM, "s")):
                ax.plot([x], [y], marker=mk, ms=3.0, mfc="none", mec="#d1495b", mew=0.7, clip_on=False, zorder=5)
            ax.set_xlim(*AXIS)
            ax.set_ylim(*AXIS)
            ax.set_xticks([0, 2, 4])
            ax.set_yticks([0, 2, 4])
            ax.tick_params(labelsize=5, length=1.5, pad=1)
            if i == 0:
                ax.set_title(MNAME[m].replace(" ", "\n", 1) if " " in MNAME[m] else MNAME[m] + "\n",
                             fontsize=6, color=MCOL[m], pad=2)
            if j == 0:
                ax.set_ylabel(CNAME[t].replace(" + Phe", "\n+ Phe"), fontsize=5.5, labelpad=2)
            else:
                ax.set_yticklabels([])
            if i < len(EFTU_SWITCH_TARGETS) - 1:
                ax.set_xticklabels([])
    fig.canvas.draw()  # box aspect is applied at draw time
    pos = [fig.axes[k].get_position() for k in (0, len(fig.axes) - 1)]
    fig.text((pos[0].x0 + pos[1].x1) / 2, pos[1].y0 - 0.055, "RMSD to GDP form 1TUI (nm)", ha="center", fontsize=6)
    fig.text(pos[0].x0 - 0.065, (pos[0].y1 + pos[1].y0) / 2, "RMSD to GTP form 1EXM (nm)", va="center",
             rotation=90, fontsize=6)

    gb = outer[1].subgridspec(2, 1, height_ratios=[0.05, 1.0], hspace=0.35)
    cax = fig.add_subplot(gb[0])
    cax.imshow(np.linspace(0, CAP, 256)[None, :], aspect="auto", cmap="viridis", extent=(0, CAP, 0, 1))
    cax.set_yticks([])
    cax.tick_params(labelsize=5, length=1.5, pad=1)
    cax.set_xlabel(r"$F$ ($k_BT$), grey above", fontsize=5.5, labelpad=1)
    axb = fig.add_subplot(gb[1])
    ys = np.arange(len(EFTU_SWITCH_TARGETS))[::-1]
    span = []  # x extent of everything drawn (arrows are not autoscaled)
    for k, m in enumerate(METHODS):
        dy = (2 - k) * 0.13
        for y, t in zip(ys, EFTU_SWITCH_TARGETS):
            r = res.get(t, {}).get(m)
            if r is None or r["dF"] is None or not np.isfinite(r["dF"]):
                continue
            span += [r["dF"], r["dF"] + 1.5] if r["lower_bound"] else [r["dF"], r["lo"] or r["dF"], r["hi"] or r["dF"]]
            if r["lower_bound"]:
                axb.annotate("", xy=(r["dF"] + 1.5, y + dy), xytext=(r["dF"], y + dy),
                             arrowprops={"arrowstyle": "->", "color": MCOL[m], "lw": 0.7})
            elif r["lo"] is not None:
                axb.plot([r["lo"], r["hi"]], [y + dy] * 2, color=MCOL[m], lw=0.8)
            axb.plot([r["dF"]], [y + dy], marker="o", ms=2.8, color=MCOL[m], mew=0.7,
                     mfc="white" if r["lower_bound"] else MCOL[m])
    ref = res.get("eftu_apo", {})
    ref_vals = [v["dF"] for v in ref.values() if v["dF"] is not None and np.isfinite(v["dF"]) and not v["lower_bound"]]
    if ref_vals:
        axb.axvline(float(np.median(ref_vals)), color="0.6", lw=0.5, ls=":")
    labels = [CNAME[t] + ("" if t not in EXPECT else "\nexpected " + ("higher" if EXPECT[t] > 0 else "lower"))
              for t in EFTU_SWITCH_TARGETS]
    axb.set_yticks(ys)
    axb.set_yticklabels(labels, fontsize=5.5)
    axb.yaxis.tick_right()
    axb.set_ylim(-0.6, len(EFTU_SWITCH_TARGETS) - 0.4)
    if span:
        axb.set_xlim(min(span) - 1.0, max(span) + 1.0)
    axb.set_xlabel(r"$\Delta F_{\mathrm{switch}}$ ($k_BT$)", fontsize=6)
    axb.tick_params(labelsize=5.5, length=1.5, pad=1)
    for k, m in enumerate(METHODS):
        axb.plot([], [], marker="o", ms=2.8, color=MCOL[m], lw=0.8, label=MNAME[m])
    axb.legend(fontsize=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, handlelength=1.2,
               columnspacing=0.8)
    fig.text(pos[0].x0 - 0.09, 0.95, "a", fontweight="bold", fontsize=9, va="top")
    fig.text(axb.get_position().x0 - 0.02, 0.95, "b", fontweight="bold", fontsize=9, va="top")
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_eftu_switch.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=REPO / "outputs/analysis/eftu_switch")
    ap.add_argument("--roots", nargs="*", help="cell roots (default: the eftu_switch run set's)")
    from scripts.progress_report.mbar_weights import add_estimator_args

    add_estimator_args(ap)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261017)
    cells = load_all(args.roots, estimator=args.estimator, normalization=args.normalization, bias_timing=args.bias_timing)
    res = {t: {m: switch(c, rng) for m, c in ms.items()} for t, ms in cells.items()}
    for t, ms in res.items():
        for m, r in ms.items():
            v = f"> {r['dF']:.2f}" if r["lower_bound"] else f"{r['dF']:.2f} [{r['lo']}, {r['hi']}]"
            print(f"{t:13s} {m:18s} round {r['round']:6d}  dF_switch {v}  P_gtp {r['P_gtp']:.3f}  ESS {r['ess']}")
    (args.out / "switch.json").write_text(json.dumps({"tau_nm": TAU, "cells": res}, indent=1))
    figure(cells, res, args.out)
    print(f"wrote {args.out}/switch.json, fig_eftu_switch.pdf")


if __name__ == "__main__":
    main()
