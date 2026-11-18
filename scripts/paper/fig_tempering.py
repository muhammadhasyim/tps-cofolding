#!/usr/bin/env python
"""Tempering on the shipped sampler: the paper's Fig. ``fig:tempering`` (appendix_temperature.tex) and its numbers.

a  Relative temperature ``T_rel(v)`` of the resolved principal modes on the four pilot rungs (prefix-velocity tilt,
   no gate; 232 structures per rung), the variance of each mode over the base rung's, against the harmonic law
   (``tempering_theory.harmonic_mode_temperature``), on chignolin and MAP2K1--FZC.
b  Path quadratic of the base rung against the number of noisy coordinates ``d``: the two pilots and every
   composite ladder of the matrix (``thermometry/shell.json``), with the planning rule ``Qbar = 73.33 d``.
c  Neighbour-swap rate of every Boltz-2 ladder in windows of rounds, from the cumulative exchange counters in its
   Slurm logs, against the Gaussian calibration ``2 Phi(-sqrt K_i)`` of its own adjacent-rung divergences
   ``K_i = (m_i - m_{i+1})^2 Qbar_i / 2`` (``shell.json`` rungs).

    python -m scripts.paper.fig_tempering --out third_party/boltz-tps-paper/figures \\
        --numbers outputs/analysis/matrix_freeze_20261020/tempering_numbers.json \\
        --freeze outputs/analysis/matrix_freeze_20261020/manifest.json --log-dirs <logs/slurm> ...
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
for p in (_REPO, _REPO / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scripts.progress_report.paper_figures import MCOL, MNAME, TNAME  # noqa: E402

PILOT = _REPO / "outputs/tempering_pilot_af3"
ABL = _REPO / "outputs/ablation_5x11_af3"
TARGETS = ("chignolin", "mek1", "1a9u", "kinase", "cryptic", "p38_gg5", "p38_sb2_gg5", "p38_apo", "cryptic_swing")
NAMES = {**{t: TNAME[t].replace("\\_", "_") for t in TARGETS if t in TNAME}, "cryptic_swing": "EF-Tu, swing"}
COMPOSITE = ("composite_metad", "composite_explore")
PILOTS = {"chignolin": "Chignolin", "mek1_fzc": "MAP2K1–FZC"}
Q_PER_DOF = 73.329  # data/campaigns/studies/thermal_ladder_tilt/ladder_plan_by_dof.json, q_per_dof
WINDOW = 250
SHIFT_COL = {-0.05: "#9ecae1", -0.1: "#4292c6", -0.2: "#08519c", -0.3: "#08306b"}
_ROUND = re.compile(r"OneOPES MC round (\d+) done in [0-9.]+s \(.*?n_exchange=(\d+) n_exchange_accepted=(\d+)")
_OUTPUT = re.compile(r"OUTPUT=(\S+)")

plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.5,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5, "pdf.fonttype": 42})


def swap_gauss(k: float) -> float:
    """``2 Phi(-sqrt k)``, the Gaussian calibration of the neighbour-swap rate (theory eq. exact-swap-acc)."""
    return math.erfc(math.sqrt(k / 2.0))


# ----------------------------------------------------------------------------------------------- data
def pilot_modes(slug: str) -> list[dict]:
    from tps_cofolding.evaluation.tps.tempering_pilot import AF3_RESOLVED_MODE

    s = json.loads((PILOT / f"oneopes_{slug}_pilot_af3_tilt_pv_g0_all/thermometry/structure.json").read_text())
    out = []
    for r in s["rungs"]:
        v = np.asarray(r["softness"], dtype=float)
        ok = v >= AF3_RESOLVED_MODE
        out.append({"shift": round(float(r["shift"]), 3), "n": int(r["n_structures"]), "v": v[ok],
                    "t": np.asarray(r["variance_ratio"], dtype=float)[ok],
                    "theory": np.asarray(r["theory_temperature"], dtype=float)[ok]})
    return out


def harmonic_curve(shift: float, v: np.ndarray) -> np.ndarray:
    from tps_cofolding.backends.af3.params import AF3Params, native_sigma_ladder
    from tps_cofolding.evaluation.tps.tempering_theory import harmonic_mode_temperature

    p = AF3Params()
    sig = native_sigma_ladder(p, 200)
    return np.array([harmonic_mode_temperature(sig, float(x), shift=shift, direction="prefix_velocity",
                                               integrator="af3", params=p).temperature for x in v])


def shell(cell: Path) -> dict | None:
    f = cell / "thermometry/shell.json"
    return json.loads(f.read_text()) if f.is_file() else None


def log_index(dirs: list[Path]) -> dict[str, list[tuple[tuple[int, ...], Path]]]:
    """Resolved OUTPUT directory -> [(job id, log file)], one entry per log file name."""
    files: dict[str, Path] = {}
    for d in dirs:
        for f in list(Path(d).glob("campaign_*.out")) + list(Path(d).glob("ablation_*.out")):
            files.setdefault(f.name, f)
    idx: dict[str, list] = {}
    for f in files.values():
        try:
            head = f.read_text(errors="replace")[:6000]
        except OSError:
            continue
        m, j = _OUTPUT.search(head), re.search(r"_(\d+)(?:_(\d+))?\.out$", f.name)
        src = f.with_suffix(".err") if f.name.startswith("ablation_") else f
        if not m or not j or not src.is_file():
            continue
        key = str(Path(m.group(1)).resolve())
        idx.setdefault(key, []).append((tuple(int(g) for g in j.groups() if g), src))
    return idx


def exchange_trajectory(logs: list[tuple[tuple[int, ...], Path]]) -> np.ndarray:
    """(round, attempts, accepted) of a cell, cumulative; a later segment replaces the rounds it re-ran."""
    traj: dict[int, tuple[int, int]] = {}
    for _job, f in sorted(logs):
        rows = []
        with f.open(errors="replace") as fh:
            for line in fh:
                if "n_exchange=" in line:
                    m = _ROUND.search(line)
                    if m:
                        rows.append((int(m.group(1)), int(m.group(2)), int(m.group(3))))
        if not rows:
            continue
        first = min(r for r, _, _ in rows)
        traj = {r: v for r, v in traj.items() if r < first}
        traj.update({r: (e, a) for r, e, a in rows})
    return np.array([(r, *traj[r]) for r in sorted(traj)], dtype=np.int64).reshape(-1, 3)


def rate(tr: np.ndarray, r0: float, r1: float, tol: float = WINDOW) -> float | None:
    """Swap rate between rounds r0 and r1 from the cumulative counters (round 0 holds no attempts).

    The counters are read at the last logged round at or before each end; None when no logged round lies within
    ``tol`` rounds of an end (a gap in the logs).
    """
    if tr.size == 0:
        return None
    rr = tr[:, 0]
    i1 = int(np.searchsorted(rr, r1, side="right")) - 1
    if i1 < 0 or r1 - rr[i1] > tol:
        return None
    if r0 <= 0:
        e0 = a0 = 0
    else:
        i0 = int(np.searchsorted(rr, r0, side="right")) - 1
        if i0 < 0 or i0 >= i1 or r0 - rr[i0] > tol:
            return None
        e0, a0 = tr[i0, 1], tr[i0, 2]
    de = tr[i1, 1] - e0
    return float((tr[i1, 2] - a0) / de) if de > 0 else None


def ladders(freeze: dict, log_dirs: list[Path]) -> list[dict]:
    idx = log_index(log_dirs)
    out = []
    for t in TARGETS:
        for m in COMPOSITE:
            cell = ABL / t / m
            sh = shell(cell)
            if sh is None:
                continue
            rungs = sorted(sh["rungs"], key=lambda r: -float(r["shift"]))
            mm = np.array([float(r["shift"]) for r in rungs])
            qq = np.array([float(r["path_quadratic"]) for r in rungs])
            k = 0.5 * np.diff(mm) ** 2 * qq[:-1]
            rec = freeze.get(f"ablation_5x11_af3/{t}/{m}", {})
            r_f = int(rec.get("dump_step") or 0)
            tr = exchange_trajectory(idx.get(str(cell.resolve()), []))
            if r_f and tr.size:
                tr = tr[tr[:, 0] <= max(r_f, int(tr[0, 0]))]
            win = []
            if tr.size:
                for lo in range(0, int(tr[-1, 0]), WINDOW):
                    v = rate(tr, lo, lo + WINDOW)
                    if v is not None:
                        win.append((lo + WINDOW / 2, v))
            q_base = float(sh["base"]["path_quadratic"])
            d = float(sh["implied_rungs"]["af3_noise_dof"])
            out.append({
                "target": t, "method": m, "n_rungs": len(rungs), "hot_shift": float(mm[-1]), "d": d,
                "q_base": q_base, "q_per_d": q_base / d, "k_median": float(np.median(k)),
                "k_design": 0.5 * (float(mm[0] - mm[-1]) / (len(rungs) - 1)) ** 2 * q_base,
                "predicted": float(np.mean([swap_gauss(x) for x in k])),
                "frozen_round": r_f, "first_logged_round": int(tr[0, 0]) if tr.size else None,
                "last_logged_round": int(tr[-1, 0]) if tr.size else None,
                "early_100": rate(tr, 0, 100), "first_250": rate(tr, 0, 250),
                "kept": rate(tr, 0.4 * r_f, r_f) if r_f else None,
                "cumulative": float(tr[-1, 2] / tr[-1, 1]) if tr.size and tr[-1, 1] > 0 else None,
                "windows": win,
            })
    return out


def pilot_quadratics() -> list[dict]:
    out = []
    for slug, name in PILOTS.items():
        sh = shell(PILOT / f"oneopes_{slug}_pilot_af3_tilt_pv_g0_all")
        q, d = float(sh["base"]["path_quadratic"]), float(sh["implied_rungs"]["af3_noise_dof"])
        out.append({"slug": slug, "name": name, "q": q, "d": d, "q_per_d": q / d})
    return out


# ----------------------------------------------------------------------------------------------- figure
def draw(modes: dict, pq: list[dict], lad: list[dict], out: Path) -> None:
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(6.75, 2.35), gridspec_kw={"wspace": 0.42})
    # a: mode temperatures; single modes faint, the median of each rung and system in bins of v, the law as lines
    vv = np.geomspace(0.04, 150.0, 90)
    edges = np.geomspace(0.05, 150.0, 8)
    for slug, marker in (("chignolin", "o"), ("mek1_fzc", "^")):
        for r in modes[slug]:
            col = SHIFT_COL.get(r["shift"], "0.4")
            a.scatter(r["v"], r["t"], s=3, marker=marker, color=col, alpha=0.25, linewidth=0, zorder=2)
            b_ = np.digitize(r["v"], edges) - 1
            xs, ys = [], []
            for k in range(len(edges) - 1):
                sel = b_ == k
                if sel.sum() >= 3:
                    xs.append(float(np.exp(np.mean(np.log(r["v"][sel])))))
                    ys.append(float(np.median(r["t"][sel])))
            a.plot(xs, ys, marker=marker, ms=3.2, mfc="white" if slug == "chignolin" else col, mec=col, mew=0.7,
                   color=col, lw=0.5, zorder=4)
    for s, col in SHIFT_COL.items():
        a.plot(vv, harmonic_curve(s, vv), color=col, lw=0.9, ls=(0, (4, 1.5)), zorder=3)
    a.set_xscale("log")
    a.set_xlabel(r"mode variance on the base replica $v$ (Å$^2$)")
    a.set_ylabel(r"relative temperature $T_{\mathrm{rel}}(v)$")
    a.axhline(1.0, color="0.75", lw=0.4, zorder=1)
    a.set_xlim(0.04, 150)
    a.set_ylim(0.6, 2.0)
    for s, col in SHIFT_COL.items():
        a.plot([], [], color=col, lw=2.0, label=f"$m={s:g}$")
    a.plot([], [], marker="o", ms=3.2, mfc="white", mec="0.3", mew=0.7, color="0.3", lw=0.5, label="chignolin")
    a.plot([], [], marker="^", ms=3.2, color="0.3", lw=0.5, label="MAP2K1–FZC")
    a.plot([], [], color="0.3", lw=0.9, ls=(0, (4, 1.5)), label="harmonic law")
    a.legend(frameon=False, fontsize=5.0, loc="upper left", handletextpad=0.3, borderaxespad=0.2, ncol=2,
             columnspacing=0.8, handlelength=1.6)
    a.set_title("a  temperature of each mode", fontsize=7, loc="left")
    # b: path quadratic against d
    dd = np.geomspace(150, 20000, 10)
    b.plot(dd, Q_PER_DOF * dd, color="0.55", lw=0.7, ls="--", zorder=1, label=r"$\overline{Q}=73.3\,d$")
    for m in COMPOSITE:
        pts = [x for x in lad if x["method"] == m]
        b.scatter([x["d"] for x in pts], [x["q_base"] for x in pts], s=10, color=MCOL[m], edgecolor="none", zorder=3,
                  label=MNAME[m] + " ladders")
    b.scatter([x["d"] for x in pq], [x["q"] for x in pq], s=16, marker="s", facecolor="none", edgecolor="k",
              linewidth=0.6, zorder=4, label="pilots")
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xlabel(r"noisy coordinates $d$")
    b.set_ylabel(r"path quadratic of the base replica $\overline{Q}$")
    b.legend(frameon=False, fontsize=5.4, loc="upper left", handletextpad=0.3, borderaxespad=0.2)
    b.set_title("b  path quadratic", fontsize=7, loc="left")
    # c: swap rate against round
    pred = [x["predicted"] for x in lad]
    c.axhspan(min(pred), max(pred), color="0.85", lw=0, zorder=0)
    c.axhline(float(np.median(pred)), color="0.45", lw=0.7, ls="--", zorder=1)
    c.text(0.98, float(np.median(pred)) - 0.012, "Gaussian calibration", fontsize=5.2, color="0.35", ha="right",
           va="top", transform=c.get_yaxis_transform())
    for x in lad:
        if not x["windows"]:
            continue
        w = np.array(x["windows"])
        c.plot(w[:, 0] / 1000.0, w[:, 1], color=MCOL[x["method"]], lw=0.55, alpha=0.8,
               ls="-" if x["method"] == "composite_metad" else (0, (3, 1.2)))
    for m in COMPOSITE:
        c.plot([], [], color=MCOL[m], lw=0.8, ls="-" if m == "composite_metad" else (0, (3, 1.2)), label=MNAME[m])
    c.set_xlabel(r"round ($10^3$)")
    c.set_ylabel("neighbour-swap rate")
    c.set_ylim(0.0, 0.8)
    c.set_xlim(0, None)
    c.legend(frameon=False, fontsize=5.4, loc="lower right", handletextpad=0.3, borderaxespad=0.2)
    c.set_title("c  exchange between replicas", fontsize=7, loc="left")
    for ax in (a, b, c):
        ax.tick_params(labelsize=6, width=0.5, length=2.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig_tempering.pdf", bbox_inches="tight")
    fig.savefig(out / "fig_tempering.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="directory for fig_tempering.pdf/.png")
    ap.add_argument("--numbers", type=Path, required=True, help="JSON of every number the text quotes")
    ap.add_argument("--freeze", type=Path, default=None, help="matrix freeze manifest (frozen round of each cell)")
    ap.add_argument("--log-dirs", nargs="*", type=Path, default=[_REPO / "logs/slurm"])
    a = ap.parse_args()
    freeze = json.loads(a.freeze.read_text())["cells"] if a.freeze else {}
    modes = {slug: pilot_modes(slug) for slug in PILOTS}
    # the stored per-mode theory must be the harmonic law drawn here
    for slug, rs in modes.items():
        for r in rs:
            th = harmonic_curve(r["shift"], r["v"])
            assert np.allclose(th, r["theory"], rtol=2e-3), (slug, r["shift"], np.max(np.abs(th / r["theory"] - 1)))
    pq = pilot_quadratics()
    lad = ladders(freeze, a.log_dirs)
    draw(modes, pq, lad, a.out)
    mode_stats = {slug: [{"shift": r["shift"], "n_modes": int(r["v"].size), "n_structures": r["n"],
                          "median_ratio_to_law": float(np.median(r["t"] / r["theory"])),
                          "median_t_rel": float(np.median(r["t"])), "median_law": float(np.median(r["theory"])),
                          "max_abs_dev_from_law": float(np.max(np.abs(r["t"] / r["theory"] - 1)))} for r in rs]
                  for slug, rs in modes.items()}
    doc = {"modes": mode_stats, "pilot_quadratics": pq,
           "ladders": [{k: v for k, v in x.items() if k != "windows"} for x in lad],
           "summary": {
               "q_per_d_range": [min(x["q_per_d"] for x in lad), max(x["q_per_d"] for x in lad)],
               "predicted_range": [min(x["predicted"] for x in lad), max(x["predicted"] for x in lad)],
               "first_250_range": [min(v for x in lad if (v := x["first_250"]) is not None),
                                   max(v for x in lad if (v := x["first_250"]) is not None)],
               "kept_range": [min(v for x in lad if (v := x["kept"]) is not None),
                              max(v for x in lad if (v := x["kept"]) is not None)],
               "n_ladders": len(lad), "n_with_logs": sum(1 for x in lad if x["windows"])}}
    a.numbers.parent.mkdir(parents=True, exist_ok=True)
    a.numbers.write_text(json.dumps(doc, indent=1))
    for x in lad:
        print(f"{x['target']:13s} {x['method']:18s} rungs {x['n_rungs']:4d} Q/d {x['q_per_d']:6.1f} K_med {x['k_median']:.3f} "
              f"pred {x['predicted']:.3f} first250 {x['first_250']} kept {x['kept']} R_f {x['frozen_round']} "
              f"logged {x['first_logged_round']}-{x['last_logged_round']}")
    print(json.dumps(doc["summary"], indent=1))
    print(json.dumps(mode_stats, indent=1))


if __name__ == "__main__":
    main()
