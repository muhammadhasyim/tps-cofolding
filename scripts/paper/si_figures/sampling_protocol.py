#!/usr/bin/env python
"""Teaching figure of the SI section "Sampling Protocol" (29 Nov 2026).

The section states the settings of the campaigns in 3,400 words and had no figure. This figure shows what a cell is,
what one round of each method does, how the ladders are planned and what a run looks like, at the sizes of the other
SI teaching figures (``sampling_pedagogy.py``: 6.5 in canvas, ticks 9.6 pt, labels 10.4 pt, lines >= 1.3 pt).

  A      a denoising path (154 noisy and 46 deterministic steps, kept prefix and regenerated suffix), the rounds of a
         run (checkpoints, burn-in), and three rounds of a cell for the three families of methods. Schematic.
  B      the score scales of every ladder, from the campaign YAML files, with the replica counts of ``ladders.tex``
  C      tempered replicas against sqrt(d), with the planning rule at K* = 1 and Qbar = 73.3 d
  D-G    run records of the five cells of p38alpha + SB203580 + 4-FPP, from their Slurm logs: bins visited and the
         freeze, acceptance of the shooting move, acceptance of an exchange, Kish fraction after burn-in

Labels inside the figure are kept few and short on the author's instruction (29 Nov 2026: "I'm not very wordy"): a
bold letter per panel and no title, symbols on the axes, one or two words or a symbol per element, each acceptance
rule once as a formula. The caption carries the description.

    PYTHONPATH=src:. .pixi/envs/default/bin/python -P -m scripts.paper.si_figures.sampling_protocol [--out DIR] [--refresh]

Every number drawn is read from the SI sources (``anc/star_tables.tex``, ``anc/tables/ladders.tex``), the campaign
YAML files or the Slurm logs; ``numbers.json`` beside the PDF lists each with its source, and ``diagnostics.json`` and
``ladders.json`` hold the parsed data, so that the figure can be redrawn without the logs. Nothing is fitted.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

from scripts.paper.si_figures import sampling_pedagogy as SP

REPO = Path(__file__).resolve().parents[3]
PAPER = REPO / "third_party/boltz-tps-paper"
TABLES = PAPER / "anc/star_tables.tex"
LADDERS = PAPER / "anc/tables/ladders.tex"
STUDIES = REPO / "data/campaigns/studies"
LOGS = REPO / "logs/slurm"
OUT = SP.OUT / "sampling_protocol"
NAME = "fig_si_sampling_protocol"
W, FS, LW = SP.W, SP.FS, SP.LW
INK, GREY, IID, TPS, OPES, COMP = SP.INK, SP.GREY, SP.IID, SP.TPS, SP.OPES, SP.COMP
KEPT = "#c9c9c9"  # the kept prefix of a path
SOFT = "#555555"
DOTS = (0, (1.2, 1.4))
DASH = (0, (3.2, 1.6))

# --------------------------------------------------------------------------------------------------------------------
# settings stated in the SI text (anc/star_tables.tex, section "Sampling Protocol"); checked against the campaign YAML
# files in ladders() and diagnostics() where a file holds them

SI = {
    "steps": 200, "noisy_steps": 154, "deterministic_steps": 46,  # star_tables.tex, "Independent Sampling"
    "walkers": (113, 148),  # nine targets of Table S2
    "target_rounds": 5000, "checkpoint_rounds": 250, "burnin": 0.40,
    "rho": 0.8, "freeze_share": 0.75, "freeze_bins": 80, "rho_target": 0.234,  # "OPES Explore and OPES MetaD"
    "gamma_hot": 0.8, "i_star": 4, "K_star": 1.0, "Q_per_d": 73.3,  # "Composite Explore and Composite MetaD"
    "swap_predicted": 0.32,
}

#: row of anc/tables/ladders.tex -> campaign file of its Composite MetaD cell (the Explore cell holds the same ladder)
LADDER_YAML = {
    "Chignolin": "ablation_5x11_tilt/oneopes_chignolin_opes_composite_pt_metad_tilt.yaml",
    "MAP2K1--FZC": "ablation_5x11_tilt/oneopes_mek1_fzc_opes_composite_pt_metad_tilt.yaml",
    "p38$\\alpha$--SB203580 (1a9u)": "ablation_5x11_tilt/oneopes_mdd_1a9u_opes_composite_pt_metad_tilt.yaml",
    "Src kinase": "ablation_5x11_tilt/oneopes_kinase_dfg_opes_composite_pt_metad_tilt.yaml",
    "EF-Tu, nucleotide-free": "ablation_5x11_tilt/oneopes_cryptic_opes_composite_pt_metad_tilt.yaml",
    "p38$\\alpha$ + 4-FPP": "twosite/oneopes_twosite_p38_gg5_opes_composite_pt_metad.yaml",
    "p38$\\alpha$ + SB203580 + 4-FPP": "twosite/oneopes_twosite_p38_sb2_gg5_opes_composite_pt_metad.yaml",
    "p38$\\alpha$, no ligand": "twosite/oneopes_twosite_p38_apo_opes_composite_pt_metad.yaml",
    "EF-Tu with GppNHp": "eftu_switch/oneopes_eftu_gnp_opes_composite_pt_metad.yaml",
    "EF-Tu with GppNHp and Phe-tRNA": "eftu_switch/oneopes_eftu_ternary_opes_composite_pt_metad.yaml",
    "EF-Tu with GDP": "eftu_switch/oneopes_eftu_gdp_opes_composite_pt_metad.yaml",
    "EF-Tu with GDP and aurodox": "eftu_switch/oneopes_eftu_aurodox_opes_composite_pt_metad.yaml",
    "8A3A--KYR": "rnp_duality_exact/oneopes_rnp_8a3a_kyr_composite_metad_exact.yaml",
    "8C3U--T9C": "rnp_duality_exact/oneopes_rnp_8c3u_t9c_composite_metad_exact.yaml",
    "8CJG--UV3": "rnp_duality_exact/oneopes_rnp_8cjg_uv3_composite_metad_exact.yaml",
}

#: rows of panel B: targets whose ladders hold the same score scales share a row
LADDER_ROWS = (
    ("Chignolin", ("Chignolin",)),
    ("8C3U–T9C", ("8C3U--T9C",)),
    ("8A3A–KYR", ("8A3A--KYR",)),
    ("MAP2K1–FZC", ("MAP2K1--FZC",)),
    ("p38α, four targets", ("p38$\\alpha$--SB203580 (1a9u)", "p38$\\alpha$ + 4-FPP", "p38$\\alpha$ + SB203580 + 4-FPP",
                            "p38$\\alpha$, no ligand")),
    ("EF-Tu free, GppNHp, GDP", ("EF-Tu, nucleotide-free", "EF-Tu with GppNHp", "EF-Tu with GDP")),
    ("EF-Tu, GDP + aurodox", ("EF-Tu with GDP and aurodox",)),
    ("Src kinase", ("Src kinase",)),
    ("8CJG–UV3", ("8CJG--UV3",)),
    ("EF-Tu ternary complex", ("EF-Tu with GppNHp and Phe-tRNA",)),
)

#: the cells of panels D to G: p38alpha + SB203580 + 4-FPP, a target of the method matrix whose five cells have complete
#: logs and whose OPES Explore cell met the occupancy criterion
DIAG_TARGET = "p38_sb2_gg5"
DIAG_ROW = "p38$\\alpha$ + SB203580 + 4-FPP"
DIAG_CELLS = {  # method -> (column of Table S3, campaign file, colour, line style)
    "iid": (1, "twosite/oneopes_twosite_p38_sb2_gg5_iid.yaml", IID, "-"),
    "opes_metad": (2, "twosite/oneopes_twosite_p38_sb2_gg5_opes_metad.yaml", OPES, "-"),
    "opes_explore": (3, "twosite/oneopes_twosite_p38_sb2_gg5_opes_explore.yaml", OPES, DASH),
    "composite_metad": (4, "twosite/oneopes_twosite_p38_sb2_gg5_opes_composite_pt_metad.yaml", COMP, "-"),
    "composite_explore": (5, "twosite/oneopes_twosite_p38_sb2_gg5_opes_composite_pt_explore.yaml", COMP, DASH),
}
ACC_WINDOW = 250  # rounds per acceptance window, the interval of the checkpoints

_ROUND = re.compile(r"OneOPES MC round (\d+) done in [0-9.]+s \(n_shoot=(\d+) accepted=(\d+) n_exchange=(\d+) "
                    r"n_exchange_accepted=(\d+)")
_OCC = re.compile(r"Occupancy round=(\d+) r0=([0-9.]+) all_rung=([0-9.]+) n_bins=(\d+) frozen=(True|False)")
_DUMP = re.compile(r"Replica-0 CV dump JSON: \S+/checkpoints/step_(\d+)-\w+/replica0_cv_dump\.json n=(\d+) ess=([0-9.eE+-]+)")
_OUTPUT = re.compile(r"OUTPUT=(\S+)")


# --------------------------------------------------------------------------------------------------------------------
# data


def _num(s: str) -> float:
    """A number of a LaTeX table cell: ``$1.67\\times10^{4}$``, ``$5{,}650$``, ``8277``."""
    s = s.strip().strip("$").replace("{,}", "")
    m = re.fullmatch(r"([0-9.]+)\\times10\^\{(\d+)\}", s)
    return float(m.group(1)) * 10 ** int(m.group(2)) if m else float(s)


def ladders() -> dict:
    """Every row of ``ladders.tex`` with the score scales of its campaign file, which must hold the table's ladder."""
    import yaml

    rows = []
    for n, line in enumerate(LADDERS.read_text().splitlines(), 1):
        cells = [c.strip() for c in line.rstrip("\\ ").split("&")]
        if len(cells) != 8 or cells[0] == "Target":
            continue
        name = cells[0]
        d, q, nrep, base, ghot = (_num(c) for c in cells[1:6])
        y = yaml.safe_load((STUDIES / LADDER_YAML[name]).read_text())
        cfg = y["replicas"]["configs"]
        gam = [float(c.get("score_scale", 1.0)) for c in cfg]
        walkers = [int(c.get("n_walkers", 1)) for c in cfg]
        mt = [i for i, c in enumerate(cfg) if "multithermal_temp_max" in c]
        if (len(gam) - 1, walkers[0], round(gam[-1], 6)) != (int(nrep), int(base), round(ghot, 6)) or set(walkers[1:]) != {1}:
            raise SystemExit(f"{name}: campaign file and ladders.tex disagree")
        if gam[0] != 1.0 or mt[0] != SI["i_star"] or np.ptp(np.diff(gam)) > 1e-6:
            raise SystemExit(f"{name}: ladder is not uniform from 1, or the multithermal bias does not start at replica 4")
        rule = math.ceil((1 - ghot) * math.sqrt(SI["Q_per_d"] * d / (2 * SI["K_star"])))
        rows.append({"target": name, "tex_line": n, "d": int(d), "Qbar": q, "tempered_replicas": int(nrep),
                     "base_walkers": int(base), "gamma_hot": ghot, "yaml": LADDER_YAML[name], "score_scales": gam,
                     "first_multithermal_replica": mt[0], "rule_replicas": rule,
                     "checkpoint_rounds": int(y["study"]["checkpoint"]["interval_rounds"])})
    if len(rows) != len(LADDER_YAML):
        raise SystemExit("ladders.tex: a row has no campaign file")
    return {"source": str(LADDERS.relative_to(REPO)), "rows": rows}


def table_rounds() -> tuple[int, list[int]]:
    """Line and the five rounds of the diagnostics target in Table S3 (``tab:rounds`` of star_tables.tex)."""
    for n, line in enumerate(TABLES.read_text().splitlines(), 1):
        cells = [c.strip() for c in line.rstrip("\\ ").split("&")]
        if cells[0] == DIAG_ROW and len(cells) == 6:
            return n, [int(_num(c)) for c in cells[1:]]
    raise SystemExit("Table S3 has no row of the diagnostics target")


def cell_logs(method: str) -> list[Path]:
    """Slurm logs of one cell, found by the OUTPUT line of their header and ordered by job."""
    want = f"/outputs/ablation_5x11_af3/{DIAG_TARGET}/{method}"
    found = []
    for f in sorted(LOGS.glob(f"campaign_ab_{DIAG_TARGET}_{method}_*.out")):
        with f.open(errors="replace") as fh:
            m = _OUTPUT.search(fh.read(6000))
        if m and m.group(1).endswith(want):
            found.append((int(re.search(r"_(\d+)\.out$", f.name).group(1)), f))
    return [f for _, f in sorted(found)]


def parse_cell(method: str, last_round: int) -> dict:
    """Cumulative move counters, bins visited and checkpoint weights of one cell, up to its round of Table S3.

    The counters are logged every ten rounds; a later job replaces the rounds that it ran again after a resume.
    """
    counters, occ, kish = {}, {}, {}
    files = cell_logs(method)
    for f in files:
        rr, oo, kk = [], [], []
        with f.open(errors="replace") as fh:
            for line in fh:
                if "OneOPES MC round" in line:
                    m = _ROUND.search(line)
                    if m:
                        rr.append(tuple(int(g) for g in m.groups()))
                elif "Occupancy round=" in line:
                    m = _OCC.search(line)
                    if m:
                        oo.append((int(m.group(1)), float(m.group(2)), float(m.group(3)), int(m.group(4)), m.group(5) == "True"))
                elif "Replica-0 CV dump JSON" in line:
                    m = _DUMP.search(line)
                    if m:
                        kk.append((int(m.group(1)), int(m.group(2)), float(m.group(3))))
        if not rr:
            continue
        first = rr[0][0]
        counters = {r: v for r, v in counters.items() if r < first}
        counters.update({r[0]: r[1:] for r in rr})
        if oo:
            occ = {r: v for r, v in occ.items() if r < oo[0][0]}
            occ.update({o[0]: o[1:] for o in oo})
        kish.update({k[0]: k[1:] for k in kk})
    rounds = np.array(sorted(r for r in counters if r <= last_round))
    if rounds[0] != 1 or np.max(np.diff(rounds)) > 10 or rounds[-1] < last_round - 10:
        raise SystemExit(f"{method}: the logs do not cover rounds 1 to {last_round}")
    cnt = np.array([counters[r] for r in rounds])
    if np.any(np.diff(cnt, axis=0) < 0):
        raise SystemExit(f"{method}: a counter decreases")
    orr = np.array(sorted(r for r in occ if r <= last_round))
    frozen = [r for r in orr if occ[r][3]]
    kr = sorted(r for r in kish if 0 < r <= last_round)
    return {"logs": [str(f.relative_to(REPO)) for f in files], "last_round": int(last_round),
            "walkers": int(cnt[0, 0] // rounds[0]), "rounds": rounds.tolist(), "n_shoot": cnt[:, 0].tolist(),
            "n_shoot_accepted": cnt[:, 1].tolist(), "n_exchange": cnt[:, 2].tolist(),
            "n_exchange_accepted": cnt[:, 3].tolist(),
            "occupancy_rounds": orr.tolist(), "occupancy_base": [occ[r][0] for r in orr],
            "occupancy_bins": int(occ[orr[0]][2]), "freeze_round": int(frozen[0]) if frozen else None,
            "kish_rounds": kr, "kish_n": [kish[r][0] for r in kr], "kish_ess": [kish[r][1] for r in kr]}


def diagnostics() -> dict:
    import yaml

    line, rounds = table_rounds()
    out = {"target": DIAG_TARGET, "table_rounds_source": f"{TABLES.relative_to(REPO)}:{line}", "cells": {}}
    for method, (col, yml, _c, _s) in DIAG_CELLS.items():
        cell = parse_cell(method, rounds[col - 1])
        y = yaml.safe_load((STUDIES / yml).read_text())
        st = y["study"]
        cell["yaml"] = yml
        cell["settings"] = {"rho": st["pcn"]["rho"], "checkpoint_rounds": st["checkpoint"]["interval_rounds"],
                            "burnin_fraction": st["fes"]["burnin_fraction"],
                            "occupancy_bins": st["occupancy_freeze"]["n_bins"],
                            "occupancy_threshold": st["occupancy_freeze"]["r0_threshold"],
                            "barrier_kj_mol": y["bias"]["params"].get("barrier"),
                            "biasfactor": y["bias"]["params"].get("biasfactor"),
                            "walkers": [int(c.get("n_walkers", 1)) for c in y["replicas"]["configs"]][:2],
                            "replicas": len(y["replicas"]["configs"]),
                            "diffusion_steps": y["system"]["diffusion_steps"]}
        s = cell["settings"]
        if (s["rho"], s["checkpoint_rounds"], s["burnin_fraction"], s["occupancy_bins"], s["occupancy_threshold"],
                s["diffusion_steps"]) != (SI["rho"], SI["checkpoint_rounds"], SI["burnin"], SI["freeze_bins"],
                                          SI["freeze_share"], SI["steps"]):
            raise SystemExit(f"{method}: the campaign file and the SI text disagree")
        out["cells"][method] = cell
    return out


def windows(rounds, tries, hits, width, last):
    """Acceptance in consecutive windows of ``width`` rounds, from cumulative counters logged every ten rounds."""
    rounds, tries, hits = (np.asarray(v, dtype=float) for v in (rounds, tries, hits))
    x, a = [], []
    for lo in range(0, int(last), width):
        hi = min(lo + width, int(last))
        i1 = int(np.searchsorted(rounds, hi, side="right")) - 1
        i0 = int(np.searchsorted(rounds, lo, side="right")) - 1
        t0, h0 = (tries[i0], hits[i0]) if lo > 0 else (0.0, 0.0)
        if i1 < 0 or tries[i1] <= t0 or hi - lo < width / 2:
            continue
        x.append(0.5 * (lo + hi))
        a.append((hits[i1] - h0) / (tries[i1] - t0))
    return np.array(x), np.array(a)


def rate(rounds, tries, hits, lo, hi):
    rounds, tries, hits = (np.asarray(v, dtype=float) for v in (rounds, tries, hits))
    i1 = int(np.searchsorted(rounds, hi, side="right")) - 1
    i0 = int(np.searchsorted(rounds, lo, side="right")) - 1
    t0, h0 = (tries[i0], hits[i0]) if i0 >= 0 else (0.0, 0.0)
    return float((hits[i1] - h0) / (tries[i1] - t0))


# --------------------------------------------------------------------------------------------------------------------
# drawing helpers (lengths in inches on a canvas that spans the figure)


def tint(colour, strength):
    from matplotlib.colors import to_rgb

    return tuple(1 - strength * (1 - v) for v in to_rgb(colour))


class Canvas:
    def __init__(self, pg):
        self.ax = pg.ax(0, 0, W, pg.H)
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(0, pg.H)
        self.ax.axis("off")

    def rect(self, x, y, w, h, fc, ec="none", lw=0.0, z=2, **kw):
        from matplotlib.patches import Rectangle

        self.ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, zorder=z, **kw))

    def line(self, xs, ys, colour=INK, lw=LW["spine"], ls="-", z=3):
        self.ax.plot(xs, ys, color=colour, lw=lw, ls=ls, zorder=z, solid_capstyle="butt")

    def text(self, x, y, s, size=FS["note"], colour=INK, ha="left", va="center", **kw):
        return self.ax.text(x, y, s, fontsize=size, color=colour, ha=ha, va=va, **kw)

    def right(self, t):
        """Right edge of a drawn text, in inches."""
        self.ax.figure.canvas.draw()
        return self.ax.transData.inverted().transform(t.get_window_extent().get_points())[1, 0]

    def arrow(self, a, b, colour=INK, lw=1.0, style="-|>", scale=7.0, z=4):
        from matplotlib.patches import FancyArrowPatch

        self.ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=scale, color=colour, lw=lw, zorder=z,
                                          shrinkA=0, shrinkB=0))

    def bracket(self, x0, x1, y, drop=0.045, colour=SOFT):
        self.line([x0, x0, x1, x1], [y - drop, y, y, y - drop], colour=colour, lw=LW["spine"])

    def dots(self, x, y, colour=SOFT):
        self.ax.plot([x, x, x], [y - 0.028, y, y + 0.028], ".", ms=2.6, color=colour, zorder=4)

    def accepted(self, x, y, colour):
        self.ax.plot([x], [y], "o", ms=3.9, mfc=colour, mec=colour, mew=0.0, zorder=5)

    def rejected(self, x, y):
        self.ax.plot([x], [y], "x", ms=4.3, mec="#6a6a6a", mew=1.15, zorder=5)

    def path(self, x, y, w, h, split, colour, state="accepted"):
        """One denoising path of a walker: kept prefix, regenerated suffix, and the mark of its terminal structure."""
        if split > 0:
            self.rect(x, y - h / 2, w * split, h, KEPT)
        self.rect(x + w * split, y - h / 2, w * (1 - split), h, colour if state == "accepted" else tint(colour, 0.30))
        if state == "accepted":
            self.accepted(x + w + 0.052, y, colour)
        else:
            self.rejected(x + w + 0.052, y)


def letter(pg, x, y, s):
    """A panel letter and nothing after it: the caption carries the description."""
    pg.letter(x, y, s)


# --------------------------------------------------------------------------------------------------------------------
# panel A: a path and a run, then three rounds of a cell for each family


def panel_a(pg, cv, top):
    rng = np.random.default_rng(20261129)
    letter(pg, 0.10, top - 0.21, "A")
    # key of the three marks, on the line of the letter
    yk = top - 0.165
    x = 0.62
    cv.accepted(x, yk, TPS)
    x = cv.right(cv.text(x + 0.10, yk, "accept")) + 0.30
    cv.rejected(x, yk)
    x = cv.right(cv.text(x + 0.10, yk, "reject")) + 0.30
    cv.arrow((x, yk - 0.075), (x, yk + 0.075), colour=COMP, lw=1.1, style="<|-|>", scale=6.0)
    cv.text(x + 0.10, yk, "exchange")

    # one denoising path
    y = top - 0.68
    x0, x1, h = 0.50, 2.90, 0.115
    L, K = SI["steps"], SI["noisy_steps"]
    xs = lambda step: x0 + (x1 - x0) * step / L
    k = 62
    cv.rect(x0, y - h / 2, xs(k) - x0, h, KEPT)
    cv.rect(xs(k), y - h / 2, xs(K) - xs(k), h, TPS)
    cv.rect(xs(K), y - h / 2, x1 - xs(K), h, "white", ec=TPS, lw=0.9, hatch="////")
    cv.line([xs(k), xs(k)], [y - h / 2 - 0.06, y + h / 2 + 0.06], lw=1.0, ls=DOTS)
    cv.text(x0 - 0.06, y, "$x_0$", size=FS["label"], ha="right")
    cv.text(x1 + 0.06, y, rf"$x_L,\ L={L}$", size=FS["label"])
    cv.bracket(x0, xs(K) - 0.012, y + 0.14)
    cv.bracket(xs(K) + 0.012, x1, y + 0.14)
    cv.text(0.5 * (x0 + xs(K)), y + 0.235, f"{SI['noisy_steps']} noisy", ha="center")
    cv.text(0.5 * (xs(K) + x1), y + 0.235, f"{SI['deterministic_steps']} deterministic", ha="center")
    cv.text(0.5 * (x0 + xs(k)), y - 0.20, "kept", ha="center", colour=SOFT)
    cv.text(xs(k), y - 0.20, "$k$", ha="center", size=FS["label"])
    cv.text(0.5 * (xs(k) + x1) + 0.05, y - 0.20, rf"shoot, $\rho={SI['rho']:g}$", ha="center", colour=TPS)

    # the rounds of a run
    x0, x1 = 4.16, 6.14
    R = SI["target_rounds"]
    xr = lambda t: x0 + (x1 - x0) * t / R
    cv.rect(x0, y - h / 2, xr(SI["burnin"] * R) - x0, h, "#e3e3e3")
    cv.rect(xr(SI["burnin"] * R), y - h / 2, x1 - xr(SI["burnin"] * R), h, "#9a9a9a")
    for t in range(0, R + 1, SI["checkpoint_rounds"]):
        cv.line([xr(t), xr(t)], [y - h / 2 - (0.075 if t % 1000 == 0 else 0.045), y - h / 2], lw=LW["spine"])
    cv.text(0.5 * (x0 + xr(SI["burnin"] * R)), y + 0.235, f"{100 * SI['burnin']:.0f}% burn-in", ha="center")
    cv.text(x0, y - 0.225, "0", ha="center", size=FS["tick"])
    cv.text(x1, y - 0.225, f"{R:,}", ha="center", size=FS["tick"])
    cv.text(0.5 * (x0 + x1), y - 0.225, rf"checkpoints, $\Delta t={SI['checkpoint_rounds']}$", ha="center")
    cv.text(x1 + 0.08, y, "$t$", size=FS["label"])

    # three rounds of a cell, one column per family
    yhead = top - 1.14
    cols = (0.10, 2.20, 4.40)
    lab, pitch, bw, bh, dy = 0.40, 0.545, 0.36, 0.058, 0.112
    ytop = yhead - 0.40  # centre of the first row
    for (name, colour), xc in zip((("Independent", IID), ("OPES", OPES), ("Composite", COMP)), cols):
        cv.text(xc, yhead, name, size=FS["title"], colour=colour)
        for j, head in enumerate(("$t$", "$t+1$", "$t+2$")):
            cv.text(xc + lab + j * pitch + bw / 2, yhead - 0.215, head, ha="center", size=FS["note"], colour=SOFT)

    # independent sampling
    xc = cols[0]
    for j in range(3):
        for r in (0, 1, 2, 3, 5):
            cv.path(xc + lab + j * pitch, ytop - r * dy, bw, bh, 0.0, IID)
        cv.dots(xc + lab + j * pitch + bw / 2, ytop - 4 * dy)
    cv.text(xc + 0.13, ytop - 2.5 * dy, rf"$N_w={SI['walkers'][0]}$–${SI['walkers'][1]}$", rotation=90, ha="center", colour=SOFT)

    # OPES: one shoot index per round, accepted and rejected moves, the bank of the cell
    xc = cols[1]
    splits = (0.46, 0.22, 0.60)
    fate = (("accepted", "rejected", "accepted", "accepted"), ("accepted", "accepted", "rejected", "accepted"),
            ("rejected", "accepted", "accepted", "rejected"))
    for j in range(3):
        xb = xc + lab + j * pitch
        for r in range(4):
            cv.path(xb, ytop - r * dy, bw, bh, splits[j], OPES, fate[j][r])
        cv.line([xb + bw * splits[j]] * 2, [ytop + 0.062, ytop - 3 * dy - 0.062], lw=0.9, ls=DOTS)
    cv.text(xc + 0.13, ytop - 1.5 * dy, "$N_w$", rotation=90, ha="center", colour=SOFT)
    yb = ytop - 6.1 * dy  # the bank: the bias of the cell deepens with the deposits of each round
    s = np.linspace(-1, 1, 60)
    for j in range(3):
        xb = xc + lab + j * pitch
        depth = (0.05, 0.11, 0.17)[j]
        v = -depth * (np.exp(-0.5 * ((s + 0.45) / 0.22) ** 2) + 0.75 * np.exp(-0.5 * ((s - 0.5) / 0.20) ** 2))
        cv.line([xb, xb + bw], [yb + 0.12, yb + 0.12], colour="#bdbdbd", lw=0.7, z=2)
        cv.line(xb + bw * (s + 1) / 2, yb + 0.12 + v, colour=OPES, lw=LW["thin"])
        if j:
            cv.arrow((xb - pitch + bw + 0.052, ytop - 3 * dy - 0.075), (xb - 0.03, yb + 0.12), colour=OPES, lw=0.9, scale=5.5)
    cv.text(xc + lab - 0.06, yb + 0.06, "$V_t$", ha="right", size=FS["label"], colour=OPES)

    # Composite: a ladder of replicas, shooting moves on each, exchanges of neighbors with alternating parity
    xc = cols[2]
    ladder = (0, 1, 2, 3, 4, 5, 7)  # drawn rows; rows 0 and 1 are walkers of the base replica, row 6 holds the dots
    cv.rect(xc + lab - 0.05, ytop - 7 * dy - 0.056, 3 * pitch - 0.02, 2 * dy + 0.112, tint(COMP, 0.16), z=1)
    splits = (0.36, 0.58, 0.20)
    for j in range(3):
        xb = xc + lab + j * pitch
        for r in ladder:
            cv.path(xb, ytop - r * dy, bw, bh, splits[j], COMP, "rejected" if rng.random() < 0.32 else "accepted")
        cv.line([xb + bw * splits[j]] * 2, [ytop + 0.062, ytop - 5 * dy - 0.062], lw=0.9, ls=DOTS)
        cv.line([xb + bw * splits[j]] * 2, [ytop - 7 * dy + 0.062, ytop - 7 * dy - 0.062], lw=0.9, ls=DOTS)
        for a, b in (((1, 2), (3, 4)) if j % 2 == 0 else ((2, 3), (4, 5))):
            xa = xb + bw + 0.135
            cv.arrow((xa, ytop - a * dy + 0.012), (xa, ytop - b * dy - 0.012), colour=COMP, lw=1.1, style="<|-|>", scale=5.5)
        cv.dots(xb + bw / 2, ytop - 6 * dy)
    cv.text(xc + 0.10, ytop - 3.5 * dy, r"$\gamma_i$", rotation=90, ha="center", size=FS["label"], colour=SOFT)
    cv.line([xc + lab - 0.075, xc + lab - 0.10, xc + lab - 0.10, xc + lab - 0.075],
            [ytop + 0.04, ytop + 0.04, ytop - dy - 0.04, ytop - dy - 0.04], colour=SOFT)
    cv.text(xc + lab - 0.13, ytop - 0.5 * dy, "1", ha="right")
    cv.text(xc + lab - 0.075, ytop - 7 * dy, f"{SI['gamma_hot']:g}", ha="right")

    # the rule of each step, once, in the symbols of the SI
    yn = ytop - 7 * dy - 0.25
    step = 0.185
    notes = (
        (cols[0], (r"fresh $\Omega\sim\mu_0$",)),
        (cols[1], (r"accept $\min\{1,e^{-[V(s')-V(s)]}\}$",
                   r"deposit $e^{V(s)}$ MetaD, $1$ Explore")),
        (cols[2], (r"exchange $\min\{1,e^{\Delta B+\Delta\ell}\}$",
                   rf"$B_i=V_i+V_i^{{\rm mt}}$, $i\geq i_\star={SI['i_star']}$")),
    )
    for xc, lines in notes:
        for n, s_ in enumerate(lines):
            cv.text(xc, yn - n * step, s_, size=FS["label"])  # at the label size, so that the exponents can be read
    return yn - step - 0.20


# --------------------------------------------------------------------------------------------------------------------
# panels B and C: the ladders


def panel_bc(pg, lad, top):
    from matplotlib.lines import Line2D

    rows = {r["target"]: r for r in lad["rows"]}
    n = len(LADDER_ROWS)
    hrow = 0.142
    hB = n * hrow
    yB = top - 0.34 - hB
    letter(pg, 0.10, top - 0.21, "B")
    xB, wB = 1.73, 1.85
    c1, c2 = xB + wB + 0.42, xB + wB + 0.80
    ax = pg.ax(xB, yB, wB, hB)
    for i, (label, members) in enumerate(LADDER_ROWS):
        gam = np.array(rows[members[0]]["score_scales"])
        for m in members[1:]:
            if not np.allclose(rows[m]["score_scales"], gam, atol=1e-6):
                raise SystemExit(f"{label}: the grouped ladders differ")
        lw = 0.95 if len(gam) < 40 else 0.6
        ax.vlines(gam[:SI["i_star"]], i - 0.34, i + 0.34, color=INK, lw=lw)
        ax.vlines(gam[SI["i_star"]:], i - 0.34, i + 0.34, color=COMP, lw=lw)
        yrow = (yB + hB - (i + 0.5) * hrow) / pg.H
        pg.fig.text((xB - 0.10) / W, yrow, label, fontsize=FS["note"], ha="right", va="center")
        base = sorted({rows[m]["base_walkers"] for m in members})
        pg.fig.text(c1 / W, yrow, f"{rows[members[0]]['tempered_replicas']}", fontsize=FS["note"], ha="right", va="center")
        pg.fig.text(c2 / W, yrow, ", ".join(str(v) for v in base), fontsize=FS["note"], ha="right", va="center")
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_xlim(1.004, SI["gamma_hot"] - 0.004)
    ax.set_xticks([1.0, 0.95, 0.9, 0.85, 0.8], ["1", "0.95", "0.9", "0.85", "0.8"])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    pg.fig.text((xB - 0.10) / W, (yB - 0.185) / pg.H, r"$\gamma_i$", fontsize=FS["label"], ha="right", va="center")
    ytxt = (yB + hB + 0.07) / pg.H
    pg.fig.text(c1 / W, ytxt, "$N-1$", fontsize=FS["label"], ha="right", va="baseline")
    pg.fig.text(c2 / W, ytxt, "$n_0$", fontsize=FS["label"], ha="right", va="baseline")
    # key of the two colours of the marks: the bias of a replica
    yk, xk = (yB - 0.185) / pg.H, xB + wB + 0.14
    for colour, name in ((INK, "$V_i$"), (COMP, r"$V_i+V_i^{\rm mt}$")):
        pg.fig.add_artist(Line2D([xk / W, xk / W], [yk - 0.055 / pg.H, yk + 0.055 / pg.H], color=colour, lw=1.3))
        pg.fig.text((xk + 0.06) / W, yk, name, fontsize=FS["note"], ha="left", va="center", color=INK)
        xk += 0.36

    # C: replica count against sqrt(d)
    xC, wC = 5.16, 1.24
    letter(pg, 4.54, top - 0.21, "C")
    ax = pg.ax(xC, yB + 0.17, wC, hB - 0.12)
    slope = (1 - SI["gamma_hot"]) * math.sqrt(SI["Q_per_d"] / (2 * SI["K_star"]))
    xx = np.linspace(0, 135, 50)
    ax.plot(xx, slope * xx, color=COMP, lw=LW["line"], zorder=2)
    d = np.array([r["d"] for r in lad["rows"]], dtype=float)
    nrep = np.array([r["tempered_replicas"] for r in lad["rows"]], dtype=float)
    ax.plot(np.sqrt(d), nrep, "o", ms=4.6, mfc="white", mec=INK, mew=1.2, zorder=4)
    off = next(r for r in lad["rows"] if r["target"] == "8CJG--UV3")
    ax.annotate("8CJG", xy=(math.sqrt(off["d"]), off["tempered_replicas"]), xytext=(math.sqrt(off["d"]) - 5, 96),
                fontsize=FS["note"], ha="center", va="top",
                arrowprops=dict(arrowstyle="-", color=SOFT, lw=0.8, shrinkA=1, shrinkB=3.5))
    ax.set_xlim(0, 135)
    ax.set_ylim(0, 172)
    ax.set_xticks([0, 50, 100])
    ax.set_yticks([0, 50, 100, 150])
    ax.set_xlabel(r"$\sqrt{d}$", labelpad=0)
    ax.set_ylabel("$N-1$", labelpad=2)
    ax.text(0.04, 0.99, rf"${1 - SI['gamma_hot']:.1f}\sqrt{{\overline{{Q}}/2K_\star}}$", transform=ax.transAxes, ha="left",
            va="top", fontsize=FS["note"], color=COMP)
    ax.text(0.97, 0.22, rf"$\overline{{Q}}={SI['Q_per_d']:g}\,d$", transform=ax.transAxes, ha="right", va="center",
            fontsize=FS["note"], color=SOFT)
    ax.text(0.97, 0.07, rf"$K_\star={SI['K_star']:g}$", transform=ax.transAxes, ha="right", va="center",
            fontsize=FS["note"], color=SOFT)
    return yB - 0.34, slope


# --------------------------------------------------------------------------------------------------------------------
# panels D to G: the run records of four cells


def panel_dg(pg, diag, top, numbers):
    from matplotlib.lines import Line2D

    cells = diag["cells"]
    hA = 1.00
    yA = top - 0.47 - hA
    xs = (0.47, 2.05, 3.66, 5.41)
    ws = (0.92, 0.96, 1.10, 0.95)
    axes = []
    for x, w, s in zip(xs, ws, "DEFG"):
        letter(pg, x - 0.42, yA + hA + 0.07, s)
        axes.append(pg.ax(x, yA, w, hA))
    xmax = max(c["last_round"] for c in cells.values())
    style = {m: dict(color=v[2], ls=v[3], lw=LW["line"]) for m, v in DIAG_CELLS.items()}
    freeze = {m: c["freeze_round"] for m, c in cells.items()}
    frozen = [m for m, f in freeze.items() if f is not None]
    if frozen != ["opes_explore"]:
        raise SystemExit(f"expected the OPES Explore cell alone to freeze, found {freeze}")
    fr = freeze["opes_explore"]
    dotted = dict(color=GREY, lw=0.9, ls=(0, (1, 1.5)), zorder=1)
    nb = SI["freeze_bins"]

    # D: bins of the first CV, of 80, that the walkers of the base replica have visited
    ax = axes[0]
    for m, c in cells.items():
        if c["occupancy_bins"] != nb:
            raise SystemExit(f"{m}: the log counts {c['occupancy_bins']} bins")
        ax.plot(c["occupancy_rounds"], np.rint(np.array(c["occupancy_base"]) * nb), **style[m], zorder=6 if m == "iid" else 3)
    ax.axhline(SI["freeze_share"] * nb, **dotted)
    ax.plot([fr, fr], [0, SI["freeze_share"] * nb], color=OPES, lw=0.9, ls=(0, (1, 1.5)), zorder=1)
    ax.plot([fr], [SI["freeze_share"] * nb], "o", ms=5.2, mfc="white", mec=OPES, mew=1.3, zorder=5)
    ax.text(0.05, SI["freeze_share"] * nb + 2.5, f"{100 * SI['freeze_share']:.0f}%", fontsize=FS["note"], color=SOFT, ha="left",
            va="bottom", transform=ax.get_yaxis_transform())
    ax.text(fr + 130, 2.5, "freeze", fontsize=FS["note"], color=OPES, ha="left", va="bottom")
    ax.set_ylim(0, nb * 1.04)
    ax.set_yticks([0, int(SI["freeze_share"] * nb), nb])
    ax.set_ylabel("bins", labelpad=2)

    # E: acceptance of the shooting move in windows of rounds
    ax = axes[1]
    acc = {}
    for m, c in cells.items():
        if m == "iid":  # no move is proposed, every path is a fresh draw
            continue
        x, a = windows(c["rounds"], c["n_shoot"], c["n_shoot_accepted"], ACC_WINDOW, c["last_round"])
        acc[m] = (x, a)
        ax.plot(x, a, **style[m], zorder=3)
    ax.axhline(SI["rho_target"], **dotted)
    ax.axvline(fr, color=OPES, lw=0.9, ls=(0, (1, 1.5)), zorder=1)
    ax.set_ylim(0, 1.04)
    ax.set_yticks([0, SI["rho_target"], 1.0], ["0", f"{SI['rho_target']:g}", "1"])
    ax.set_ylabel(r"$\langle a\rangle$", labelpad=2)

    # F: acceptance of an exchange, the mean over the neighboring pairs of a sweep
    ax = axes[2]
    for m in ("composite_metad", "composite_explore"):
        c = cells[m]
        x, a = windows(c["rounds"], c["n_exchange"], c["n_exchange_accepted"], ACC_WINDOW, c["last_round"])
        acc[m + "_exchange"] = (x, a)
        ax.plot(x, a, **style[m], zorder=3)
    ax.axhline(SI["swap_predicted"], **dotted)
    ax.text(0.05, SI["swap_predicted"] - 0.04, r"$2\Phi(-\sqrt{K_\star})$", fontsize=FS["note"], color=SOFT, ha="left",
            va="top", transform=ax.get_yaxis_transform())
    ax.set_ylim(0, 1.04)
    ax.set_yticks([0, SI["swap_predicted"], 1.0], ["0", f"{SI['swap_predicted']:g}", "1"])
    ax.set_ylabel(r"$\langle a_{i,i+1}\rangle$", labelpad=2)

    # G: Kish fraction of the weights of the base replica after burn-in, at every checkpoint
    ax = axes[3]
    kish = {}
    for m, c in cells.items():
        r = np.array(c["kish_rounds"], dtype=float)
        k = np.array(c["kish_ess"]) / np.array(c["kish_n"])
        kish[m] = (r, k)
        ax.plot(r, k, **style[m], zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(0.01, 1.8)
    ax.set_yticks([0.01, 0.1, 1.0], ["0.01", "0.1", "1"])
    ax.minorticks_off()
    ax.set_ylabel(r"$\mathrm{ESS}/n$", labelpad=1)

    for ax in axes:
        ax.set_xlim(0, xmax)
        ax.set_xticks([0, 2500, 5000], ["0", "2,500", "5,000"])
        ax.set_xlabel("$t$", labelpad=1)

    # one key for the four panels: colour for the family, line style for the mode of the deposits
    def width(t):
        pg.fig.canvas.draw()
        return t.get_window_extent().width / pg.fig.dpi

    yk = (top - 0.12) / pg.H
    entries = ((OPES, "-", "OPES"), (COMP, "-", "Composite"), (SOFT, "-", "MetaD"), (SOFT, DASH, "Explore"),
               (IID, "-", "Independent"))
    texts = [pg.fig.text(0, yk, name, fontsize=FS["note"], ha="left", va="center", color=INK) for _, _, name in entries]
    hand, gap = 0.30, 0.34
    x = 0.5 * (W - sum(hand + 0.06 + width(t) for t in texts) - gap * (len(texts) - 1))
    for (colour, ls, _), t in zip(entries, texts):
        pg.fig.add_artist(Line2D([x / W, (x + hand) / W], [yk, yk], color=colour, ls=ls, lw=LW["line"]))
        t.set_x((x + hand + 0.06) / W)
        x += hand + 0.06 + width(t) + gap

    c = cells["opes_explore"]
    after = acc["opes_explore"][0] > fr + ACC_WINDOW
    numbers["diagnostics"] = {
        "target": DIAG_TARGET, "acceptance_window_rounds": ACC_WINDOW, "table_rounds_source": diag["table_rounds_source"],
        "cells": {m: {"last_round": cc["last_round"], "walkers": cc["walkers"], "replicas": cc["settings"]["replicas"],
                      "base_walkers": cc["settings"]["walkers"][0], "logs": cc["logs"], "yaml": cc["yaml"],
                      "freeze_round": cc["freeze_round"],
                      "bins_visited_end": int(round(cc["occupancy_base"][-1] * nb)),
                      "shoot_acceptance_all_rounds": cc["n_shoot_accepted"][-1] / cc["n_shoot"][-1] if m in acc else None,
                      "shoot_acceptance_windows_min_max": [float(acc[m][1].min()), float(acc[m][1].max())] if m in acc else None,
                      "exchange_acceptance_all_rounds": (cc["n_exchange_accepted"][-1] / cc["n_exchange"][-1]
                                                        if cc["n_exchange"][-1] else None),
                      "exchange_acceptance_windows_min_max": ([float(acc[m + "_exchange"][1].min()),
                                                               float(acc[m + "_exchange"][1].max())]
                                                              if m + "_exchange" in acc else None),
                      "exchange_attempts_per_round": cc["n_exchange"][-1] / cc["rounds"][-1],
                      "kish_checkpoints": len(kish[m][0]),
                      "kish_first": float(kish[m][1][0]), "kish_last": float(kish[m][1][-1]),
                      "kish_min": float(kish[m][1].min()), "kish_max": float(kish[m][1].max())}
                  for m, cc in cells.items()},
        "opes_explore_freeze": {
            "round": fr,
            "bins_visited_at_freeze": int(round(c["occupancy_base"][c["occupancy_rounds"].index(fr)] * nb)),
            "acceptance_500_rounds_before": rate(c["rounds"], c["n_shoot"], c["n_shoot_accepted"], fr - 506, fr - 6),
            "acceptance_after_freeze": rate(c["rounds"], c["n_shoot"], c["n_shoot_accepted"], fr + 4, c["last_round"]),
            "acceptance_windows_after_freeze_min_max": [float(acc["opes_explore"][1][after].min()),
                                                        float(acc["opes_explore"][1][after].max())]},
    }
    return yA - 0.44


# --------------------------------------------------------------------------------------------------------------------


def build(out: Path, refresh: bool = False, height: float = 7.00) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    plt = SP.setup()
    plt.rcParams["hatch.linewidth"] = 0.8
    plt.rcParams["hatch.color"] = TPS
    lad_file, diag_file = out / "ladders.json", out / "diagnostics.json"
    lad = ladders()
    lad_file.write_text(json.dumps(lad, indent=1) + "\n")
    if diag_file.exists() and not refresh:
        diag = json.loads(diag_file.read_text())
    else:
        diag = diagnostics()
        diag_file.write_text(json.dumps(diag) + "\n")

    pg = SP.Page(plt, height)
    cv = Canvas(pg)
    numbers = {"si_text": SI, "si_text_source": str(TABLES.relative_to(REPO))}
    y = panel_a(pg, cv, height - 0.02)
    y, slope = panel_bc(pg, lad, y)
    y = panel_dg(pg, diag, y, numbers)
    numbers["ladders"] = {"source": lad["source"], "rule_slope_replicas_per_sqrt_d": slope,
                          "rows": [{k: r[k] for k in ("target", "tex_line", "d", "tempered_replicas", "base_walkers",
                                                      "rule_replicas", "yaml")} | {"spacing": r["score_scales"][0] - r["score_scales"][1]}
                                   for r in lad["rows"]]}
    numbers["figure_height_in"] = height
    numbers["unused_height_in"] = y
    path = out / f"{NAME}.pdf"
    pg.save(path)
    (out / "numbers.json").write_text(json.dumps(numbers, indent=1, default=float) + "\n")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--refresh", action="store_true", help="parse the Slurm logs again instead of diagnostics.json")
    a = ap.parse_args()
    print("wrote", build(a.out, a.refresh))


if __name__ == "__main__":
    main()
