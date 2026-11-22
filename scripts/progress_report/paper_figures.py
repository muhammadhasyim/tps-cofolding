#!/usr/bin/env python
"""Paper figures and tables from the progress page's own data (same numbers, same conventions).

    python -m scripts.progress_report.paper_figures --build <progress out-dir> --out <paper>/figures

Reads ``data.json`` (the page blob: status, 2-D FES with bootstrap error, basins) and
``composite_fes.json`` from the progress build, and writes:

``fig_status.pdf``         status matrix of run set 3 (round reached, running / requeued / queued)
``fig_boltz_fes.pdf``      Boltz-2 targets x methods, 0-12 kBT, bins not resolved at 2 sigma faded
``fig_confornet_fes.pdf``  the six ConforNet targets, same convention
``fig_composite.pdf``      ESS/N against the rung cut K (SNIS reweight, SNIS state, MBAR) and the
                           five composite estimators on one cell
``fig_basins.pdf``         basin maps and the representative structure of each basin
``tab_trust.tex``          per-cell rounds, ESS/N, bins resolved at 2 sigma and their ceiling
``tab_composite.tex``      ESS/N of every composite cell at r0, all rungs (SNIS, MBAR)
``numbers.json``           every number quoted in the text, for checking

Conventions follow the page: F = -ln(p / p_max) from the weighted histogram, colour scale 0-12 kBT
(viridis), a bin is resolved at k sigma when k * sigma_F <= 1 kBT and it holds >= k^2 effective
samples; unresolved bins are drawn at reduced opacity, above-scale resolved bins in grey.
"""
from __future__ import annotations

import argparse
import base64
import json
import zlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

BOLTZ = ["chignolin", "mek1", "1a9u", "kinase", "cryptic"]
#: Boltz-2 targets added after the matrix was laid out (rows of the status figure in --boltz-only mode).
ADDED = ["p38_gg5", "p38_sb2_gg5", "p38_apo"]
OF3P = ["PF0708", "OCC_13226", "TSIB_1728", "TM_1701", "mdfA", "ptsG"]
#: Composite cells drawn in the top row of fig_composite: the original choice, and the Boltz-2-only one.
COMPOSITE_SHOW = [("chignolin", "composite_metad"), ("1a9u", "composite_metad"), ("PF0708", "composite_metad"),
                  ("TM_1701", "composite_explore"), ("mdfA", "composite_explore"), ("ptsG", "composite_metad")]
COMPOSITE_SHOW_BOLTZ = [("chignolin", "composite_metad"), ("1a9u", "composite_metad"), ("mek1", "composite_explore"),
                        ("kinase", "composite_explore"), ("cryptic", "composite_explore"), ("p38_gg5", "composite_metad")]
METHODS = ["iid", "opes_metad", "opes_explore", "composite_metad", "composite_explore"]
MNAME = {"iid": "i.i.d.", "opes_metad": "OPES MetaD", "opes_explore": "OPES Explore",
         "composite_metad": "Composite MetaD", "composite_explore": "Composite Explore"}
TNAME = {"chignolin": "Chignolin", "mek1": "MAP2K1–FZC", "1a9u": "1a9u", "kinase": "Src kinase",
         "cryptic": "EF-Tu", "PF0708": "PF0708", "OCC_13226": "OCC\\_13226", "TSIB_1728": "TSIB\\_1728",
         "TM_1701": "TM\\_1701", "mdfA": "mdfA", "ptsG": "ptsG",
         "p38_gg5": "p38$\\alpha$ + 4-FPP", "p38_sb2_gg5": "p38$\\alpha$ + SB203580 + 4-FPP",
         "p38_apo": "p38$\\alpha$, no ligand"}
MCOL = {"iid": "#1f9d63", "opes_metad": "#5b2a86", "opes_explore": "#2f6f9f",
        "composite_metad": "#b57a00", "composite_explore": "#c0392b"}
CAP = 12.0
K_SIGMA = 2

plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.5,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5, "pdf.fonttype": 42})


def tname(t: str) -> str:
    return TNAME[t].replace("\\_", "_")


def arr(rows) -> np.ndarray:
    return np.array([[np.nan if v is None else v for v in r] for r in rows], dtype=float)


def resolved(c: dict, k: int = K_SIGMA) -> np.ndarray | None:
    if not c.get("s"):
        return None
    s = arr(c["s"])
    ok = np.isfinite(s) & (k * s <= 1.0)
    if c.get("ne"):
        ok &= arr(c["ne"]) >= k * k
    return ok


def rgba_surface(f: np.ndarray, ok: np.ndarray | None = None, cap: float = CAP) -> np.ndarray:
    """``f[j][i]`` (row = y) -> RGBA image as the page draws it: every estimate at full strength,
    estimates above the colour scale in grey. ``ok`` is accepted for compatibility and ignored."""
    cmap = plt.get_cmap("viridis")
    img = np.zeros(f.shape + (4,))
    fin = np.isfinite(f)
    col = cmap(np.clip(f / cap, 0, 1))
    img[fin] = col[fin]
    img[fin & (f > cap)] = (0.5, 0.52, 0.55, 1.0)
    return img


def trust(c: dict, k: int) -> tuple[int, float | None]:
    ok = resolved(c, k)
    if ok is None:
        return 0, None
    f = arr(c["f"])
    sel = ok & np.isfinite(f)
    return int(sel.sum()), (float(np.nanmax(f[sel])) if sel.any() else None)


def decode(b64: str, nb: int) -> np.ndarray:
    q = np.frombuffer(zlib.decompress(base64.b64decode(b64)), dtype=np.uint8).reshape(nb, nb).astype(float)
    return np.where(q == 255, np.nan, q * 0.05)


# ----------------------------------------------------------------------------- figures
def fig_status(d: dict, out: Path, rows: list[str] | None = None) -> dict:
    """Status matrix; the line separates the first five Boltz-2 targets from the rows below them."""
    cells = d["cells"]["af3"]
    rows = rows or BOLTZ + OF3P
    colours = {"running": "#1f5c7a", "requeue": "#c9a227", "queue": "#d9d9d9", "done": "#1c7a4b", "none": "#ffffff"}
    fig, ax = plt.subplots(figsize=(3.6, 0.6 + 0.3 * len(rows)))
    counts: dict[str, int] = {}
    nofreeze = d["cells"].get("af3_nofreeze", {})
    for i, t in enumerate(rows):
        for j, m in enumerate(METHODS):
            c = cells.get(f"{t}/{m}", {})
            st = c.get("state", "none")
            st = st if st in colours else ("requeue" if st in ("stop", "early") else "none")
            counts[st] = counts.get(st, 0) + 1
            ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=colours[st], edgecolor="white", lw=1.2))
            r = c.get("round")
            # Cells read from the run with the occupancy freeze off: that run's round, or a label.
            if not r and "nofreeze" in str(c.get("root", "")):
                r_nf = (nofreeze.get(f"{t}/{m}") or {}).get("round")
                txt = f"{r_nf:,}*" if r_nf else "no freeze"
            else:
                txt = f"{r:,}" if r else ("queued" if st == "queue" else "")
            ax.text(j + 0.5, i + 0.5, txt, ha="center", va="center", fontsize=5.6,
                    color="white" if st in ("running", "done") else "black")
    ax.set_xlim(0, len(METHODS)); ax.set_ylim(len(rows), 0)
    ax.set_xticks(np.arange(len(METHODS)) + 0.5, [MNAME[m].replace(" ", "\n") for m in METHODS], fontsize=5.4)
    ax.set_yticks(np.arange(len(rows)) + 0.5, [tname(t) for t in rows], fontsize=6)
    ax.tick_params(length=0); ax.xaxis.tick_top()
    for s in ax.spines.values():
        s.set_visible(False)
    ax.axhline(len(BOLTZ), color="black", lw=0.8)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=colours[k], edgecolor="0.6", lw=0.3) for k in ("running", "requeue", "queue", "done")]
    ax.legend(handles, ["running", "stopped, requeued", "queued", "finished"], ncol=2, fontsize=5.4, frameon=False,
              loc="upper center", bbox_to_anchor=(0.5, -0.01), handlelength=1.0, columnspacing=0.8)
    fig.tight_layout(pad=0.5)
    fig.savefig(out / "fig_status.pdf", bbox_inches="tight", pad_inches=0.04); plt.close(fig)
    return counts


def fes_grid(d: dict, targets: list[str], out: Path, name: str, width: float) -> dict:
    fes = d["fes"]
    n_r, n_c = len(targets), len(METHODS)
    fig, axes = plt.subplots(n_r, n_c, figsize=(width, width / n_c * n_r * 1.02 + 0.35), squeeze=False)
    meta: dict = {}
    for i, t in enumerate(targets):
        e = fes.get(t) or {}
        V = (e.get("views") or {}).get("af3", e)
        cells = (e.get("cells") or {}).get("af3", {})
        for j, m in enumerate(METHODS):
            ax = axes[i][j]
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_linewidth(0.4)
            c = cells.get(m)
            if c and c.get("f"):
                f = arr(c["f"])
                ax.imshow(rgba_surface(f, resolved(c)), origin="lower", interpolation="nearest", aspect="auto")
                n2, fmax2 = trust(c, 2)
                ax.text(0.03, 0.97, f"R {c['round']:,}\nESS/N {c['ess']:.2g}", transform=ax.transAxes, va="top", ha="left",
                        fontsize=4.6, color="black", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
                meta[f"{t}/{m}"] = {"round": c["round"], "ess": c["ess"], "n2": n2, "fmax2": fmax2}
            else:
                st = (d["cells"]["af3"].get(f"{t}/{m}") or {}).get("state", "none")
                ax.set_facecolor("#f2f2f2")
                ax.text(0.5, 0.5, {"queue": "queued", "running": "first dump\npending", "requeue": "no dump yet"}.get(st, "—"),
                        transform=ax.transAxes, ha="center", va="center", fontsize=5.2, color="0.4")
            if i == 0:
                ax.set_title(MNAME[m], fontsize=6.2, color=MCOL[m], pad=2)
            if j == 0:
                ax.set_ylabel(tname(t), fontsize=6.4)
        if V and "x" in V:
            axes[i][n_c - 1].text(1.04, 0.5, f"x: {V['cv_x']}\n{V['x'][0]:.3g} – {V['x'][1]:.3g}\n\ny: {V['cv_y']}\n{V['y'][0]:.3g} – {V['y'][1]:.3g}",
                                  transform=axes[i][n_c - 1].transAxes, fontsize=4.6, va="center", ha="left", color="0.25")
    cax = fig.add_axes([0.25, 0.035, 0.45, 0.011])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0, CAP)), cax=cax, orientation="horizontal")
    cb.set_label(r"$F/k_{\mathrm{B}}T$ (grey: estimate above the scale)", fontsize=5.4)
    cb.ax.tick_params(labelsize=5, length=1.5)
    fig.subplots_adjust(left=0.05, right=0.86, top=0.95, bottom=0.1, wspace=0.05, hspace=0.06)
    fig.savefig(out / name, dpi=300); plt.close(fig)
    return meta


def fig_composite(d: dict, comp: dict, out: Path, show: list[tuple[str, str]] | None = None,
                  targets: list[str] | None = None) -> dict:
    cc = comp.get("cells") or {}
    show = [(t, m) for t, m in (show or COMPOSITE_SHOW) if m in cc.get(t, {})]
    targets = targets or BOLTZ + OF3P
    fig = plt.figure(figsize=(6.75, 3.4))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.0, 1.05], hspace=0.62, wspace=0.42)
    for k, (t, m) in enumerate(show[:6]):
        ax = fig.add_subplot(gs[0, k])
        r = cc[t][m]
        ks = np.arange(len(r["ess_snis_rw"]))
        ax.semilogy(ks, [v if v else np.nan for v in r["ess_snis_rw"]], color="#1f5c7a", lw=1.0, label="SNIS reweight")
        ax.semilogy(ks, [v if v else np.nan for v in r["ess_snis_st"]], color="#1f5c7a", lw=1.0, ls=":", label="SNIS state")
        mk = [p["k"] for p in r["mbar"]]; me = [p["ess"] for p in r["mbar"]]
        ax.semilogy(mk, me, color="#b57a00", lw=1.0, ls="--", marker="o", ms=1.8, label="MBAR")
        ax.set_ylim(1e-6, 1.2); ax.set_xlim(0, r["n_rungs"] - 1)
        ax.set_title(f"{tname(t)}\n{MNAME[m]}", fontsize=5.6, pad=2)
        ax.tick_params(labelsize=5, length=1.5)
        ax.set_xlabel("rungs pooled, $K$", fontsize=5.4, labelpad=1)
        if k == 0:
            ax.set_ylabel("ESS/N", fontsize=5.8)
            fig.legend(*ax.get_legend_handles_labels(), fontsize=5.4, frameon=False, loc="upper center", ncol=3,
                       bbox_to_anchor=(0.45, 1.0), handlelength=2.2)
    # Five estimators on one cell, all rungs.
    t0, m0 = ("1a9u", "composite_metad") if "composite_metad" in cc.get("1a9u", {}) else show[0]
    r = cc[t0][m0]
    e = d["fes"][t0]; nb = int(e.get("nb", 88))
    base = (e.get("cells") or {}).get("af3", {}).get(m0)
    panels = [("Default\nrung 0 only", arr(base["f"]) if base else None, base["ess"] if base else None)]
    last = len(r["stops"]) - 1
    for key, lab in (("snis_rw", "SNIS reweight"), ("mbar_rw", "MBAR reweight"), ("snis_st", "SNIS state"), ("mbar_st", "MBAR state")):
        b = r["surf"][key][last]
        panels.append((f"{lab}\nall {r['n_rungs']} rungs", decode(b, nb) if b else None, r["ess_at"][key][last]))
    V = (e.get("views") or {}).get("af3", e)
    for k, (lab, f, ess) in enumerate(panels):
        ax = fig.add_subplot(gs[1, k if k < 5 else 4])
        ax.set_xticks([]); ax.set_yticks([])
        if f is not None:
            ax.imshow(rgba_surface(f, None), origin="lower", interpolation="nearest", aspect="auto")
            ax.text(0.03, 0.97, f"ESS/N {ess:.2g}", transform=ax.transAxes, va="top", fontsize=4.8,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
        ax.set_title(lab, fontsize=5.6, pad=2)
        if k == 0:
            ax.set_ylabel(f"{tname(t0)}, {MNAME[m0]}\n{V['cv_y']}", fontsize=5.2)
        ax.set_xlabel(V["cv_x"], fontsize=5.0, labelpad=1)
    cax = fig.add_axes([0.86, 0.08, 0.012, 0.33])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0, CAP)), cax=cax)
    cb.set_label(r"$F/k_{\mathrm{B}}T$", fontsize=5.4); cb.ax.tick_params(labelsize=5, length=1.5)
    fig.subplots_adjust(left=0.06, right=0.84, top=0.86, bottom=0.07)
    fig.savefig(out / "fig_composite.pdf", dpi=300); plt.close(fig)
    rows = {}
    for t in targets:
        for m in ("composite_metad", "composite_explore"):
            r = cc.get(t, {}).get(m)
            if not r:
                continue
            rows[f"{t}/{m}"] = {"round": r["round"], "n_rungs": r["n_rungs"], "snis_r0": r["ess_snis_rw"][0],
                                "snis_all": r["ess_snis_rw"][-1], "snis_st_all": r["ess_snis_st"][-1],
                                "mbar_all": r["mbar"][-1]["ess"], "mbar_converged": r["mbar"][-1]["converged"],
                                "snis_k3": r["ess_snis_rw"][min(3, len(r["ess_snis_rw"]) - 1)]}
    return {"shown": f"{t0}/{m0}", "rows": rows}


#: Rows of the basin figure: targets whose extended map resolves more than one basin, one per kind of motion.
BASIN_ROWS = ("mek1", "cryptic", "PF0708", "mdfA")
#: What each basin is, from the structures (outputs/analysis/basin_structures, compare_eftu_states.py).
BASIN_NAMES = {
    ("mek1", 1): "crystal pose", ("mek1", 2): "ring flipped", ("mek1", 3): "second pose (1.9 Å)",
    ("cryptic", 1): "GTP-like form", ("cryptic", 2): "open GDP form (1TUI, 1.6 Å)",
    ("PF0708", 1): "main state", ("PF0708", 2): "one bundle end opened",
    ("mdfA", 1): "reference state 1 (1.1 Å)", ("mdfA", 2): "reference state 2 (1.1 Å)",
}


def fig_basins(d: dict, img_dir: Path, out: Path) -> dict:
    B = d["basins"]["targets"]
    pick = [t for t in BASIN_ROWS if t in B]
    ncol = 1 + max(len(B[t]["basins"]) for t in pick)
    fig, axes = plt.subplots(len(pick), ncol, figsize=(6.75, 1.62 * len(pick)), squeeze=False)
    bcol = ["#1f5c7a", "#b57a00", "#c0392b", "#5b2a86"]
    info = {}
    for i, t in enumerate(pick):
        T = B[t]
        f = arr(T["f"]).T  # stored x-major
        lab = np.array(T["labels"]).T
        ax = axes[i][0]
        img = rgba_surface(f, None)
        img[..., 3] = np.where(np.isfinite(f), np.where(lab > 0, 1.0, 0.35), 0)
        ax.imshow(img, origin="lower", interpolation="nearest", aspect="auto",
                  extent=[T["x"][0], T["x"][1], T["y"][0], T["y"][1]])
        for bi, b in enumerate(T["basins"]):
            ax.text(b["centre"][0], b["centre"][1], str(bi + 1), color="white", fontsize=6, ha="center", va="center",
                    bbox=dict(boxstyle="circle,pad=0.15", fc=bcol[bi % 4], ec="white", lw=0.6))
        ax.set_xlabel(T["cv_x"], fontsize=5.2, labelpad=1); ax.set_ylabel(f"{tname(t)}\n{T['cv_y']}", fontsize=5.4)
        ax.tick_params(labelsize=4.8, length=1.5)
        info[t] = []
        for bi in range(ncol - 1):
            ax = axes[i][bi + 1]
            ax.axis("off")
            if bi >= len(T["basins"]):
                continue
            b = T["basins"][bi]
            p = img_dir / f"{t}_b{bi + 1}_pocket.png"
            if not p.is_file():
                p = img_dir / f"{t}_b{bi + 1}.png"
            if p.is_file():
                ax.imshow(plt.imread(p))
            g = b.get("geo") or {}
            pop = b["pop"]
            ptxt = "<0.01" if pop < 1e-4 else f"{100 * pop:.{2 if pop < 0.01 else 1}f}"
            what = BASIN_NAMES.get((t, bi + 1))
            ax.set_title(f"basin {bi + 1}{': ' + what if what else ''}\n{ptxt}% · {b['n_structures']} structures",
                         fontsize=5.4, color=bcol[bi % 4], pad=2)
            info[t].append({"pop": pop, "n": b["n_structures"], "n_moved": g.get("n_moved"), "max_disp": g.get("max_disp"),
                            "by_method": b.get("by_method")})
    fig.subplots_adjust(left=0.07, right=0.99, top=0.95, bottom=0.05, wspace=0.08, hspace=0.35)
    fig.savefig(out / "fig_basins.pdf", dpi=300); plt.close(fig)
    return info


def decode16(b64: str, nb: int, scale: float) -> np.ndarray:
    q = np.frombuffer(zlib.decompress(base64.b64decode(b64)), dtype="<u2").reshape(nb, nb).astype(float)
    return np.where(q == 65535, np.nan, q * scale)


def fig_full(d: dict, full: dict, out: Path, cap: float = 40.0) -> dict:
    """Boltz-2 targets x methods on the full-extent axes (where the samplers went), colour scale 0-cap."""
    n_c = len(METHODS)
    fig, axes = plt.subplots(len(BOLTZ), n_c, figsize=(6.75, 6.75 / n_c * len(BOLTZ) * 1.02 + 0.35), squeeze=False)
    meta: dict = {}
    for i, t in enumerate(BOLTZ):
        F = (full.get("fes") or {}).get(t) or {}
        V = (F.get("views") or {}).get("af3")
        cells = (F.get("cells") or {}).get("af3", {})
        tight = ((d["fes"].get(t) or {}).get("cells") or {}).get("af3", {})
        nb = int((d["fes"].get(t) or {}).get("nb", 88))
        for j, m in enumerate(METHODS):
            ax = axes[i][j]
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.4)
            r = cells.get(m)
            if r:
                f = decode16(r["f"], nb, 0.05)
                ax.imshow(rgba_surface(f, None, cap), origin="lower", interpolation="nearest", aspect="auto")
                n2 = fmax = None
                if r.get("s"):
                    sg, ne = decode16(r["s"], nb, 0.001), decode16(r["ne"], nb, 1.0)
                    ok = np.isfinite(sg) & np.isfinite(f) & (2 * sg <= 1.0) & (ne >= 4)
                    n2 = int(ok.sum()); fmax = float(np.nanmax(np.where(ok, f, np.nan))) if ok.any() else None
                c = tight.get(m, {})
                meta[f"{t}/{m}"] = {"round": c.get("round"), "ess": c.get("ess"), "n2": n2, "fmax2": fmax}
                ax.text(0.03, 0.97, f"R {c.get('round', 0):,}" + (f"\nto {fmax:.0f} kBT" if fmax is not None else ""), transform=ax.transAxes,
                        va="top", ha="left", fontsize=4.6, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
            else:
                ax.set_facecolor("#f2f2f2")
                ax.text(0.5, 0.5, "no surface", transform=ax.transAxes, ha="center", va="center", fontsize=5.2, color="0.4")
            if i == 0:
                ax.set_title(MNAME[m], fontsize=6.2, color=MCOL[m], pad=2)
            if j == 0:
                ax.set_ylabel(tname(t), fontsize=6.4)
        if V:
            axes[i][n_c - 1].text(1.04, 0.5, f"x: {V['cv_x']}\n{V['x'][0]:.3g} – {V['x'][1]:.3g}\n\ny: {V['cv_y']}\n{V['y'][0]:.3g} – {V['y'][1]:.3g}",
                                  transform=axes[i][n_c - 1].transAxes, fontsize=4.6, va="center", ha="left", color="0.25")
    cax = fig.add_axes([0.25, 0.035, 0.45, 0.011])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0, cap)), cax=cax, orientation="horizontal")
    cb.set_label(r"$F/k_{\mathrm{B}}T$ (grey: estimate above %d)" % cap, fontsize=5.4)
    cb.ax.tick_params(labelsize=5, length=1.5)
    fig.subplots_adjust(left=0.05, right=0.86, top=0.95, bottom=0.1, wspace=0.05, hspace=0.06)
    fig.savefig(out / "fig_full_fes.pdf", dpi=300); plt.close(fig)
    return meta


def tab_full(meta: dict, out: Path) -> None:
    lines = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
             r"Target & i.i.d. & OPES MetaD & OPES Explore & Comp.\ MetaD & Comp.\ Explore \\", r"\midrule"]
    for t in BOLTZ:
        row = [TNAME[t]]
        for m in METHODS:
            c = meta.get(f"{t}/{m}")
            row.append("--" if not c or c["fmax2"] is None else f"{c['fmax2']:.0f}")
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "tab_full.tex").write_text("\n".join(lines) + "\n")


#: Text sizes (pt on the canvas) of the two layouts of fig_temperature. The wide canvas of 6.75 in is included at
#: 0.98 text widths, so its text prints 0.98 times smaller; the column canvas is included at \\columnwidth and prints
#: as drawn.
TEMPERATURE_FS = {"wide": {"label": 6.0, "title": 6.2, "tick": 5.5, "legend1": 5.0, "legend2": 4.8},
                  "column": {"label": 7.5, "title": 7.5, "tick": 7.0, "legend1": 7.0, "legend2": 7.0}}
#: Inches of the column layout (22 Nov 2026), top to bottom: title of the first panel, the panel, the gap (its ticks
#: and label, the title of the second panel), the second panel, then its ticks, label and the legend of the cells.
TEMPERATURE_COL = {"width": 3.25, "left": 0.60, "right": 0.06, "top": 0.22, "panel1": 1.85, "gap": 0.60, "panel2": 1.90,
                   "bottom": 1.00, "legend_drop": 0.37, "ylabel": 0.40}


def fig_temperature(rungs: dict, out: Path, exclude: tuple[str, ...] = (), layout: str = "column") -> dict:
    """Thermometer temperature of each rung, and the AMARO configurational temperature by band of rungs.

    ``layout="column"`` (the default since 22 Nov 2026; the user: "if you can fit things as single-column stacked
    figures then you do so") stacks the two panels on a canvas of one column, 3.25 in; ``layout="wide"`` draws the
    former figure, the panels side by side on 6.75 in.
    """
    cells = {t: ms for t, ms in (rungs.get("cells") or {}).items() if t not in exclude}
    wide = layout == "wide"; fs = TEMPERATURE_FS[layout]
    if wide:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.75, 3.3), gridspec_kw={"wspace": 0.32})
    else:
        g = TEMPERATURE_COL
        W_, H_ = g["width"], g["top"] + g["panel1"] + g["gap"] + g["panel2"] + g["bottom"]
        fig = plt.figure(figsize=(W_, H_))
        w_ax = (W_ - g["left"] - g["right"]) / W_
        ax1 = fig.add_axes([g["left"] / W_, (g["bottom"] + g["panel2"] + g["gap"]) / H_, w_ax, g["panel1"] / H_])
        ax2 = fig.add_axes([g["left"] / W_, g["bottom"] / H_, w_ax, g["panel2"] / H_])

    def title(ax, text: str) -> None:
        if wide:
            ax.set_title(text, fontsize=fs["title"])
        else:  # centred on the column: the first title is wider than the axes
            fig.text(0.5, ax.get_position().y1 + 0.05 / H_, text, fontsize=fs["title"], ha="center", va="bottom")

    rep = (cells.get("mek1") or {}).get("composite_explore") or next(iter(next(iter(cells.values())).values()))
    th = rep["therm"]
    x = np.arange(len(th))
    for key, col, lab, ls in (("target_temperature", "#1f5c7a", "target $1/\\beta$", "-"), ("shell_temperature", "#c0392b", "measured (noise shell)", "-"),
                              ("theory_soft_mode_temperature", "#1c7a4b", "theory, soft mode (10 Å$^2$)", "--"),
                              ("theory_stiff_mode_temperature", "#b57a00", "theory, stiff mode (0.01 Å$^2$)", "--")):
        ax1.plot(x, [r.get(key) for r in th], color=col, lw=1.1, ls=ls, label=lab)
    hot = []
    for t, ms in cells.items():
        for m, r in ms.items():
            if r.get("therm"):
                hot.append(r["therm"][-1]["shell_temperature"])
    ax1.set_xlabel("replica", fontsize=fs["label"]); ax1.set_ylabel("$T/T_0$", fontsize=fs["label"])
    title(ax1, "MAP2K1 Composite Explore: temperature of each replica")
    ax1.tick_params(labelsize=fs["tick"]); ax1.legend(fontsize=fs["legend1"], frameon=False, loc="upper left")
    names = {"chignolin": "chignolin", "mek1": "MAP2K1", "1a9u": "1a9u", "kinase": "Src", "cryptic": "EF-Tu", "PF0708": "PF0708",
             "rnp_8a3a_kyr": "8a3a/KYR", "rnp_8c3u_t9c": "8c3u/T9C", "rnp_8cjg_uv3": "8cjg/UV3",
             "p38_gg5": "p38+4-FPP", "p38_sb2_gg5": "p38+SB2+4-FPP", "p38_apo": "p38 apo"}
    tcols = plt.get_cmap("tab20").colors
    tcol = {t: matplotlib.colors.to_hex(tcols[(2 * i) % 20 + (i // 10)]) for i, t in enumerate(cells)}
    rows, k = [], 0
    for t, ms in cells.items():
        for m, r in ms.items():
            am = r.get("amaro")
            if not am:
                continue
            n_r = r["n_rungs"]
            xs = [0.5 * (b["rungs"][0] + b["rungs"][1]) / max(1, n_r - 1) for b in am]
            ys = [b["t"] for b in am]
            err = [[b["t"] - b["lo"] for b in am], [b["hi"] - b["t"] for b in am]]
            lab = f"{names.get(t, t)} {m.replace('composite_', 'C-')}"
            eb = ax2.errorbar(xs, ys, yerr=err, color=tcol[t], lw=0.9, marker="o", ms=2, capsize=1.2,
                              ls="-" if m.endswith("metad") else "--")
            if not any(r_["cell"].startswith(t + "/") for r_ in rows):
                eb.set_label(names.get(t, t))
            rows.append({"cell": f"{t}/{m}", "label": lab, "n_rungs": n_r, "base": am[0]["t"], "base_lo": am[0]["lo"], "base_hi": am[0]["hi"],
                         "hot": am[-1]["t"] if len(am) > 1 else None, "hot_rungs": am[-1]["rungs"],
                         "hot_lo": am[-1]["lo"] if len(am) > 1 else None, "hot_hi": am[-1]["hi"] if len(am) > 1 else None,
                         "T_hot_target": (r.get("therm") or [{}])[-1].get("target_temperature"),
                         "T_hot_shell": (r.get("therm") or [{}])[-1].get("shell_temperature"), "source": r.get("amaro_source")})
            k += 1
    ax2.set_xlabel("position on the ladder (replica / hottest replica)", fontsize=fs["label"])
    ax2.set_ylabel("AMARO configurational $T$ (K)", fontsize=fs["label"])
    title(ax2, "Configurational temperature by band of replicas")
    ax2.tick_params(labelsize=fs["tick"])
    from matplotlib.lines import Line2D
    h, l = ax2.get_legend_handles_labels()
    h += [Line2D([], [], color="0.3", lw=0.9, ls="-"), Line2D([], [], color="0.3", lw=0.9, ls="--")]
    l += ["Composite MetaD", "Composite Explore"]
    if wide:
        ax2.legend(h, l, fontsize=fs["legend2"], frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2), handlelength=2.2)
    else:  # under the axis label, two columns (cells down the first, then the two line styles), centred on the column
        ax2.legend(h, l, fontsize=fs["legend2"], frameon=False, ncol=2, loc="upper center", handlelength=2.2, borderaxespad=0,
                   bbox_to_anchor=(0.5, (g["bottom"] - g["legend_drop"]) / H_), bbox_transform=fig.transFigure)
    ax2.set_ylim(90, 215)
    ax1.legend(fontsize=fs["legend1"], frameon=False, loc="upper left")
    if wide:
        fig.subplots_adjust(left=0.07, right=0.99, top=0.92, bottom=0.36)
    else:  # the two axis labels on one vertical (their edge towards the axes), clear of the widest tick labels (1.175)
        for ax in (ax1, ax2):
            ax.yaxis.set_label_coords(-g["ylabel"] / (W_ - g["left"] - g["right"]), 0.5)
    fig.savefig(out / "fig_temperature.pdf"); plt.close(fig)
    return {"rows": rows, "hot_shell_range": [min(hot), max(hot)] if hot else None, "n_cells_therm": len(hot)}


def tab_temperature(meta: dict, out: Path) -> None:
    lines = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
             r"Cell & $T/T_0$ hottest (target / meas.) & AMARO, replica 0 (K) & AMARO, hottest band (K) \\", r"\midrule"]
    lines[0] = r"\begin{tabular}{@{}lccc@{}}"
    for r in meta["rows"]:
        tt = "--" if r["T_hot_target"] is None else f"{r['T_hot_target']:.2f} / {r['T_hot_shell']:.2f}"
        b = f"{r['base']:.0f} [{r['base_lo']:.0f}, {r['base_hi']:.0f}]"
        h = "--" if r["hot"] is None else f"{r['hot']:.0f} [{r['hot_lo']:.0f}, {r['hot_hi']:.0f}]"
        lines.append(f"{r['label'].replace('_', chr(92) + '_')} & {tt} & {b} & {h} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "tab_temperature.tex").write_text("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------- tables
def tab_trust(meta: dict, out: Path) -> None:
    def fmt(v, d=0):
        return "--" if v is None else f"{v:,.{d}f}"
    lines = [r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
             r"Target & Method & Rounds & ESS/$N$ & Bins at $2\sigma$ & Ceiling ($k_{\mathrm B}T$) \\", r"\midrule"]
    for t in BOLTZ:
        first = True
        for m in METHODS:
            c = meta.get(f"{t}/{m}")
            if not c:
                continue
            lines.append(f"{TNAME[t] if first else ''} & {MNAME[m]} & {c['round']:,} & {c['ess']:.3g} & {c['n2']:,} & {fmt(c['fmax2'], 1)} \\\\")
            first = False
        lines.append(r"\addlinespace[2pt]")
    lines[-1:] = [r"\bottomrule", r"\end{tabular}"]
    (out / "tab_trust.tex").write_text("\n".join(lines) + "\n")


def tab_composite(rows: dict, out: Path) -> None:
    def e(v):
        if v is None:
            return "--"
        if v >= 1e-2:
            return f"{v:.2g}"
        m, x = f"{v:.1e}".split("e")
        return f"${m}\\times10^{{{int(x)}}}$"
    lines = [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
             r"Target & Cell & Replicas & Round & r0 & SNIS, all & MBAR, all \\", r"\midrule"]
    for key, r in rows.items():
        t, m = key.split("/")
        lines.append(f"{TNAME[t]} & {MNAME[m].replace('Composite ', '')} & {r['n_rungs']} & {r['round']:,} & "
                     f"{e(r['snis_r0'])} & {e(r['snis_all'])} & {e(r['mbar_all'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "tab_composite.tex").write_text("\n".join(lines) + "\n")


# ------------------------------------------------------------------------------- convergence vs compute
#: Two-basin targets drawn in full; every multi-basin target with an i.i.d. reference enters the summaries.
CONV_ROWS = ("mek1", "TSIB_1728", "mdfA", "cryptic")


def _interp(x: list, y: list, at: float) -> float | None:
    pts = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    if not pts or at < pts[0][0]:
        return None
    xs, ys = zip(*pts)
    return float(np.interp(at, xs, ys))


def fig_convergence(conv_dir: Path, out: Path) -> dict:
    """Exploration (basin-map coverage) and convergence (dF to basin 2) against A100-equivalent GPU-hours."""
    docs = {f.stem: json.loads(f.read_text()) for f in sorted(conv_dir.glob("*.json")) if f.stem != "summary"}
    docs = {t: D for t, D in docs.items() if D["cells"]}
    rows = [t for t in CONV_ROWS if t in docs]
    fig = plt.figure(figsize=(6.75, 1.55 * len(rows) + 1.75))
    gs = fig.add_gridspec(len(rows) + 1, 6, height_ratios=[1] * len(rows) + [1.15], hspace=0.62, wspace=1.1)
    info: dict = {"targets": {}}
    for i, t in enumerate(rows):
        D = docs[t]
        axc, axd = fig.add_subplot(gs[i, 0:3]), fig.add_subplot(gs[i, 3:6])
        ref = D["ref"].get("2")
        for m in METHODS:
            c = D["cells"].get(m)
            if c is None:
                continue
            x = c["gpu_hours"]
            axc.plot(x, c["coverage"], color=MCOL[m], lw=0.9, label=MNAME[m])
            y, lo, hi = c["dF"]["2"], c["dF_lo"]["2"], c["dF_hi"]["2"]
            ok = [k for k in range(len(x)) if y[k] is not None]
            if ok:
                axd.plot([x[k] for k in ok], [y[k] for k in ok], color=MCOL[m], lw=0.9)
                band = [k for k in ok if lo[k] is not None and hi[k] is not None]
                if band:
                    axd.fill_between([x[k] for k in band], [lo[k] for k in band], [hi[k] for k in band], color=MCOL[m], alpha=0.15, lw=0)
            fb = c["first_basin_gpu_h"][1] if len(c["first_basin_gpu_h"]) > 1 else None
            if fb is not None:
                axc.plot([fb], [0.02], marker="v", color=MCOL[m], ms=3, clip_on=False)
        if ref:
            axd.axhspan(ref["dF"] - 0.5, ref["dF"] + 0.5, color="0.85", lw=0, zorder=0)
            axd.axhline(ref["dF"], color="0.35", lw=0.6, ls="--", zorder=0.5)
            axd.set_ylim(max(-1.0, ref["dF"] - 4.0), ref["dF"] + 8.0)  # transients above are clipped, not dropped
        else:
            axd.text(0.02, 0.92, "no i.i.d. reference: the unbiased cell never reaches basin 2", transform=axd.transAxes,
                     fontsize=4.8, va="top")
        axc.set_ylim(0, 1)
        axc.set_ylabel(f"{tname(t)}\ncoverage", fontsize=6)
        axd.set_ylabel(r"$\Delta F_{2}$ ($k_BT$)", fontsize=6)
        for a in (axc, axd):
            a.tick_params(labelsize=5.2, length=1.5)
            a.set_xscale("log")
            if i == len(rows) - 1:
                a.set_xlabel("A100-equivalent GPU-hours", fontsize=6)
        if i == 0:
            axc.set_title("exploration: share of the basin map visited", fontsize=6.4)
            axd.set_title(r"convergence: $\Delta F$ to basin 2 (band: i.i.d. reference $\pm$0.5 $k_BT$)", fontsize=6.4)
        info["targets"][t] = {"ref": ref, "pop": D["pop"]}
    # summaries over every multi-basin target with a reference
    summ = [t for t, D in docs.items() if D["ref"].get("2")]
    allt = list(docs)
    ax1, ax2, ax3 = (fig.add_subplot(gs[len(rows), 2 * k:2 * k + 2]) for k in range(3))
    xs = {m: j for j, m in enumerate(METHODS)}
    cov_at, neff, tconv = {m: [] for m in METHODS}, {m: [] for m in METHODS}, {m: [] for m in METHODS}
    for t in allt:
        D = docs[t]
        budget = min(c["gpu_hours"][-1] for c in D["cells"].values() if c["gpu_hours"])
        for m, c in D["cells"].items():
            v = _interp(c["gpu_hours"], c["coverage"], budget)
            if v is not None:
                cov_at[m].append((t, v))
            if t not in summ:
                continue
            if len(c["n_eff_per_gpu_h"]) > 1 and c["n_eff_per_gpu_h"][1]:
                neff[m].append((t, c["n_eff_per_gpu_h"][1]))
            tconv[m].append((t, c["t_conv"].get("2"), c["gpu_hours"][-1]))
    rng = np.random.default_rng(0)
    for m in METHODS:
        jit = lambda n: xs[m] + rng.uniform(-0.18, 0.18, n)  # noqa: E731
        if cov_at[m]:
            v = [b for _, b in cov_at[m]]
            ax1.scatter(jit(len(v)), v, s=6, color=MCOL[m], lw=0)
            ax1.plot([xs[m] - 0.3, xs[m] + 0.3], [np.median(v)] * 2, color=MCOL[m], lw=1.2)
        if neff[m]:
            v = [b for _, b in neff[m]]
            ax2.scatter(jit(len(v)), v, s=6, color=MCOL[m], lw=0)
            ax2.plot([xs[m] - 0.3, xs[m] + 0.3], [np.median(v)] * 2, color=MCOL[m], lw=1.2)
        done = [a for _, a, _ in tconv[m] if a is not None]
        never = [b for _, a, b in tconv[m] if a is None]
        if done:
            ax3.scatter(jit(len(done)), done, s=6, color=MCOL[m], lw=0)
        if never:
            ax3.scatter(jit(len(never)), never, s=9, marker="^", facecolors="none", edgecolors=MCOL[m], lw=0.6)
    ax1.set_ylabel("coverage at equal budget", fontsize=6)
    ax2.set_ylabel("effective samples of $p_2$\nper GPU-hour", fontsize=6)
    ax2.set_yscale("log")
    ax3.set_ylabel(r"GPU-hours to $|\Delta F_2-\mathrm{ref}|\leq0.5$", fontsize=6)
    ax3.set_yscale("log")
    for a in (ax1, ax2, ax3):
        a.set_xticks(range(len(METHODS)))
        a.set_xticklabels([MNAME[m].replace("Composite ", "Comp. ").replace("OPES ", "") for m in METHODS], rotation=40, ha="right", fontsize=5)
        a.tick_params(labelsize=5.2, length=1.5)
    ax3.text(0.98, 0.02, "△ not converged (at run length)", transform=ax3.transAxes, fontsize=4.6, ha="right", va="bottom")
    handles = [plt.Line2D([], [], color=MCOL[m], lw=1.2, label=MNAME[m]) for m in METHODS]
    fig.legend(handles=handles, loc="upper center", ncol=5, fontsize=5.6, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(left=0.08, right=0.99, top=0.925, bottom=0.09)
    fig.savefig(out / "fig_convergence.pdf"); plt.close(fig)
    info["summary"] = {"targets": summ, "coverage_targets": allt,
                       "coverage_at_budget": {m: v for m, v in cov_at.items()},
                       "n_eff_per_gpu_h": {m: v for m, v in neff.items()},
                       "t_conv": {m: v for m, v in tconv.items()}}
    return info


def _pareto(points: list[tuple[float, float, str]]) -> list[tuple[float, float, str]]:
    """Non-dominated points when both coordinates are to be maximised, ordered by the first."""
    front = [a for a in points if not any(b[0] >= a[0] and b[1] >= a[1] and (b[0] > a[0] or b[1] > a[1]) for b in points)]
    return sorted(front, key=lambda a: a[0])


def fig_pareto(conv_dir: Path, out: Path) -> dict:
    """Exploration against precision: one point per method and target, the non-dominated ones joined.

    x: share of the basin map visited at the target's equal budget (the shortest cell's GPU-hours).
    y: effective independent samples of the basin-2 population per A100-equivalent GPU-hour.
    Last panel: every method against i.i.d. on the same target (coverage gain, precision ratio), with medians.
    """
    docs = {f.stem: json.loads(f.read_text()) for f in sorted(conv_dir.glob("*.json")) if f.stem != "summary"}
    targets = [t for t, D in docs.items() if D["ref"].get("2") and "iid" in D["cells"]]
    n = len(targets) + 1
    ncol = 4
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(6.75, 1.6 * nrow + 0.35), squeeze=False)
    info: dict = {}
    rel: dict[str, list[tuple[float, float]]] = {m: [] for m in METHODS if m != "iid"}
    for i, t in enumerate(targets):
        ax = axes[i // ncol][i % ncol]
        D = docs[t]
        budget = min(c["gpu_hours"][-1] for c in D["cells"].values() if c["gpu_hours"])
        pts = []
        for m, c in D["cells"].items():
            cov = _interp(c["gpu_hours"], c["coverage"], budget)
            ne = c["n_eff_per_gpu_h"][1] if len(c["n_eff_per_gpu_h"]) > 1 else None
            if cov is None or not ne:
                continue
            pts.append((cov, ne, m))
            ax.scatter([cov], [ne], s=14, color=MCOL[m], zorder=3, lw=0)
        front = _pareto(pts)
        if len(front) > 1:
            ax.plot([a[0] for a in front], [a[1] for a in front], color="0.4", lw=0.7, ls="-", zorder=2)
        for a in front:
            ax.scatter([a[0]], [a[1]], s=26, facecolors="none", edgecolors="0.2", lw=0.6, zorder=4)
        ax.set_yscale("log")
        ax.set_title(f"{tname(t)} · {budget:.0f} GPU-h", fontsize=5.8)
        ax.tick_params(labelsize=5, length=1.5)
        base = next((a for a in pts if a[2] == "iid"), None)
        if base:
            for cov, ne, m in pts:
                if m != "iid":
                    rel[m].append((cov - base[0], ne / base[1]))
        info[t] = {"budget": budget, "points": pts, "front": [a[2] for a in front]}
        if i % ncol == 0:
            ax.set_ylabel("eff. samples of $p_2$ / GPU-h", fontsize=5.6)
        ax.set_xlabel("coverage at budget", fontsize=5.6)
    ax = axes[(n - 1) // ncol][(n - 1) % ncol]
    for m, v in rel.items():
        if not v:
            continue
        x, y = zip(*v)
        ax.scatter(x, y, s=9, color=MCOL[m], lw=0, alpha=0.75)
        ax.scatter([np.median(x)], [np.median(y)], s=40, color=MCOL[m], marker="D", edgecolors="k", lw=0.5, zorder=4)
    ax.scatter([0], [1], s=40, color=MCOL["iid"], marker="D", edgecolors="k", lw=0.5, zorder=5)
    ax.axhline(1, color="0.6", lw=0.5, ls=":")
    ax.axvline(0, color="0.6", lw=0.5, ls=":")
    ax.set_yscale("log")
    ax.set_title("all targets vs i.i.d. (◆ median)", fontsize=5.8)
    ax.set_xlabel("coverage gain over i.i.d.", fontsize=5.6)
    ax.set_ylabel("precision rate / i.i.d.", fontsize=5.6)
    ax.tick_params(labelsize=5, length=1.5)
    for k in range(n, nrow * ncol):
        axes[k // ncol][k % ncol].axis("off")
    handles = [plt.Line2D([], [], marker="o", ls="", color=MCOL[m], label=MNAME[m], ms=4) for m in METHODS]
    handles.append(plt.Line2D([], [], marker="o", ls="-", color="0.4", mfc="none", mec="0.2", label="Pareto front", ms=5, lw=0.7))
    fig.legend(handles=handles, loc="upper center", ncol=6, fontsize=5.4, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(left=0.08, right=0.99, top=1 - 0.42 / (1.6 * nrow + 0.35), bottom=0.09, wspace=0.42, hspace=0.62)
    fig.savefig(out / "fig_pareto.pdf"); plt.close(fig)
    info["relative_to_iid"] = {m: {"n": len(v), "median_coverage_gain": float(np.median([a for a, _ in v])) if v else None,
                                   "median_precision_ratio": float(np.median([b for _, b in v])) if v else None}
                               for m, v in rel.items()}
    return info


def tab_convergence(conv_dir: Path, out: Path) -> None:
    """Per target and method: coverage, basins found, first visit of basin 2, time to converge, n_eff/GPU-h."""
    docs = {f.stem: json.loads(f.read_text()) for f in sorted(conv_dir.glob("*.json")) if f.stem != "summary"}
    fmt = lambda v, d=1: "--" if v is None else f"{v:.{d}f}"  # noqa: E731
    lines = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r"Target & Method & GPU-h & Coverage & Basins & First $B_2$ (GPU-h) & Conv. (GPU-h) & $n_\mathrm{eff}(p_2)$/GPU-h \\",
             r"\midrule"]
    for t, D in docs.items():
        ref = D["ref"].get("2")
        first = True
        for m in METHODS:
            c = D["cells"].get(m)
            if c is None:
                continue
            tc = c["t_conv"].get("2") if ref else None
            fb = c["first_basin_gpu_h"][1] if len(c["first_basin_gpu_h"]) > 1 else None
            ne = c["n_eff_per_gpu_h"][1] if len(c["n_eff_per_gpu_h"]) > 1 else None
            name = TNAME.get(t, t.replace("_", "\\_")) if first else ""
            lines.append(f"{name} & {MNAME[m]} & {fmt(c['gpu_hours'][-1])} & {fmt(c['coverage'][-1], 2)} & "
                         f"{c['basins_found'][-1]}/{D['n_basins']} & {fmt(fb)} & "
                         f"{'--' if not ref else ('n.c.' if tc is None else fmt(tc))} & {fmt(ne, 0)} \\\\")
            first = False
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    (out / "tab_convergence.tex").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--build", type=Path, required=True, help="progress page out-dir (data.json, composite_fes.json)")
    ap.add_argument("--images", type=Path, default=Path("outputs/analysis/basin_structures/images"))
    ap.add_argument("--basins", type=Path, default=None,
                    help="basins.json from basin_structures.py assemble; overrides the build's copy")
    ap.add_argument("--convergence", type=Path, default=Path("outputs/analysis/convergence_basins"),
                    help="convergence_basins.py output (fig_convergence.pdf, tab_convergence.tex)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--preview", action="store_true", help="also write a PNG next to every PDF")
    ap.add_argument("--boltz-only", action="store_true",
                    help="leave out the OpenFold3p/ConforNet targets (a separate study): status rows are the Boltz-2 "
                         "matrix and added targets, composite panels and rows Boltz-2 cells only")
    ap.add_argument("--appendix-only", action="store_true",
                    help="write only fig_status, fig_composite, fig_temperature, tab_composite, tab_temperature "
                         "and numbers.json")
    ap.add_argument("--temperature-only", action="store_true",
                    help="write only fig_temperature.pdf, from the build's fes_rungs.json (--boltz-only leaves out the "
                         "OpenFold3p cells)")
    ap.add_argument("--temperature-layout", choices=("column", "wide"), default="column",
                    help="fig_temperature: column = 3.25 in, panels stacked (default); wide = the former 6.75 in canvas")
    a = ap.parse_args()
    if a.preview:
        from matplotlib.figure import Figure

        _save = Figure.savefig

        def _with_png(self, fname, *args, **kw):
            _save(self, fname, *args, **kw)
            if str(fname).endswith(".pdf"):
                _save(self, str(fname)[:-4] + ".png", dpi=110)

        Figure.savefig = _with_png
    if a.temperature_only:
        a.out.mkdir(parents=True, exist_ok=True)
        fig_temperature(json.loads((a.build / "fes_rungs.json").read_text()), a.out,
                        exclude=tuple(OF3P) if a.boltz_only else (), layout=a.temperature_layout)
        print("wrote", a.out / "fig_temperature.pdf", f"({a.temperature_layout})")
        return
    d = json.loads((a.build / "data.json").read_text())
    if a.basins is not None:
        d["basins"] = json.loads(a.basins.read_text())
    comp = d.get("fes_comp") or json.loads((a.build / "composite_fes.json").read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    if a.boltz_only:
        targets = BOLTZ + ADDED
        nums = {"snapshot": d["snapshot"], "status": fig_status(d, a.out, rows=targets)}
        nums["composite"] = fig_composite(d, comp, a.out, show=COMPOSITE_SHOW_BOLTZ, targets=targets)
    else:
        nums = {"snapshot": d["snapshot"], "status": fig_status(d, a.out)}
        nums["composite"] = fig_composite(d, comp, a.out)
    if a.appendix_only:
        rungs_path = a.build / "fes_rungs.json"
        if rungs_path.is_file():
            exclude = tuple(OF3P) if a.boltz_only else ()
            nums["temperature"] = fig_temperature(json.loads(rungs_path.read_text()), a.out, exclude=exclude,
                                                  layout=a.temperature_layout)
            tab_temperature(nums["temperature"], a.out)
        tab_composite(nums["composite"]["rows"], a.out)
        (a.out / "numbers.json").write_text(json.dumps(nums, indent=1, default=str))
        print("wrote", sorted(p.name for p in a.out.glob("fig_*.pdf")), "tab_composite.tex tab_temperature.tex numbers.json")
        return
    nums["boltz"] = fes_grid(d, BOLTZ, a.out, "fig_boltz_fes.pdf", 6.75)
    if not a.boltz_only:
        nums["confornet"] = fes_grid(d, OF3P, a.out, "fig_confornet_fes.pdf", 6.75)
    nums["basins"] = fig_basins(d, a.images, a.out)
    if a.convergence.is_dir() and any(a.convergence.glob("*.json")):
        nums["convergence"] = fig_convergence(a.convergence, a.out)
        nums["pareto"] = fig_pareto(a.convergence, a.out)
        tab_convergence(a.convergence, a.out)
    rungs_path = a.build / "fes_rungs.json"
    if rungs_path.is_file():
        nums["temperature"] = fig_temperature(json.loads(rungs_path.read_text()), a.out, layout=a.temperature_layout)
        tab_temperature(nums["temperature"], a.out)
    full_path = a.build / "fes_full.json"
    if full_path.is_file():
        nums["full"] = fig_full(d, json.loads(full_path.read_text()), a.out)
        tab_full(nums["full"], a.out)
    nums["findings"] = d.get("findings")
    nums["s2text"] = d.get("s2text")
    nums["s3text"] = d.get("s3text")
    nums["summary"] = [r for r in d["summary"]["af3"] if r["target"] in BOLTZ]
    tab_trust(nums["boltz"], a.out)
    tab_composite(nums["composite"]["rows"], a.out)
    (a.out / "numbers.json").write_text(json.dumps(nums, indent=1, default=str))
    print("wrote", sorted(p.name for p in a.out.glob("fig_*.pdf")), "tab_trust.tex tab_composite.tex numbers.json")


if __name__ == "__main__":
    main()
