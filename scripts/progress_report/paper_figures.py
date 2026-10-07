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
OF3P = ["PF0708", "OCC_13226", "TSIB_1728", "TM_1701", "mdfA", "ptsG"]
METHODS = ["iid", "opes_metad", "opes_explore", "composite_metad", "composite_explore"]
MNAME = {"iid": "i.i.d.", "opes_metad": "OPES MetaD", "opes_explore": "OPES Explore",
         "composite_metad": "Composite MetaD", "composite_explore": "Composite Explore"}
TNAME = {"chignolin": "Chignolin", "mek1": "MAP2K1–FZC", "1a9u": "MDD 1a9u", "kinase": "Src DFG",
         "cryptic": "EF-Tu", "PF0708": "PF0708", "OCC_13226": "OCC\\_13226", "TSIB_1728": "TSIB\\_1728",
         "TM_1701": "TM\\_1701", "mdfA": "mdfA", "ptsG": "ptsG"}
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
def fig_status(d: dict, out: Path) -> dict:
    cells = d["cells"]["af3"]
    rows = BOLTZ + OF3P
    colours = {"running": "#1f5c7a", "requeue": "#c9a227", "queue": "#d9d9d9", "done": "#1c7a4b", "none": "#ffffff"}
    fig, ax = plt.subplots(figsize=(3.3, 3.1))
    counts: dict[str, int] = {}
    for i, t in enumerate(rows):
        for j, m in enumerate(METHODS):
            c = cells.get(f"{t}/{m}", {})
            st = c.get("state", "none")
            st = st if st in colours else ("requeue" if st in ("stop", "early") else "none")
            counts[st] = counts.get(st, 0) + 1
            ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=colours[st], edgecolor="white", lw=1.2))
            r = c.get("round")
            txt = f"{r:,}" if r else ("queued" if st == "queue" else "")
            ax.text(j + 0.5, i + 0.5, txt, ha="center", va="center", fontsize=5.6,
                    color="white" if st in ("running", "done") else "black")
    ax.set_xlim(0, len(METHODS)); ax.set_ylim(len(rows), 0)
    ax.set_xticks(np.arange(len(METHODS)) + 0.5, [MNAME[m].replace(" ", "\n") for m in METHODS], fontsize=5.8)
    ax.set_yticks(np.arange(len(rows)) + 0.5, [tname(t) for t in rows], fontsize=6)
    ax.tick_params(length=0); ax.xaxis.tick_top()
    for s in ax.spines.values():
        s.set_visible(False)
    ax.axhline(len(BOLTZ), color="black", lw=0.8)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=colours[k], edgecolor="0.6", lw=0.3) for k in ("running", "requeue", "queue", "done")]
    ax.legend(handles, ["running", "stopped, requeued", "queued", "finished"], ncol=4, fontsize=5.4, frameon=False,
              loc="upper center", bbox_to_anchor=(0.5, -0.01), handlelength=1.0, columnspacing=0.8)
    fig.tight_layout(pad=0.2)
    fig.savefig(out / "fig_status.pdf"); plt.close(fig)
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


def fig_composite(d: dict, comp: dict, out: Path) -> dict:
    cc = comp.get("cells") or {}
    show = [("chignolin", "composite_metad"), ("1a9u", "composite_metad"), ("PF0708", "composite_metad"),
            ("TM_1701", "composite_explore"), ("mdfA", "composite_explore"), ("ptsG", "composite_metad")]
    show = [(t, m) for t, m in show if m in cc.get(t, {})]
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
    for t in BOLTZ + OF3P:
        for m in ("composite_metad", "composite_explore"):
            r = cc.get(t, {}).get(m)
            if not r:
                continue
            rows[f"{t}/{m}"] = {"round": r["round"], "n_rungs": r["n_rungs"], "snis_r0": r["ess_snis_rw"][0],
                                "snis_all": r["ess_snis_rw"][-1], "snis_st_all": r["ess_snis_st"][-1],
                                "mbar_all": r["mbar"][-1]["ess"], "mbar_converged": r["mbar"][-1]["converged"],
                                "snis_k3": r["ess_snis_rw"][min(3, len(r["ess_snis_rw"]) - 1)]}
    return {"shown": f"{t0}/{m0}", "rows": rows}


def fig_basins(d: dict, img_dir: Path, out: Path) -> dict:
    B = d["basins"]["targets"]
    pick = [t for t in ("mek1", "1a9u", "PF0708", "mdfA") if t in B]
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
            ax.set_title(f"basin {bi + 1}: {ptxt}% · {b['n_structures']} structures",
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


def fig_temperature(rungs: dict, out: Path) -> dict:
    """Thermometer temperature of each rung, and the AMARO configurational temperature by band of rungs."""
    cells = rungs.get("cells") or {}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.75, 3.3), gridspec_kw={"wspace": 0.32})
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
    ax1.set_xlabel("rung", fontsize=6); ax1.set_ylabel("$T/T_0$", fontsize=6)
    ax1.set_title("MAP2K1 Composite Explore: temperature of each rung", fontsize=6.2)
    ax1.tick_params(labelsize=5.5); ax1.legend(fontsize=5, frameon=False, loc="upper left")
    names = {"chignolin": "chignolin", "mek1": "MAP2K1", "1a9u": "1a9u", "kinase": "Src DFG", "cryptic": "EF-Tu", "PF0708": "PF0708", "rnp_8a3a_kyr": "8a3a/KYR"}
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
    ax2.set_xlabel("position on the ladder (rung / hottest rung)", fontsize=6); ax2.set_ylabel("AMARO configurational $T$ (K)", fontsize=6)
    ax2.set_title("Configurational temperature by band of rungs", fontsize=6.2)
    ax2.tick_params(labelsize=5.5)
    from matplotlib.lines import Line2D
    h, l = ax2.get_legend_handles_labels()
    h += [Line2D([], [], color="0.3", lw=0.9, ls="-"), Line2D([], [], color="0.3", lw=0.9, ls="--")]
    l += ["Composite MetaD", "Composite Explore"]
    ax2.legend(h, l, fontsize=4.8, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2), handlelength=2.2)
    ax2.set_ylim(90, 215)
    ax1.legend(fontsize=5, frameon=False, loc="upper left")
    fig.subplots_adjust(left=0.07, right=0.99, top=0.92, bottom=0.36)
    fig.savefig(out / "fig_temperature.pdf"); plt.close(fig)
    return {"rows": rows, "hot_shell_range": [min(hot), max(hot)] if hot else None, "n_cells_therm": len(hot)}


def tab_temperature(meta: dict, out: Path) -> None:
    lines = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
             r"Cell & $T/T_0$ hottest (target / meas.) & AMARO, rung 0 (K) & AMARO, hottest band (K) \\", r"\midrule"]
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
             r"Target & Cell & Rungs & Round & r0 & SNIS, all & MBAR, all \\", r"\midrule"]
    for key, r in rows.items():
        t, m = key.split("/")
        lines.append(f"{TNAME[t]} & {MNAME[m].replace('Composite ', '')} & {r['n_rungs']} & {r['round']:,} & "
                     f"{e(r['snis_r0'])} & {e(r['snis_all'])} & {e(r['mbar_all'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "tab_composite.tex").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--build", type=Path, required=True, help="progress page out-dir (data.json, composite_fes.json)")
    ap.add_argument("--images", type=Path, default=Path("outputs/analysis/basin_structures/images"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    d = json.loads((a.build / "data.json").read_text())
    comp = d.get("fes_comp") or json.loads((a.build / "composite_fes.json").read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    nums = {"snapshot": d["snapshot"], "status": fig_status(d, a.out)}
    nums["boltz"] = fes_grid(d, BOLTZ, a.out, "fig_boltz_fes.pdf", 6.75)
    nums["confornet"] = fes_grid(d, OF3P, a.out, "fig_confornet_fes.pdf", 6.75)
    nums["composite"] = fig_composite(d, comp, a.out)
    nums["basins"] = fig_basins(d, a.images, a.out)
    rungs_path = a.build / "fes_rungs.json"
    if rungs_path.is_file():
        nums["temperature"] = fig_temperature(json.loads(rungs_path.read_text()), a.out)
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
