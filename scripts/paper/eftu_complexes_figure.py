#!/usr/bin/env python
"""Main-text figure of the EF-Tu complexes, in the style of the EF-Tu case figure (``cell_figures.fig_eftu``):

* one case row per molecular input on its most informative plane (landscape with states, strings and transition
  states; structures in path order; -ln p along the path with the AMARO energy of nearby generated structures),
  drawn by ``case_figure_draw.draw_row`` on the ``eftu_complexes`` outputs;
* a bottom row: per-residue C-alpha displacement between the model's compact and open states of the nucleotide
  complexes against the crystals 1EXM -> 1TUI (``eftu_complexes_insight``), and the distance of every complex
  state to the nearest pre-cutoff training chain and to its crystal.

    PYTHONPATH=src:. python -m scripts.paper.eftu_complexes_figure --rows gdp-swing gnp-switch ternary-trna aurodox-swing
Writes ``outputs/analysis/eftu_complexes_20261030/figures/fig_cell_eftu_complexes.pdf``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.paper import eftu_complexes as E

INS = E.OUT / "insight"
OCHRE, BLUE, GREY, INK, GOLD, SAGE = "#b07d1a", "#3a75a8", "#9aa29c", "#26332a", "#c99a2e", "#9bb59a"
COND_COLOUR = {"gdp": "#835f9c", "aurodox": "#287a91", "apo": "#6b7169", "gnp": OCHRE, "ternary": "#65924b"}
SHORT = {"apo": "protein", "gdp": "GDP", "gnp": "GppNHp", "ternary": "ternary", "aurodox": "aurodox"}
LEG = {"apo": "no nucleotide", "gdp": "GDP", "aurodox": "GDP/aurodox"}


def insight(cond: str) -> dict:
    p = INS / f"{cond}.json"
    return json.loads(p.read_text()) if p.is_file() else {}


def open_pair(cond: str) -> tuple[dict, str, str] | None:
    """The swing plane's compact (reference) state and its most open state, if the input has one."""
    I = insight(cond).get("planes", {}).get("swing")
    if not I:
        return None
    states = {k: v for k, v in I["marks"].items() if k.startswith("S") and not v.get("same_as")}
    ref = I.get("reference_state")
    if ref is None or len(states) < 2:
        return None
    far = min((k for k in states if k != ref), key=lambda k: states[k]["domI_rmsd_1TUI"].get("median", 1e9))
    return I, ref, far


def per_residue_panel(ax, conds: list[str]) -> None:
    from scripts.paper import cell_figures as CF

    first = insight(conds[0])
    res = np.array(first["crystal_displacement"]["residues"])
    cry = np.array(first["crystal_displacement"]["1EXM->1TUI"], dtype=float)
    ax.plot(res, cry, color=INK, lw=0.9, zorder=3)
    ax.text(0.99, 0.97, "crystals 1EXM → 1TUI", transform=ax.transAxes, ha="right", va="top",
            fontsize=CF.FS["legend"], color=INK)
    y = 0.85
    ax2 = ax.twinx()
    top_rmsf = 0.0
    for c in conds:
        op = open_pair(c)
        if op is None:
            continue
        I, ref, far = op
        d = np.array(I["marks"][far]["displacement_from_reference"], dtype=float)
        ax.plot(res, d, color=COND_COLOUR[c], lw=0.8, zorder=3)
        rm = np.array(I["marks"][ref]["rmsf"], dtype=float)
        ax2.plot(res, rm, color=COND_COLOUR[c], lw=0.5, ls=(0, (2, 1)), zorder=2)
        top_rmsf = max(top_rmsf, np.nanmax(rm))
        ax.text(0.99, y, f"model, {LEG[c]}", transform=ax.transAxes, ha="right", va="top",
                fontsize=CF.FS["legend"], color=COND_COLOUR[c])
        y -= 0.12
    ax.text(0.99, y, "RMSF, dashed (right)", transform=ax.transAxes, ha="right", va="top",
            fontsize=CF.FS["legend"], color=GREY)
    ax.set_xlim(res.min(), res.max())
    ax.set_ylim(0, np.nanmax(cry) * 1.15)
    CF.tidy(ax, "residue (model numbering)", "Cα displacement (Å)")
    ax2.set_ylim(0, max(top_rmsf, 1.0) / 0.45)
    ax2.set_ylabel("RMSF (Å)", fontsize=CF.FS["label"], color=GREY, labelpad=1.5)
    ax2.tick_params(axis="y", colors=GREY, labelsize=CF.FS["tick"], pad=1.5)
    for sp in ("top", "left"):
        ax2.spines[sp].set_visible(False)
    for name, a, b, col in (("I", 1, 210, GOLD), ("II", 211, 300, SAGE), ("III", 301, 403, SAGE)):
        ax.add_patch(__import__("matplotlib.patches", fromlist=["Rectangle"]).Rectangle(
            (a, 1.015), b - a, 0.045, transform=ax.get_xaxis_transform(), color=col, lw=0, clip_on=False))
        ax.text((a + b) / 2, 1.075, name, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=CF.FS["legend"], color=INK)


#: Reference chains of the state matrix (domain I after superposing II-III): free GTP form, free GDP form, free
#: ternary complex, ternary complex on the ribosome, GDP/aurodox complex.
REFS = [("1EXM_A", "1EXM"), ("1TUI_A", "1TUI"), ("1TTT_D", "1TTT"), ("4V5L_Z", "4V5L"), ("1HA3_A", "1HA3")]


def state_rows(spec: list[tuple[str, str, str, str]]) -> list[tuple[str, dict]]:
    """(label, mark record) for each (input, plane, mark key, label) that exists."""
    out = []
    for cond, plane, key, label in spec:
        m = insight(cond).get("planes", {}).get(plane, {}).get("marks", {}).get(key)
        if m and m.get("named_chains"):
            out.append((label, m))
    return out


def reference_matrix(ax, rows: list[tuple[str, dict]]) -> None:
    """Median domain-I C-alpha RMSD of each state's structures to each reference chain and to the nearest of all
    pre-cutoff training chains; the closest reference of each row is outlined."""
    from matplotlib.colors import LinearSegmentedColormap

    from scripts.paper import cell_figures as CF

    cols = [r for r, _ in REFS] + ["nearest"]
    M = np.array([[m["named_chains"].get(c, np.nan) if c != "nearest" else m["training"]["median"] for c in cols]
                  for _l, m in rows], dtype=float)
    cmap = LinearSegmentedColormap.from_list("near", ["#2c5d8f", "#8fb4d4", "#eef0ec"])
    ax.imshow(np.minimum(M, 12.0), cmap=cmap, vmin=0, vmax=12, aspect="auto")
    for i in range(M.shape[0]):
        j0 = int(np.nanargmin(M[i, :-1]))
        ax.add_patch(__import__("matplotlib.patches", fromlist=["Rectangle"]).Rectangle(
            (j0 - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=0.9))
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j, i, "--" if not np.isfinite(v) else (f"{v:.1f}" if v < 10 else f"{v:.0f}"), ha="center",
                    va="center", fontsize=CF.FS["legend"] - 0.5, color="white" if v < 4 else INK)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([lab for _r, lab in REFS] + ["any"], fontsize=CF.FS["legend"] - 0.5, rotation=0)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([l for l, _m in rows], fontsize=CF.FS["tick"])
    ax.tick_params(length=0, pad=1.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel("domain I Cα RMSD (Å)", fontsize=CF.FS["label"], labelpad=2)


#: The states of the matrix: (input, plane, mark, label).
MATRIX = [("gdp", "swing", "S1", "GDP compact"), ("gdp", "swing", "T1-2-0", "GDP ‡ opening"),
          ("gdp", "swing", "S2", "GDP open"), ("gnp", "swing", "S1", "GppNHp compact"),
          ("ternary", "trna", "S1", "ternary main"), ("ternary", "trna", "S2", "ternary hollow"),
          ("aurodox", "antibiotic", "S1", "aurodox, crystal pose"), ("aurodox", "antibiotic", "S2", "aurodox on dom. II"),
          ("aurodox", "swing", "S2", "aurodox open")]


def figure(rows: list[str], out: Path | None = None) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    E.point_out()  # before case_figure_draw is imported: it binds landscape_states.OUT at import time
    from scripts.paper import case_figure_draw as C
    from scripts.paper import cell_figures as CF

    draw = E.setup_draw()
    C.style(plt)
    hs = [draw.row_height(t) for t in rows]
    h_b = 1.80
    H = sum(hs) + h_b
    fig = CF.begin(H)
    y = H
    for i, (t, h) in enumerate(zip(rows, hs)):
        y -= h
        draw.draw_row(fig, t, y0=y, title=chr(ord("A") + i))
    k = len(rows)
    top = sum(hs)
    CF.letter(fig, H, 0.02, top + 0.05, chr(ord("A") + k))
    ax = CF.axin(fig, H, 0.55, 0.40, 2.95, 0.95)
    per_residue_panel(ax, ["gdp", "aurodox", "apo"])
    CF.letter(fig, H, 3.92, top + 0.05, chr(ord("A") + k + 1))
    rws = state_rows(MATRIX)
    if rws:
        ax_c = CF.axin(fig, H, 5.05, 0.40, 1.68, 1.12)
        reference_matrix(ax_c, rws)
    out_dir = out or (E.OUT / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "fig_cell_eftu_complexes.pdf"
    fig.savefig(path, dpi=300)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    print(figure(a.rows, a.out))


if __name__ == "__main__":
    main()
