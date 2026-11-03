#!/usr/bin/env python
"""Equilibrium temperature diagnostic panel: AMARO configurational temperature of replica 0 and the hottest band
across the six composite campaign cells, compared against the 320-450 K training range of the AMARO potential.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from scripts.paper.cell_figures import FS, GREY, INK, OCHRE, PURPLE, begin, tidy

REPO = Path(__file__).resolve().parents[2]
TAB_PATH = REPO / "third_party/boltz-tps-paper/figures/tab_temperature.tex"
NUMBERS_PATH = REPO / "outputs/analysis/matrix_freeze_20261020/paper_figures/numbers.json"
SCRATCH_DIR = Path(
    "/tmp/claude-4253265/-scratch-mh7373-tps-cofolding/"
    "5eff30a5-8e78-4279-a746-18c2060de944/scratchpad/agy_amaro"
)
TRAIN_RANGE_K = (320.0, 450.0)
CMU_DIR = Path.home() / ".local/share/fonts/cmu"
_FONTS_REGISTERED = False


def _ensure_cmu_fonts() -> None:
    global _FONTS_REGISTERED
    if _FONTS_REGISTERED:
        return
    _FONTS_REGISTERED = True
    if CMU_DIR.is_dir():
        from matplotlib import font_manager

        for otf in sorted(CMU_DIR.glob("*.otf")):
            if otf.name != "Fontmap.CMU.otf":
                try:
                    font_manager.fontManager.addfont(str(otf))
                except Exception:
                    pass


_INTERVAL_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]\s*$")
_RATIO_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*$")


def _short_cell_name(label: str) -> str:
    """Strip the method suffix ('C-metad' / 'C-explore') from a table cell label."""
    return re.sub(r"\s+C-(?:metad|explore)\s*$", "", label.replace(r"\_", "_").strip())


def _parse_interval(cell_text: str) -> tuple[float, float, float]:
    m = _INTERVAL_RE.match(cell_text)
    if not m:
        raise ValueError(f"Cannot parse AMARO median [low, high] from {cell_text!r}")
    md, lo, hi = (float(m.group(1)), float(m.group(2)), float(m.group(3)))
    return md, lo, hi


def parse_tab_temperature(path: Path = TAB_PATH) -> list[dict]:
    """Parse ``third_party/boltz-tps-paper/figures/tab_temperature.tex`` programmatically."""
    rows: list[dict] = []
    in_body = False
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if line == r"\midrule":
            in_body = True
            continue
        if line == r"\bottomrule":
            break
        if not in_body or not line or line.startswith("%"):
            continue
        body = re.sub(r"\\\\\s*$", "", line).strip()
        parts = [p.strip() for p in body.split("&")]
        if len(parts) != 4:
            continue
        label_Col, ratio_col, r0_col, hot_col = parts
        rm = _RATIO_RE.match(ratio_col)
        t_target = float(rm.group(1)) if rm else None
        t_meas = float(rm.group(2)) if rm else None
        base, base_lo, base_hi = _parse_interval(r0_col)
        hot, hot_lo, hot_hi = _parse_interval(hot_col)
        label_clean = label_Col.replace(r"\_", "_")
        rows.append(
            {
                "label": label_clean,
                "name": _short_cell_name(label_clean),
                "T_hot_target": t_target,
                "T_hot_shell": t_meas,
                "base": base,
                "base_lo": base_lo,
                "base_hi": base_hi,
                "hot": hot,
                "hot_lo": hot_lo,
                "hot_hi": hot_hi,
            }
        )
    if not rows:
        raise RuntimeError(f"No temperature rows parsed from {path}")
    return rows


def load_rows(tab_path: Path = TAB_PATH, numbers_path: Path = NUMBERS_PATH) -> list[dict]:
    """Load AMARO temperature rows from the LaTeX table and verify agreement with ``numbers.json``."""
    tab_rows = parse_tab_temperature(tab_path)
    if numbers_path.is_file():
        raw_rows = json.loads(numbers_path.read_text())["temperature"]["rows"]
        if len(raw_rows) != len(tab_rows):
            raise AssertionError(f"Row count mismatch: {len(raw_rows)} in JSON vs {len(tab_rows)} in TeX")
        for jr, tr in zip(raw_rows, tab_rows):
            if jr["label"] != tr["label"]:
                raise AssertionError(f"Label mismatch: {jr['label']!r} != {tr['label']!r}")
            for key in ("base", "base_lo", "base_hi", "hot", "hot_lo", "hot_hi"):
                if f"{jr[key]:.0f}" != f"{tr[key]:.0f}":
                    raise AssertionError(f"Mismatch on {tr['label']} {key}: JSON {jr[key]} vs TeX {tr[key]}")
            if f"{jr['T_hot_target']:.2f}" != f"{tr['T_hot_target']:.2f}":
                raise AssertionError(f"Target T/T0 mismatch on {tr['label']}")
            if f"{jr['T_hot_shell']:.2f}" != f"{tr['T_hot_shell']:.2f}":
                raise AssertionError(f"Measured T/T0 mismatch on {tr['label']}")
            tr["json_exact"] = {
                k: float(jr[k]) for k in ("base", "base_lo", "base_hi", "hot", "hot_lo", "hot_hi")
            }
    return tab_rows


def draw(ax) -> list[dict]:
    """Draw the horizontal dot-and-interval AMARO temperature panel into ``ax``."""
    _ensure_cmu_fonts()
    rows = load_rows()
    lo_train, hi_train = TRAIN_RANGE_K
    ax.axvspan(lo_train, hi_train, color="#eef0ec", lw=0, zorder=0)
    ax.axvline(lo_train, color=GREY, lw=0.5, ls=(0, (2, 2)), zorder=1)
    ax.axvline(hi_train, color=GREY, lw=0.5, ls=(0, (2, 2)), zorder=1)

    off = 0.18
    for i, r in enumerate(rows):
        for dy, md, lo, hi, col, marker, ms in (
            (-off, r["base"], r["base_lo"], r["base_hi"], PURPLE, "o", 2.5),
            (off, r["hot"], r["hot_lo"], r["hot_hi"], OCHRE, "s", 2.3),
        ):
            y = i + dy
            ax.plot([lo, hi], [y, y], color=col, lw=1.3, solid_capstyle="butt", zorder=3)
            ax.plot([lo, lo], [y - 0.09, y + 0.09], color=col, lw=0.75, zorder=3)
            ax.plot([hi, hi], [y - 0.09, y + 0.09], color=col, lw=0.75, zorder=3)
            ax.plot(md, y, marker, color=col, ms=ms, zorder=4)

    ax.text(
        0.5 * (lo_train + hi_train),
        0.5 * (len(rows) - 1),
        "AMARO\ntraining\n320–450 K",
        ha="center",
        va="center",
        fontsize=FS["legend"],
        color=INK,
        zorder=2,
    )

    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r["name"] for r in rows], fontsize=FS["tick"])
    ax.set_ylim(len(rows) - 0.42, -0.58)
    ax.set_xlim(105.0, 465.0)
    ax.set_xticks([150, 250, 350, 450])
    tidy(ax, "AMARO temperature (K)")

    ax.plot([], [], "o", color=PURPLE, ms=2.8, label="replica 0")
    ax.plot([], [], "s", color=OCHRE, ms=2.6, label="hottest band")
    ax.legend(
        loc="lower right",
        bbox_to_anchor=(1.02, 0.99),
        ncol=2,
        fontsize=FS["legend"],
        frameon=False,
        handletextpad=0.15,
        columnspacing=0.6,
        borderaxespad=0.0,
    )
    return rows


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scripts.paper import case_figure_draw as C

    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    _ensure_cmu_fonts()
    C.style(plt)

    # Standalone 2.3 x 1.6 in preview
    fig, ax = plt.subplots(figsize=(2.3, 1.6))
    fig.subplots_adjust(left=0.31, right=0.97, bottom=0.23, top=0.86)
    parsed = draw(ax)
    pdf_path = SCRATCH_DIR / "equilibrium_amaro_preview.pdf"
    png_path = SCRATCH_DIR / "equilibrium_amaro_preview.png"
    fig.savefig(pdf_path, dpi=300)
    fig.savefig(png_path, dpi=200)
    plt.close(fig)

    # Also preview inside a 3-panel 6.75 x 1.6 in row to verify side-by-side spacing
    fig3 = begin(1.6)
    ax_b = fig3.add_axes([2.90 / 6.75, 0.36 / 1.6, 1.60 / 6.75, 1.00 / 1.6])
    draw(ax_b)
    fig3.savefig(SCRATCH_DIR / "equilibrium_amaro_row_preview.pdf", dpi=300)
    plt.close(fig3)

    for r in parsed:
        print(
            f"{r['name']:10s} ({r['label']:18s}): "
            f"replica 0 = {r['base']:.0f} [{r['base_lo']:.0f}, {r['base_hi']:.0f}] K, "
            f"hottest = {r['hot']:.0f} [{r['hot_lo']:.0f}, {r['hot_hi']:.0f}] K "
            f"| JSON exact: {r.get('json_exact')}"
        )
    print(f"Saved preview to {pdf_path}")
