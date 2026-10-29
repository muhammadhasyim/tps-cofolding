#!/usr/bin/env python
"""Figure 2 of the Cell Systems manuscript: sampling, from toy example to the eight-target comparison.

A-C  the analytic-score toy example (TPS, TPS + OPES, OPES + replica exchange): the vector panels of
     ``scripts/toy_diffusion/plots.py`` in the paper's figures folder, re-placed under letters in the shared typeface;
D-F  exploration, exploitation and the trade-off of the five Boltz-2 methods over eight targets, redrawn from
     ``outputs/analysis/frontier_absolute`` by ``paper_results.fig_agnostic`` with the letters D, E, F.

    PYTHONPATH=<dir with pymupdf>:src:. python -m scripts.paper.cell_sampling [--paper-figures <dir>]

PyMuPDF is used only to place the toy panels' vector pages; no other part of the pipeline needs it.
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import pymupdf as pdf

from scripts.paper import case_figure_draw as C
from scripts.progress_report import paper_results as PR

REPO = Path(__file__).resolve().parents[2]
PAPER_FIG = REPO / "third_party/boltz-tps-paper/figures"
OUT_DIR = REPO / "outputs/analysis/cell_figures"
W_PT, H_PT = 504.0, 592.0  # 7 in wide, as the manuscript's text width


def build(out: Path | None = None) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    C.style(plt)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        PR.plt.rcParams.update({"font.family": "serif", "font.serif": ["CMU Serif"], "mathtext.fontset": "cm"})
        PR.fig_agnostic(Path(td), letters="DEF", name="agnostic.pdf", bold_font=C.bold(11), font_scale=1.15, height=2.3, top=0.78, theory=True)
        doc = pdf.open()
        page = doc.new_page(width=W_PT, height=H_PT)
        bfont = str(C.BOLD_FONT)

        def label(text, x, y, size=11):
            page.insert_text((x, y), text, fontsize=size, fontfile=bfont, fontname="cmbx")

        def place(name, rect, clip=None, src=None, ref=None):
            """Show a page of ``name`` in ``rect``; ``clip`` is given on a page of size ``ref`` and scaled to the real one."""
            path = src or (PAPER_FIG / f"{name}.pdf")
            with pdf.open(path) as s:
                if clip is not None and ref is not None:
                    sx, sy = s[0].rect.width / ref[0], s[0].rect.height / ref[1]
                    clip = (clip[0] * sx, clip[1] * sy, clip[2] * sx, clip[3] * sy)
                page.show_pdf_page(pdf.Rect(rect), s, 0, clip=pdf.Rect(clip) if clip else None)

        label("A", 4, 13)
        label("B", 262, 13)
        place("fig_toy_algorithm_tps", (0, 15, 244, 270))
        place("fig_toy_algorithm_opes", (260, 15, 504, 270))
        label("C", 4, 282)
        replica_page = (204.57, 325.73)  # page size the two clips below were set on; scaled if the panel is redrawn
        place("fig_toy_algorithm_replica", (0, 285, 244, 392), clip=(0, 96, 204.57, 185), ref=replica_page)
        place("fig_toy_algorithm_replica", (262, 283, 504, 428), clip=(0, 185, 204.57, 325.73), ref=replica_page)
        # D-F: the regenerated panels carry their own letters
        place("", (0, 424, 504, 424 + 504 * 2.3 / 6.9), src=Path(td) / "agnostic.pdf")
        path = OUT_DIR / "fig_cell_sampling.pdf"
        doc.subset_fonts()  # the shared typeface is embedded whole by insert_text; keep only the glyphs used
        doc.save(path, garbage=4, deflate=True)
        pix = doc[0].get_pixmap(dpi=200)
        pix.save(str(path.with_suffix(".png")))
        if out is not None:
            out.mkdir(parents=True, exist_ok=True)
            doc.save(out / path.name, garbage=4, deflate=True)
        doc.close()
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=None, help="also write the PDF here (the paper's figures folder)")
    ap.add_argument("--statistics-only", action="store_true", help="Refresh D-F while preserving the current toy artwork A-C")
    a = ap.parse_args()
    print("wrote", refresh_statistics(a.out) if a.statistics_only else build(a.out))


def refresh_statistics(out: Path | None = None) -> Path:
    """Replace only D-F of the current seven-figure paper layout, retaining vector toy panels."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        PR.plt.rcParams.update({"font.family": "serif", "font.serif": ["CMU Serif"], "mathtext.fontset": "cm"})
        PR.fig_agnostic(Path(td), letters="DEF", name="statistics.pdf", bold_font=C.bold(11), font_scale=1.15, height=2.3, top=.78, theory=True)
        with pdf.open(Path(td) / "statistics.pdf") as stats:
            stats.save(PAPER_FIG / "fig_cell_sampling_statistics.pdf")  # the strip, always
        doc = pdf.open()
        with pdf.open(PAPER_FIG / "fig_cell_sampling.pdf") as old:
            if abs(old[0].rect.height - H_PT) > 1:
                # the paper's Figure 2 has become the toy-only figure (370 pt): the strip is its own figure there
                # (fig_cell_sampling_statistics.pdf -> fig_cell_tradeoff.pdf), so pasting a strip over it would
                # corrupt it (caught 28 Oct 2026)
                raise SystemExit(f"{PAPER_FIG / 'fig_cell_sampling.pdf'} is {old[0].rect.height:.0f} pt high, not the "
                                 f"{H_PT:.0f} pt seven-figure layout; only the statistics strip was written")
            page = doc.new_page(width=old[0].rect.width, height=old[0].rect.height)
            page.show_pdf_page(pdf.Rect(0, 0, W_PT, 424), old, 0, clip=pdf.Rect(0, 0, W_PT, 424))
        with pdf.open(Path(td) / "statistics.pdf") as stats:
            page.show_pdf_page(pdf.Rect(0, 424, W_PT, H_PT), stats, 0)
        path = OUT_DIR / "fig_cell_sampling.pdf"
        doc.save(path, garbage=4, deflate=True)
        doc[0].get_pixmap(dpi=160).save(str(path.with_suffix(".png")))
        if out is not None:
            out.mkdir(parents=True, exist_ok=True)
            doc.save(out / path.name, garbage=4, deflate=True)
        doc.close()
    return path


if __name__ == "__main__":
    main()
