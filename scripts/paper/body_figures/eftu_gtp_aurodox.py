#!/usr/bin/env python
"""Three EF-Tu figures of the paper with ALL their text at the ratio to the body text of Figure 3 (18 Nov 2026; the
user: "Do similar ratios for fontsizes in all the results plots!"), and nothing but subscripts and superscripts below
9.5 pt in print.

The paper's text is 6.75 in wide (``icml2026.sty``: \\textwidth 6.75 in, \\textheight 9.0 in; the 0.7-in margins of
the ``geometry`` line do not apply), so a figure drawn on the 6.75-in canvas and included at \\textwidth prints at
scale 1.0: the body-size font table ``case_figure_draw._FS_BODY`` then prints tick labels at 9.7 pt, axis labels and
panel letters at 10.5 pt, headings and structure labels at 10 pt and legends at 9.5 pt. Figure 3 itself (a 7-in
canvas at \\textwidth) prints its ticks at 9.8 pt, its axis labels at 10.8 pt and its legend at 10.1 pt.

* ``fig_cell_eftu_gtp_branch.pdf``  Figure 10, a page float included at 0.9\\textwidth (print scale 0.9): at the full
  width it would have to be 7.7 in or lower to leave its long caption room on the page, and it needs 8.4 in; the
  canvas keeps its width and the font table is raised by 1 / 0.9 (``GTP_FS``) for the same printed sizes as the
  other figures.
* ``fig_cell_eftu_aurodox.pdf``     Figure 12, path 1 of the aurodox pose plane, at \\textwidth (print scale 1.0).
* ``fig_cell_eftu_aurodox_branches.pdf``  Figure 13, its paths 2-5, at \\textwidth.

The compositions are those of ``eftu_context_figures.fig_gtp_branch``, ``fig_aurodox`` and ``fig_aurodox_branches``;
the shared drawing module is used as it is. Where the larger text needs room the panels are re-fitted through the
parameters of ``draw_row`` / ``draw_strip`` / ``draw_branch_grid`` and, after they return, on the artists they made
(``_refit_*``: axis labels re-set, small marks raised to size, axes moved). One function of the module is wrapped
while a row is drawn and restored after it: ``case_figure_draw.mark_info`` (``_two_line_values``), so that the value
of a mark stands on two lines beside its mark in a grid cell.

    PYTHONPATH=src:. python -P -m scripts.paper.body_figures.eftu_gtp_aurodox --out DIR [--only gtp aurodox branches]
"""
from __future__ import annotations

import argparse
import contextlib
from pathlib import Path

import numpy as np

from scripts.paper import eftu_context_figures as X

PRINT_W_PT = 6.75 * 72.0  # the text width of the paper (icml2026.sty)
#: print scale of each figure: included width / canvas width
SCALE = {"gtp": 0.9, "aurodox": 1.0, "branches": 1.0}
MIN_PT = 9.5  # in print; smaller text is raised to this (subscripts and superscripts aside)


def _modules():
    from scripts.paper import case_figure_draw as C
    from scripts.paper import cell_figures as CF

    return C, CF


@contextlib.contextmanager
def _fonts(scale: float):
    """The font table of the body-size figures, times ``scale`` (a figure printed smaller than the text width)."""
    C, _CF = _modules()
    saved = dict(C.FS)
    C.FS.update({k: v * scale for k, v in C._FS_BODY.items()})
    try:
        yield
    finally:
        C.FS.clear()
        C.FS.update(saved)


@contextlib.contextmanager
def _two_line_values(t: str, keys=None):
    """While active, ``mark_info`` returns the value of the marks of target ``t`` (``keys``: only these) broken onto two
    lines, before its heights or before its population, as ``draw_row`` does itself in a narrow cell."""
    C, _CF = _modules()
    orig = C.mark_info
    values: set = set()

    def wrapped(D, k):
        kind, g, value = orig(D, k)
        if "\n" not in value and (keys is None or k in keys):
            value = value.replace(" (", "\n(", 1) if " (" in value else value.replace(", ", "\n", 1)
        values.add(value)
        return kind, g, value

    C.mark_info = wrapped
    try:
        yield values  # the values handed out: the headings of the cells are the figure texts that carry them
    finally:
        C.mark_info = orig


@contextlib.contextmanager
def _layout(**consts):
    """Module-level layout constants of ``case_figure_draw`` (``L_LEFT``, ``L_W``, ...) set for one call."""
    C, _CF = _modules()
    saved = {k: getattr(C, k) for k in consts}
    for k, v in consts.items():
        setattr(C, k, v)
    try:
        yield
    finally:
        for k, v in saved.items():
            setattr(C, k, v)


def _place(ax, *, x0=None, y0=None, w=None, h=None, dy=0.0) -> None:
    """Move an axes: left edge, bottom, width, height in inches of the figure (None: kept); ``dy`` raises the bottom
    and takes the same height off (room under the axes for a label of two lines)."""
    W, H = ax.figure.get_size_inches()
    b = ax.get_position()
    x, y, ww, hh = b.x0 * W, b.y0 * H, b.width * W, b.height * H
    x, y, ww, hh = (x if x0 is None else x0), (y if y0 is None else y0), (ww if w is None else w), (hh if h is None else h)
    ax.set_position([x / W, (y + dy) / H, ww / W, (hh - dy) / H])


def _save(fig, name: str, out: Path, scale: float) -> Path:
    """Write the figure, after a last pass that raises any text still below ``MIN_PT`` in print (the dotted marks of
    shallow states are drawn a point smaller than the states' own)."""
    import matplotlib.pyplot as plt
    from matplotlib.text import Text

    from scripts.paper.prx_figures.evals import truetype_fonts

    _min_size(fig.findobj(Text), scale)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"fig_cell_{name}.pdf"
    fig.savefig(path, dpi=300)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)
    truetype_fonts.fix(str(path))
    return path


def _min_size(texts, scale: float, floor_pt: float = MIN_PT) -> None:
    """Raise the texts that would print below ``floor_pt``."""
    for tx in texts:
        if tx.get_text().strip() and tx.get_fontsize() * scale < floor_pt:
            tx.set_fontsize(floor_pt / scale + 0.02)


def _ylabel_is(ax, piece: str) -> bool:
    return piece in ax.get_ylabel()


# ------------------------------------------------------------------------------------------------ Figure 13
GRID_H = 5.80  # in, the two rows of branch cells (5.4 with the small plot text): the close-ups stay 1.2 in wide
GRID_BANDS = (0.28, 0.42, 0.40, 0.68)  # heading, numbers under the close-up, axis labels, profiles (0.26, 0.38, 0.36, 0.56)
GRID_SLACK = 0.16  # in, left between the bands of a cell
NUM_COL = 0.56  # in, a column of the three numbers under a close-up


def fig_aurodox_branches(out: Path) -> Path:
    """Paths 2-5 of the aurodox pose plane (``draw_branch_grid``). Against ``eftu_context_figures``: one x label under
    the two profiles of a cell in place of one under each (two labels at this size run into each other and off the
    page); the marks on the profiles, the names of the three numbers and the value of the last state at full size."""
    C, CF = _modules()
    s = SCALE["branches"]
    fig = CF.begin(GRID_H)
    n0, t0 = len(fig.axes), len(fig.texts)
    C.draw_branch_grid(fig, "aurodox-antibiotic", y0=0.0, h=GRID_H, add_marks=X.AURODOX_SADDLES, bands=GRID_BANDS, slack=GRID_SLACK)
    W, H = fig.get_size_inches()
    axes = fig.axes[n0:]
    aps = [a for a in axes if _ylabel_is(a, r"F_\theta")]
    aes = [a for a in axes if _ylabel_is(a, r"\Delta U")]
    assert len(aps) == len(aes) == 4, (len(aps), len(aes))
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for ap, ae in zip(aps, aes):
        label = ap.get_xlabel()
        for a in (ap, ae):
            a.set_xlabel("")
            a.tick_params(labelsize=C.FS["tick"], pad=1.5, length=2.2)
            a.yaxis.label.set_fontsize(C.FS["label"])
            _min_size(a.texts, s)  # the states' numbers and the daggers on the profile
        fig.canvas.draw()
        low = min(tl.get_window_extent(r).y0 for a in (ap, ae) for tl in a.get_xticklabels() if tl.get_text())
        pa, pe_ = ap.get_position(), ae.get_position()
        fig.text(0.5 * (pa.x0 + pe_.x1), low / fig.dpi / H - 0.02 / H, label, fontsize=C.FS["label"], ha="center", va="top")
    for ap in aps:  # a dagger raised to full size reaches its curve: lifted clear of it
        C.lift_clear(ap, [tx for tx in ap.texts if "ddagger" in tx.get_text()], *_curve(ap), gap_pt=2.0)
    head = list(fig.texts[t0:])
    for i, tx in enumerate(head):
        if tx.get_text() in ("shift", "turn", "internal"):  # the names of the numbers under a close-up
            tx.set_fontsize(MIN_PT / s + 0.05)
        elif tx.get_text() == r"$\rightarrow$":  # the two marks of a heading stand a little further apart
            for other, dx in ((tx, 0.055), (head[i + 1], 0.11), (head[i + 2], 0.11)):
                x, y = other.get_position()
                other.set_position((x + dx / W, y))
            head[i + 2].set_fontsize(C.FS["head"] - 0.4)  # the value of the last state
    # the three numbers under a close-up: columns NUM_COL wide (a third of the close-up is narrower than "internal" at
    # this size), ending at the close-up's right edge, and each number clear of its name
    fig.canvas.draw()
    names = [tx for tx in fig.texts[t0:] if tx.get_text() in ("shift", "turn", "internal")]
    frames = [a for a in axes if a not in aps and a not in aes][1::2]  # per cell: the structure, then its close-up
    for i, nm in enumerate(names):
        val = fig.texts[fig.texts.index(nm) + 1]
        right = frames[i // 3].get_position().x1
        x = right - (2.5 - i % 3) * NUM_COL / W
        gap = (nm.get_window_extent(r).y0 - val.get_window_extent(r).y1) * 72.0 / fig.dpi  # points
        nm.set_position((x, nm.get_position()[1]))
        val.set_position((x, val.get_position()[1] - max(0.0, 2.2 - gap) / 72.0 / H))
    return _save(fig, "eftu_aurodox_branches", out, s)


# ------------------------------------------------------------------------------------------------ Figure 12
AURODOX_ROW = 2.56  # in, the landscape and the two profiles of path 1
AURODOX_LEFT = 0.60  # in, the landscape's left edge: its y label takes two lines
AURODOX_LW = 1.84  # in, the landscape
AURODOX_PX = 3.12  # in, the left edge of the two profiles
AURODOX_PW = 1.40  # in, the width of each
AURODOX_HEAD_H = 0.42  # in, the band of a structure's mark and its value on two lines


def fig_aurodox(out: Path) -> Path:
    """Path 1 of the aurodox pose plane. Against ``eftu_context_figures``: the values over the structures on two lines
    (a transition state's value with its two heights does not fit one line at full size), the landscape a little
    narrower so that the x label of the right profile ends inside the page, and the line that names the string at
    full size."""
    import matplotlib.pyplot as plt

    C, CF = _modules()
    s = SCALE["aurodox"]
    t = "aurodox-antibiotic"
    strip_kw = dict(only_keys=X.AURODOX_PATH1, h=X.AURODOX_STRIP + (AURODOX_HEAD_H - 0.27), stems=X.AURODOX_STEMS, ordered=True,
                    rows=2, values=X.AURODOX_VALUES, two_line=True, head_h=AURODOX_HEAD_H)
    probe = CF.begin(4.0)
    strip_h = C.draw_strip(probe, t, y0=0.0, **strip_kw) + 0.08
    plt.close(probe)
    H = X.HEAD_H + AURODOX_ROW + X.HEAD_H + strip_h
    fig = CF.begin(H)
    for letter, y_top, text in (("A", H, X.HEAD[t]), ("B", strip_h + X.HEAD_H, X.AURODOX_B_HEAD)):
        fig.text(0.02 / CF.W, (y_top - 0.03) / H, letter, fontproperties=C.bold(C.FS["title"]), ha="left", va="top")
        fig.text(0.30 / CF.W, (y_top - 0.045) / H, text, fontsize=C.FS["title"] - 1, ha="left", va="top")
    n0 = len(fig.axes)
    with _layout(L_W=AURODOX_LW, L_LEFT=AURODOX_LEFT):
        C.draw_row(fig, t, y0=strip_h + X.HEAD_H, title=None, h=AURODOX_ROW, only_keys=[], profile_path=0, p_x=AURODOX_PX,
                   p_w=AURODOX_PW, profile_row=True, skip_marks=X.AURODOX_SKIP, add_marks=X.AURODOX_SADDLES)
    _refit_profiles(fig, fig.axes[n0:], s)
    C.draw_strip(fig, t, y0=0.04, **strip_kw)
    return _save(fig, "eftu_aurodox", out, s)


def _curve(ax) -> tuple:
    """Every line of an axes as one curve sorted along x (a profile drawn in several stretches)."""
    xs = np.concatenate([np.asarray(l.get_xdata(), dtype=float) for l in ax.lines])
    ys = np.concatenate([np.asarray(l.get_ydata(), dtype=float) for l in ax.lines])
    ok = np.isfinite(xs) & np.isfinite(ys)
    o = np.argsort(xs[ok])
    return xs[ok][o], ys[ok][o]


def _refit_profiles(fig, axes, scale: float) -> None:
    """The profile panels of a row: every text at least ``MIN_PT`` in print (the line that names the string and the
    marks on the curve are drawn smaller than the labels); marks that then crowd are set apart and the daggers lifted
    clear of the curve, as ``draw_row`` does itself."""
    C, _CF = _modules()
    for a in axes:
        if not (_ylabel_is(a, r"F_\theta") or _ylabel_is(a, r"\Delta U")):
            continue
        before = [tx.get_fontsize() for tx in a.texts]
        _min_size(a.texts, scale)
        if _ylabel_is(a, r"F_\theta") and [tx.get_fontsize() for tx in a.texts] != before:
            fig.canvas.draw()
            data = [tx for tx in a.texts if tx.get_transform() == a.transData]
            fixed = [tx for tx in a.texts if tx.get_transform() != a.transData]
            if C.declutter(a, data, fixed=fixed, mark_home=False):
                C.lift_clear(a, [tx for tx in data if "ddagger" in tx.get_text()], *_curve(a))


# ------------------------------------------------------------------------------------------------ Figure 10
GTP_FS = SCALE["aurodox"] / SCALE["gtp"]  # 1.111: the font table of a figure printed at 0.9 of the text width
GTP_A_H = 2.95  # in, the GppNHp row (2.85 with the small plot text)
GTP_B_H, GTP_C_H = 1.86, 2.60  # in: the row of the three ternary plots, and the ternary structures under it
GTP_A_PW = 1.36  # in, the right column of row A as ``draw_row`` lays it out: the grid of structures ends 0.42 in left of it
GTP_A_AX = (5.52, 1.13)  # in, where the two profiles of row A then stand (left edge, width): room for "-50" and the y label
#: labels of the whole ternary view (name, offset from the anchor in pixels of the render): clear of the dashed box
GTP_C_LABELS = {"lab:I": ("domain I", 153, -400), "lab:II": ("II", 120, 250), "lab:GNP": ("GppNHp", -158, -350)}
GTP_C_ANGLE = (138.0, 46.0)  # pixels of the render: the angle of the rotation symbol stands right of the dashed box
GTP_B = dict(L_LEFT=0.70, L_W=1.46, p_x=2.82, p_w=1.48)  # in, row B: the landscape (y label of two lines) and the two profiles


def fig_gtp_branch(out: Path) -> Path:
    """The GTP branch, composed as ``eftu_context_figures.fig_gtp_branch``."""
    C, CF = _modules()
    s = SCALE["gtp"]
    (ta, keys_a), (tb, _kb) = X.GTP_ROWS
    head_h = X.HEAD_H + 0.10  # the band of a row's letter and heading: the colour bar's tick labels stand right under it
    with _fonts(GTP_FS):
        H = GTP_A_H + GTP_B_H + GTP_C_H + 3 * head_h
        fig = CF.begin(H)
        letters = iter("ABC")

        def heading(y_top: float, text: str) -> None:
            fig.text(0.02 / CF.W, (y_top - 0.03) / H, next(letters), fontproperties=C.bold(C.FS["title"]), ha="left", va="top")
            fig.text(0.30 / CF.W, (y_top - 0.045) / H, text, fontsize=C.FS["title"] - 1, ha="left", va="top")

        y = H - head_h - GTP_A_H
        heading(H, X.HEAD[ta])
        n0 = len(fig.axes)
        t0 = len(fig.texts)
        with _two_line_values(ta) as values:
            C.draw_row(fig, ta, y0=y, title=None, only_keys=keys_a, **{**X.ROW_KW[ta], "h": GTP_A_H, "p_w": GTP_A_PW})
        for tx in fig.texts[t0:]:  # the value of a cell stands clear of its mark's circle, larger at this size
            if tx.get_text() in values:
                x_, y_ = tx.get_position()
                tx.set_position((x_ + 0.035 / CF.W, y_))
        _refit_profiles(fig, fig.axes[n0:], s)
        for a in fig.axes[n0:]:
            if _ylabel_is(a, r"F_\theta") or _ylabel_is(a, r"\Delta U"):
                _place(a, x0=GTP_A_AX[0], w=GTP_A_AX[1])
            if _ylabel_is(a, r"\Delta U"):  # its x label, wider than the panel at this size, on two lines
                a.set_xlabel("position along\nthe string", fontsize=C.FS["label"], labelpad=1.5, linespacing=1.0)
                _place(a, dy=0.19)
        y -= head_h + GTP_B_H
        heading(y + GTP_B_H + head_h, X.HEAD[tb])
        n0 = len(fig.axes)
        with _layout(L_W=GTP_B["L_W"], L_LEFT=GTP_B["L_LEFT"]):
            C.draw_row(fig, tb, y0=y, title=None, only_keys=[], h=GTP_B_H, p_x=GTP_B["p_x"], p_w=GTP_B["p_w"], profile_row=True)
        _refit_profiles(fig, fig.axes[n0:], s)
        y -= head_h + GTP_C_H
        heading(y + GTP_C_H + head_h, X.GTP_C_HEAD)
        kw = X.ROW_KW[tb]
        labels = {k: dict(v) for k, v in kw["inset_labels"].items()}
        labels["S1"].update(GTP_C_LABELS)  # at this size three labels of the whole view reached the dashed box
        n0 = len(fig.axes)
        C.draw_zoom_pair(fig, tb, y0=y, h=GTP_C_H, keys=("S1", "S2"), stems=kw["stems"], labels=labels,
                         heads={"S1": [("S1", r"$\rightarrow$"), ("S2", "")], "S2": [(None, "domain I, hinge-axis view")]})
        whole = fig.axes[n0]
        for tx in whole.texts:  # the angle beside the rotation symbol of the whole view: off the end of the ribbon
            if "circ" in tx.get_text():
                x_, y_ = tx.get_position()
                tx.set_position((x_ + GTP_C_ANGLE[0], y_ + GTP_C_ANGLE[1]))
        return _save(fig, "eftu_gtp_branch", out, s)


FIGURES = {"gtp": fig_gtp_branch, "aurodox": fig_aurodox, "branches": fig_aurodox_branches}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="the folder the PDFs (and PNG previews) are written to")
    ap.add_argument("--only", nargs="+", choices=sorted(FIGURES), default=None)
    a = ap.parse_args()
    X.setup()  # the 1 Nov analysis directory, the EF-Tu adapters, the compact layout
    C, _CF = _modules()
    drag, fs, motion = C.DRAG_PANEL, dict(C.FS), dict(C.MOTION)
    C.DRAG_PANEL = True
    C.set_motion(True)
    C.set_label_size("body")
    try:
        for name in (a.only or FIGURES):
            print(FIGURES[name](a.out), flush=True)
    finally:
        C.set_layout("default")
        C.DRAG_PANEL = drag
        C.MOTION.clear()
        C.MOTION.update(motion)
        C.FS.clear()
        C.FS.update(fs)


if __name__ == "__main__":
    main()
