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
* ``fig_cell_eftu_aurodox.pdf``     Figure 12, path 1 of the aurodox pose plane, at \\textwidth (print scale 1.0);
  drawn by ``eftu_aurodox_path1`` (``--only aurodox`` here calls it).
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


# ------------------------------------------------------------------------------------------------ the crystal-like pose
#: The state of the aurodox pose plane that lies on the crystal pose (analysis key; pose RMSD 1.7 A to 1HA3, 23 %), which
#: the figures print as state 5 while the dominant state 1 lies 22 A from that pose. Its numbered circle is marked in
#: both aurodox figures (21 Nov 2026, the user: "the most dominant pose is actually not the correct structure. That
#: ... is in state 5 right? Like, state 5 should be highlighted as a different marker maybe?").
CRYSTAL_KEY = "S1"
CRYSTAL_TAG = "1HA3"
CRYSTAL_FILL = "#f7e6ae"  # pale gold, the antibiotic's colour lightened: no path and no transition state has it
CRYSTAL_GAP = 2.0  # pt between the state's circle and the second ring around it


def crystal_number() -> str:
    """The number the figures print for the crystal-like state."""
    C, _CF = _modules()
    return C.mark_info(C.load("aurodox-antibiotic"), CRYSTAL_KEY)[1]


def crystal_glyph(fig, tx) -> float:
    """The numbered circle ``tx`` of the crystal-like state filled pale gold inside a second ring, so that it reads
    as a different kind of state while it keeps its number. Returns the radius of the outer ring, points. Called
    after every text has its final size."""
    from matplotlib.lines import Line2D

    C, _CF = _modules()
    patch = tx.get_bbox_patch()
    patch.set_facecolor(CRYSTAL_FILL)
    fig.canvas.draw()
    bb = patch.get_window_extent(fig.canvas.get_renderer())
    d_pt = max(bb.width, bb.height) * 72.0 / fig.dpi
    x, y = tx.get_position()
    ring = Line2D([x], [y], marker="o", ms=d_pt + 2.0 * CRYSTAL_GAP, mfc="white", mec=C.INK, mew=0.7, lw=0,
                  transform=tx.get_transform(), zorder=tx.get_zorder() - 0.3, clip_on=False)
    (tx.axes.add_line if tx.axes is not None else fig.add_artist)(ring)
    return 0.5 * d_pt + CRYSTAL_GAP


# ------------------------------------------------------------------------------------------------ Figure 13
STEREO_H = 1.52  # in, the bottom row on the handedness of the generated antibiotic (22 Nov 2026)
STEREO_JSON = Path(__file__).resolve().parents[3] / "outputs/analysis/aurodox_stereo_20261122/stereo.json"
GRID_H = 5.80  # in, the two rows of branch cells (5.4 with the small plot text): the close-ups stay 1.2 in wide
GRID_BANDS = (0.28, 0.42, 0.40, 0.68)  # heading, numbers under the close-up, axis labels, profiles (0.26, 0.38, 0.36, 0.56)
GRID_SLACK = 0.16  # in, left between the bands of a cell
NUM_COL = 0.56  # in, a column of the three numbers under a close-up


LETTER_DX = 0.18  # in, a panel letter stands this far left of the heading of its panel


def draw_stereo_row(fig, y0: float, letters=()) -> None:
    """The handedness of the generated antibiotic against the 1HA3 ligand (``scripts.paper.aurodox_stereo``), as the
    chance of each stereocentre coming out mirrored (left) and the chance of each number of mirrored centres in one
    structure (right). ``letters``: (x in inches, letter) of the two panels, at the height of the title."""
    import json

    C, CF = _modules()
    H = fig.get_size_inches()[1]
    d = json.loads(STEREO_JSON.read_text())
    nm = d["centres"]
    frac = [100.0 * d["centre_mirrored"][k] for k in nm]
    cnt = np.array(d["per_draw_centres"], dtype=float)
    cnt = 100.0 * cnt / cnt.sum()

    # no title over the row (22 Nov 2026, the user on the caption: "Remove the label on 'Handedness of the generated
    # antibiotic'"): the caption names the two panels
    for x_in, letter in letters:
        fig.text(x_in / CF.W, (y0 + STEREO_H - 0.03) / H, letter, fontproperties=C.bold(C.FS["title"]), ha="left", va="top")
    ah = STEREO_H - 0.78
    a1 = CF.axin(fig, H, 0.62, y0 + 0.52, 2.75, ah)
    a1.bar(np.arange(len(nm)), frac, width=0.68, color=CF.PURPLE, lw=0)
    a1.set_xticks(np.arange(len(nm)))
    a1.set_xticklabels(nm, rotation=90)
    a1.set_ylim(0, 100)
    a1.set_yticks([0, 50, 100])
    a1.set_ylabel("mirrored (%)")

    a2 = CF.axin(fig, H, 4.32, y0 + 0.52, 2.18, ah)
    a2.bar(np.arange(len(cnt)), cnt, width=0.72, color=CF.OCHRE, lw=0)
    a2.set_xlim(-0.8, len(cnt) - 1.2)
    a2.set_xticks([0, 2, 4, 6, 8, 10])
    a2.set_ylim(0, 1.18 * cnt.max())
    a2.set_ylabel("chance (%)")
    a2.set_xlabel("mirrored stereocentres per structure")
    a2.annotate("1HA3", xy=(0, 0.02 * cnt.max()), xytext=(1.7, 0.74 * cnt.max()), fontsize=C.FS["legend"],
                color=C.INK, ha="left", va="center",
                arrowprops=dict(arrowstyle="-|>", color=C.INK, lw=0.8, shrinkA=1.0, shrinkB=1.5))
    for a in (a1, a2):
        a.tick_params(labelsize=C.FS["tick"], pad=1.5, length=2.2)
        a.xaxis.label.set_fontsize(C.FS["label"])
        a.yaxis.label.set_fontsize(C.FS["label"])
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)


def fig_aurodox_branches(out: Path) -> Path:
    """Paths 2-5 of the aurodox pose plane (``draw_branch_grid``). Against ``eftu_context_figures``: one x label under
    the two profiles of a cell in place of one under each (two labels at this size run into each other and off the
    page); the marks on the profiles, the names of the three numbers and the value of the last state at full size."""
    C, CF = _modules()
    s = SCALE["branches"]
    fig = CF.begin(GRID_H + STEREO_H)
    n0, t0 = len(fig.axes), len(fig.texts)
    C.draw_branch_grid(fig, "aurodox-antibiotic", y0=STEREO_H, h=GRID_H, add_marks=X.AURODOX_SADDLES, bands=GRID_BANDS, slack=GRID_SLACK)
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
    # the crystal-like state: its circle marked in the heading of its path and on that path's profile, and the
    # crystal named after its value (last, when every text has its size)
    from matplotlib.text import Text

    _min_size(fig.findobj(Text), s)
    num = crystal_number()
    for i, tx in enumerate(head):
        if tx.get_text() == num and tx.get_bbox_patch() is not None:
            for other, dx in ((tx, CRYSTAL_GAP), (head[i + 1], 2.0 * CRYSTAL_GAP)):  # room for the second ring in the heading
                x, y = other.get_position()
                other.set_position((x + dx / 72.0 / W, y))
            crystal_glyph(fig, tx)
            head[i + 1].set_text(f"{head[i + 1].get_text()} ({CRYSTAL_TAG})")
    for ap in aps:
        for tx in [t for t in ap.texts if t.get_text() == num and t.get_bbox_patch() is not None]:
            crystal_glyph(fig, tx)
    # panel letters (22 Nov 2026, the user: "why is there no A, B, C, D, E, etc. in Figure 13. Please fix this!"):
    # A-D left of the headings of the four cells, in path order, E and F on the two plots of the bottom row
    cells = sorted((tx for tx in head if tx.get_text().startswith("path ") and tx.get_text()[5:].isdigit()),
                   key=lambda tx: int(tx.get_text()[5:]))
    assert len(cells) == 4, [tx.get_text() for tx in cells]
    for letter, tx in zip("ABCD", cells):
        x, y = tx.get_position()
        fig.text(x - LETTER_DX / W, y, letter, fontproperties=C.bold(C.FS["title"]), ha="left", va="center")
    xs = sorted({round(tx.get_position()[0] * W - LETTER_DX, 3) for tx in cells})
    draw_stereo_row(fig, 0.0, letters=((xs[0], "E"), (xs[-1], "F")))
    return _save(fig, "eftu_aurodox_branches", out, s)


# ------------------------------------------------------------------------------------------------ Figure 12
def fig_aurodox(out: Path) -> Path:
    """Path 1 of the aurodox pose plane: drawn by ``eftu_aurodox_path1`` since 18 Nov 2026 (heavier paths with the
    transition states beside them, the profile over the dragged energy, the structures in three rows seen down the
    hinge axis with their turns marked)."""
    from scripts.paper.body_figures import eftu_aurodox_path1

    return eftu_aurodox_path1.fig_aurodox(out)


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
#: Row A since 21 Nov 2026 (the user: "is it weird that I cannot see the full protein here? ... I prefer that I can see
#: the full protein and we just zoom in to the inset for ... state 1"): the landscape and the two profiles in one low
#: row, as in row B, and under them the whole protein of state 1 beside the four close-ups of the switch, which are
#: enlargements of its dashed box (``scripts.paper.eftu_gdp_insets gnp-whole gnp-site``).
#: 21 Nov 2026, the user: the FES "so horribly narrow", "The height of the FES should at least be as much as the
#: string panels!!", "panel C has some decent white space, so how about minimize panel C white space to give more
#: room for the FES panels". Panel C's two pictures leave it 0.40 in of slack, which goes to the two plot rows, and
#: ``p_top`` below gives the profiles the landscape's top margin, so the landscape is no shorter than they are.
GTP_A_ROW, GTP_B_H, GTP_C_H = 1.75, 1.75, 1.90  # in: the plot rows of A and B, and the ternary structures
#: the height of the canvas is bounded by the page: at the 0.9 print scale, with the caption of eight lines, a canvas of
#: 8.41 in ends 0.2 in above the foot of the text block under pdfLaTeX (22 Nov 2026); with the longer caption of
#: 21 Nov, 8.26 in was reported as "Float too large for page" by 21 pt and 8.10 in by 10 pt
GTP_A_LEAD = "path_gnp-whole_S1"  # the whole protein of state 1, in the camera of the nucleotide-free figure
#: 22 Nov 2026, the user: "Can we provide more space for the inset structures in EF-Tu GppNHp Mg2+ on the switch-I
#: plane? The labels and arrows kind of block the how are strutures are moving?" The row now spans the page (1.12 in
#: before, with half an inch unused at either side) and the close-ups carry no text (``framed_strip(plain=True)``).
GTP_A_FRAME_H = 1.36  # in, the height of that view and of the four close-ups beside it
GTP_A_NAMES = (("switch I", "#4a5f9c"), ("GppNHp", "#27356b"))  # the parts, in their colours (a third name is wider than the frame)
GTP_A_HEAD2 = 0.45  # in, the band of a heading of two lines at this figure's font size
GTP_A_LEAD_LABELS = {"lab:I": "I", "lab:II": "II", "lab:III": "III"}
GTP_A_LABELS = {"lab:GppNHp": "GppNHp", "lab:Thr62": "Thr62", "lab:switch I": "switch I"}  # the Mg2+ is the green sphere
#: labels of the whole ternary view (name, offset from the anchor in pixels of the render): clear of the dashed box
GTP_C_LABELS = {"lab:I": ("domain I", 153, -400), "lab:II": ("II", 120, 250), "lab:GNP": ("GppNHp", -158, -350)}
GTP_C_ANGLE = (138.0, 46.0)  # pixels of the render: the angle of the rotation symbol stands right of the dashed box
GTP_B = dict(L_LEFT=0.70, L_W=1.70, p_x=3.05, p_w=1.42)  # in, row B: the landscape (y label of two lines) and the two profiles


def fig_gtp_branch(out: Path) -> Path:
    """The GTP branch, composed as ``eftu_context_figures.fig_gtp_branch``."""
    C, CF = _modules()
    s = SCALE["gtp"]
    (ta, keys_a), (tb, _kb) = X.GTP_ROWS
    head_h = X.HEAD_H + 0.10  # the band of a row's letter and heading: the colour bar's tick labels stand right under it
    with _fonts(GTP_FS):
        from scripts.paper.body_figures import eftu_apo_gdp as AG

        h_strip = GTP_A_FRAME_H + GTP_A_HEAD2 + AG.FRAME_FOOT
        H = GTP_A_ROW + h_strip + GTP_B_H + GTP_C_H + 3 * head_h
        fig = CF.begin(H)
        letters = iter("ABC")

        def heading(y_top: float, text: str) -> None:
            fig.text(0.02 / CF.W, (y_top - 0.03) / H, next(letters), fontproperties=C.bold(C.FS["title"]), ha="left", va="top")
            fig.text(0.30 / CF.W, (y_top - 0.045) / H, text, fontsize=C.FS["title"] - 1, ha="left", va="top")

        y = H - head_h - GTP_A_ROW
        heading(H, X.HEAD[ta])
        n0 = len(fig.axes)
        with _layout(L_W=GTP_B["L_W"], L_LEFT=GTP_B["L_LEFT"]):
            C.draw_row(fig, ta, y0=y, title=None, only_keys=[], h=GTP_A_ROW, p_x=GTP_B["p_x"], p_w=GTP_B["p_w"], profile_row=True, p_top=0.30)
        _refit_profiles(fig, fig.axes[n0:], s)
        y -= h_strip
        AG.framed_strip(fig, ta, keys_a, y + AG.FRAME_FOOT, GTP_A_FRAME_H, GTP_A_LEAD, labels=GTP_A_LABELS,
                        lead_labels=GTP_A_LEAD_LABELS, head_h=GTP_A_HEAD2, plain=True, names=GTP_A_NAMES)
        y -= head_h + GTP_B_H
        heading(y + GTP_B_H + head_h, X.HEAD[tb])
        n0 = len(fig.axes)
        with _layout(L_W=GTP_B["L_W"], L_LEFT=GTP_B["L_LEFT"]):
            C.draw_row(fig, tb, y0=y, title=None, only_keys=[], h=GTP_B_H, p_x=GTP_B["p_x"], p_w=GTP_B["p_w"], profile_row=True, p_top=0.30)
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
