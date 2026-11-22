#!/usr/bin/env python3
"""One figure for "Designing future evaluations": the equilibrium panels over the three Runs N' Poses rows.

Panels A-C are the existing ``figures/fig_cell_equilibrium.pdf`` (tilt temperature, AMARO temperature, population
penalties). Panels D-F are one row per complex from the same frozen data as ``combined_rnp.py``
(``scripts/case_figures/data/rnp_ligands``): the landscape with states and strings, the model -ln p and the
ligand-protein Lennard-Jones energy (ff14SB/GAFF 2.11, ``energetics/<target>/path_profile.npz``) along the string,
and, since 22 Nov 2026, one structure panel per state under them (``scripts/paper/rnp_pose_insets.py``, read from
``RNP_POSES``): the whole protein of state 1 with a dashed box, the framed close-up of that box, and every further
state in the same field over the grey pose of state 1 with its turn and shift; a state at another site (8C3U, state 3)
is drawn in the whole protein. The user on the earlier two-panel version: "If there's a state 3, we should also display
that? ... why the transition goes from 1 to three? ... I don't understand the C02 C10 R and S thing ... Make the
structural visualizations as 'simple' as the rest of the other figures". No new sampling, fits, weights or energies.
Needs a LaTeX with Computer Modern on PATH (usetex).

    PYTHONPATH=scripts/cell_systems python scripts/cell_systems/combined_evaluations.py
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backend_bases import RendererBase as _RB
# matplotlib 3.11.0: path effects on usetex text call _draw_text_as_path without the new ``mtext`` argument
_orig_dtap = _RB._draw_text_as_path
def _dtap(self, gc, x, y, s, prop, angle, ismath, mtext=None):
    return _orig_dtap(self, gc, x, y, s, prop, angle, ismath, mtext)
_RB._draw_text_as_path = _dtap
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch
from matplotlib.ticker import MaxNLocator
from matplotlib import patheffects as pe
import pymupdf
from energy_zero import zeroed_kcal
from rnp_separate_figures import TARGETS, INK, RED, GOLD, GREEN, label
from matplotlib import _type1font
# matplotlib 3.10-3.11 subsets usetex Type 1 fonts and always maps code 0 to .notdef, which drops cmsy's minus
# (code 0) from -ln p. A font whose code 0 is a used glyph is embedded whole, as earlier versions did (compact_eftu.py).
_subset = _type1font.Type1Font.subset
def _subset_keeping_code0(self, characters, name_prefix):
    if 0 in characters and self.prop['Encoding'].get(0, '.notdef') != '.notdef':
        return self
    return _subset(self, characters, name_prefix)
_type1font.Type1Font.subset = _subset_keeping_code0

ROOT = Path('/scratch/mh7373/tps-cofolding/third_party/boltz-tps-paper')
import os
OUT = Path(os.environ.get('RNP_OUT', Path(__file__).resolve().parent / 'out'))  # RNP_OUT: write the figure elsewhere
BASE = Path(os.environ.get('RNP_BASE', Path(__file__).resolve().parent / 'rnp_ligands'))  # disk JSON of the paper repo + cell-systems npz/png
from rnp_drag import DRAG, DRAG_WALKS, DRAG_BLUE, drag_curves  # noqa: E402
from matplotlib.patches import ConnectionPatch, Rectangle
POSES = Path(os.environ.get('RNP_POSES', '/scratch/mh7373/tps-cofolding/outputs/analysis/rnp_poses_20261122'))
NAMES = ['8A3A--KYR', '8C3U--T9C', '8CJG--UV3']
#: 22 Nov 2026: the rows stand in the order in which the text takes the complexes (8A3A, 8CJG, 8C3U), so the panel
#: letters rise through the paragraph. TARGETS keeps its order: the per-complex settings below index it by complex.
ORDER = (0, 2, 1)
#: the structure panels of each complex, one per state: ('close', key) in the field of the pocket, ('whole', key) in the
#: whole protein (a state at another site). 8A3A's key S4 is drawn as state 3.
SHOWN = {TARGETS[0]: [('close', 'S1'), ('close', 'S4')],  # 8A3A since the spread over one count of coverage: the crystal pose and the 26 degree pose (key S4, drawn as state 2)
         TARGETS[1]: [('close', 'S1'), ('close', 'S2'), ('whole', 'S3')],
         TARGETS[2]: [('close', 'S1'), ('close', 'S2')]}
W = 486                     # the text width in pt; rows are laid out directly at this width
#: Font sizes in pt on the 486-pt page (18 Nov 2026: the user asked for the label-to-text ratio of the redrawn Figure 3
#: in every Results figure). The figure is included at the text width (7.1 in), so everything prints 1.052 times
#: larger: tick labels 10.2, axis labels 11.0, column headings 10.5, panel letters 11.0 with the names of the
#: complexes, marks 10.0, state headings 10.2, CIP labels and metrics 10.0, residue labels and angles 9.8, scale bars 9.6.
FS = dict(tick=9.7, label=10.45, head=10.0, row=10.45, mark=9.5, pmark=9.5, cbar=9.5, cbar_label=9.7, branch=9.5,
          state=9.7, cip=9.5, metric=9.5, res=9.3, angle=9.3, bar=9.1, link=9.3)
ROW, TOP = 185, 2           # height of a complex's block (plots over structures); room above the first
LX, LW, LH = 82, 94, 70     # landscape axes offset, width, height: the earlier 94 x 70 (22 Nov 2026, the user on a wider one: "I hate the aspect ratio ... What you had before was already so perfect"); offsets centre the plots on the page
PX, PW, PH = 250, 200, 30   # profile axes offset, width, height (two stacked)
LY = PY = 12                # top of the landscape and of the upper profile below the block's top (its label)
PGAP = 10                   # between the two stacked profiles
RX = 36                     # left edge of a block's label, over the left edge of its plots
SY, SH = 120, 63            # structure strip: top below the block's top (the headings stand above it), height; the strip is centred
SGAP, WGAP = 12, 20         # between two state panels; between the whole protein and the framed close-up
ROW_A = LY + LH + 26        # 8A3A has no string: one band, its structures beside the landscape
LBLOCK = 46 + LW + 29       # a landscape with its y label and its colour bar, left to right
H = TOP + ROW_A + 2 * ROW
#: the number drawn for each state key of the complex being drawn (the landscape document's label)
LAB = {}


def disp(k):
    return LAB.get(k, label(k))
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Computer Modern Roman'],
    'text.usetex': True, 'font.size': FS['tick'], 'axes.labelsize': FS['label'], 'axes.linewidth': .6,
    'xtick.labelsize': FS['tick'], 'ytick.labelsize': FS['tick'], 'xtick.major.size': 2, 'ytick.major.size': 2,
    'xtick.major.pad': 2, 'ytick.major.pad': 2, 'text.color': INK, 'axes.labelcolor': INK,
    'axes.edgecolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'pdf.fonttype': 3})
fig = plt.figure(figsize=(W / 72, H / 72))


def box(x, y, w, h): return [x / W, 1 - (y + h) / H, w / W, h / H]
def txt(x, y, s, **kw): return fig.text(x / W, 1 - y / H, s, va=kw.pop('va', 'center'), **kw)
def axes(x, y, w, h): return fig.add_axes(box(x, y, w, h))


def mark(ax, x, y, k, size=None, va='center'):
    size = FS['mark'] if size is None else size
    state = k.startswith('S')
    ax.text(x, y, disp(k), ha='center', va=va, fontsize=size, color=INK if state else RED, zorder=8,
            bbox=dict(boxstyle='circle,pad=.1' if state else 'round,pad=.02', fc='white',
                      ec=INK if state else 'none', lw=.5, alpha=.95))


def landscape(t, d, a, y0, lx=LX):
    ax = axes(lx, y0 + LY, LW, LH)
    xx, yy, z = a['xe'], a['ye'], a['F']
    xc, yc = (xx[1:] + xx[:-1]) / 2, (yy[1:] + yy[:-1]) / 2
    cap = 30 if np.nanmax(z) > 20 else 16
    cmap = LinearSegmentedColormap.from_list('rnp', ['#24305a', '#3f5a92', '#5f8fa8', '#8dba8f', '#c9dcaa', '#f1efd9'])
    cf = ax.contourf(xc, yc, np.minimum(z, cap).T, levels=np.linspace(0, cap, 65), cmap=cmap)
    cf.set_zorder(0)
    ax.set_rasterization_zorder(.5)
    ax.contour(xc, yc, z.T, levels=np.arange(2, cap, 2), colors='white', linewidths=.3, alpha=.65)
    p = np.array(d['path']['xy'], dtype=float).reshape(-1, 2)  # empty: a complex without a string
    if len(p):
        ax.plot(*p.T, color='white', lw=2); ax.plot(*p.T, color=INK, lw=.7)
    pts = [p[np.all(np.isfinite(p), axis=1)]]
    for k in d['route']['order']:
        xy = np.array(d['marks'][k]['xy']); pts.append([xy])
        if t == TARGETS[1] and k in ('S1', 'T1-2-0', 'S2'):
            # 18 Nov 2026: at the larger marks state 2 also steps off its point, down the string's end
            dest = xy + {'S1': (.006, .55), 'T1-2-0': (-.006, -.35), 'S2': (-.003, -.75)}[k]; pts.append([dest])
            ax.plot([xy[0], dest[0]], [xy[1], dest[1]], color=INK, lw=.5); mark(ax, *dest, k)  # a leader to the true point
        else:
            mark(ax, *xy, k)
    ii, jj = np.nonzero(np.isfinite(z)); pts = np.vstack(pts)
    # Zoom 8A3A and 8C3U landscapes to the conformational basins (+35% box padding, within the finite grid extent).
    for i, (setter, lo, hi) in enumerate([(ax.set_xlim, xx[ii.min()], xx[ii.max() + 1]), (ax.set_ylim, yy[jj.min()], yy[jj.max() + 1])]):
        pad = .1 * (hi - lo); glo, ghi = lo - pad, hi + pad
        if t in TARGETS[:2]:
            blo, bhi = pts[:, i].min(), pts[:, i].max(); bpad = .35 * (bhi - blo)
            setter(max(glo, blo - bpad), min(ghi, bhi + bpad))
        else:
            setter(glo, ghi)
    ax.xaxis.set_major_locator(MaxNLocator(3)); ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.set_xlabel('SuCOS to training ligand', labelpad=1, fontsize=FS['label'])
    ax.set_ylabel(r'\shortstack{Ligand\\RMSD ($\mathrm{\AA}$)}', labelpad=2, fontsize=FS['label'])  # two lines: the block's label stands right over the axes
    # upright at the landscape's right, its name over it (22 Nov 2026: the block's height goes to the structures)
    cax = axes(lx + LW + 5, y0 + LY, 4, LH)
    cb = fig.colorbar(cf, cax=cax, orientation='vertical', ticks=[0, cap / 2, cap])
    cb.ax.tick_params(labelsize=FS['cbar'], length=2, pad=1.5)
    txt(lx + LW + 7, y0 + LY - 6.5, r'$F_\theta$', ha='center', fontsize=FS['cbar_label'])
    return ax


def branch_spans(path):
    """(first, last + 1) index pairs of the string's branches: the figure string joins its branches with a NaN gap."""
    finite = np.isfinite(np.array(path['F'], dtype=float))
    edges = np.flatnonzero(np.diff(np.r_[0, finite.astype(int), 0]))
    return list(zip(edges[::2], edges[1::2]))


BGAP = 9  # pt between the sub-panels of a branched string
TOP_PAD = (.85, 1.65, 2.45)  # room of the upper profile below zero, above a plain string, above a branched one (-ln p)
XLAB_DOWN = 18.5  # pt from the lower profile's foot to the centre of the branched row's x label
XPAD = .045  # x margin of each sub-panel, as a fraction of the whole string length (the same data units in every sub-panel)


def profiles(t, d, y0):
    """-ln p and the dragged energy along the string. A string with branches that leave the same state (8C3U: 1 -> 2 and
    1 -> 3) gets one pair of sub-panels per branch, each from s = 0 at the shared state, with shared y axes and widths in
    proportion to the branch lengths, so that one CV-bin unit has the same width in every sub-panel."""
    path = d['path']
    if not path['xy']:  # no string, no profiles
        return
    s = np.array(path['s'], dtype=float); v = np.array(path['F'], dtype=float)
    spans = branch_spans(path)
    lengths = [s[b - 1] - s[a] for a, b in spans]
    pad = XPAD * sum(lengths)
    widths = [(PW - BGAP * (len(spans) - 1)) * (L + 2 * pad) / sum(L + 2 * pad for L in lengths) for L in lengths]
    curves = drag_curves(t, d)
    steps = d['route']['steps']
    pairs = []
    x = PX
    for k, ((a, b), w) in enumerate(zip(spans, widths)):
        s0, s1 = s[a], s[b - 1]
        sb, vb = s[a:b] - s0, v[a:b]
        prof = axes(x, y0 + PY, w, PH)
        for p0, p1, _ in path['plateaus']:
            if p1 > s0 and p0 < s1:
                prof.axvspan(max(p0, s0) - s0, min(p1, s1) - s0, color='#ecdfb4', lw=0)
        prof.plot(sb, vb, color=INK, lw=1)
        t_off = .30 if len(spans) > 1 else .25
        marks = {kk: sk - s0 for kk, sk in path['at'].items() if s0 - 1e-6 <= sk <= s1 + 1e-6}
        if len(spans) > 1 and not any(kk.startswith('S') and abs(m) < .5 for kk, m in marks.items()):
            marks[f"S{steps[k]['from']}"] = 0.0  # the shared start state opens every branch
        for kk, m in marks.items():
            ts = kk.startswith('T')
            mark(prof, m, np.interp(m, sb, vb) + (t_off if ts else 0), kk, FS['pmark'], va='bottom' if ts else 'center')
        if len(spans) > 1:  # inside the sub-panel, upper right, clear of the saddle's mark: the block above ends right over these axes
            prof.text(.98, 1.02, rf"${steps[k]['from']}\to{steps[k]['to']}$", transform=prof.transAxes, ha='right', va='top',
                      fontsize=FS['branch'])
        prof.set_xlim(-pad, sb[-1] + pad)
        ax = axes(x, y0 + PY + PH + PGAP, w, PH)
        if curves:
            sd, med, lo, hi, held = curves[k] if len(curves) == len(spans) else curves[0]
            sd = sd - s0
            ax.fill_between(sd, lo, hi, color=DRAG_BLUE, alpha=.18, lw=0)
            # solid where the exact score lies within 1e-2 of the string, dotted where the target falls between two levels
            # of the score and the drag holds the nearer level
            ax.plot(sd, med, color=DRAG_BLUE, lw=.85, ls=(0, (1, 1.3)))
            ax.plot(sd, np.where(held, med, np.nan), color=DRAG_BLUE, lw=.85)
        else:
            energy = dict(np.load(BASE / 'energetics' / t / 'path_profile.npz'))
            for field in ('s', 'xy'):
                assert np.allclose(energy[field], np.asarray(path[field]), equal_nan=True)
            med, lo, hi, _ = zeroed_kcal(v, *[energy['lig_lj' + suf] for suf in ('_med', '_q1', '_q3')])
            ax.fill_between(energy['s'][a:b] - s0, lo[a:b], hi[a:b], color='#d9c9a0', alpha=.7, lw=0)
            ax.plot(energy['s'][a:b] - s0, med[a:b], color=GOLD, lw=.85)
        ax.set_xlim(-pad, sb[-1] + pad)
        for a_ in (prof, ax):
            a_.xaxis.set_major_locator(MaxNLocator(3 if w > 40 else 2, steps=[1, 2, 5, 10]))
            a_.yaxis.set_major_locator(MaxNLocator(2)); a_.spines[['top', 'right']].set_visible(False)
        prof.tick_params(labelbottom=False)
        pairs.append((prof, ax)); x += w + BGAP
    top = (-TOP_PAD[0], np.nanmax(v) + (TOP_PAD[2] if len(spans) > 1 else TOP_PAD[1]))
    lo_ = min(a_.get_ylim()[0] for _, a_ in pairs); hi_ = max(a_.get_ylim()[1] for _, a_ in pairs)
    for k, (prof, ax) in enumerate(pairs):
        prof.set_ylim(*top); ax.set_ylim(lo_, hi_)
        if k:
            prof.tick_params(labelleft=False); ax.tick_params(labelleft=False)
    pairs[0][0].set_ylabel(r'$F_\theta$', labelpad=2, fontsize=FS['label'])
    pairs[0][1].set_ylabel(r'\shortstack{$\Delta U$\\[-1pt](kcal/mol)}' if curves else r'\shortstack{$E_{\rm LJ}$\\[-1pt](kcal/mol)}',
                           labelpad=2, fontsize=FS['tick'])
    # one label for every row: the caption says that each branch of a branched string starts from s = 0 at state 1
    # (the longer label of the branched row does not fit under its column at this size)
    if len(spans) > 1:
        txt(PX + PW / 2, y0 + PY + 2 * PH + PGAP + XLAB_DOWN, r'$s$ (CV-bin units)', ha='center', fontsize=FS['label'])
    else:
        pairs[0][1].set_xlabel(r'$s$ (CV-bin units)', labelpad=1, fontsize=FS['label'])


#: heavy dark motion arrows over a white outline, as in the other case studies (``case_figure_draw._MOTION_BOLD``)
MOTION = dict(color='#26332a', lw=2.0, head=11.0, halo=3.2)
#: where the name of a pocket side chain stands in the framed close-up of state 1: its offset from the side chain in pt
#: (x right, y down) and the alignment of the name at that point; the leader runs from there to the side chain
RES_AT = {('rnp_8a3a_kyr', 'Phe77'): (-13, -7, 'right', 'bottom'), ('rnp_8a3a_kyr', 'Asp123'): (-12, 5, 'right', 'top'),
          ('rnp_8cjg_uv3', 'Met224'): (10, -7, 'left', 'bottom'), ('rnp_8cjg_uv3', 'Ser531'): (-10, -5, 'right', 'bottom'),
          ('rnp_8c3u_t9c', 'Glu105'): (-4, -6, 'right', 'bottom'), ('rnp_8c3u_t9c', 'Met148'): (8, -11, 'center', 'bottom')}
HALO = [pe.withStroke(linewidth=1.9, foreground='white')]


def pose_image(stem, x, y, h):
    """A rendered structure panel ``h`` pt high with its top left corner at (x, y); returns its axes, its document and
    its width in pt."""
    d = json.loads((POSES / f'{stem}.json').read_text())
    img = plt.imread(POSES / d['png']); ih, iw = img.shape[:2]
    w = h * iw / ih
    ax = axes(x, y, w, h); ax.imshow(img); ax.axis('off')
    return ax, d, w


def motion(ax, a, pt_per_px, label_side=None):
    """One motion arrow of a panel with its label beyond the bow (a turn) or beside the middle (a distance)."""
    p0, p1 = np.array(a['from'], dtype=float), np.array(a['to'], dtype=float)
    length = float(np.hypot(*(p1 - p0))) * pt_per_px
    k = float(np.clip(length / 20.0, 0.5, 1.0))  # a short heavy arrow is a blot
    lw, head = MOTION['lw'] * k, MOTION['head'] * max(k, 0.65)
    rad = a.get('rad', 0.0)
    patch = FancyArrowPatch(p0, p1, connectionstyle=f'arc3,rad={rad}', arrowstyle='-|>', lw=lw, color=MOTION['color'],
                            mutation_scale=head, zorder=6, shrinkA=0, shrinkB=0)
    patch.set_path_effects([pe.withStroke(linewidth=lw + MOTION['halo'] * k, foreground='white')])
    ax.add_patch(patch)
    if a.get('label'):
        n = np.array([-(p1 - p0)[1], (p1 - p0)[0]])  # arc3 in image pixels: the control point is mid + rad * n
        nu = n / max(np.linalg.norm(n), 1e-9)
        side = np.sign(rad) if rad else (label_side or 1.0)
        at = 0.5 * (p0 + p1) + 0.5 * rad * n + side * (9.5 / pt_per_px) * nu
        s = a['label']
        s = rf'${s[:-1]}^\circ$' if s.endswith('°') else s.replace(' Å', r'~$\mathrm{\AA}$')
        ax.text(*at, s, ha='center', va='center', fontsize=FS['angle'] + .4, color=MOTION['color'], zorder=9, path_effects=HALO)
        return at
    return None


def head(x, ytop, k, value):
    """The heading of a state's panel whose top is at ``ytop``: its mark and its F and chance (the landscape document's label)."""
    yh = ytop - 6.5
    fig.text((x + 7.5) / W, 1 - yh / H, disp(k), ha='center', va='center', fontsize=FS['mark'], color=INK, zorder=8,
             bbox=dict(boxstyle='circle,pad=.1', fc='white', ec=INK, lw=.5))
    txt(x + 17, yh, value, ha='left', fontsize=FS['state'])


def strip_width(t, wgap=WGAP, sgap=SGAP):
    stems = [f'pose_{t}_whole_S1'] + [f'pose_{t}_{k}' if kind == 'close' else f'pose_{t}_whole_{k}' for kind, k in SHOWN[t]]
    sizes = [json.loads((POSES / f'{s}.json').read_text())['size'] for s in stems]
    widths = [SH * iw_ / ih_ for iw_, ih_ in sizes]
    return sum(widths) + wgap + sgap * (len(widths) - 2)


def strip(t, d, y, SX=None, WGAP=WGAP, SGAP=SGAP):
    """The structures of a complex in one row whose top is at ``y``: the whole protein of state 1 with the dashed box of
    the close-ups, the framed close-up of state 1 with the names of two pocket side chains, and one panel per further
    state, in colour over the grey pose of state 1 (a state at another site in the whole protein, with the distance
    between the sites). ``SX``: its left edge (None: centred on the page; 22 Nov 2026, the user: "Make sure that figure
    is centered")."""
    stems = [f'pose_{t}_whole_S1'] + [f'pose_{t}_{k}' if kind == 'close' else f'pose_{t}_whole_{k}' for kind, k in SHOWN[t]]
    if SX is None:
        SX = .5 * (W - strip_width(t, WGAP, SGAP))
    wax, wd, ww = pose_image(stems[0], SX, y, SH)
    cs = [wd['anchors'][f'zoombox0:{q}'] for q in range(4)]
    bx0, bx1 = min(c[0] for c in cs), max(c[0] for c in cs)
    by0, by1 = min(c[1] for c in cs), max(c[1] for c in cs)
    wax.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False, ec=INK, lw=.6, ls=(0, (3, 2)), clip_on=False, zorder=20))
    x = SX + ww + WGAP
    for i, (kind, k) in enumerate(SHOWN[t]):
        ax, pd, w = pose_image(f'pose_{t}_{k}' if kind == 'close' else f'pose_{t}_whole_{k}', x, y, SH)
        iw, ih = pd['size']
        pt_per_px = w / iw
        if i == 0:  # the box of the whole protein opens into this frame
            ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, ec=INK, lw=.6, clip_on=False, zorder=20))
            for (qx, qy), corner in (((bx1, by0), (0, 1)), ((bx1, by1), (0, 0))):
                fig.add_artist(ConnectionPatch(xyA=(qx, qy), coordsA=wax.transData, xyB=corner, coordsB=ax.transAxes,
                                               color=INK, lw=.4, alpha=.8, zorder=19))
            for name, (px_, py_) in ((s[4:], xy) for s, xy in pd['anchors'].items() if s.startswith('lab:')):
                dx, dy, ha, va = RES_AT[(t, name)]
                tx, ty = px_ + dx / pt_per_px, py_ + dy / pt_per_px
                ax.plot([tx, px_], [ty, py_], color=GREEN, lw=.5, zorder=7)
                ax.text(tx, ty, name, ha=ha, va=va, fontsize=FS['res'], zorder=9, path_effects=HALO)
        at = [motion(ax, a, pt_per_px, label_side=-1.0) for a in pd['arrows']]
        m = pd['notes'].get('metrics')
        if m and kind == 'close':
            sh = m['centroid_shift_A']
            left = any(q is not None and q[0] > .5 * iw and q[1] > .55 * ih for q in at)  # the arc's angle stands lower right
            ax.text(.015 if left else .985, .035, rf"shift ${sh:.2f}$~$\mathrm{{\AA}}$" if sh < .1 else rf"shift ${sh:.1f}$~$\mathrm{{\AA}}$",
                    transform=ax.transAxes, ha='left' if left else 'right', va='bottom', fontsize=FS['metric'], color=INK,
                    zorder=9, path_effects=HALO)
        head(x, y, k, d['labels'][k][2])
        x += w + SGAP


y0 = TOP
#: the three labels stand at one x, the left edge of the widest row (8A3A's band, centred on the page)
RXC = .5 * (W - (LBLOCK + 14 + strip_width(TARGETS[0], 16, 10)))
for row, i in enumerate(ORDER):
    t, name = TARGETS[i], NAMES[i]
    d = json.loads((BASE / 'landscapes' / f'{t}.json').read_text()); a = dict(np.load(BASE / 'landscapes' / f'{t}.npz'))
    LAB.clear(); LAB.update({k: v[1] for k, v in d['labels'].items() if v[0] == 'state'})
    if d['path']['xy']:  # plots over structures
        txt(RXC, y0 + 6, rf'\textbf{{{chr(65 + row)}}}  {name}', fontsize=FS['row'], va='center')
        landscape(t, d, a, y0); profiles(t, d, y0); strip(t, d, y0 + SY)
        y0 += ROW
    else:  # no string: the structures stand beside the landscape, the band centred on the page
        gap, wgap, sgap = 14, 16, 10
        left = .5 * (W - (LBLOCK + gap + strip_width(t, wgap, sgap)))
        txt(left, y0 + 6, rf'\textbf{{{chr(65 + row)}}}  {name}', fontsize=FS['row'], va='center')
        landscape(t, d, a, y0, lx=left + 46)
        strip(t, d, y0 + LY + .5 * (LH - SH) + 2, SX=left + LBLOCK + gap, WGAP=wgap, SGAP=sgap)
        y0 += ROW_A
OUT.mkdir(exist_ok=True)
fig.savefig(OUT / 'fig_cell_eval_rnp.pdf', dpi=300)
plt.close(fig)
print('wrote', OUT / 'fig_cell_eval_rnp.pdf')
