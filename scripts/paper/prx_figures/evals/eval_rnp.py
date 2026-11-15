#!/usr/bin/env python3
"""One figure for "Designing future evaluations": the equilibrium panels over the three Runs N' Poses rows.

Panels A-C are the existing ``figures/fig_cell_equilibrium.pdf`` (tilt temperature, AMARO temperature, population
penalties). Panels D-F are one row per complex from the same frozen data as ``combined_rnp.py``
(``scripts/case_figures/data/rnp_ligands``): the landscape with states and strings, the model -ln p and the
ligand-protein Lennard-Jones energy (ff14SB/GAFF 2.11, ``energetics/<target>/path_profile.npz``) along the string,
and two pocket-aligned structures (the dominant state and its main alternative) with their pocket contacts, CIP
labels and rotation / shift / internal RMSD against state 1. The ridge structures, the third 8C3U state and the
ligand strain profiles stay in the full figure ``fig_cell_rnp_combined.pdf`` (supplement). Only layout and typography
are new: no new sampling, fits, weights or energies. Needs a LaTeX with Computer Modern on PATH (usetex).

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
OUT = Path(__file__).resolve().parent / 'out'
import os
BASE = Path(os.environ.get('RNP_BASE', Path(__file__).resolve().parent / 'rnp_ligands'))  # disk JSON of the paper repo + cell-systems npz/png
from rnp_drag import DRAG, DRAG_WALKS, DRAG_BLUE, drag_curves  # noqa: E402
from rnp_inset_marks import draw_arcs, ARROW
NAMES = ['8A3A--KYR', '8C3U--T9C', '8CJG--UV3']
#: the two structures of each row: the dominant state and its main alternative (8A3A: key S4, drawn as state 3, the Phe77 pose, is not
#: connected to state 1 by a sampled path; 8C3U and 8CJG: state 2, reached through the ridge)
SHOWN = {TARGETS[0]: ('S1', 'S4'), TARGETS[1]: ('S1', 'S2'), TARGETS[2]: ('S1', 'S2')}
W = 486                     # the text width in pt; rows are laid out directly at this width
ROW, TOP = 114, 22          # row height and the header band
LX, LW, LH = 36, 98, 66     # landscape axes offset, width, height
PX, PW, PH = 180, 90, 30    # profile axes offset, width, height (two stacked)
IX, IW, IH = 290, 82, 62    # inset offset, width, height (4:3 images), two per row
IGAP = 26                   # horizontal gap between the two structure insets
H = TOP + 3 * ROW
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Computer Modern Roman'],
    'text.usetex': True, 'font.size': 9, 'axes.labelsize': 9, 'axes.linewidth': .6,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'xtick.major.size': 2, 'ytick.major.size': 2,
    'xtick.major.pad': 2, 'ytick.major.pad': 2, 'text.color': INK, 'axes.labelcolor': INK,
    'axes.edgecolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'pdf.fonttype': 3})
fig = plt.figure(figsize=(W / 72, H / 72))
geometry = json.loads((BASE / 'geometry.json').read_text())


def box(x, y, w, h): return [x / W, 1 - (y + h) / H, w / W, h / H]
def txt(x, y, s, **kw): return fig.text(x / W, 1 - y / H, s, va=kw.pop('va', 'center'), **kw)
def axes(x, y, w, h): return fig.add_axes(box(x, y, w, h))


def mark(ax, x, y, k, size=8.5, va='center'):
    state = k.startswith('S')
    ax.text(x, y, label(k), ha='center', va=va, fontsize=size, color=INK if state else RED, zorder=8,
            bbox=dict(boxstyle='circle,pad=.1' if state else 'round,pad=.02', fc='white',
                      ec=INK if state else 'none', lw=.5, alpha=.95))


def landscape(t, d, a, y0):
    ax = axes(LX, y0 + 20, LW, LH)
    xx, yy, z = a['xe'], a['ye'], a['F']
    xc, yc = (xx[1:] + xx[:-1]) / 2, (yy[1:] + yy[:-1]) / 2
    cap = 30 if np.nanmax(z) > 20 else 16
    cmap = LinearSegmentedColormap.from_list('rnp', ['#24305a', '#3f5a92', '#5f8fa8', '#8dba8f', '#c9dcaa', '#f1efd9'])
    cf = ax.contourf(xc, yc, np.minimum(z, cap).T, levels=np.linspace(0, cap, 65), cmap=cmap)
    cf.set_zorder(0)
    ax.set_rasterization_zorder(.5)
    ax.contour(xc, yc, z.T, levels=np.arange(2, cap, 2), colors='white', linewidths=.3, alpha=.65)
    p = np.array(d['path']['xy']); ax.plot(*p.T, color='white', lw=2); ax.plot(*p.T, color=INK, lw=.7)
    pts = [p[np.all(np.isfinite(p), axis=1)]]
    for k in d['route']['order']:
        xy = np.array(d['marks'][k]['xy']); pts.append([xy])
        if t == TARGETS[0] and k in ('S1', 'S2'):
            dest = xy + ((.06, .85) if k == 'S1' else (-.08, .85)); pts.append([dest])
            ax.plot([xy[0], dest[0]], [xy[1], dest[1]], color=INK, lw=.5); mark(ax, *dest, k)
        elif t == TARGETS[1] and k in ('S1', 'T1-2-0'):
            dest = xy + ((.006, .55) if k == 'S1' else (-.006, -.35)); pts.append([dest])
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
    ax.set_xlabel('SuCOS to training ligand', labelpad=2, fontsize=8.5)
    ax.set_ylabel(r'Ligand RMSD ($\mathrm{\AA}$)', labelpad=2, fontsize=8.5)
    cax = axes(LX + LW - 26, y0 + 13, 40, 3)  # right of the row label, above the landscape
    cb = fig.colorbar(cf, cax=cax, orientation='horizontal', ticks=[0, cap / 2, cap])
    cb.ax.tick_params(labelsize=7, length=2, pad=1, top=True, labeltop=True, bottom=False, labelbottom=False)
    txt(LX + LW - 30, y0 + 14.5, r'$-\ln p$', ha='right', fontsize=8)
    return ax


def branch_spans(path):
    """(first, last + 1) index pairs of the string's branches: the figure string joins its branches with a NaN gap."""
    finite = np.isfinite(np.array(path['F'], dtype=float))
    edges = np.flatnonzero(np.diff(np.r_[0, finite.astype(int), 0]))
    return list(zip(edges[::2], edges[1::2]))


BGAP = 9  # pt between the sub-panels of a branched string
XPAD = .045  # x margin of each sub-panel, as a fraction of the whole string length (the same data units in every sub-panel)


def profiles(t, d, y0):
    """-ln p and the dragged energy along the string. A string with branches that leave the same state (8C3U: 1 -> 2 and
    1 -> 3) gets one pair of sub-panels per branch, each from s = 0 at the shared state, with shared y axes and widths in
    proportion to the branch lengths, so that one CV-bin unit has the same width in every sub-panel."""
    path = d['path']; s = np.array(path['s'], dtype=float); v = np.array(path['F'], dtype=float)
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
        prof = axes(x, y0 + 16, w, PH)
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
            mark(prof, m, np.interp(m, sb, vb) + (t_off if ts else 0), kk, 8, va='bottom' if ts else 'center')
        if len(spans) > 1:
            prof.text(.5 * sb[-1], np.nanmax(v) + 2.95, rf"${steps[k]['from']}\to{steps[k]['to']}$", ha='center', va='bottom',
                      fontsize=7.5)
        prof.set_xlim(-pad, sb[-1] + pad)
        ax = axes(x, y0 + 16 + PH + 10, w, PH)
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
    top = (-.85, np.nanmax(v) + (2.25 if len(spans) > 1 else 1.65))
    lo_ = min(a_.get_ylim()[0] for _, a_ in pairs); hi_ = max(a_.get_ylim()[1] for _, a_ in pairs)
    for k, (prof, ax) in enumerate(pairs):
        prof.set_ylim(*top); ax.set_ylim(lo_, hi_)
        if k:
            prof.tick_params(labelleft=False); ax.tick_params(labelleft=False)
    pairs[0][0].set_ylabel(r'$-\ln p$', labelpad=2, fontsize=8.5)
    pairs[0][1].set_ylabel(r'\shortstack{$\Delta U$\\[-1pt](kcal/mol)}' if curves else r'\shortstack{$E_{\rm LJ}$\\[-1pt](kcal/mol)}',
                           labelpad=2, fontsize=8)
    if len(spans) > 1:
        txt(PX + PW / 2, y0 + 16 + 2 * PH + 10 + 18, r'$s$ (CV-bin units, from state 1)', ha='center', fontsize=8.5)
    else:
        pairs[0][1].set_xlabel(r'$s$ (CV-bin units)', labelpad=2, fontsize=8.5)


RES_LAYOUT = {
    ('rnp_8a3a_kyr', 'S1', 'Asp123'): (.04, .91, 'left', .24, .82),
    ('rnp_8a3a_kyr', 'S1', 'Phe77'):  (.96, .13, 'right', .65, .17),
    ('rnp_8a3a_kyr', 'S4', 'Phe77'):  (.05, .88, 'left', .24, .80),
    ('rnp_8a3a_kyr', 'S4', 'Asn36'):  (.96, .12, 'right', .65, .15),
    ('rnp_8c3u_t9c', 'S1', 'Glu105'): (.03, .86, 'left', .32, .80),
    ('rnp_8c3u_t9c', 'S1', 'Met148'): (.98, .10, 'right', .74, .18),
    ('rnp_8c3u_t9c', 'S2', 'Phe150'): (.03, .86, 'left', .24, .78),
    ('rnp_8c3u_t9c', 'S2', 'Met148'): (.98, .06, 'right', .74, .14),
    ('rnp_8cjg_uv3', 'S1', 'Met224'): (.03, .90, 'left', .28, .82),
    ('rnp_8cjg_uv3', 'S1', 'Ser531'): (.96, .13, 'right', .62, .15),
    ('rnp_8cjg_uv3', 'S2', 'Val505'): (.96, .88, 'right', .62, .83),
    ('rnp_8cjg_uv3', 'S2', 'Gln508'): (.96, .12, 'right', .82, .20),
}


def inset(t, k, x, y):
    d = json.loads((BASE / 'insets' / f'path_{t}_{k}.json').read_text())
    img = plt.imread(BASE / 'insets' / d['png']); ih, iw = img.shape[:2]
    ax = axes(x, y, IW, IH); ax.imshow(img); ax.axis('off')
    halo = [pe.withStroke(linewidth=1.7, foreground='white')]
    for a in d['arrows']:
        if np.linalg.norm(np.array(a['to']) - a['from']) < .07 * iw:
            continue
        ax.add_patch(FancyArrowPatch(a['from'], a['to'], arrowstyle='-|>', connectionstyle=f"arc3,rad={a.get('rad', 0)}",
                                     lw=1.1, color=ARROW, mutation_scale=7, zorder=5))
    draw_arcs(ax, d, iw, halo, 7.5)
    for line, dist in zip(d['lines'], d['notes']['contact_line_distances_A']):
        aa, bb = np.array(line['from']), np.array(line['to'])
        ax.plot([aa[0], bb[0]], [aa[1], bb[1]], ls=(0, (2, 2)), lw=.5, color=RED if dist < 2.2 else GREEN)
    anchors = sorted([(s[4:], xy) for s, xy in d['anchors'].items() if s.startswith('res:')], key=lambda q: q[1][0])
    for i, (name, xy) in enumerate(anchors):
        tx, ty, ha, lx, ly = RES_LAYOUT.get(
            (t, k, name),
            (.03 if i == 0 else .96, .86 if i == 0 else .13, 'left' if i == 0 else 'right',
             .26 if i == 0 else .65, .80 if i == 0 else .17),
        )
        ax.plot([xy[0], lx * iw], [xy[1], (1 - ly) * ih], color=GREEN, lw=.45, zorder=4)
        ax.text(tx, ty, name, transform=ax.transAxes, ha=ha, va='center', fontsize=7.5, path_effects=halo, zorder=8)
    bar = 2 * d['px_per_A']; ax.plot([.04 * iw, .04 * iw + bar], [.93 * ih, .93 * ih], color=INK, lw=1)
    ax.text(.04 * iw + bar / 2, .93 * ih - 8, r'2 $\mathrm{\AA}$', ha='center', va='bottom', fontsize=7, path_effects=halo)
    stereo = geometry[t]['states'][k]['stereocenters']
    txt(x + IW / 2 - (16 if stereo else 0), y - 7.5, 'State ' + label(k), ha='center', fontsize=8.5)
    if stereo:  # the CIP label of the first stereocentre, red where it differs from the chemical reference
        c = stereo[0]; wrong = not c['same_orientation_as_ccd']
        txt(x + IW / 2 + 21, y - 7.5, f"{c['atom']}: {c['rdkit_CIP']}", ha='center', fontsize=8, color=RED if wrong else GREEN)
    m = d['notes']['metrics']
    if m:
        shift = m['centroid_shift_A']; ds = f'{shift:.2f}' if shift < .1 else f'{shift:.1f}'
        metric = rf"${m['rotation_degrees']:.0f}^\circ\,/\,{ds}\,\mathrm{{\AA}}\,/\,{m['internal_rmsd_A']:.2f}\,\mathrm{{\AA}}$"
    else:
        metric = 'overlay reference'
    txt(x + IW / 2, y + IH + 7, metric, ha='center', fontsize=8, color=GOLD if m else INK)


def arrow(p, q, red=False, dashed=False, st=''):
    fig.add_artist(FancyArrowPatch((p[0] / W, 1 - p[1] / H), (q[0] / W, 1 - q[1] / H), transform=fig.transFigure,
                                   arrowstyle='-|>', mutation_scale=8, lw=.9, color=RED if red else INK,
                                   linestyle=(0, (3, 2)) if dashed else '-', connectionstyle='arc3,rad=0'))
    if st:
        txt((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 - 7, st, ha='center', fontsize=7.5, color=RED if red else INK)


txt(LX + LW / 2, 8, 'Landscape', ha='center', fontsize=9.5)
txt(PX + PW / 2, 8, 'Path profiles', ha='center', fontsize=9.5)
txt(W - 4, 8, r'Pocket-aligned structures: $\theta$ / $d$ / $\rho$ vs.\ state 1', ha='right', fontsize=9.5)
for row, (t, name) in enumerate(zip(TARGETS, NAMES)):
    y0 = TOP + row * ROW
    d = json.loads((BASE / 'landscapes' / f'{t}.json').read_text()); a = dict(np.load(BASE / 'landscapes' / f'{t}.npz'))
    txt(4, y0 + 6, rf'\textbf{{{chr(65 + row)}}}  {name}', fontsize=10, va='center')
    landscape(t, d, a, y0); profiles(t, d, y0)
    k1, k2 = SHOWN[t]
    inset(t, k1, IX, y0 + 22); inset(t, k2, IX + IW + IGAP, y0 + 22)
    s1 = geometry[t]['states'][k1]['stereocenters']; s2 = geometry[t]['states'][k2]['stereocenters']
    flips = bool(s1 and s2 and s1[0]['rdkit_CIP'] != s2[0]['rdkit_CIP'])
    if row == 0:  # state 3 of 8A3A is not connected to state 1 by a sampled path
        arrow((IX + IW + 4, y0 + 22 + IH / 2), (IX + IW + IGAP - 4, y0 + 22 + IH / 2), dashed=True, st='no path')
    else:
        arrow((IX + IW + 4, y0 + 22 + IH / 2), (IX + IW + IGAP - 4, y0 + 22 + IH / 2), red=flips,
              st=r'$\ddagger_{12}$')
OUT.mkdir(exist_ok=True)
fig.savefig(OUT / 'fig_cell_eval_rnp.pdf', dpi=300)
plt.close(fig)
print('wrote', OUT / 'fig_cell_eval_rnp.pdf')
