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

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'scripts/case_figures/data/rnp_ligands'
from rnp_inset_marks import draw_arcs, ARROW
NAMES = ['8A3A--KYR', '8C3U--T9C', '8CJG--UV3']
#: the two structures of each row: the dominant state and its main alternative (8A3A: key S4, drawn as state 3, the Phe77 pose, is not
#: connected to state 1 by a sampled path; 8C3U and 8CJG: state 2, reached through the ridge)
SHOWN = {TARGETS[0]: ('S1', 'S4'), TARGETS[1]: ('S1', 'S2'), TARGETS[2]: ('S1', 'S2')}
W = 486                     # the text width in pt; rows are laid out directly at this width
ROW, TOP = 112, 22          # row height and the header band
LX, LW, LH = 36, 100, 66    # landscape axes offset, width, height
PX, PW, PH = 182, 92, 30    # profile axes offset, width, height (two stacked)
IX, IW, IH = 300, 84, 63    # inset offset, width, height (4:3 images), two per row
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


def mark(ax, x, y, k, size=8.5):
    state = k.startswith('S')
    ax.text(x, y, label(k), ha='center', va='center', fontsize=size, color=INK if state else RED, zorder=8,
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


def profiles(t, d, y0):
    path = d['path']; s = np.array(path['s']); v = np.array(path['F']); finite = np.isfinite(v)
    prof = axes(PX, y0 + 16, PW, PH)
    for a, b, _ in path['plateaus']:
        prof.axvspan(a, b, color='#ecdfb4', lw=0)
    prof.plot(s, v, color=INK, lw=1)
    for k, sk in path['at'].items():
        mark(prof, sk, np.interp(sk, s[finite], v[finite]) + (.35 if k.startswith('T') else 0), k, 8)
    prof.set_ylim(-.8, np.nanmax(v) + 1.1)
    if t == TARGETS[1]:
        cut = np.where(~finite)[0][0]
        for i, j, st in [(0, cut, r'$1\to2$'), (cut + 1, len(s), r'$1\to3$')]:
            prof.text(np.nanmean(s[i:j]), np.nanmax(v) + 1.4, st, ha='center', fontsize=7.5)
    prof.set_ylabel(r'$-\ln p$', labelpad=2, fontsize=8.5)
    energy = dict(np.load(BASE / 'energetics' / t / 'path_profile.npz'))
    for field in ('s', 'xy'):
        assert np.allclose(energy[field], np.asarray(path[field]), equal_nan=True)
    ax = axes(PX, y0 + 16 + PH + 9, PW, PH)
    med, lo, hi, _ = zeroed_kcal(v, *[energy['lig_lj' + suf] for suf in ('_med', '_q1', '_q3')])
    ax.fill_between(energy['s'], lo, hi, color='#d9c9a0', alpha=.7, lw=0)
    ax.plot(energy['s'], med, color=GOLD, lw=.85)
    ax.set_ylabel(r'$E_{\rm LJ}$ (kcal/mol)', labelpad=7 if t == TARGETS[0] else 2, fontsize=8.5)
    ax.set_xlabel(r'$s$ (CV-bin units)', labelpad=2, fontsize=8.5)
    for a_ in (prof, ax):
        a_.set_xlim(prof.get_xlim()); a_.xaxis.set_major_locator(MaxNLocator(3))
        a_.yaxis.set_major_locator(MaxNLocator(2)); a_.spines[['top', 'right']].set_visible(False)
    prof.tick_params(labelbottom=False)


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
        ax.annotate(name, xy=xy, xytext=(.02 if i == 0 else .98, .86 if i == 0 else .15), textcoords='axes fraction',
                    ha='left' if i == 0 else 'right', va='center', fontsize=7.5,
                    arrowprops=dict(arrowstyle='-', lw=.45, color=GREEN), path_effects=halo)
    bar = 2 * d['px_per_A']; ax.plot([.04 * iw, .04 * iw + bar], [.93 * ih, .93 * ih], color=INK, lw=1)
    ax.text(.04 * iw + bar / 2, .93 * ih - 8, r'2 $\mathrm{\AA}$', ha='center', va='bottom', fontsize=7, path_effects=halo)
    stereo = geometry[t]['states'][k]['stereocenters']
    txt(x + IW / 2 - (16 if stereo else 0), y - 6, 'State ' + label(k), ha='center', fontsize=8.5)
    if stereo:  # the CIP label of the first stereocentre, red where it differs from the chemical reference
        c = stereo[0]; wrong = not c['same_orientation_as_ccd']
        txt(x + IW / 2 + 22, y - 6, f"{c['atom']}: {c['rdkit_CIP']}", ha='center', fontsize=8, color=RED if wrong else GREEN)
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


txt(LX + LW / 2, 8, 'Free-energy surface', ha='center', fontsize=9.5)
txt(PX + PW / 2, 8, 'Path profiles', ha='center', fontsize=9.5)
txt(W - 2, 8, r'Pocket-aligned structures: $\theta$ / $d$ / $\rho$ vs.\ state 1', ha='right', fontsize=9.5)
for row, (t, name) in enumerate(zip(TARGETS, NAMES)):
    y0 = TOP + row * ROW
    d = json.loads((BASE / 'landscapes' / f'{t}.json').read_text()); a = dict(np.load(BASE / 'landscapes' / f'{t}.npz'))
    txt(4, y0 + 6, rf'\textbf{{{chr(68 + row)}}}  {name}', fontsize=10, va='center')
    landscape(t, d, a, y0); profiles(t, d, y0)
    k1, k2 = SHOWN[t]
    inset(t, k1, IX, y0 + 22); inset(t, k2, IX + IW + 22, y0 + 22)
    s1 = geometry[t]['states'][k1]['stereocenters']; s2 = geometry[t]['states'][k2]['stereocenters']
    flips = bool(s1 and s2 and s1[0]['rdkit_CIP'] != s2[0]['rdkit_CIP'])
    if row == 0:  # state 3 of 8A3A is not connected to state 1 by a sampled path
        arrow((IX + IW + 3, y0 + 22 + IH / 2), (IX + IW + 19, y0 + 22 + IH / 2), dashed=True, st='no path')
    else:
        arrow((IX + IW + 3, y0 + 22 + IH / 2), (IX + IW + 19, y0 + 22 + IH / 2), red=flips,
              st=r'$\ddagger_{12}$')
rnp = ROOT / 'build/cell-systems-panels/rnp_rows.pdf'
rnp.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(rnp, dpi=300)
plt.close(fig)

# compose: the equilibrium row on top, the RNP rows below, at the text width of 486 pt
EQ = ROOT / 'figures/fig_cell_equilibrium.pdf'
with pymupdf.open(EQ) as e:
    ew, eh = e[0].rect.width, e[0].rect.height
with pymupdf.open(rnp) as r:
    rw, rh = r[0].rect.width, r[0].rect.height
PW_ = 486.0
eq_h = eh * PW_ / ew
rnp_h = rh * PW_ / rw
gap = 2.0
doc = pymupdf.open(); page = doc.new_page(width=PW_, height=eq_h + gap + rnp_h)
with pymupdf.open(EQ) as e:
    page.show_pdf_page(pymupdf.Rect(0, 0, PW_, eq_h), e, 0)
with pymupdf.open(rnp) as r:
    page.show_pdf_page(pymupdf.Rect(0, eq_h + gap, PW_, eq_h + gap + rnp_h), r, 0)
out = ROOT / 'figures/fig_cell_evaluations.pdf'
doc.save(out, garbage=4, deflate=True); doc.close()
print('wrote', out, f'{PW_:.0f} x {eq_h + gap + rnp_h:.0f} pt')

manifest_path = ROOT / 'submission/figure_sources.json'
manifest = json.loads(manifest_path.read_text())
inputs = [p for p in BASE.rglob('*') if p.is_file() and p.suffix in ('.json', '.npz', '.png')]
manifest['combined_evaluations'] = {
    'driver': str(Path(__file__).relative_to(ROOT)), 'output': str(out.relative_to(ROOT)),
    'panels': {'A-C': 'figures/fig_cell_equilibrium.pdf (scripts/paper/equilibrium_figure.py of the analysis repository)',
               'D-F': 'one row per RNP complex: landscape and -ln p profile from scripts/case_figures/data/rnp_ligands/landscapes, '
                      'ligand-protein LJ (ff14SB/GAFF 2.11) from energetics/<target>/path_profile.npz, two pocket overlays '
                      'from insets/ (' + ', '.join(f'{t}: {a}+{b}' for t, (a, b) in SHOWN.items()) + ')'},
    'note': 'Frozen landscapes, paths, energy profiles and overlays; the ridge structures, 8C3U state 3 and the strain '
            'profiles remain in fig_cell_rnp_combined.pdf.',
    'input_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
    'sha256': hashlib.sha256(out.read_bytes()).hexdigest()}
manifest['source_sha256']['fig_cell_evaluations.pdf'] = manifest['combined_evaluations']['sha256']
manifest_path.write_text(json.dumps(manifest, indent=1) + '\n')
