#!/usr/bin/env python3
"""The supplement's Runs N' Poses figure (fig:rnp-full, fig_cell_rnp_combined.pdf) from frozen data and pocket renders.

Moved from the paper repo's cell-systems branch (scripts/cell_systems/combined_rnp.py, reproduced there pixel for pixel)
on 15 Nov 2026, when the 8C3U branches were split into one column of sub-panels per branch. Inputs as eval_rnp.py:
RNP_BASE = the paper repo's scripts/case_figures/data/rnp_ligands plus the .png/.npz of origin/cell-systems; writes
out/fig_cell_rnp_combined.pdf. No new sampling, fits, weights or energies.
"""
from pathlib import Path
import hashlib
import json
import os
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
from energy_zero import KJ_PER_KCAL, zeroed_kcal
from rnp_separate_figures import TARGETS, INK, RED, GOLD, GREEN, label
from matplotlib import _type1font
_subset = _type1font.Type1Font.subset
def _subset_keeping_code0(self, characters, name_prefix):
    if 0 in characters and self.prop['Encoding'].get(0, '.notdef') != '.notdef':
        return self
    return _subset(self, characters, name_prefix)
_type1font.Type1Font.subset = _subset_keeping_code0

OUT = Path(__file__).resolve().parent / 'out'
BASE = Path(os.environ.get('RNP_BASE', Path(__file__).resolve().parent / 'rnp_ligands'))
from rnp_inset_marks import draw_arcs, ARROW
from rnp_drag import DRAG_BLUE, drag_curves
W, H = 600, 715  # 595 before the dragged-energy panels (15 Nov 2026)
plt.rcParams.update({'font.family':'serif','font.serif':['Computer Modern Roman'],
    'text.usetex':True,'font.size':10,'axes.labelsize':10,'axes.linewidth':.6,
    'xtick.labelsize':9,'ytick.labelsize':9,'xtick.major.size':2,'ytick.major.size':2,
    'xtick.major.pad':2,'ytick.major.pad':2,'text.color':INK,'axes.labelcolor':INK,
    'axes.edgecolor':INK,'xtick.color':INK,'ytick.color':INK,'pdf.fonttype':3})
fig = plt.figure(figsize=(W/72,H/72))
geometry = json.loads((BASE/'geometry.json').read_text())

def box(x,y,w,h):return [x/W,1-(y+h)/H,w/W,h/H]
def txt(x,y,s,**kw):
    return fig.text(x/W,1-y/H,s,va=kw.pop('va','center'),**kw)
def axes(x,y,w,h):return fig.add_axes(box(x,y,w,h))
def mark(ax,x,y,k,size=9):
    state=k.startswith('S')
    ax.text(x,y,label(k),ha='center',va='center',fontsize=size,
            color=INK if state else RED,zorder=8,
            bbox=dict(boxstyle='circle,pad=.1' if state else 'round,pad=.02',
                      fc='white',ec=INK if state else 'none',lw=.5,alpha=.95))

def landscape(t,d,a,y):
    ax=axes(35,y+11,108,144 if t == TARGETS[1] else 104)
    xx,yy,z=a['xe'],a['ye'],a['F']; xc=(xx[1:]+xx[:-1])/2;yc=(yy[1:]+yy[:-1])/2
    cap=30 if np.nanmax(z)>20 else 16
    cmap=LinearSegmentedColormap.from_list('rnp',['#24305a','#3f5a92','#5f8fa8','#8dba8f','#c9dcaa','#f1efd9'])
    cf=ax.contourf(xc,yc,np.minimum(z,cap).T,levels=np.linspace(0,cap,65),cmap=cmap)
    cf.set_zorder(0)
    ax.set_rasterization_zorder(.5)
    ax.contour(xc,yc,z.T,levels=np.arange(2,cap,2),colors='white',linewidths=.3,alpha=.65)
    p=np.array(d['path']['xy']);ax.plot(*p.T,color='white',lw=2);ax.plot(*p.T,color=INK,lw=.7)
    for k in d['route']['order']:
        xy=np.array(d['marks'][k]['xy'])
        if t==TARGETS[0] and k in ('S1','S2'):
            dest=xy+((.06,.85) if k=='S1' else (-.08,.85))
            ax.plot([xy[0],dest[0]],[xy[1],dest[1]],color=INK,lw=.5);mark(ax,*dest,k)
        else:mark(ax,*xy,k)
    ii,jj=np.nonzero(np.isfinite(z))
    for setter,lo,hi in [(ax.set_xlim,xx[ii.min()],xx[ii.max()+1]),(ax.set_ylim,yy[jj.min()],yy[jj.max()+1])]:
        pad=.1*(hi-lo);setter(lo-pad,hi+pad)
    ax.xaxis.set_major_locator(MaxNLocator(3));ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.set_xlabel('SuCOS to training ligand',labelpad=3,fontsize=9)
    ax.set_ylabel(r'Crystal ligand RMSD ($\mathrm{\AA}$)',labelpad=3,fontsize=9)
    cax=axes(64,y-2,79,3)
    cb=fig.colorbar(cf,cax=cax,orientation='horizontal',ticks=[0,cap/2,cap])
    cb.ax.tick_params(labelsize=8,length=2,pad=1,top=True,labeltop=True,bottom=False,labelbottom=False)
    txt(60,y,r'$F_\theta$',ha='right',fontsize=9)

def draw_drag(ax,curve,s0):
    """The dragged energy of one walk, as in Figure 13: median and interquartile range over the starts, solid where the
    exact score lies within 1e-2 of the string, dotted where the target falls between two levels of the score."""
    sd,med,lo,hi,held=curve;sd=sd-s0
    ax.fill_between(sd,lo,hi,color=DRAG_BLUE,alpha=.18,lw=0)
    ax.plot(sd,med,color=DRAG_BLUE,lw=.85,ls=(0,(1,1.3)))
    ax.plot(sd,np.where(held,med,np.nan),color=DRAG_BLUE,lw=.85)


def branch_spans(path):
    """(first, last + 1) index pairs of the string's branches, joined in the figure string by a NaN gap."""
    finite=np.isfinite(np.array(path['F'],dtype=float))
    edges=np.flatnonzero(np.diff(np.r_[0,finite.astype(int),0]))
    return list(zip(edges[::2],edges[1::2]))


def branched_profiles(t,d,y,spans):
    """One column of sub-panels per branch (8C3U: 1 -> 2 and 1 -> 3, both from state 1), each from s = 0 at the shared
    state, with shared y axes and widths in proportion to the branch lengths (one CV-bin unit is equally wide)."""
    path=d['path'];s=np.array(path['s'],dtype=float);v=np.array(path['F'],dtype=float)
    energy=dict(np.load(BASE/'energetics'/t/'path_profile.npz'))
    for field in ('s','xy'):
        assert np.allclose(energy[field],np.asarray(path[field]),equal_nan=True)
    steps=d['route']['steps'];X0,PW,GAP=202,91,8
    L=[s[b-1]-s[a] for a,b in spans];pad=.045*sum(L)
    widths=[(PW-GAP*(len(spans)-1))*(l+2*pad)/sum(l2+2*pad for l2 in L) for l in L]
    rows=[(3,56,None,r'$F_\theta$'),(69,36,'lig_lj',r'$E_{\rm LJ}$'),(115,36,'lig_strain',r'$E_{\rm BA}$'),
          (161,36,'drag',r'$\Delta U$')]
    curves=drag_curves(t,d)
    cols=[];x=X0
    for k,((a,b),w) in enumerate(zip(spans,widths)):
        s0,s1=s[a],s[b-1];col=[]
        for dy,h,field,lab in rows:
            ax=axes(x,y+dy,w,h);col.append(ax)
            if field is None:
                for p0,p1,_ in path['plateaus']:
                    if p1>s0 and p0<s1:ax.axvspan(max(p0,s0)-s0,min(p1,s1)-s0,color='#ecdfb4',lw=0)
                ax.plot(s[a:b]-s0,v[a:b],color=INK,lw=1)
                marks={kk:sk-s0 for kk,sk in path['at'].items() if s0-1e-6<=sk<=s1+1e-6}
                if not any(kk.startswith('S') and abs(m)<.5 for kk,m in marks.items()):
                    marks[f"S{steps[k]['from']}"]=0.0  # the shared start state opens every branch
                for kk,m in marks.items():
                    mark(ax,m,np.interp(m,s[a:b]-s0,v[a:b])+(.35 if kk.startswith('T') else 0),kk,8.5)
                ax.text(.5,1.02,rf"${steps[k]['from']}\to{steps[k]['to']}$",ha='center',va='bottom',fontsize=8,transform=ax.transAxes)
            elif field=='drag':
                draw_drag(ax,curves[k],s0)
            else:
                med,lo,hi,_=zeroed_kcal(v,*[energy[field+suf] for suf in ('_med','_q1','_q3')])
                es=energy['s'][a:b]-s0
                ax.fill_between(es,lo[a:b],hi[a:b],color='#d9c9a0',alpha=.7,lw=0)
                ax.plot(es,med[a:b],color=GOLD,lw=.85)
                if np.nanmax(np.abs(np.r_[lo,hi]))>1e4/KJ_PER_KCAL:ax.set_yscale('symlog',linthresh=100/KJ_PER_KCAL)
            ax.set_xlim(-pad,s1-s0+pad)
            ax.xaxis.set_major_locator(MaxNLocator(3 if w>40 else 2,steps=[1,2,5,10]))
            ax.spines[['top','right']].set_visible(False)
        for ax in col[:-1]:ax.tick_params(labelbottom=False)
        cols.append(col);x+=w+GAP
    for r,(dy,h,field,lab) in enumerate(rows):
        axs=[c[r] for c in cols]
        if field is None:lim=(-.8,np.nanmax(v)+1.1)
        else:lim=(min(a_.get_ylim()[0] for a_ in axs),max(a_.get_ylim()[1] for a_ in axs))
        for k,a_ in enumerate(axs):
            a_.set_ylim(*lim);a_.yaxis.set_major_locator(MaxNLocator(2))
            if k:a_.tick_params(labelleft=False)
        if field is None:axs[0].set_ylabel(lab,labelpad=4)
        else:
            axs[0].set_ylabel(lab,labelpad=3,fontsize=9)  # kcal/mol, stated in the caption
            axs[0].yaxis.set_label_coords(-.27*PW/widths[0],.5)
    txt(X0+PW/2,y+161+36+20,r'$s$ (CV-bin units, from state 1)',ha='center',fontsize=9)


def profiles(t,d,y):
    path=d['path'];s=np.array(path['s']);v=np.array(path['F']);finite=np.isfinite(v)
    spans=branch_spans(path)
    if len(spans)>1:
        return branched_profiles(t,d,y,spans)
    branched = t == TARGETS[1]
    prof=axes(202,y+3,91,56 if branched else 40)
    for a,b,_ in path['plateaus']:prof.axvspan(a,b,color='#ecdfb4',lw=0)
    prof.plot(s,v,color=INK,lw=1)
    for k,sk in path['at'].items():
        mark(prof,sk,np.interp(sk,s[finite],v[finite])+(.35 if k.startswith('T') else 0),k,8.5)
    prof.set_ylim(-.8,np.nanmax(v)+1.1)
    prof.set_ylabel(r'$F_\theta$',labelpad=4)
    if t==TARGETS[1]:
        cut=np.where(~finite)[0][0]
        for i,j,st in [(0,cut,r'$1\to2$'),(cut+1,len(s),r'$1\to3$')]:
            prof.text(np.nanmean(s[i:j]),np.nanmax(v)+.7,st,ha='center',fontsize=8)
    energy=dict(np.load(BASE/'energetics'/t/'path_profile.npz'))
    for field in ('s','xy'):
        assert np.allclose(energy[field],np.asarray(path[field]),equal_nan=True)
    aa=[prof]
    for dy,field,lab in [(69 if branched else 53,'lig_lj',r'$E_{\rm LJ}$'),
                         (120 if branched else 93,'lig_strain',r'$E_{\rm BA}$')]:
        ax=axes(202,y+dy,91,40 if branched else 29);aa.append(ax)
        med,lo,hi,_=zeroed_kcal(v,*[energy[field+suf] for suf in ('_med','_q1','_q3')])
        ax.fill_between(energy['s'],lo,hi,color='#d9c9a0',alpha=.7,lw=0)
        ax.plot(energy['s'],med,color=GOLD,lw=.85)
        if np.nanmax(np.abs(np.r_[lo,hi]))>1e4/KJ_PER_KCAL:ax.set_yscale('symlog',linthresh=100/KJ_PER_KCAL)
        ax.set_ylabel(lab,labelpad=3,fontsize=9)  # kcal/mol, stated in the caption
        ax.yaxis.set_label_coords(-.27, .5)
    ax=axes(202,y+133,91,29);aa.append(ax)
    curves=drag_curves(t,d)
    for c in curves:draw_drag(ax,c,0.)
    ax.set_ylabel(r'$\Delta U$',labelpad=3,fontsize=9)
    ax.yaxis.set_label_coords(-.27,.5)
    # The energy and probability panels use the same path coordinate and limits.
    for ax in aa:
        ax.set_xlim(prof.get_xlim());ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.yaxis.set_major_locator(MaxNLocator(2));ax.spines[['top','right']].set_visible(False)
    for ax in aa[:-1]:ax.tick_params(labelbottom=False)
    aa[-1].set_xlabel(r'$s$ (CV-bin units)',labelpad=3,fontsize=9)

def inset(t,k,x,y):
    height = 60 if t == TARGETS[1] else 69
    d=json.loads((BASE/'insets'/f'path_{t}_{k}.json').read_text())
    img=plt.imread(BASE/'insets'/d['png']);ih,iw=img.shape[:2]
    ax=axes(x,y,92,height);ax.imshow(img);ax.axis('off')
    halo=[pe.withStroke(linewidth=1.7,foreground='white')]
    for a in d['arrows']:
        if np.linalg.norm(np.array(a['to'])-a['from'])<.07*iw:continue
        ax.add_patch(FancyArrowPatch(a['from'],a['to'],arrowstyle='-|>',
            connectionstyle=f"arc3,rad={a.get('rad',0)}",lw=1.1,color=ARROW,mutation_scale=7,zorder=5))
    draw_arcs(ax,d,iw,halo,8.5)
    for line,dist in zip(d['lines'],d['notes']['contact_line_distances_A']):
        aa,bb=np.array(line['from']),np.array(line['to'])
        ax.plot([aa[0],bb[0]],[aa[1],bb[1]],ls=(0,(2,2)),lw=.5,color=RED if dist<2.2 else GREEN)
    anchors=sorted([(s[4:],xy) for s,xy in d['anchors'].items() if s.startswith('res:')],key=lambda q:q[1][0])
    for i,(name,xy) in enumerate(anchors):
        ax.annotate(name,xy=xy,xytext=(.02 if i==0 else .98,.86 if i==0 else .15),
            textcoords='axes fraction',ha='left' if i==0 else 'right',va='center',fontsize=8.5,
            arrowprops=dict(arrowstyle='-',lw=.45,color=GREEN),path_effects=halo)
    bar=2*d['px_per_A'];ax.plot([.04*iw,.04*iw+bar],[.93*ih,.93*ih],color=INK,lw=1)
    ax.text(.04*iw+bar/2,.93*ih-8,r'2 $\mathrm{\AA}$',ha='center',va='bottom',fontsize=8,path_effects=halo)
    title=('State ' if k.startswith('S') else 'Ridge ')+label(k)
    txt(x+46,y-20,title,ha='center',fontsize=10)
    stereo=geometry[t]['states'][k]['stereocenters']
    if stereo:
        c=stereo[0];wrong=not c['same_orientation_as_ccd']
        txt(x+46,y-8,c['atom']+': '+c['rdkit_CIP'],ha='center',fontsize=9,color=RED if wrong else GREEN)
    m=d['notes']['metrics']
    if m:
        shift=m['centroid_shift_A'];ds=f'{shift:.2f}' if shift<.1 else f'{shift:.1f}'
        metric=rf"${m['rotation_degrees']:.0f}^\circ\,/\,{ds}\,/\,{m['internal_rmsd_A']:.2f}$"
    else:metric='Overlay reference'
    txt(x+46,y+height+5,metric,ha='center',va='top',fontsize=9,color=GOLD if m else INK)

def arrow(p,q,red=False,dashed=False,st=''):
    fig.add_artist(FancyArrowPatch((p[0]/W,1-p[1]/H),(q[0]/W,1-q[1]/H),
        transform=fig.transFigure,arrowstyle='-|>',mutation_scale=8,lw=.9,
        color=RED if red else INK,linestyle=(0,(3,2)) if dashed else '-',
        connectionstyle='arc3,rad=0'))
    if st:txt((p[0]+q[0])/2,(p[1]+q[1])/2-22,st,ha='center',fontsize=8,color=RED if red else INK)

txt(89,9,'Free-energy surface',ha='center',fontsize=11)
txt(247,9,'Path profiles',ha='center',fontsize=11)
txt(453,9,'Pocket-aligned structures',ha='center',fontsize=11)
txt(453,25,r'$\theta\ ({}^\circ)\,/\,d\ (\mathrm{\AA})\,/\,\rho\ (\mathrm{\AA})$',ha='center',fontsize=9)
for row,(t,y,name) in enumerate(zip(TARGETS,[48,262,520],['8A3A--KYR','8C3U--T9C','8CJG--UV3'])):
    d=json.loads((BASE/'landscapes'/f'{t}.json').read_text());a=dict(np.load(BASE/'landscapes'/f'{t}.npz'))
    txt(4,y-29,rf'\textbf{{{chr(65+row)}}}  {name}',fontsize=11)
    landscape(t,d,a,y);profiles(t,d,y)
    if row==1:
        positions={'S1':(309,y+66),'T1-2-0':(407,y-1),'S2':(505,y-1),
                   'T1-3-0':(407,y+105),'S3':(505,y+105)}
        arrow((386,y+77),(421,y+33),red=True)
        arrow((487,y+23),(515,y+23))
        arrow((386,y+121),(421,y+133))
        arrow((487,y+129),(515,y+129),red=True)
    else:
        positions=dict(zip(d['route']['order'],[(309,y+25),(407,y+25),(505,y+25)]))
        arrow((387,y+45),(421,y+45),red=row==2,dashed=row==0,st='gap' if row==0 else '')
        if row==2:arrow((487,y+45),(519,y+45),st='')
        if row==0:txt(551,y+120,'vs. state 1; no path',ha='center',fontsize=8.5)
    for k,(x,sy) in positions.items():inset(t,k,x,sy)
# Extra room below the final shared path-coordinate label.
fig.set_size_inches(W/72, H/72)
OUT.mkdir(exist_ok=True)
out=OUT/'fig_cell_rnp_combined.pdf'
fig.savefig(out,dpi=300)
print('wrote', out)
