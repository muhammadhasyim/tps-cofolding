#!/usr/bin/env python3
"""Draw three RNP figures from saved landscapes and unchanged pocket renders.

No simulation, coordinate relaxation, or network access is performed.
"""
from pathlib import Path
import json
import argparse
import hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch
from matplotlib import patheffects as pe
from energy_zero import KJ_PER_KCAL, zeroed_kcal

ROOT = Path(__file__).resolve().parents[2]
INK = '#26332a'
RED = '#b3261e'
GOLD = '#8a6418'
GREEN = '#66876a'
TARGETS = ['rnp_8a3a_kyr', 'rnp_8c3u_t9c', 'rnp_8cjg_uv3']


def style():
    plt.rcParams.update({'font.family':'serif','font.serif':['CMU Serif'],
        'mathtext.fontset':'cm','axes.unicode_minus':False,'font.size':8,
        'axes.linewidth':.6,'xtick.major.width':.6,'ytick.major.width':.6,
        'xtick.major.size':2.5,'ytick.major.size':2.5,'text.color':INK,
        'axes.labelcolor':INK,'axes.edgecolor':INK,'xtick.color':INK,
        'ytick.color':INK,'pdf.fonttype':42})


def label(k):
    return {'S1':'1','S2':'2','S3':'3','S4':'3','T1-2-0':r'$\ddagger_{12}$',
            'T1-3-0':r'$\ddagger_{13}$'}[k]


def mark(ax, x, y, k):
    state=k.startswith('S')
    ax.text(x,y,label(k),ha='center',va='center',fontsize=9,
        color=INK if state else RED,zorder=8,
        bbox=dict(boxstyle='circle,pad=.14' if state else 'round,pad=.06',
                  fc='white',ec=INK if state else 'none',lw=.6,alpha=.95))


def plots(fig,F,t,data,arrays,H):
    ax=fig.add_axes(F(.55,H-2.28,2.55,1.62))
    prof=fig.add_axes(F(4.0,H-2.28,2.55,1.62))
    fig.text(.02/6.75,(H-.19)/H,'A',fontsize=11,fontweight='bold',va='top')
    fig.text(3.48/6.75,(H-.19)/H,'B',fontsize=11,fontweight='bold',va='top')
    fig.text(.55/6.75,(H-.22)/H,'Model landscape',fontsize=9,va='top')
    fig.text(4.0/6.75,(H-.22)/H,'Probability along the string',fontsize=9,va='top')
    xx,yy=arrays['xe'],arrays['ye'];z=arrays['F']
    xc,yc=(xx[1:]+xx[:-1])/2,(yy[1:]+yy[:-1])/2
    cap=30 if np.nanmax(z)>20 else 16
    cmap=LinearSegmentedColormap.from_list('rnp',['#24305a','#3f5a92','#5f8fa8','#8dba8f','#c9dcaa','#f1efd9'])
    cf=ax.contourf(xc,yc,np.minimum(z,cap).T,levels=np.linspace(0,cap,65),cmap=cmap)
    cf.set_rasterized(True)
    ax.contour(xc,yc,z.T,levels=np.arange(2,cap,2),colors='white',linewidths=.3,alpha=.65)
    path=data['path'];p=np.array(path['xy']);s=np.array(path['s']);v=np.array(path['F'])
    ax.plot(p[:,0],p[:,1],color='white',lw=2.5)
    ax.plot(p[:,0],p[:,1],color=INK,lw=.8)
    for k in data['route']['order']:
        xy=data['marks'][k]['xy']
        # KYR's two nearly coincident marks need separated labels, with leaders.
        if t==TARGETS[0] and k in ('S1','S2'):
            offset=(.08,.85) if k=='S1' else (-.07,.85)
            dest=np.array(xy)+offset
            ax.plot([xy[0],dest[0]],[xy[1],dest[1]],color=INK,lw=.5)
            mark(ax,*dest,k)
        else:mark(ax,*xy,k)
    ax.set_xlabel('SuCOS to the training ligand',labelpad=2)
    ax.set_ylabel('ligand RMSD to crystal (Å)',labelpad=3)
    ii,jj=np.nonzero(np.isfinite(z))
    for setter,lo,hi in [(ax.set_xlim,xx[ii.min()],xx[ii.max()+1]),
                         (ax.set_ylim,yy[jj.min()],yy[jj.max()+1])]:
        pad=.10*(hi-lo)
        setter(lo-pad,hi+pad)
    ax.tick_params(labelsize=8)
    cax=fig.add_axes(F(2.05,H-.49,1.05,.045))
    cb=fig.colorbar(cf,cax=cax,orientation='horizontal',ticks=[0,cap/2,cap])
    cb.ax.tick_params(labelsize=7,length=2,pad=1,top=True,labeltop=True,bottom=False,labelbottom=False)
    fig.text(1.98/6.75,(H-.46)/H,r'$-\ln p$',ha='right',va='center',fontsize=8)
    for a,b,_ in path['plateaus']:prof.axvspan(a,b,color='#ecdfb4',lw=0)
    prof.plot(s,v,color=INK,lw=1.2)
    finite=np.isfinite(v)
    for k,sk in path['at'].items():
        vk=np.interp(sk,s[finite],v[finite])
        mark(prof,sk,vk+(.35 if k.startswith('T') else 0),k)
    prof.set_ylim(-.8,np.nanmax(v)+1.1)
    prof.set_xlabel('string position (CV-bin units)',labelpad=2)
    prof.set_ylabel(r'$-\ln p$',labelpad=3)
    prof.spines[['top','right']].set_visible(False)
    # The two T9C profiles are separate branches rooted at state 1.
    if t==TARGETS[1]:
        breaks=np.where(~finite)[0]
        if len(breaks):
            cut=breaks[0]
            for i,j,txt in [(0,cut,'1 → 2'),(cut+1,len(s),'1 → 3')]:
                prof.text(np.nanmean(s[i:j]),np.nanmax(v)+.83,txt,ha='center',fontsize=8)
    return ax,prof


def inset(fig,F,base,t,k,x,y,w,h,geometry):
    d=json.loads((base/'insets'/f'path_{t}_{k}.json').read_text())
    img=plt.imread(base/'insets'/d['png']);ih,iw=img.shape[:2]
    # Reserve a header and a separate metric line; keep text off the molecule.
    ax=fig.add_axes(F(x,y,w,h-.12));ax.imshow(img);ax.axis('off')
    halo=[pe.withStroke(linewidth=1.7,foreground='white')]
    for a in d['arrows']:
        if np.linalg.norm(np.array(a['to'])-a['from'])<.07*iw:continue
        ax.add_patch(FancyArrowPatch(a['from'],a['to'],arrowstyle='-|>',
            connectionstyle=f"arc3,rad={a.get('rad',0)}",lw=1.1,color=GOLD,mutation_scale=8,zorder=5))
    for line,dist in zip(d['lines'],d['notes']['contact_line_distances_A']):
        aa,bb=np.array(line['from']),np.array(line['to'])
        ax.plot([aa[0],bb[0]],[aa[1],bb[1]],ls=(0,(2,2)),lw=.55,color=RED if dist<2.2 else GREEN)
    anchors=sorted([(s[4:],xy) for s,xy in d['anchors'].items() if s.startswith('res:')],key=lambda q:q[1][0])
    for i,(name,xy) in enumerate(anchors):
        ax.annotate(name,xy=xy,xytext=(.02 if i==0 else .98,.80 if i==0 else .20),
            textcoords='axes fraction',ha='left' if i==0 else 'right',va='center',fontsize=8,
            arrowprops=dict(arrowstyle='-',lw=.5,color=GREEN),path_effects=halo)
    bar=2*d['px_per_A']
    ax.plot([.04*iw,.04*iw+bar],[.9*ih,.9*ih],color=INK,lw=1.2)
    ax.text(.04*iw+bar/2,.9*ih-8,'2 Å',ha='center',va='bottom',fontsize=7,path_effects=halo)
    stereo=geometry[t]['states'][k]['stereocenters']
    title=('State '+label(k)) if k.startswith('S') else ('Ridge '+label(k))
    fig.text((x+w/2)/6.75,(y+h+.14)/fig.get_figheight(),title,ha='center',fontsize=9)
    if stereo:
        c=stereo[0];wrong=not c['same_orientation_as_ccd']
        fig.text((x+w/2)/6.75,(y+h-.03)/fig.get_figheight(),
            c['atom']+': '+c['rdkit_CIP']+('  (reference: S)' if wrong else ''),
            ha='center',fontsize=7.5,color=RED if wrong else GREEN)
    m=d['notes']['metrics']
    if m:
        shift=m['centroid_shift_A'];ds=f'{shift:.2f}' if shift<.1 else f'{shift:.1f}'
        metric=rf"$\theta={m['rotation_degrees']:.0f}^\circ,\quad d={ds}\,\mathrm{{\AA}}$"
        metric+='\n'+rf"$\rho={m['internal_rmsd_A']:.2f}\,\mathrm{{\AA}}$"
    else:metric='Overlay reference'
    fig.text((x+w/2)/6.75,(y-.04)/fig.get_figheight(),metric,ha='center',va='top',fontsize=8,color=GOLD if m else INK)
    return ax


def energy_plots(fig,F,t,data,H,energy_root):
    """Conditional force-field scores of the saved geometries, never -ln p."""
    folder=energy_root/t
    profile=dict(np.load(folder/'path_profile.npz'))
    for name in ('s','xy'):
        if not np.allclose(profile[name],np.asarray(data['path'][name]),equal_nan=True):
            raise ValueError(f'{t}: energy profile does not match the displayed path')
    fig.text(.02/6.75,(H-2.73)/H,'C',fontsize=11,fontweight='bold',va='top')
    fig.text(.55/6.75,(H-2.73)/H,
             r'ff14SB / GAFF 2.11 / AM1-BCC · vacuum · median [IQR], $n\geq5$',
             fontsize=7,va='top')
    for x,field,title,ylabel in [(.55,'lig_lj','Ligand–protein interaction','Lennard-Jones (kcal/mol)'),
                               (4.0,'lig_strain','Ligand internal geometry','bond + angle (kcal/mol)')]:
        ax=fig.add_axes(F(x,H-3.90,2.55,.87))
        s=profile['s'];median,lo,hi,_=zeroed_kcal(data['path']['F'],*[profile[field+suf] for suf in ('_med','_q1','_q3')])
        if np.isfinite(median).sum()<5:
            raise ValueError(f'{t}: insufficient support for {field}')
        ax.plot(s,median,color=GOLD,lw=1)
        ax.fill_between(s,lo,hi,color='#d9c9a0',alpha=.7,lw=0)
        if np.nanmax(np.abs(np.r_[lo,hi]))>1e4/KJ_PER_KCAL:
            ax.set_yscale('symlog',linthresh=100/KJ_PER_KCAL)
        ax.set_xlabel('string position (CV-bin units)',labelpad=1,fontsize=7)
        ax.set_ylabel(ylabel,labelpad=2,fontsize=7)
        ax.set_title(title,fontsize=8,pad=2)
        ax.tick_params(labelsize=7,pad=1)
        ax.spines[['top','right']].set_visible(False)


def draw(t,base,out,geometry,energy_root=None):
    data=json.loads((base/'landscapes'/f'{t}.json').read_text())
    arrays=dict(np.load(base/'landscapes'/f'{t}.npz'))
    branched=t==TARGETS[1];H=7.5 if branched else 5.55
    have_energy=energy_root is not None
    if have_energy:H+=1.65
    fig=plt.figure(figsize=(6.75,H));F=lambda x,y,w,h:[x/6.75,y/H,w/6.75,h/H]
    plots(fig,F,t,data,arrays,H)
    if have_energy:energy_plots(fig,F,t,data,H,energy_root)
    cy=H-2.75-(1.65 if have_energy else 0)
    fig.text(.02/6.75,cy/H,'D' if have_energy else 'C',fontsize=11,fontweight='bold',va='top')
    fig.text(.28/6.75,cy/H,'Pocket-aligned structures',fontsize=9,va='top')
    if branched:
        positions={'S1':(.10,2.05),'T1-2-0':(2.37,2.94),'S2':(4.64,2.94),
                   'T1-3-0':(2.37,.82),'S3':(4.64,.82)}
        iw,ih=1.95,1.36
    else:
        positions=dict(zip(data['route']['order'],[(.10,.87),(2.37,.87),(4.64,.87)]))
        iw,ih=1.95,1.48
    for k,(x,y) in positions.items():inset(fig,F,base,t,k,x,y,iw,ih,geometry)
    def arrow(a,b,p,q,txt='',dashed=False):
        sa,sb=[geometry[t]['states'][k]['stereocenters'] for k in (a,b)]
        wrong=[s['rdkit_CIP'] for s in sa]!=[s['rdkit_CIP'] for s in sb]
        color=RED if wrong else INK
        fig.add_artist(FancyArrowPatch((p[0]/6.75,p[1]/H),(q[0]/6.75,q[1]/H),
            transform=fig.transFigure,arrowstyle='-|>',mutation_scale=11,lw=1.2,
            color=color,linestyle=(0,(3,2)) if dashed else '-',
            connectionstyle='arc3,rad=.12' if abs(p[1]-q[1])>.1 else 'arc3,rad=0'))
        if txt:fig.text((p[0]+q[0])/2/6.75,((p[1]+q[1])/2+.14)/H,txt,ha='center',fontsize=7,color=color)
    if t==TARGETS[0]:
        arrow('S1','S2',(1.80,1.88),(2.61,1.88),'gap',True)
        fig.text(5.62/6.75,.48/H,'Compared with state 1; no path',ha='center',fontsize=7)
        note='1 → 2: ligand nearly fixed; Phe77 exchanges equivalent ring-atom positions.\nThe unsampled CV gap does not establish a physical barrier.'
    elif branched:
        arrow('S1','T1-2-0',(1.85,3.25),(2.63,3.82))
        arrow('T1-2-0','S2',(4.08,3.87),(4.90,3.87))
        arrow('S1','T1-3-0',(1.85,2.37),(2.63,1.75))
        arrow('T1-3-0','S3',(4.08,1.73),(4.90,1.73))
        note='Red arrows change stereoisomer (R to S), not only conformation.\nLarge translations and internal deformations coexist in these selected structures.'
    else:
        arrow('S1','T1-2-0',(1.80,1.88),(2.61,1.88),'R → S')
        arrow('T1-2-0','S2',(4.08,1.88),(4.90,1.88),'S → S')
        note='State 1 is close to the crystal, but has the wrong handedness.\nThe projected ridge does not establish a physical transition pathway.'
    fig.text(.20/6.75,.13/H,note,fontsize=8,ha='left',va='bottom',linespacing=1.35)
    name='fig_case_'+t
    fig.savefig(out/(name+'.pdf'),dpi=300)
    fig.savefig(out/(name+'.png'),dpi=180)
    plt.close(fig)
    return {'file':name+'.pdf','width_inches':6.75,'height_inches':H,
            'states':data['route']['order'],'source_coordinates_changed':False,
            'energetics':str(energy_root/t/'path_profile.npz') if have_energy else None}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,default=ROOT/'scripts/case_figures/data/rnp_ligands')
    ap.add_argument('--out',type=Path,default=ROOT/'figures')
    ap.add_argument('--energetics',type=Path,default=None,help='Directory of completed, frozen AMBER/GAFF pathway profiles')
    a=ap.parse_args();a.out.mkdir(exist_ok=True,parents=True);style()
    bundled_energy=a.data/'energetics'
    if a.energetics is None and bundled_energy.is_dir():a.energetics=bundled_energy
    geometry=json.loads((a.data/'geometry.json').read_text())
    records=[draw(t,a.data,a.out,geometry,a.energetics) for t in TARGETS]
    for r in records:r['sha256']=hashlib.sha256((a.out/r['file']).read_bytes()).hexdigest()
    (a.out/'rnp_separate_layout.json').write_text(json.dumps(records,indent=2)+'\n')


if __name__=='__main__':main()
