"""Compact numerical illustrations for the six algorithm side panels."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter1d
from core import log_density
from palette import TPS, OPES, COMPOSITE, BLUE, REWEIGHT, INDEPENDENT, BLUE_RAMP, tint


RASTER_DPI=600


def setup():
    plt.rcParams.update({'text.usetex':True,'font.family':'serif','font.serif':['Computer Modern Roman'],
        'text.latex.preamble':r'\usepackage{amsmath,amssymb}',
        'font.size':8,'axes.titlesize':8,'axes.labelsize':8,
        'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':6.5,
        'axes.linewidth':.55,'lines.linewidth':.95,
        'xtick.major.width':.5,'ytick.major.width':.5,
        'axes.spines.top':False,'axes.spines.right':False,
        'savefig.bbox':'tight','savefig.pad_inches':.025})


def density_estimate(x,grid,w=None,bw=.12):
    dx=grid[1]-grid[0];edges=np.r_[grid-dx/2,grid[-1]+dx/2]
    if x.ndim==1:x=x[:,None]
    if w is None:w=np.ones_like(x)
    if w.ndim==1:w=w[:,None]
    ans=np.zeros(len(grid))
    for j in range(x.shape[1]):
        h,_=np.histogram(x[:,j],bins=edges,weights=w[:,j]/w[:,j].sum())
        ans+=gaussian_filter1d(h.astype(float),bw/dx,mode='constant')/dx/x.shape[1]
    return ans


def save(fig,name,figdir,out):
    # Dense trajectory layers are rasterized (artists marked rasterized=True); dpi sets their resolution in the PDF.
    fig.savefig(figdir/f'fig_toy_algorithm_{name}.pdf',dpi=RASTER_DPI,metadata={'Creator':'Analytic-score diffusion example'})
    previews=out/'previews';previews.mkdir(exist_ok=True)
    fig.savefig(previews/f'{name}.png',dpi=240)
    plt.close(fig)


def reference_landscape(ax,sigma,limit=4.5,compact=False):
    x=np.linspace(-limit,limit,241);progress=np.arange(len(sigma))/(len(sigma)-1)
    U=-log_density(x[:,None],sigma[None,:]);U-=U.min(axis=0)
    ax.contourf(progress,x,np.minimum(U,8),levels=[0,.5,1,2,4,8],cmap='viridis',alpha=.08 if compact else .10)
    ax.contour(progress,x,U,levels=[.5,2,4] if compact else [.5,1,2,4],colors='.8',linewidths=.25 if compact else .35)


def path_axes(ax,begin=.35,limit=4.,ticks=True,sigma=None):
    if sigma is not None:reference_landscape(ax,sigma,limit)
    ax.set(xlim=(begin,1.015),ylim=(-limit,limit))
    ax.set_xticks([.4,.7,1.]);ax.set_yticks([-2,0,2])
    ax.axhline(-2,color='.88',lw=.5,ls=':');ax.axhline(2,color='.88',lw=.5,ls=':')
    if not ticks:ax.tick_params(labelbottom=False)


def make_figures(c,out,figdir):
    setup();figdir.mkdir(exist_ok=True)
    # Read compressed records once, rather than decompressing during selection.
    op=dict(np.load(out/'opes.npz'));ind=dict(np.load(out/'independent.npz'));paired=dict(np.load(out/'paired.npz'))
    events=json.loads((out/'events.json').read_text());exj=json.loads((out/'exchange_event.json').read_text())
    ev=exj['event'];summary=json.loads((out/'summary.json').read_text())
    s=op['sigma'];L=len(s)-1;xx=np.arange(L+1)/L
    start=c['adapt_rounds']+c['equilibration_rounds']
    from trace_panels import draw_trace_panels
    trace_out=out/c.get('display_comparison','long-comparison')
    trace_c=json.loads((trace_out/'config.json').read_text())
    if (trace_out/'illustration.json').exists():
        trace_c['tps_opes_illustration']=json.loads((trace_out/'illustration.json').read_text())
    else:
        trace_c['tps_opes_illustration']=c['tps_opes_illustration']
    trace_c['trace_early_rounds']=c.get('trace_early_rounds',2048)
    with np.load(trace_out/'opes.npz') as trace_file:
        trace_op={k:trace_file[k] for k in ['sigma','bias_grid','shoot','accepted','alpha']}
        trace_op['bias']=(np.load(trace_out/'opes_bias.npy',mmap_mode='r')
                          if (trace_out/'opes_bias.npy').exists() else trace_file['bias'])
    series=draw_trace_panels(trace_c,trace_out,figdir,trace_op,save)

    # Two replica lanes, with a separate narrow column for each exchange.
    strip=json.loads((out/'exchange_strip.json').read_text());attempts=strip['attempts']
    fig=plt.figure(figsize=(3.12,2.9))
    left=.085;right=.985;gap=.040;cw=(right-left-5*gap)/6
    row_h=.25;row_bottom=[.60,.26];axs=[]
    for i in range(2):
        row=[]
        for n in range(6):
            ax=fig.add_axes([left+n*(cw+gap),row_bottom[i],cw,row_h]);row.append(ax)
            reference_landscape(ax,s,4.5,compact=True)
            ax.set(xlim=(.35,1.015),ylim=(-4.5,4.5));ax.set_xticks([]);ax.set_yticks([-2,2])
            ax.tick_params(axis='y',length=1.5,pad=2,labelsize=6,labelleft=n==0)
            if n:ax.spines['left'].set_visible(False);ax.tick_params(left=False)
            for y in [-2,2]:ax.axhline(y,color='.88',lw=.4,ls=':')
            if n<5:
                rec=attempts[n]
                color=[OPES,COMPOSITE][rec['labels_before'][i]]
                ax.plot(xx,np.array(rec['before'])[i],color=color,alpha=.13,lw=.6)
                for j,move in enumerate(rec['moves']):
                    path=np.array(move['proposal'])[i];k=move['shoot'];acc=move['accepted'][i]
                    opacity=[.23,.43,.68][j]
                    ax.plot(xx,path,color=color,alpha=opacity,lw=.7,ls='-' if acc else ':')
                    ax.plot(k/L,path[k],marker='o',ms=1.9,mfc='white',mec=tint(color,opacity),mew=.4,zorder=6)
                    if not acc:ax.plot(1,path[-1],marker='x',ms=2.3,color=color,mew=.5,clip_on=False)
                ax.plot(xx,np.array(rec['pre_swap'])[i],color=color,lw=.9)
                ident=rec['labels_before'][i]
            else:
                ax.plot(xx,np.array(attempts[-1]['after'])[i],color=[OPES,COMPOSITE][attempts[-1]['labels_after'][i]],lw=.9)
                ident=attempts[-1]['labels_after'][i]
            ax.text(.5,1.03,'AB'[ident],transform=ax.transAxes,ha='center',fontsize=6.5)
            if i==0:ax.set_title(r'$%d$--$%d$'%(3*n+1,3*n+3) if n<5 else 'After',fontsize=6.5,pad=14)
        axs.append(row)
        fig.text(.01,row_bottom[i]+row_h+.025,r'$\gamma=%g$'%strip['gammas'][i],fontsize=7,ha='left',rotation=90,va='top')
    for n,rec in enumerate(attempts):
        gx=left+(n+1)*cw+n*gap+gap/2
        # Cross-lane connections encode permutation, never physical trajectory.
        for i in range(2):
            dest=1-i if rec['accepted'] else i
            ident=rec['labels_before'][i]
            fig.add_artist(ConnectionPatch((1.035,.5),(-.035,.5),
                coordsA=axs[i][n].transAxes,coordsB=axs[dest][n+1].transAxes,
                arrowstyle='->',mutation_scale=4,lw=.65,color=[OPES,COMPOSITE][ident],
                linestyle='-' if ident==0 else '--',clip_on=False))
        fig.text(gx,.20,r'$S_%d$'%(n+1),ha='center',fontsize=6.5)
        fig.text(gx,.155,r'$%.2f$'%rec['alpha'],ha='center',fontsize=6.5)
        fig.text(gx,.11,r'$\checkmark$' if rec['accepted'] else r'$\times$',ha='center',fontsize=7)
    fig.text(.5,.99,'TPS rounds',ha='center',va='top',fontsize=8)
    fig.text(.5,.035,r'Each path: $j/L=0.35\to1$; $S_n$: swap, $\alpha_n$',ha='center',fontsize=6.5)
    save(fig,'replica_moves',figdir,out)
    if (out/c['replica_ladder'].get('display_directory','replica-ladder')/'records.npz').exists():
        from replica_ladder_plot import draw_ladder
        draw_ladder(c,out,figdir,save)
    else:
        import shutil
        shutil.copy2(figdir/'fig_toy_algorithm_replica_moves.pdf',figdir/'fig_toy_algorithm_replica.pdf')

    # Deposition: the actual merge and the resulting bank update.
    de=next(z for z in events['deposits'] if z['merge_index']>=0)
    before,after=de['before'],de['after'];j=de['merge_index'];grid=np.linspace(-5,5,801)
    fig,axs=plt.subplots(2,1,figsize=(3.12,3.4),layout='constrained')
    ax=axs[0]
    for center,width,height,ls,col,lab in [
        (before['centers'][j],before['widths'][j],before['heights'][j],'--',tint(OPES,.5),'Old'),
        (de['x'],de['bandwidth'],de['height'],':',COMPOSITE,'Deposit'),
        (after['centers'][j],after['widths'][j],after['heights'][j],'-',OPES,'Merged')]:
        den=height*np.exp(-.5*((grid-center)/width)**2)/(np.sqrt(2*np.pi)*width)
        ax.plot(grid,den,ls=ls,color=col,label=lab)
    ax.set(xlim=(min(de['x'],before['centers'][j])-2,max(de['x'],before['centers'][j])+2),ylabel='Kernel weight')
    ax.legend(frameon=False,loc='upper left',fontsize=6.5);ax.set_ylim(0,1.55);ax.set_title('A recorded kernel merge',loc='left',pad=6)
    ax=axs[1]
    ax.plot(op['bias_grid'],before['P'],color=tint(OPES,.5),ls='--',label='Before')
    ax.plot(op['bias_grid'],after['P'],color=OPES,label='After')
    ax.axvline(de['x'],color=COMPOSITE,ls=':',lw=.6)
    ax.set(xlim=(-4,4),xlabel=r'Terminal CV $s$',ylabel=r'$\widehat P(s)$')
    ax.legend(frameon=False,loc='upper left');ax.set_title('Updated bank',loc='left',pad=6)
    save(fig,'deposit',figdir,out)

    # Score tempering: one common-noise pair, then its ensemble-level check.
    paths=paired['paths'];idx=int(np.argmax(np.abs(paths[0,:,-1]-paths[-1,:,-1])))
    ref=density_estimate(ind['base'],grid);hot=density_estimate(ind['hot'],grid)
    hotrw=density_estimate(ind['hot'],grid,np.exp(ind['hot_logw']))
    fig,axs=plt.subplots(2,1,figsize=(3.12,3.5),layout='constrained')
    ax=axs[0];path_axes(ax,begin=.35,limit=4.5,sigma=s)
    ax.plot(xx,paths[0,idx],color=TPS,label=r'$\gamma=1$')
    ax.plot(xx,paths[-1,idx],color=BLUE_RAMP[1],ls='--',label=r'$\gamma=0.8$')
    ax.legend(frameon=False,loc='upper right');ax.set(xlabel=r'Denoising progress $j/L$',ylabel=r'$x_j$')
    ax.set_title('The same Gaussian draws',loc='left',pad=6)
    ax=axs[1]
    for den,col,ls,lab in [(ref,TPS,'-','Base'),(hot,BLUE_RAMP[1],'--','Tempered'),(hotrw,REWEIGHT,':','Reweighted')]:
        ax.plot(grid,den,color=col,ls=ls,label=lab)
    ax.set(xlim=(-4,4),ylim=(0,.57),xlabel=r'Terminal position $x_L$',ylabel='Density')
    ax.legend(frameon=False,loc='upper center',ncol=1);ax.set_title('Path-weighted terminals',loc='left',pad=6)
    save(fig,'temper',figdir,out)

    # Reconstruction: data law vs generator, then the two reconstruction routes.
    samples=op['terminal'][start:];weights=np.exp(op['prebias'][start:])
    matched=density_estimate(ind['conditional'],grid);rw=density_estimate(samples,grid,weights)
    fig,axs=plt.subplots(2,1,figsize=(3.12,3.5),layout='constrained')
    ax=axs[0]
    for den,col,ls,lab in [(np.exp(log_density(grid)),'.5','-.','Analytic target'),
                            (matched,INDEPENDENT,'-','Matched generator'),(rw,REWEIGHT,':','Reweighted')]:
        ax.plot(grid,den,color=col,ls=ls,label=lab)
    ax.set(xlim=(-4,4),ylim=(0,.57),ylabel='Density');ax.legend(frameon=False,loc='upper center')
    ax.set_title('Terminal distribution',loc='left',pad=6)
    ax=axs[1]
    state=op['density'][-1]/float(op['Z'])+np.exp(-c['opes_barrier']/(1-1/c['opes_gamma']))
    for gg,den,col,ls,lab in [(grid,matched,INDEPENDENT,'-','Matched generator'),
                             (grid,rw,REWEIGHT,'--','Reweighted'),(op['bias_grid'],state,OPES,':','Kernel bank')]:
        F=-np.log(np.maximum(den,1e-6));F-=F.min();ax.plot(gg,F,color=col,ls=ls,label=lab)
    ax.set(xlim=(-3.5,3.5),ylim=(0,9.5),xlabel=r'Terminal CV $s=x_L$',ylabel=r'$F(s)-\min F$')
    ax.legend(frameon=False,loc='upper center');ax.set_title('Landscape reconstruction',loc='left',pad=6)
    save(fig,'reconstruct',figdir,out)

    write_tables(summary,events,ev,series,figdir)


def write_tables(summary,events,ev,series,figdir):
    rows=summary['rows'];names={'independent':'Independent base','conditional':'Matched fixed inputs',
        'opes_raw':'Frozen OPES, unweighted','opes_reweighted':'Frozen OPES, reweighted',
        'tempered_raw':r'Tempered ($\gamma=0.8$)', 'tempered_reweighted':'Tempered, path-reweighted'}
    lines=[r'\begin{tabular}{@{}lccc@{}}',r'\toprule',r'Ensemble & $\Pr(x_L>0)$ & $\langle x_L^2\rangle$ & $D_{\rm CDF}$ [resampling range] \\',r'\midrule']
    for key,z in rows.items():
        lines.append(names[key]+r' & $%.3f\pm%.3f$ & $%.3f\pm%.3f$ & $%.3f\ [%.3f,%.3f]$ \\'%(z['basin'],z['basin_se'],z['second_moment'],z['second_moment_se'],z['cdf_distance'],*z['cdf_bootstrap_interval']))
    lines.extend([r'\bottomrule',r'\end{tabular}']);(figdir/'tab_toy_checks.tex').write_text('\n'.join(lines)+'\n')
    lines=[r'\begin{tabular}{@{}rrcc@{}}',r'\toprule',r'$L$ & $\sigma_{\max}$ & $\langle x_L^2\rangle$ & $D_{\rm CDF}(p_0)$ \\',r'\midrule']
    for z in summary['sensitivity']:
        n,top=z['setting'][1:].split('_s');lines.append(r'%s & %s & $%.3f\pm%.3f$ & $%.3f$ \\'%(n,top,z['second_moment'],z['second_moment_se'],z['cdf_to_target']))
    lines.extend([r'\bottomrule',r'\end{tabular}']);(figdir/'tab_toy_sensitivity.tex').write_text('\n'.join(lines)+'\n')
    numbers={'ToyAcceptedAlpha':events['tps']['accepted']['alpha'],'ToyRejectedAlpha':events['tps']['rejected']['alpha'],
        'ToySwapAlpha':ev['alpha'],'ToyMeanWeight':summary['mean_path_weight'],'ToyMeanWeightSE':summary['mean_path_weight_se'],
        'ToyBaseMoment':rows['independent']['second_moment'],'ToyHotMoment':rows['tempered_raw']['second_moment'],
        'ToyWeightedMoment':rows['tempered_reweighted']['second_moment']}
    txt=''.join(r'\newcommand{\%s}{%.3f}'%(key,val)+'\n' for key,val in numbers.items())
    txt+=r'\newcommand{\ToySeriesFirst}{%d}'%series['rounds'][0]+'\n'
    txt+=r'\newcommand{\ToySeriesLast}{%d}'%series['rounds'][-1]+'\n'
    txt+=r'\newcommand{\ToySeriesWalker}{%d}'%(series['walker_index']+1)+'\n'
    (figdir/'toy_numbers.tex').write_text(txt)
