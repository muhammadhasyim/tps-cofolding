"""Matched shooting episodes and early/late terminal coverage."""
import json
import numpy as np
import matplotlib.pyplot as plt
from core import log_density
from palette import TPS, OPES, tint
from display_sampling import trace_indices, EARLY_MARKERS, LATE_MARKERS


def first_barrier_passage(values, accepted, stop, basin_edge=1., barrier_edge=.4):
    """First accepted barrier visit bracketed by opposite basin observations.

    Basin observations are accepted states with |s| >= basin_edge. This is an
    illustrative event selector, not an estimator of transition frequencies.
    """
    visits=np.flatnonzero(accepted[:stop] & (abs(values[:stop])<barrier_edge))
    for middle in visits:
        before=np.flatnonzero(accepted[:middle] & (abs(values[:middle])>=basin_edge))
        after=np.flatnonzero(accepted[middle+1:stop] & (abs(values[middle+1:stop])>=basin_edge))+middle+1
        if len(before) and len(after) and values[before[-1]]*values[after[0]]<0:
            return np.array([before[-1],middle,after[0]],dtype=int)
    raise ValueError('No barrier passage in the configured initial interval')


def draw_trace_panels(c,out,figdir,op,save,metadata_dir=None,width=3.12,layout=None):
    cfg=c['tps_opes_illustration'];w=cfg['walker_index'];r0=cfg['start_round'];r1=cfg['stop_round']
    early_count=c.get('trace_early_rounds',2048)
    s=op['sigma'];L=len(s)-1;progress=np.arange(L+1)/L
    if 'tps_paths_file' in c:
        base={'paths':np.load(out/c['tps_paths_file'],mmap_mode='r')}
    else:
        with np.load(out/'unbiased_tps.npz') as base_file:
            base={'paths':base_file['paths']}
    biased=np.load(out/'opes_paths.npy',mmap_mode='r')
    late_start=r1-c['comparison_late_rounds'];early_stop=min(r0+early_count,late_start)
    rr=first_barrier_passage(biased[:,w,-1],op['accepted'][:,w],early_stop)
    episode=np.arange(rr[0],rr[-1]+1)
    windows=[(r0,early_stop),(late_start,r1)]
    shown=np.concatenate([np.arange(a,b) for a,b in windows])
    extent=max(np.max(np.abs(hist[r0:r1,w,-1])) for hist in [base['paths'],biased])
    extent=max(extent,max(np.max(np.abs(hist[episode,w,70:])) for hist in [base['paths'],biased]))
    limit=max(4.5,np.ceil(2*extent)/2)
    xgrid=np.linspace(-limit,limit,401)
    # Analytic noised density is a reference, not a sampler empirical marginal.
    U=-log_density(xgrid[:,None],s[None,:]);U-=U.min(axis=0)
    shades=[.48,.72,1.];markers=['s','D','v']
    bias_rounds=[0,min(128,early_stop),early_stop,r1]
    bias_high=max(.4,np.ceil(2*max(np.max(op['bias'][r]) for r in bias_rounds))/2+.1)
    serial={'trace_windows_half_open':windows,'omitted_interval_half_open':[early_stop,late_start],
            'walker_index':w,'rounds':rr.tolist(),'episode_half_open':[int(rr[0]),int(rr[-1]+1)],
            'start_round':r0,'stop_round':r1,'bias_rounds':bias_rounds,'shoot_indices':op['shoot'][rr].tolist(),
            'selection':'First accepted OPES visit to |s|<0.4 whose preceding and following accepted basin observations (|s|>=1) lie in opposite basins. All accepted paths between these observations are shown, including the starting state; TPS uses the same rounds. Three symbols mark the bracketing observations and the first barrier visit. This endpoint-selected episode is illustrative, not a frequency estimate. Both runs use identical initial states and proposal draws.',
            'barrier_interval':[-.4,.4], 'histogram_windows_half_open':windows,
            'display_sampling':{'rule':'Uniformly spaced round indices, independent of values; selected events retained separately',
                                'early_cap':EARLY_MARKERS,'late_cap':LATE_MARKERS,'all_samples_used_for_statistics':True}}
    for name,hist in [('tps',base['paths']),('opes',biased)]:
        color=TPS if name=='tps' else OPES
        pp=hist[rr,w]
        path_rounds=episode[op['accepted'][episode,w]] if name=='opes' else episode
        for r in path_rounds:
            k=int(op['shoot'][r])
            np.testing.assert_array_equal(hist[r,w,:k+1],hist[r-1,w,:k+1])
        early_values=hist[r0:early_stop,w,-1];late_values=hist[late_start:r1,w,-1]
        early_hits=int(np.sum(abs(early_values)<.4));late_hits=int(np.sum(abs(late_values)<.4))
        serial[name]={'selected_terminal':pp[:,-1].tolist(),'accepted_path_rounds':path_rounds.tolist(),
                      'selected_alpha':(op['alpha'][rr,w] if name=='opes' else np.ones(len(rr))).tolist(),
                      'early_barrier_count':early_hits,'late_barrier_count':late_hits,
                      'displayed_trace_barrier_count':early_hits+late_hits,'displayed_trace_samples':len(shown),
                      'all_rounds_barrier_count':int(np.sum(abs(hist[:c['adapt_rounds'],:,-1])<.4)),
                      'all_rounds_samples':c['adapt_rounds']*c['walkers']}
        if layout is None:
            # Supplement and earlier Figure 2 geometry (figure fractions, small type).
            fs=dict(tick=6,xlabel=7,ylabel=8,title=8,legend=6.5,small_title=7,bias_title=6,v_title=7,annot=5.0)
            fig=plt.figure(figsize=(width,3.28))
            axp=fig.add_axes([.16,.59,.61,.305]);axv=fig.add_axes([.82,.59,.16,.305],sharey=axp)
            axe=fig.add_axes([.16,.15,.30,.29],sharey=axp)
            axl=fig.add_axes([.50,.15,.27,.29],sharey=axp)
            axh=fig.add_axes([.82,.15,.16,.29],sharey=axp)
            bottom_axes=[axe,axl,axh];headroom=0
        else:
            # Figure 2 at print size: every rectangle in points from the top-left corner, type at the caption's size
            # or larger. The terminal-sample axes keep headroom above the data for the barrier count.
            # Per-panel overrides (C is narrower and shares B's y axis).
            lay={**layout,**layout.get('per_name',{}).get(name,{})}
            fs=lay['fonts'];Wp,Hp=lay['size']
            fig=plt.figure(figsize=(Wp/72,Hp/72))
            R=lambda x,y,w,h:[x/Wp,1-(y+h)/Hp,w/Wp,h/Hp]
            axp=fig.add_axes(R(*lay['paths']));axv=fig.add_axes(R(*lay['bias']),sharey=axp)
            axe=fig.add_axes(R(*lay['early']))
            axl=fig.add_axes(R(*lay['late']),sharey=axe)
            axh=fig.add_axes(R(*lay['visits']),sharey=axe)
            bottom_axes=[axe,axl,axh];headroom=lay.get('headroom',0)
        big=layout is not None
        # At print size the axes are short: ticks at +-2 only; the hatched band marks the barrier around 0.
        yticks=[-2,2] if big else [-2,0,2]
        for ax in [axp,axv,axe,axl,axh]:
            ax.set_ylim(-limit,limit+(headroom if ax in bottom_axes else 0))
            ax.set_yticks(yticks)
            ax.tick_params(labelsize=fs['tick'],pad=2,length=2)
        # C shares B's y axis (same limits): its y tick labels and y labels are left to B.
        ylabels=not big or name not in lay.get('shared_y',())
        if not ylabels:
            for ax in [axp,axe]:ax.tick_params(labelleft=False)
        for ax in [axv,axl,axh]:
            ax.tick_params(labelleft=False,left=False);ax.spines['left'].set_visible(False)
        axp.contourf(progress,xgrid,np.minimum(U,8),levels=[0,.5,1,2,4,8],cmap='viridis',alpha=.10)
        axp.contour(progress,xgrid,U,levels=[.5,1,2,4],colors='.8',linewidths=.3)
        axp.axhspan(-.4,.4,facecolor='none',hatch='////',edgecolor='.89',lw=0,zorder=0)
        axp.set(xlim=(.35,1.02),xlabel=r'Denoising progress $j/L$',ylabel=r'$x_j$' if ylabels else '')
        axp.set_xticks([.4,.7,1.]);axp.xaxis.label.set_size(fs['xlabel']);axp.yaxis.label.set_size(fs['ylabel'])
        if layout is not None:
            axp.xaxis.labelpad=2;axp.yaxis.labelpad=1
        # Every accepted state in the episode is visible; no intermediate move
        # is omitted to suggest a smoother transition than the recorded chain.
        for r in path_rounds:
            path=hist[r,w];k=int(op['shoot'][r]);a=.10+.40*(r-rr[0])/(rr[-1]-rr[0])
            axp.plot(progress,path,color=color,alpha=a,lw=.5,zorder=3)
            if k>=70:
                axp.plot(k/L,path[k],'o',ms=2.4 if big else 1.8,mfc='white',mec=tint(color,a),mew=.4,zorder=4)
        for n,(path,r) in enumerate(zip(pp,rr)):
            axp.plot(progress,path,color=color,alpha=shades[n],lw=.8+.12*n,zorder=5+n)
            axp.plot(1,path[-1],marker=markers[n],ms=4.2 if big else 3.2,mfc='white',mec=color,mew=.7 if big else .6,zorder=12,clip_on=not big)
            axe.plot(r,path[-1],marker=markers[n],ms=4.8 if big else 3.8,mfc='white',mec=color,mew=.7 if big else .6,zorder=12)
        if not big:
            axp.set_title('Accepted paths',loc='left',fontsize=fs['title'],pad=3.5)
            fig.text(.10,.972,r'$t$',va='center',fontsize=fs['legend'])
            for n,a in enumerate(shades):
                x=.18+n*.195
                fig.add_artist(plt.Line2D([x,x+.035],[.972,.972],transform=fig.transFigure,color=color,alpha=a,lw=1))
                fig.add_artist(plt.Line2D([x+.018],[.972],transform=fig.transFigure,marker=markers[n],ms=2.8,mfc='white',mec=color,mew=.5))
                fig.text(x+.045,.972,str(rr[n]),va='center',fontsize=fs['legend'])
        else:
            # The three marked rounds, on one line above the axes (points from the top-left corner).
            lx,ly,step=lay['legend']
            P=lambda x,y:(x/Wp,1-y/Hp)
            fig.text(*P(lx,ly),r'$t$',va='center',fontsize=fs['legend'])
            for n,a in enumerate(shades):
                x=lx+12+n*step
                (x0,y0),(x1,_)=P(x,ly),P(x+13,ly)
                fig.add_artist(plt.Line2D([x0,x1],[y0,y0],transform=fig.transFigure,color=color,alpha=a,lw=1.1))
                fig.add_artist(plt.Line2D([(x0+x1)/2],[y0],transform=fig.transFigure,marker=markers[n],ms=4.2,mfc='white',mec=color,mew=.7))
                fig.text(*P(x+16,ly),str(rr[n]),va='center',fontsize=fs['legend'])
        if name=='opes':
            for t,col,ls in zip(bias_rounds,['.7',tint(OPES,.45),OPES,OPES],[':','-','-','--']):
                axv.plot(op['bias'][t],op['bias_grid'],color=col,ls=ls,lw=.7)
            if not big:  # at print size the caption names the four rounds
                axv.set_title(r'$0\!\to\!%d$'%r1,fontsize=fs['bias_title'],pad=3.5,loc='right')
        else:
            axv.axvline(0,color='.4',ls=':',lw=.7)
            if not big:
                axv.set_title(r'$V=0$',fontsize=fs['v_title'],pad=3.5)
            else:
                axv.text(.5,.5,r'$V=0$',transform=axv.transAxes,rotation=90,ha='center',va='center',fontsize=fs['annot'],
                         bbox=dict(facecolor='white',edgecolor='none',pad=1))
        axv.set(xlim=(-c['opes_barrier']-.3,bias_high),xlabel=r'$V_t(s)$');axv.set_xticks([-c['opes_barrier'],0]);axv.xaxis.label.set_size(fs['xlabel'])
        if big:
            # Keep the end labels of the paths and bias axes apart: 1.0 ends at the paths axis, -12 starts at the bias axis.
            axv.xaxis.labelpad=2;axv.get_xticklabels()[0].set_ha('left')
            axp.get_xticklabels()[-1].set_ha('right')
        for ax,(a,b) in zip([axe,axl],windows):
            times=np.arange(a,b)
            if name=='opes':
                bt=np.unique(np.r_[times[::max(1,len(times)//512)],times[-1]])
                vb=np.array([np.interp(xgrid,op['bias_grid'],op['bias'][t]) for t in bt]).T
                ax.contourf(bt,xgrid,-vb,levels=np.linspace(0,c['opes_barrier'],13),cmap='Purples',alpha=.10,rasterized=True)
                ax.contour(bt,xgrid,vb,levels=np.linspace(-c['opes_barrier'],0,7)[1:-1],colors=[tint(OPES,.25)],linewidths=.3,rasterized=True)
            ax.axhspan(-.4,.4,facecolor='none',hatch='////',edgecolor='.85',lw=0,zorder=0)
            values=hist[a:b,w,-1]
            display=trace_indices(len(times),late=ax is axl)
            central=abs(values[display])<.4
            # Retain the actual early-time jumps; never connect thinned samples.
            if ax is axe:
                ax.step(times,values,where='post',color=color,alpha=.025,lw=.25,zorder=3,rasterized=True)
            ax.plot(times[display],values[display],'.',color=color,alpha=.5,ms=1.0 if ax is axe else .8,zorder=4,rasterized=True)
            ax.plot(times[display][central],values[display][central],'.',color=color,alpha=.75,ms=1.35 if ax is axe else 1.,zorder=5,rasterized=True)
            if big and lay.get('xunit'):
                # Window ends in units of xunit rounds (half-open windows: the right end is b).
                u=lay['xunit'];ax.set_xlim(a,b);ax.set_xticks([a,b]);ax.set_xticklabels([f'${a//u}$',f'${b//u}$'])
            else:
                ax.set_xlim(a,b-1);ax.set_xticks([a,b-1])
            ax.get_xticklabels()[0].set_ha('left');ax.get_xticklabels()[-1].set_ha('right')
        if ylabels:axe.set_ylabel(r'$s_L$',fontsize=fs['ylabel'])
        # A count is a descriptive property of the displayed history, including
        # repeated states after rejection. It is not an independent-sample count.
        if not big:
            axe.set_title('Terminal samples',loc='left',fontsize=fs['title'],pad=5)
            axe.text(.02,.97,r'$%d$ barrier samples'%early_hits,transform=axe.transAxes,va='top',fontsize=fs['annot'])
            fig.text(.465,.052,r'Monte Carlo round $t$',ha='center',fontsize=7)
            breaks=[(x,(.141,.159)) for x in [.473,.487]]
        else:
            axe.yaxis.labelpad=1
            axe.text(.03,.985,r'$%d$ at barrier'%early_hits,transform=axe.transAxes,va='top',fontsize=fs['annot'])
            x0=lay['early'][0];x1=lay['late'][0]+lay['late'][2];yb=lay['early'][1]+lay['early'][3]
            fig.text((x0+x1)/2/Wp,1-lay['xlabel_y']/Hp,lay.get('round_label',r'Monte Carlo round $t$'),ha='center',
                     va='baseline',fontsize=fs['xlabel'])
            gap=(lay['early'][0]+lay['early'][2]+lay['late'][0])/2
            breaks=[((gap+d)/Wp,(1-(yb+4)/Hp,1-(yb-4)/Hp)) for d in (-2.,2.)]
        for x,(y0,y1) in breaks:
            dx=.004 if not big else 1.6/Wp
            fig.add_artist(plt.Line2D([x-dx,x+dx],[y0,y1],transform=fig.transFigure,color='black',lw=.65,clip_on=False))
        axh.axhspan(-.4,.4,facecolor='none',hatch='////',edgecolor='.85',lw=0,zorder=0)
        bins=np.arange(-limit,limit+.25,.5)
        den,_=np.histogram(early_values,bins=bins,density=True)
        axh.barh((bins[:-1]+bins[1:])/2,den,height=np.diff(bins),facecolor=tint(color,.22),edgecolor=tint(color,.6),lw=.35)
        den,_=np.histogram(late_values,bins=bins,density=True)
        axh.stairs(den,bins,orientation='horizontal',color=color,lw=.7)
        axh.set(xlim=(0,.65),xlabel=r'$\widehat p(s_L)$');axh.set_xticks([.5]);axh.xaxis.label.set_size(fs['xlabel'])
        if not big:axh.set_title('Visits',fontsize=fs['small_title'],pad=5)
        if big:axh.xaxis.labelpad=2
        save(fig,name,figdir,out)
    ((metadata_dir or out)/'tps_opes_comparison.json').write_text(json.dumps(serial,indent=2)+'\n')
    return serial
