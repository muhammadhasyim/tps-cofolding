"""Compact base-terminal traces above a ten-rung replica-assignment diagram."""
import json
import numpy as np
import matplotlib.pyplot as plt
from core import log_density
from palette import OPES, COMPOSITE, TPS, BLUE, BLUE_RAMP, tint
from display_sampling import trace_indices, EARLY_MARKERS, LATE_MARKERS


def assignment_axes(fig,rect,f,cfg,gs,temps,W,G,w,color,biased,every=1,labelsize=7.5,titlepad=16,fonts=None,title=True,xunit=None):
    """Persistent-identity rungs; returns the highlighted identity and the displayed set."""
    # Follow persistent identities; index changes occur only at exchange times.
    n=cfg['assignment_rounds'];labels=f['labels'][:n+1].reshape(n+1,G*W)
    position=np.argsort(labels,axis=1)//W
    ax=fig.add_axes(rect);right=ax.twinx()
    for i in range(G):ax.axhline(i,color='.83',lw=.4,zorder=0)
    identities=np.arange(G)*W+w
    for identity in identities[1:]:
        ax.step(np.arange(n+1),position[:,identity],where='post',color=BLUE_RAMP[1],alpha=.06,lw=.3,rasterized=True)
    identity=int(identities[0]);ax.step(np.arange(n+1),position[:,identity],where='post',color=color,lw=.5,zorder=5,rasterized=True)
    # Local moves occur before the exchange and keep the identity on its rung.
    slots=np.argsort(labels[:-1],axis=1)[:,identity]
    accepted=f['local_accepted'][:n].reshape(n,G*W)[np.arange(n),slots]
    display=trace_indices(n);display=display[accepted[display]]
    ax.plot(display+.25,position[:-1,identity][display],'.',color=color,ms=1.,zorder=6,rasterized=True)
    ax.set(xlim=(0,n),ylim=(-.35,G-.65),xlabel=r'Frozen-bias round $t$' if biased else r'Monte Carlo round $t$')
    # Every rung keeps its grid line; with every>1 only some carry labels.
    ticks=np.arange(G)[::-1][::every][::-1]
    ax.set_yticks(ticks);ax.set_yticklabels([f'{gs[i]:.3f}' for i in ticks]);ax.set_xticks(np.linspace(0,n,5,dtype=int))
    if fonts is None:
        ax.tick_params(labelsize=labelsize,pad=2,length=2);ax.xaxis.label.set_size(8)
        ax.set_title('Replica assignments',loc='left',fontsize=8,pad=titlepad)
        ax.text(-.10,1.07,r'$\gamma_i$',transform=ax.transAxes,ha='right',va='bottom',fontsize=8.5)
        right.set_ylim(ax.get_ylim());right.set_yticks(ticks);right.set_yticklabels([f'{temps[i]:.2f}' for i in ticks])
        right.tick_params(labelsize=labelsize,pad=3,length=2);right.spines['right'].set_visible(True)
        right.text(1.16,1.07,r'$T_{\rm harm}/T_{\rm harm,0}$',transform=ax.transAxes,ha='right',va='bottom',fontsize=8.5)
        return identity,identities
    # Print-size Figure 2F: gamma_i labels the left axis; the temperature ratio heads the right tick column on the
    # title line.
    ax.tick_params(labelsize=fonts['tick'],pad=2,length=2);ax.xaxis.label.set_size(fonts['xlabel']);ax.xaxis.labelpad=2
    ax.set_ylabel(r'$\gamma_i$',fontsize=fonts['ylabel'],labelpad=2)
    if title:ax.set_title('Replica assignments',loc='left',fontsize=fonts['title'],pad=titlepad)
    if xunit:
        # Rounds in units of xunit, as in E.
        xt=np.arange(0,n+1,xunit);ax.set_xticks(xt);ax.set_xticklabels([f'${v//xunit}$' for v in xt])
        ax.set_xlabel((r'Frozen-bias round $t/%d$' if biased else r'Monte Carlo round $t/%d$')%xunit)
    right.set_ylim(ax.get_ylim());right.set_yticks(ticks);right.set_yticklabels([f'{temps[i]:.2f}' for i in ticks])
    right.tick_params(labelsize=fonts['tick'],pad=2,length=2);right.spines['right'].set_visible(True)
    fig.canvas.draw()
    edge=max(t.get_window_extent().x1 for t in right.get_yticklabels() if t.get_text())
    edge=fig.transFigure.inverted().transform((edge,0))[0]
    fig.text(edge,ax.get_position().y1+titlepad/72/fig.get_figheight(),r'$T_{\rm harm}/T_{\rm harm,0}$',ha='right',va='baseline',
             fontsize=fonts['title'])
    return identity,identities


def draw_assignment_panel(c,root,path,size=(3.1,1.62),rect=(.17,.24,.6,.53),layout=None):
    """Compact assignment-only panel (Figure 2F) from the saved ladder records. With layout (points from the
    top-left corner and print font sizes), it is drawn at its size in the composite."""
    cfg=c['replica_ladder'];out=root/cfg.get('display_directory','replica-ladder')
    with np.load(out/'records.npz') as records:
        f={key:records[key] for key in ['gammas','labels','local_accepted']}
    summary=json.loads((out/'summary.json').read_text());plan=summary['schedule']
    gs=f['gammas'];temps=np.array(plan['harmonic_temperatures']);G=len(gs);biased=summary.get('biased',False)
    color=COMPOSITE if biased else BLUE
    if layout is None:
        fig=plt.figure(figsize=size)
        assignment_axes(fig,list(rect),f,cfg,gs,temps,c['walkers'],G,cfg['display_walker'],color,biased,every=3,labelsize=6.5,titlepad=20)
        fig.savefig(path,dpi=600,metadata={'Creator':'Analytic-score diffusion example'});plt.close(fig)
        return
    Wp,Hp=layout['size'];x,y,w,h=layout['axes']
    fig=plt.figure(figsize=(Wp/72,Hp/72))
    assignment_axes(fig,[x/Wp,1-(y+h)/Hp,w/Wp,h/Hp],f,cfg,gs,temps,c['walkers'],G,cfg['display_walker'],color,biased,every=3,
                    titlepad=layout.get('titlepad',3),fonts=layout['fonts'],title=layout.get('titles',True),xunit=layout.get('xunit'))
    with plt.rc_context({'savefig.bbox':None}):
        fig.savefig(path,dpi=600,metadata={'Creator':'Analytic-score diffusion example'})
    plt.close(fig)


def draw_base_row(c,root,path,layout,metadata_dir=None):
    """Figure 2E at print size: the base replica's terminal samples under OPES plus exchange in the early and late
    windows, with exchange arrivals (circles), the selected exchange events (symbols) and the visits beside the
    reweighted reference. The same records, selection and display thinning as the 'Swaps' row of draw_ladder."""
    cfg=c['replica_ladder'];out=root/cfg.get('display_directory','replica-ladder')
    with np.load(out/'records.npz') as records:
        f={key:records[key] for key in ['terminal','control_terminal','gammas','source_for_destination','local_accepted','shoot']}
    summary=json.loads((out/'summary.json').read_text())
    W=c['walkers'];G=len(f['gammas']);R=cfg['rounds'];w=cfg['display_walker']
    early=cfg['trace_early_rounds'];late=R-cfg['trace_late_rounds']
    windows=[(0,early),(late,R)];reference=np.load(out/'matched_reference.npy').ravel()
    biased=summary.get('biased',False);reference_weights=None
    if biased:
        logw=np.load(out/'matched_reference_logweights.npy');reference_weights=np.exp(logw-logw.max())
    limit=max(4.,np.ceil(2*max(np.max(abs(f['terminal'][:,0,w])),np.max(abs(f['control_terminal'][:,w]))))/2)
    selected,paths,sources,_=exchange_events(f,out,W,G,w,early,biased)
    limit=max(limit,np.ceil(2*np.max(abs(paths[:,70:])))/2)
    markers=['s','^','D','v'];values=f['terminal'][:,0,w]
    color=COMPOSITE if biased else BLUE
    fs=layout['fonts'];Wp,Hp=layout['size'];Rr=lambda x,y,w_,h:[x/Wp,1-(y+h)/Hp,w_/Wp,h/Hp]
    fig=plt.figure(figsize=(Wp/72,Hp/72))
    if 'paths' in layout:
        # Figure 2E in the format of B and C: the four selected paths exchanged into the base replica (top left) beside
        # the base replica's frozen bias (top right), above its terminal samples.
        draw_base_paths(fig,layout,f,out,selected,paths,color,limit)
    axes=[fig.add_axes(Rr(*layout['early'])),fig.add_axes(Rr(*layout['late']))]
    side=fig.add_axes(Rr(*layout['visits']))
    side.tick_params(labelleft=False,left=False,labelsize=fs['tick'],pad=2,length=2);side.spines['left'].set_visible(False)
    for n,(ax,(a,b)) in enumerate(zip(axes,windows)):
        tt=np.arange(a,b);vv=values[a:b]
        ax.axhspan(-.4,.4,facecolor='none',hatch='////',edgecolor='.87',lw=0)
        display=trace_indices(len(tt),late=n==1)
        if n==0:
            ax.step(tt,vv,where='post',color=color,lw=.25,alpha=.025,rasterized=True)
        ax.plot(tt[display],vv[display],'.',color=color,ms=1.0 if n==0 else .8,alpha=.5,rasterized=True)
        ax.set_ylim(-limit,limit+layout.get('headroom',0));ax.set_yticks(layout.get('yticks',[-2,0,2]))
        if layout.get('xunit'):
            # Window ends in units of xunit rounds (half-open windows: the right end is b).
            u=layout['xunit'];ax.set_xlim(a,b);ax.set_xticks([a,b]);ax.set_xticklabels([f'${a//u}$',f'${b//u}$'])
        else:
            ax.set_xlim(a,b-1);ax.set_xticks([a,b-1])
        ax.tick_params(labelsize=fs['tick'],pad=2,length=2)
        ax.get_xticklabels()[0].set_ha('left');ax.get_xticklabels()[-1].set_ha('right')
        if n:ax.tick_params(left=False,labelleft=False);ax.spines['left'].set_visible(False)
    axes[0].tick_params(axis='y',pad=5)  # clear of the exchange symbols drawn on the left spine
    axes[0].set_ylabel(r'$s_L$',fontsize=fs['ylabel'],labelpad=1)
    if layout.get('titles',True):
        axes[0].set_title('Base: OPES + exchange' if biased else 'Base replica: swaps',loc='left',fontsize=fs['title'],pad=3)
    if 'paths' in layout:
        hits=int(np.sum(abs(values[:early])<.4))
        axes[0].text(.03,.985,r'$%d$ at barrier'%hits,transform=axes[0].transAxes,va='top',fontsize=fs['annot'])
    swapped=f['source_for_destination'][:early,0,w]!=w
    rr=trace_indices(early);rr=rr[swapped[rr]]
    axes[0].plot(rr,values[rr],'o',ms=1.3,mfc='white',mec=tint(color,.65),mew=.35,zorder=6,rasterized=True)
    for n,r in enumerate(selected):
        axes[0].plot(r,values[r],marker=markers[n],ms=4.8,mfc='white',mec=color,mew=.7,zorder=8,clip_on=False)
    yb=layout['early'][1]+layout['early'][3]
    gap=(layout['early'][0]+layout['early'][2]+layout['late'][0])/2
    for d in (-2.,2.):
        fig.add_artist(plt.Line2D([(gap+d-1.6)/Wp,(gap+d+1.6)/Wp],[1-(yb+4)/Hp,1-(yb-4)/Hp],
            transform=fig.transFigure,color='black',lw=.65,clip_on=False))
    bins=np.arange(-limit,limit+.25,.5)
    den,_=np.histogram(reference,bins=bins,density=True,weights=reference_weights)
    side.barh((bins[:-1]+bins[1:])/2,den,height=np.diff(bins),color='.88',edgecolor='.55',lw=.35)
    den,_=np.histogram(values[cfg['burn_in']:],bins=bins,density=True)
    side.stairs(den,bins,orientation='horizontal',color=color,lw=.6)
    side.set(ylim=(-limit,limit+layout.get('headroom',0)),xlim=(0,.65));side.set_xticks([.5])
    side.set_xlabel(r'$\widehat p(s_L)$',fontsize=fs['xlabel'],labelpad=2)
    if layout.get('titles',True):side.set_title('Visits',fontsize=fs['title'],pad=3)
    x0=layout['early'][0];x1=layout['late'][0]+layout['late'][2]
    unit=r'/%d'%layout['xunit'] if layout.get('xunit') else ''
    label=layout.get('round_label') or (r'Frozen-bias round $t%s$' if biased else r'Monte Carlo round $t%s$')%unit
    fig.text((x0+x1)/2/Wp,1-layout['xlabel_y']/Hp,label,
             ha='center',va='baseline',fontsize=fs['xlabel'])
    with plt.rc_context({'savefig.bbox':None}):
        fig.savefig(path,dpi=600,metadata={'Creator':'Analytic-score diffusion example'})
    plt.close(fig)
    record=dict(trace_windows_half_open=windows,display_slot=w,selected_rounds=selected,source_replica_slots=sources,
                selected_terminals=paths[:,-1].tolist(),histogram_rounds=[cfg['burn_in'],R],
                selection='First accepted local proposal with shoot>=70 that is exchanged into the base slot in each quarter of the early window, excluding round 0.',
                circles='Exchange arrivals among the uniformly selected early trace points; selected path events retained separately.')
    if metadata_dir is not None:
        (metadata_dir/'replica_row_illustration.json').write_text(json.dumps(record,indent=2)+'\n')
    return record


def draw_base_paths(fig,layout,f,out,selected,paths,color,limit):
    """Top half of Figure 2E, drawn like B and C: the selected paths exchanged into the base replica over the
    noised density of the model (gamma = 1), their shooting points and terminal symbols, the round legend, and the
    frozen bias of the base replica (solid) beside the other replicas' (faint)."""
    fs=layout['fonts'];Wp,Hp=layout['size'];Rr=lambda x,y,w_,h:[x/Wp,1-(y+h)/Hp,w_/Wp,h/Hp]
    sigma=np.load(out/'production_initial.npz')['sigma'];L=len(sigma)-1;progress=np.arange(L+1)/L
    axp=fig.add_axes(Rr(*layout['paths']));axv=fig.add_axes(Rr(*layout['bias']),sharey=axp)
    xgrid=np.linspace(-limit,limit,401)
    U=-log_density(xgrid[:,None],sigma[None,:]);U-=U.min(axis=0)
    axp.contourf(progress,xgrid,np.minimum(U,8),levels=[0,.5,1,2,4,8],cmap='viridis',alpha=.10)
    axp.contour(progress,xgrid,U,levels=[.5,1,2,4],colors='.8',linewidths=.3)
    axp.axhspan(-.4,.4,facecolor='none',hatch='////',edgecolor='.89',lw=0,zorder=0)
    markers=['s','^','D','v'];shades=[.4,.58,.78,1.]
    lx,ly,step=layout['legend'];P=lambda x,y:(x/Wp,1-y/Hp)
    fig.text(*P(lx,ly),r'$t$',va='center',fontsize=fs['legend'])
    # Four rounds of unequal length: the entries are packed by their measured widths (gap of `step` points).
    renderer=fig.canvas.get_renderer();x=lx+11
    for n,(r,path) in enumerate(zip(selected,paths)):
        k=int(f['shoot'][r])
        axp.plot(progress,path,color=color,alpha=shades[n],lw=.8+.12*n,zorder=5+n)
        axp.plot(k/L,path[k],'o',ms=2.4,mfc='white',mec=tint(color,shades[n]),mew=.4,zorder=9)
        axp.plot(1,path[-1],marker=markers[n],ms=4.2,mfc='white',mec=color,mew=.7,zorder=12,clip_on=False)
        (x0,y0),(x1,_)=P(x,ly),P(x+13,ly)
        fig.add_artist(plt.Line2D([x0,x1],[y0,y0],transform=fig.transFigure,color=color,alpha=shades[n],lw=1.1))
        fig.add_artist(plt.Line2D([(x0+x1)/2],[y0],transform=fig.transFigure,marker=markers[n],ms=4.2,mfc='white',mec=color,mew=.7))
        t_=fig.text(*P(x+15.5,ly),str(r),va='center',fontsize=fs['legend'])
        x+=15.5+t_.get_window_extent(renderer).width*72/fig.dpi+step
    for ax in (axp,axv):
        ax.set_ylim(-limit,limit);ax.set_yticks(layout.get('yticks',[-2,2]));ax.tick_params(labelsize=fs['tick'],pad=2,length=2)
    axp.set(xlim=(.35,1.02));axp.set_xticks([.4,.7,1.])
    axp.set_xlabel(r'Denoising progress $j/L$',fontsize=fs['xlabel'],labelpad=2)
    axp.set_ylabel(r'$x_j$',fontsize=fs['ylabel'],labelpad=1)
    axp.get_xticklabels()[-1].set_ha('right')
    B=np.load(out/'frozen_bias.npz');barrier=float(B['barrier'])
    for V in B['V'][1:]:
        axv.plot(V,B['grid'],color=tint(color,.3),lw=.4)
    axv.plot(B['V'][0],B['grid'],color=color,lw=.8)
    axv.set(xlim=(-barrier-.3,max(.4,float(B['V'].max())+.1)));axv.set_xticks([-barrier,0])
    axv.set_xticklabels([r'$%d$'%-barrier if barrier==int(barrier) else r'$%g$'%-barrier,r'$0$'])
    axv.set_xlabel(r'$V(s)$',fontsize=fs['xlabel'],labelpad=2);axv.get_xticklabels()[0].set_ha('left')
    axv.tick_params(labelleft=False,left=False);axv.spines['left'].set_visible(False)
    return axp,axv


def exchange_events(f,out,W,G,w,early,biased):
    """First accepted local proposal with shoot>=70 exchanged into the base slot in each quarter of the early window
    (round 0 excluded); returns the rounds, the paths, their source slots and the noise schedule."""
    local=np.load(out/'local_paths.npy',mmap_mode='r')
    initial=np.load(out/('production_initial.npz' if biased else 'initial.npz'))
    sigma=initial['sigma'];L=len(sigma)-1
    selected,paths,sources=[],[],[]
    edges=np.linspace(0,early,5,dtype=int)
    for a,b in zip(edges[:-1],edges[1:]):
        for r in range(max(1,a),b):
            source=int(f['source_for_destination'][r,0,w]);i,j=divmod(source,W)
            if source==w or not f['local_accepted'][r,i,j] or f['shoot'][r]<70:continue
            path=np.array(local[r,i,j]);k=int(f['shoot'][r])
            previous=(initial['paths'] if r==0 else local[r-1].reshape(G*W,L+1)[f['source_for_destination'][r-1]])
            np.testing.assert_array_equal(path[:k+1],previous[i,j,:k+1])
            assert path[-1]==f['terminal'][r,0,w]
            selected.append(r);paths.append(path);sources.append([i,j]);break
        else:raise ValueError('No accepted, visible shooting-and-swap event in early interval')
    return selected,np.array(paths),sources,sigma


def draw_ladder(c,root,figdir,save,output_name='replica',show_paths=True,metadata_dir=None,width=3.12,height=None):
    if output_name=='replica' and show_paths:
        draw_ladder(c,root,figdir,save,output_name='replica_comparison',show_paths=False,metadata_dir=metadata_dir)
    cfg=c['replica_ladder'];out=root/cfg.get('display_directory','replica-ladder')
    with np.load(out/'records.npz') as records:
        f={key:records[key] for key in ['terminal','control_terminal','gammas','source_for_destination','labels','local_accepted','shoot']}
    summary=json.loads((out/'summary.json').read_text());plan=summary['schedule']
    gs=f['gammas'];temps=np.array(plan['harmonic_temperatures']);W=c['walkers'];G=len(gs)
    R=cfg['rounds'];w=cfg['display_walker'];early=cfg['trace_early_rounds'];late=R-cfg['trace_late_rounds']
    windows=[(0,early),(late,R)];reference=np.load(out/'matched_reference.npy').ravel()
    biased=summary.get('biased',False)
    reference_weights=None
    if biased:
        logw=np.load(out/'matched_reference_logweights.npy');reference_weights=np.exp(logw-logw.max())
    limit=max(4.,np.ceil(2*max(np.max(abs(f['terminal'][:,0,w])),np.max(abs(f['control_terminal'][:,w]))))/2)
    markers=['s','^','D','v'];shades=[.28,.47,.68,1.];selected=[];paths=[];sources=[]
    if show_paths:
        selected,paths,sources,sigma=exchange_events(f,out,W,G,w,early,biased)
        L=len(sigma)-1;progress=np.arange(L+1)/L
        limit=max(limit,np.ceil(2*np.max(abs(paths[:,70:])))/2)
    fig=plt.figure(figsize=(width,height or (4.65 if show_paths else 2.9)))
    rows=[('Swaps',.505,f['terminal'][:,0,w])] if show_paths else [('No swaps',.63,f['control_terminal'][:,w]),('Swaps',.18,f['terminal'][:,0,w])]
    h=.165 if show_paths else .25
    for name,bottom,values in rows:
        color=(OPES if name=='No swaps' else COMPOSITE) if biased else (TPS if name=='No swaps' else BLUE)
        axes=[fig.add_axes([.17,bottom,.29,h]),fig.add_axes([.50,bottom,.27,h])]
        side=fig.add_axes([.82,bottom,.14,h]);side.tick_params(labelleft=False,left=False,labelsize=6,pad=2,length=2)
        side.spines['left'].set_visible(False)
        for n,(ax,(a,b)) in enumerate(zip(axes,windows)):
            tt=np.arange(a,b);vv=values[a:b]
            ax.axhspan(-.4,.4,facecolor='none',hatch='////',edgecolor='.87',lw=0)
            display=trace_indices(len(tt),late=n==1)
            if n==0:
                ax.step(tt,vv,where='post',color=color,lw=.25,alpha=.025,rasterized=True)
            ax.plot(tt[display],vv[display],'.',color=color,ms=1.0 if n==0 else .8,alpha=.5,rasterized=True)
            ax.set(xlim=(a,b-1),ylim=(-limit,limit));ax.set_xticks([a,b-1]);ax.set_yticks([-2,0,2])
            ax.tick_params(labelsize=6,pad=2,length=2)
            ax.get_xticklabels()[0].set_ha('left');ax.get_xticklabels()[-1].set_ha('right')
            if n:ax.tick_params(left=False,labelleft=False);ax.spines['left'].set_visible(False)
        axes[0].set_ylabel(r'$s_L$',fontsize=8)
        axes[0].set_title(('Base: OPES' if name=='No swaps' else 'Base: OPES + exchange') if biased else 'Base replica: '+name.lower(),loc='left',fontsize=8,pad=4)
        if name=='Swaps':
            swapped=f['source_for_destination'][:early,0,w]!=w
            rr=trace_indices(early);rr=rr[swapped[rr]]
            axes[0].plot(rr,values[rr],'o',ms=.95,mfc='white',mec=tint(color,.65),mew=.3,zorder=6,rasterized=True)
            for n,r in enumerate(selected):
                axes[0].plot(r,values[r],marker=markers[n],ms=3.6,mfc='white',mec=color,mew=.55,zorder=8,clip_on=False)
        for x in [.473,.487]:
            fig.add_artist(plt.Line2D([x-.004,x+.004],[bottom-.007,bottom+.007],
                transform=fig.transFigure,color='black',lw=.65,clip_on=False))
        bins=np.arange(-limit,limit+.25,.5)
        den,_=np.histogram(reference,bins=bins,density=True,weights=reference_weights)
        side.barh((bins[:-1]+bins[1:])/2,den,height=np.diff(bins),color='.88',edgecolor='.55',lw=.35)
        den,_=np.histogram(values[cfg['burn_in']:],bins=bins,density=True)
        side.stairs(den,bins,orientation='horizontal',color=color,lw=.6)
        side.set(ylim=(-limit,limit),xlim=(0,.65));side.set_xticks([.5]);side.set_xlabel(r'$\widehat p$',fontsize=7,labelpad=2)
        if name=='No swaps' or show_paths:side.set_title('Visits',fontsize=7,pad=4)
        fig.text(.47,bottom-(.055 if show_paths else .09),r'Frozen-bias round $t$' if biased else r'Monte Carlo round $t$',ha='center',fontsize=7)
    identity,identities=None,np.array([],dtype=int)
    if show_paths and output_name!='replica_row':
        axp=fig.add_axes([.17,.785,.60,.14])
        xgrid=np.linspace(-limit,limit,401)
        U=-log_density(xgrid[:,None],sigma[None,:]);U-=U.min(axis=0)
        axp.contourf(progress,xgrid,np.minimum(U,8),levels=[0,.5,1,2,4,8],cmap='viridis',alpha=.10)
        axp.contour(progress,xgrid,U,levels=[.5,1,2,4],colors='.78',linewidths=.3)
        for n,(r,path) in enumerate(zip(selected,paths)):
            k=int(f['shoot'][r])
            axp.plot(progress,path,color=color,alpha=shades[n],lw=.7+.15*n)
            axp.plot(k/L,path[k],'o',ms=2.3,mfc='white',mec=tint(color,shades[n]),mew=.5,zorder=8)
            axp.plot(1,path[-1],marker=markers[n],ms=3.,mfc='white',mec=color,mew=.6,zorder=10)
            x=.18+n*.145
            fig.add_artist(plt.Line2D([x,x+.035],[.98,.98],transform=fig.transFigure,color=color,alpha=shades[n],lw=1))
            fig.add_artist(plt.Line2D([x+.018],[.98],transform=fig.transFigure,marker=markers[n],ms=2.8,mfc='white',mec=color,mew=.5))
            fig.text(x+.045,.98,str(r),va='center',fontsize=6.5)
        fig.text(.10,.98,r'$t$',va='center',fontsize=6.5)
        axp.set(xlim=(.35,1.02),ylim=(-limit,limit),xlabel=r'Denoising progress $j/L$',ylabel=r'$x_j$')
        axp.set_xticks([.4,.7,1]);axp.set_yticks([-2,0,2]);axp.tick_params(labelsize=6,pad=2,length=2)
        axp.xaxis.label.set_size(7);axp.yaxis.label.set_size(8)
        axp.set_title('Early arriving paths',loc='left',fontsize=8,pad=3.5)
        identity,identities=assignment_axes(fig,[.17,.085,.60,.265],f,cfg,gs,temps,W,G,w,color,biased,titlepad=22)
    save(fig,output_name,figdir,out)
    write=dict(trace_windows_half_open=windows,display_slot=w,assignment_rounds=cfg['assignment_rounds'] if show_paths else 0,
               displayed_identities=identities.tolist() if show_paths else [],highlighted_identity=identity if show_paths else None,
               selected_rounds=selected,source_replica_slots=sources,selected_terminals=paths[:,-1].tolist() if show_paths else [],
               selection='First accepted local proposal with shoot>=70 that is exchanged into the base slot in each quarter of the early window, excluding round 0.',
               all_points_retained=False,display_sampling={'rule':'Uniformly spaced round indices; selected events retained separately',
                   'early_cap':EARLY_MARKERS,'late_cap':LATE_MARKERS,'all_samples_used_for_statistics':True},histogram_rounds=[cfg['burn_in'],R],
               circles='Exchange arrivals among the uniformly selected early trace points; selected path events retained separately.',
               dots='Accepted local updates at uniformly selected early rounds; the full assignment path is retained.')
    ((metadata_dir or out)/('illustration.json' if output_name=='replica' else output_name+'_illustration.json')).write_text(json.dumps(write,indent=2)+'\n')
    if output_name!='replica':return
    # Save the calibration and run-level results as reproducible LaTeX numbers.
    fmt=lambda v:f'{v:.3f}'
    rows=[]
    for i,(g,T,Q) in enumerate(zip(gs,temps,plan['validation_Q'])):
        K=fmt(plan['validation_adjacent_KL'][i]) if i<G-1 else r'\multicolumn{1}{c}{--}'
        A=fmt(summary['neighbor_acceptance'][i]) if i<G-1 else r'\multicolumn{1}{c}{--}'
        rows.append(f'{i} & {g:.3f} & {T:.2f} & {Q:.2f} & {K} & {A} '+r'\\')
    table=r'\begin{tabular}{rrrrrr}'+'\n'+r'\toprule $i$ & $\gamma_i$ & $T_{\rm harm}/T_{\rm harm,0}$ & $\overline Q_i$ & $K_{i,i+1}$ & $\widehat\alpha_{i,i+1}$ \\ \midrule'+'\n'+'\n'.join(rows)+'\n'+r'\bottomrule\end{tabular}'+'\n'
    (figdir/'tab_toy_ladder.tex').write_text(table)
    macros={'ToyLadderK':fmt(plan['K_star']),'ToyLadderPredicted':fmt(plan['predicted_acceptance']),
        'ToyLadderHot':fmt(gs[-1]),'ToyLadderAcceptanceLow':fmt(min(summary['neighbor_acceptance'])),
        'ToyLadderAcceptanceHigh':fmt(max(summary['neighbor_acceptance'])),
        'ToyLadderTrips':str(sum(summary['round_trips_per_identity'])),
        'ToyLadderIACT':f"{summary['exchange']['iact_basin_mean']:.2f}",
        'ToyControlIACT':f"{summary['control']['iact_basin_mean']:.2f}",
        'ToyLadderPassages':str(sum(summary['exchange']['basin_passages_per_slot'])),
        'ToyControlPassages':str(sum(summary['control']['basin_passages_per_slot']))}
    for name,key in [('Ladder','exchange'),('Control','control')]:
        for label,field in [('Basin','basin_probability'),('SE','basin_block_se'),('CDF','cdf_discrepancy')]:
            macros['Toy'+name+label]=f'{summary[key][field]:.4f}'
    if biased:
        for label,key in [('RWBasin','reweighted_basin'),('RWBasinSE','reweighted_basin_block_se'),
                          ('RWMoment','reweighted_second_moment'),('RWMomentSE','reweighted_second_moment_block_se'),
                          ('RWCDF','reweighted_cdf_discrepancy')]:
            macros['ToyLadder'+label]=f"{summary['exchange'][key]:.4f}"
    (figdir/'toy_ladder_numbers.tex').write_text('\n'.join('\\newcommand{\\'+k+'}{'+v+'}' for k,v in macros.items())+'\n')
