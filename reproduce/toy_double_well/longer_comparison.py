#!/usr/bin/env python3
"""Long matched comparison of unbiased shooting moves (TPS) and OPES MetaD on the double well.

    python longer_comparison.py [--output build] [--finite-gamma] [--save-arrays]

This is the run behind Figure 1A-C of the paper and the two occupancies quoted in its text: over the last 32,768
of 131,072 rounds, the share of terminal points on the barrier (|x_L| < 0.4) under OPES MetaD with an infinite
bias factor and a 12 kT cutoff, and under TPS. Eight walkers; every chain starts from the same eight paths and uses
the same shooting indices, the same Gaussian draws for its proposals and the same uniform numbers for its
acceptance tests, so the chains differ by the bias alone.

It writes ``longer_comparison_results.json`` (occupancies with block-bootstrap uncertainties, the barrier of the
sampler from 1,048,576 independent paths, and how much of it the final bias cancels) and
``figure1_numbers.json`` (what panels A to C of Figure 1 draw, as numbers). ``--finite-gamma`` adds the chain with
bias factor 100 of the original run, which the paper does not use. ``--save-arrays`` also writes the terminal
points, shooting indices and acceptances of every round as ``.npz``.

The original stored every path, proposal and bias of every round (about 19 GB); none of that enters a number.
Its three consistency checks against earlier, shorter runs are not repeated here.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from core import Bank, schedule, generate, propose

HERE=Path(__file__).resolve().parent
BIAS_ROUNDS=(0,128,1024,2048,32768,65536,98304)  # plus every multiple of 8192 and the last round
WINDOW=(1064,1129)  # rounds of the terminal-state trajectory in Figure 1A (half-open)


def dump(path, value):
    def encode(x):
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, np.generic): return x.item()
        raise TypeError(type(x).__name__)
    path.write_text(json.dumps(value, default=encode, indent=2, allow_nan=False)+'\n')


def run_longer(c, finite_gamma=False, progress=True):
    """TPS and OPES chains on common random numbers; returns their records in memory."""
    R=c['longer_rounds'];W=c['walkers'];s,t,nu=schedule(c);L=len(t)
    rng=np.random.default_rng(c['seed']+1)
    x0=rng.normal(0,s[0],W)
    initial,initial_e,initial_d=generate(x0,rng.normal(size=(W,L)),s,t,nu,c['eta'],0.)
    keep_bias=set(BIAS_ROUNDS)|set(range(0,R+1,8192))|{R}
    states=[]
    variants=([('gamma-100',100.)] if finite_gamma else [])+[('gamma-inf','inf')]
    for name,gamma in variants:
        cfg=dict(c,adapt_rounds=R,opes_gamma=gamma,opes_barrier=12.,
                 comparison_late_rounds=c['longer_late_rounds'])
        states.append(dict(name=name,cfg=cfg,bank=Bank(cfg),p=initial.copy(),
                           e=initial_e.copy(),d=initial_d.copy(),bias={0:np.zeros(c['grid_points'])},
                           terminal=np.zeros((R,W)),alpha=np.zeros((R,W)),accepted=np.zeros((R,W),bool),
                           delta=np.zeros((R,W)),prebias=np.zeros((R,W)),snapshots={}))
    flat=states[-1]['bank']
    assert flat.kappa==1.
    assert flat.floor==np.exp(-12.)
    p,e,d=initial.copy(),initial_e.copy(),initial_d.copy()
    terminal=np.empty((R,W));shoot=np.empty(R,int);uniform=np.empty((R,W))
    checkpoints={1024,32768,65536,98304,R}
    for r in range(R):
        k=int(rng.integers(np.count_nonzero(nu)));shoot[r]=k
        z=rng.normal(size=(W,L));u=rng.random(W);uniform[r]=u
        p,e,d=propose(p,e,d,z,k,c['pcn_correlation'],s,t,nu,c['eta'],0.)
        terminal[r]=p[:,-1]
        for st in states:
            bank=st['bank']
            pp,ep,dp=propose(st['p'],st['e'],st['d'],z,k,c['pcn_correlation'],s,t,nu,c['eta'],0.)
            np.testing.assert_array_equal(pp[:,:k+1],st['p'][:,:k+1])
            oldV=bank.bias(st['p'][:,-1]);newV=bank.bias(pp[:,-1])
            if r==0: oldV[:]=0.;newV[:]=0.
            delta=newV-oldV;alpha=np.exp(np.minimum(0.,-delta));accepted=u<alpha
            st['p'][accepted]=pp[accepted];st['e'][accepted]=ep[accepted];st['d'][accepted]=dp[accepted]
            st['terminal'][r]=st['p'][:,-1]
            st['alpha'][r]=alpha;st['accepted'][r]=accepted;st['delta'][r]=delta
            pre=bank.bias(st['p'][:,-1]) if r else np.zeros(W)
            st['prebias'][r]=pre
            bank.deposit(st['p'][:,-1],pre,r)
            if r+1 in keep_bias:st['bias'][r+1]=bank.V.copy()
            if r+1 in checkpoints:
                st['snapshots'][str(r+1)]=dict(bank.snapshot(),count=bank.count,mean=bank.mean,
                    m2=bank.m2,lo=bank.lo,hi=bank.hi)
        if progress and (r+1)%8192==0:
            print(f'Long comparison: {r+1}/{R} rounds for TPS and {len(states)} OPES chain(s)',flush=True)
    runs={'tps':dict(x0=x0,initial=initial,initial_innovations=initial_e,terminal=terminal,shoot=shoot,
                     uniform=uniform,sigma=s,alpha=np.ones((R,W)),accepted=np.ones((R,W),bool))}
    for st in states:
        run=dict(x0=x0,initial=initial,initial_innovations=initial_e,terminal=st['terminal'],alpha=st['alpha'],
                 accepted=st['accepted'],delta=st['delta'],prebias=st['prebias'],shoot=shoot,uniform=uniform,
                 sigma=s,bias_grid=st['bank'].grid,bias=st['bias'],bank_checkpoints=st['snapshots'],cfg=st['cfg'])
        # Accepted landmarks of the display walker, with the rule saved alongside the data.
        w=c['tps_opes_illustration']['walker_index'];start=R-c['longer_late_rounds'];rr=[]
        for target,tol in [(-2,.15),(-.3,.12),(.3,.12),(2,.15)]:
            valid=np.flatnonzero(st['accepted'][:,w]&(shoot>=70)&(abs(st['terminal'][:,w]-target)<tol))
            rr.append(int(valid[valid>=start][0]));start=rr[-1]+1
        run['illustration']=dict(walker_index=w,start_round=0,stop_round=R,
            selected_rounds=rr,bias_rounds=[0,1024,32768,R],
            selection_rule='Starting in the final quarter, first accepted states in chronological order within 0.15 of -2, 0.12 of -0.3, 0.12 of 0.3, and 0.15 of 2; require shoot index >=70. Illustrative, not consecutive proposals.')
        runs[st['name']]=run
    return runs


def reference(c,x0,progress=True):
    """Independent paths of the base sampler from the eight starts of the walkers."""
    N=c['longer_reference_samples'];rng=np.random.default_rng(c['seed']+81)
    s,t,nu=schedule(c);terminal=np.empty(N)
    for start in range(0,N,8192):
        n=min(8192,N-start);init=np.resize(x0,n)
        p,_,_=generate(init,rng.normal(size=(n,len(t))),s,t,nu,c['eta'],0.)
        terminal[start:start+n]=p[:,-1]
    if progress:print(f'Independent reference from the same starts: {N} paths',flush=True)
    return dict(terminal=terminal,x0=x0,seed=c['seed']+81)


def analyze_longer(c,runs,reference_data):
    R=c['longer_rounds'];late=c['longer_late_rounds']
    np.testing.assert_array_equal(reference_data['x0'],runs['tps']['x0'])
    ref=reference_data['terminal'];q=np.array([0.,2.]);reference_estimates={}
    for bw in [.04,.08,.12,.16]:
        kernels=np.exp(-.5*((q[:,None]-ref)/bw)**2)/(np.sqrt(2*np.pi)*bw)
        den=kernels.mean(axis=1)
        # Independent-draw delta-method uncertainty for this kernel-density contrast only.
        influence=kernels[1]/den[1]-kernels[0]/den[0]
        reference_estimates[str(bw)]=dict(barrier=float(np.log(den[1]/den[0])),
                se=float(np.sqrt(influence.reshape(-1,c['walkers']).var(axis=0,ddof=1).mean()/len(ref))),density=den.tolist())
    F=reference_estimates['0.08']['barrier'];rng=np.random.default_rng(c['seed']+82)
    edges=np.linspace(-2,2,17)
    def counts(x):
        return np.r_[np.sum(abs(x)<.4),x.size,np.histogram(x,bins=edges)[0]]
    def metrics(v):
        return np.array([v[0]/v[1],v[0]/v[2:].sum(),.5*abs(v[2:]/v[2:].sum()-1/16).sum()])
    summary=dict(rounds=R,late_rounds=late,walkers=c['walkers'],reference_samples=len(ref),
                 reference=reference_estimates,barrier_reference_bandwidth=.08,
                 barrier_interval=[-.4,.4],evenness_interval=[-2,2],bins=edges.tolist(),
                 uncertainty='Block bootstrap jointly across walkers in adaptive segments, descriptive rather than stationary uncertainty. Residual-barrier SE includes independent-reference KDE sampling only; bandwidth sensitivity is separate.',runs={})
    for name in ['tps','gamma-100','gamma-inf']:
        if name not in runs:
            # The original drew the bootstrap of the three chains from one generator, in this order; a chain
            # that is not run still takes its draws, so that the uncertainties of the others are unchanged.
            for block in [256,1024,4096]:
                for _ in range(c['bootstrap_replicates']):rng.integers(late//block,size=late//block)
            continue
        a=runs[name];x=a['terminal']
        if name!='tps':
            bias=a['bias'];grid=a['bias_grid']
            np.testing.assert_array_equal(a['accepted'],a['uniform']<a['alpha'])
            np.testing.assert_allclose(a['alpha'],np.exp(np.minimum(0,-a['delta'])),atol=1e-14)
        windows=[]
        for start in range(0,R,8192):
            end=start+8192;v=counts(x[start:end]);m=metrics(v)
            cancel=0. if name=='tps' else float(np.diff(np.interp([0,2],grid,bias[end]))[0])
            windows.append(dict(start=start,stop=end,barrier_fraction=m[0],conditional_barrier_fraction=m[1],
                                uniform_tv=m[2],bias_cancellation=cancel,residual_barrier=F-cancel))
        v=counts(x[-late:]);m=metrics(v);ses={}
        for block in [256,1024,4096]:
            block_counts=np.array([counts(xx) for xx in x[-late:].reshape(-1,block,c['walkers'])])
            samples=np.array([metrics(block_counts[rng.integers(len(block_counts),size=len(block_counts))].sum(axis=0))
                              for _ in range(c['bootstrap_replicates'])])
            ses[str(block)]=samples.std(axis=0,ddof=1).tolist()
        summary['runs'][name]=dict(late_barrier_count=int(v[0]),late_samples=int(v[1]),
             late_barrier_fraction=m[0],late_conditional_barrier_fraction=m[1],late_uniform_tv=m[2],
             block_bootstrap_se=ses,windows=windows,final_residual_barrier=windows[-1]['residual_barrier'],
             full_walker_barrier_counts=np.sum(abs(x)<.4,axis=0).tolist())
    for name in ['gamma-100','gamma-inf']:
        if name not in runs:continue
        snap=runs[name]['bank_checkpoints'][str(R)]
        cfg=runs[name]['cfg']
        grid=np.linspace(cfg['grid_min'],cfg['grid_max'],cfg['grid_points'])
        p0,p2=np.interp([0,2],grid,snap['P'])
        kappa=1-1/float(cfg['opes_gamma']);eps=np.exp(-12/kappa)
        bank_barrier=float(np.log(p2/p0))
        regularized=float(np.log((p2/snap['Z']+eps)/(p0/snap['Z']+eps)))
        components=dict(kernel_estimation_and_smoothing=F-bank_barrier,
                        finite_gamma=(1-kappa)*bank_barrier,
                        probability_floor=kappa*(bank_barrier-regularized))
        np.testing.assert_allclose(sum(components.values()),summary['runs'][name]['final_residual_barrier'],atol=1e-11)
        summary['runs'][name]['residual_components']=components
        summary['runs'][name]['final_kernel_widths']=snap['widths']
    flat=summary['runs']['gamma-inf'];base=summary['runs']['tps']
    # The numbers of the paper, formatted as its text prints them.
    macros={'ToyLongRounds':format(R,','),'ToyLongLate':format(late,','),
            'ToyLongTPSPercent':f"{100*base['late_barrier_fraction']:.3f}",
            'ToyLongFlatPercent':f"{100*flat['late_barrier_fraction']:.2f}",
            'ToyLongFlatSE':f"{100*flat['block_bootstrap_se']['1024'][0]:.2f}",
            'ToyLongFlatConditional':f"{100*flat['late_conditional_barrier_fraction']:.1f}",
            'ToyLongTPSConditional':f"{100*base['late_conditional_barrier_fraction']:.2f}",
            'ToyLongFineResidual':f"{flat['final_residual_barrier']+reference_estimates['0.04']['barrier']-F:.2f}",
            'ToyLongCoarseResidual':f"{flat['final_residual_barrier']+reference_estimates['0.16']['barrier']-F:.2f}",
            'ToyLongTPSSE':f"{100*base['block_bootstrap_se']['1024'][0]:.3f}",
            'ToyLongTPSTV':f"{base['late_uniform_tv']:.3f}",
            'ToyLongFlatTV':f"{flat['late_uniform_tv']:.3f}",
            'ToyLongF':f"{F:.2f}",'ToyLongFSE':f"{reference_estimates['0.08']['se']:.2f}",
            'ToyLongFlatResidual':f"{flat['final_residual_barrier']:.2f}",
            'ToyShortFlatResidual':f"{flat['windows'][3]['residual_barrier']:.2f}",
            'ToyLongKernelResidual':f"{flat['residual_components']['kernel_estimation_and_smoothing']:.2f}",
            'ToyLongFloorResidual':f"{flat['residual_components']['probability_floor']:.3f}"}
    if 'gamma-100' in summary['runs']:
        finite=summary['runs']['gamma-100']
        macros.update({'ToyLongFinitePercent':f"{100*finite['late_barrier_fraction']:.2f}",
            'ToyLongFiniteTV':f"{finite['late_uniform_tv']:.3f}",
            'ToyLongFiniteResidual':f"{finite['final_residual_barrier']:.2f}",
            'ToyShortFiniteResidual':f"{finite['windows'][3]['residual_barrier']:.2f}"})
    summary['paper_numbers']=macros
    return summary


def first_barrier_passage(values, accepted, stop, basin_edge=1., barrier_edge=.4):
    """First accepted barrier visit bracketed by observations of opposite basins: rounds (before, visit, after)."""
    visits=np.flatnonzero(accepted[:stop] & (abs(values[:stop])<barrier_edge))
    for middle in visits:
        before=np.flatnonzero(accepted[:middle] & (abs(values[:middle])>=basin_edge))
        after=np.flatnonzero(accepted[middle+1:stop] & (abs(values[middle+1:stop])>=basin_edge))+middle+1
        if len(before) and len(after) and np.sign(values[before[-1]])!=np.sign(values[after[0]]):
            return np.array([before[-1],middle,after[0]],dtype=int)
    raise ValueError('No barrier passage in the configured initial interval')


def figure1_numbers(c,runs):
    """Panels A to C of Figure 1 as numbers: the display walker of the TPS chain and of the OPES chain.

    A: terminal state and shooting index of the TPS walker over the rounds ``WINDOW``, and how basin changes
    relate to the step at which the noised distribution splits in two (sigma^2 = a^2 - v).
    B, C: terminal points over the first ``trace_early_rounds`` and the last ``longer_late_rounds`` rounds as
    histograms (bins of width 0.5) with their barrier counts, the rounds of the first barrier passage under OPES,
    and the bias V_t on a grid at the rounds drawn.
    """
    R=c['longer_rounds'];w=c['tps_opes_illustration']['walker_index']
    tps=runs['tps'];op=runs['gamma-inf'];s=tps['sigma'];L=len(s)-1
    a,v=c['a'],c['variance']
    split=int(np.nonzero(s**2<a*a-v)[0][0])
    tt=np.arange(*WINDOW);x=tps['terminal'][tt,w]
    change=np.r_[False,np.sign(x[1:])!=np.sign(x[:-1])]
    whole=tps['terminal'][:,w];switch=np.r_[False,np.sign(whole[1:])!=np.sign(whole[:-1])]
    panel_a=dict(walker=w,rounds_half_open=list(WINDOW),split_step=split,split_progress=split/L,
                 terminal=x.tolist(),shoot_index=tps['shoot'][tt].tolist(),
                 basin_changes_in_window=int(change.sum()),
                 basin_changes_with_shoot_before_split=float((tps['shoot'][switch]<split).mean()),
                 shoot_before_split=float((tps['shoot']<split).mean()))
    early_stop=min(c['trace_early_rounds'],R-c['longer_late_rounds']);late_start=R-c['longer_late_rounds']
    rr=first_barrier_passage(op['terminal'][:,w],op['accepted'][:,w],early_stop)
    extent=max(np.max(np.abs(run['terminal'][:,w])) for run in (tps,op))
    limit=max(4.5,np.ceil(2*extent)/2);bins=np.arange(-limit,limit+.25,.5)
    panels={}
    for name,run in [('tps',tps),('opes',op)]:
        early=run['terminal'][:early_stop,w];late=run['terminal'][late_start:,w]
        panels[name]=dict(selected_terminal=run['terminal'][rr,w].tolist(),
            selected_alpha=run['alpha'][rr,w].tolist(),
            early_barrier_count=int(np.sum(abs(early)<.4)),late_barrier_count=int(np.sum(abs(late)<.4)),
            early_histogram=np.histogram(early,bins=bins)[0].tolist(),
            late_histogram=np.histogram(late,bins=bins)[0].tolist(),
            all_rounds_barrier_count=int(np.sum(abs(run['terminal'])<.4)),
            all_rounds_samples=int(run['terminal'].size))
    grid=op['bias_grid'];coarse=slice(None,None,10)
    bias_rounds=[0,min(128,early_stop),early_stop,R]
    panels['opes']['bias']=dict(grid=grid[coarse].tolist(),rounds=bias_rounds,
                                V=[op['bias'][r][coarse].tolist() for r in bias_rounds])
    return dict(panel_A=panel_a,panels_B_C=dict(walker_index=w,rounds=rr.tolist(),
        shoot_indices=op['shoot'][rr].tolist(),trace_windows_half_open=[[0,early_stop],[late_start,R]],
        histogram_bins=bins.tolist(),barrier_interval=[-.4,.4],illustration=op['illustration'],**panels))


def run_all(c,finite_gamma=False,progress=True):
    runs=run_longer(c,finite_gamma=finite_gamma,progress=progress)
    ref=reference(c,runs['tps']['x0'],progress=progress)
    return runs,analyze_longer(c,runs,ref),figure1_numbers(c,runs)


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--output',type=Path,default=Path('build'))
    p.add_argument('--config',type=Path,default=HERE/'config.json')
    p.add_argument('--finite-gamma',action='store_true',help='also run the chain with bias factor 100')
    p.add_argument('--save-arrays',action='store_true',help='write the per-round records of every chain as .npz')
    args=p.parse_args()
    c=json.loads(args.config.read_text());out=args.output;out.mkdir(parents=True,exist_ok=True)
    start=time.time()
    runs,summary,figure=run_all(c,finite_gamma=args.finite_gamma)
    dump(out/'longer_comparison_results.json',summary);dump(out/'figure1_numbers.json',figure)
    if args.save_arrays:
        for name,run in runs.items():
            np.savez_compressed(out/f'longer_comparison_{name}.npz',
                **{k:v for k,v in run.items() if isinstance(v,np.ndarray)})
    print('Paper numbers:',json.dumps(summary['paper_numbers'],indent=1),flush=True)
    print('Finished in %.1f s'%(time.time()-start),flush=True)


if __name__=='__main__':main()
