#!/usr/bin/env python3
"""Ten score-tempered replicas with frozen OPES biases and exchange, against the same OPES run without exchange.

    python replica_ladder_opes.py [--output build] [--save-arrays]

This is the run behind Figure 1E,F of the paper and the statement of its Supplementary Information that, with
exchange, the base replica samples the same biased distribution as without. Eight walkers on each replica share one
frozen Gaussian start, so that the base replica has the same target whichever path an exchange brings to it.

Stages, each with its own random-number seed (``seed + replica_ladder.seed_offset`` plus an offset):

ladder (+0, +4)   ``replica_ladder.plan`` and the check of its harmonic temperature scale;
biases (+5)       ``bias_rounds`` rounds of OPES MetaD (infinite bias factor, 12 kT cutoff) on every replica,
                  without exchange; the biases are then frozen;
comparison (+1)   ``rounds`` rounds of shooting moves under the frozen biases, each followed by exchange attempts
                  between neighboring replicas (random pairs of walkers, drawn with +2), and a control that makes
                  the base replica's moves from the same draws without exchange;
reference (+3)    independent paths of the base sampler from the same start, weighted by exp(-V_0).

It writes ``replica_ladder_opes_results.json`` and ``figure1_ladder_numbers.json`` (what panels E and F of Figure 1
draw, as numbers). The original stored every path and proposal of every round (about 21 GB); the rounds that its
self-check re-derives from stored data are kept in memory here and checked in the same way.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from core import Bank,schedule,generate,propose,statistics,exchange_log_ratio,analytic_score
from replica_ladder import write_json,plain,plan,verify_harmonic,analyze_ladder

HERE=Path(__file__).resolve().parent


def run_opes_ladder(c,progress=True):
    cfg=c['replica_ladder']
    harmonic=verify_harmonic(c);pl=plan(c)
    gs=np.array(pl['gammas']);G=len(gs);W=c['walkers'];R=cfg['rounds'];A=cfg['bias_rounds']
    s,t,nu=schedule(c);L=len(t);active=nu>0
    rng=np.random.default_rng(c['seed']+cfg['seed_offset']+1)
    arng=np.random.default_rng(c['seed']+cfg['seed_offset']+5)
    srng=np.random.default_rng(c['seed']+cfg['seed_offset']+2)
    x0=np.repeat(rng.normal(0,s[0]),W)
    parts=[generate(x0,rng.normal(size=(W,L)),s,t,nu,c['eta'],g-1) for g in gs]
    p,e,d=[np.stack([v[j] for v in parts]) for j in range(3)]
    labels=np.arange(G*W).reshape(G,W)
    bc=dict(c,opes_gamma=cfg['opes_gamma'],opes_barrier=cfg['opes_barrier'])
    banks=[Bank(bc) for _ in gs]
    aa=np.ones((A,G,W));au=np.empty_like(aa);ac=np.zeros_like(aa,dtype=bool)
    ab=np.empty_like(aa);at=np.empty_like(aa);ak=np.zeros(A,dtype='int16')
    # The biases are built before the controlled comparison, without exchange.
    for r in range(A):
        k=int(arng.integers(np.count_nonzero(active)));ak[r]=k
        z=arng.normal(size=(G,W,L));u=arng.random((G,W));au[r]=u
        for i,g in enumerate(gs):
            pp,ep,dp=propose(p[i],e[i],d[i],z[i],k,c['pcn_correlation'],s,t,nu,c['eta'],g-1)
            assert np.array_equal(pp[:,:k+1],p[i,:,:k+1])
            dv=banks[i].bias(pp[:,-1])-banks[i].bias(p[i,:,-1]) if r else np.zeros(W)
            alpha=np.exp(np.minimum(0.,-dv));accept=u[i]<alpha;aa[r,i]=alpha;ac[r,i]=accept
            p[i,accept]=pp[accept];e[i,accept]=ep[accept];d[i,accept]=dp[accept]
            pre=banks[i].bias(p[i,:,-1]) if r else np.zeros(W);ab[r,i]=pre;at[r,i]=p[i,:,-1]
            banks[i].deposit(p[i,:,-1],pre,r)
        if progress and (r+1)%1024==0:print('OPES ladder bias round',r+1,'/',A,flush=True)
    frozen=dict(grid=banks[0].grid,V=np.array([b.V for b in banks]),gamma=bc['opes_gamma'],barrier=bc['opes_barrier'])
    initial=p.copy()
    bp,be,bd=p[0].copy(),e[0].copy(),d[0].copy()
    terminal=np.empty((R,G,W));base=np.empty((R,W));localterm=np.empty_like(terminal)
    local_alpha=np.empty_like(terminal);local_accepted=np.zeros_like(terminal,dtype=bool);uniform=np.empty_like(terminal)
    control_alpha=np.empty_like(base);control_accepted=np.zeros_like(base,dtype=bool)
    labs=np.empty((R+1,G,W),dtype='int16');labs[0]=labels
    permutation=np.empty((R,G,W),dtype='int16');shoot=np.empty(R,dtype='int16')
    swaps=np.full((R,(G//2)*W,8),np.nan);counts=np.zeros(R,dtype='int16')
    maxanti=0.;replay_error=0.
    checked=[0,1,127,R-1];wanted=set(checked)|{r-1 for r in checked if r};kept={}
    for r in range(R):
        k=int(rng.integers(np.count_nonzero(active)));shoot[r]=k
        z=rng.normal(size=(G,W,L));u=rng.random((G,W));uniform[r]=u
        pp,ep,dp=propose(bp,be,bd,z[0],k,c['pcn_correlation'],s,t,nu,c['eta'],0.)
        control_proposal=pp
        alpha=np.exp(np.minimum(0.,banks[0].bias(bp[:,-1])-banks[0].bias(pp[:,-1])))
        accept=u[0]<alpha;control_alpha[r]=alpha;control_accepted[r]=accept
        bp[accept]=pp[accept];be[accept]=ep[accept];bd[accept]=dp[accept]
        base[r]=bp[:,-1]
        proposals=np.empty_like(p)
        for i,g in enumerate(gs):
            pp,ep,dp=propose(p[i],e[i],d[i],z[i],k,c['pcn_correlation'],s,t,nu,c['eta'],g-1)
            assert np.array_equal(pp[:,:k+1],p[i,:,:k+1])
            proposals[i]=pp
            alpha=np.exp(np.minimum(0.,banks[i].bias(p[i,:,-1])-banks[i].bias(pp[:,-1])))
            accept=u[i]<alpha;local_alpha[r,i]=alpha;local_accepted[r,i]=accept
            p[i,accept]=pp[accept];e[i,accept]=ep[accept];d[i,accept]=dp[accept]
        local_p=p.copy();local_e=e.copy();localterm[r]=p[:,:,-1]
        stat=statistics(e,d,nu);source=np.arange(G*W).reshape(G,W);n=0
        for i in range(r%2,G-1,2):
            j=i+1
            for wi,wj in zip(srng.permutation(W),srng.permutation(W)):
                a,b=p[i,wi,-1],p[j,wj,-1]
                terms=[banks[i].bias(a),banks[i].bias(b),banks[j].bias(a),banks[j].bias(b)]
                lr=float(exchange_log_ratio(stat[i,wi],stat[j,wj],gs[i],gs[j],*terms))
                anti=lr+float(exchange_log_ratio(stat[j,wj],stat[i,wi],gs[i],gs[j],terms[1],terms[0],terms[3],terms[2]))
                maxanti=max(maxanti,abs(anti));alpha=float(np.exp(min(0.,lr)));v=float(srng.random());accept=v<alpha
                swaps[r,n]=[i,wi,wj,lr,alpha,v,accept,labels[i,wi]];n+=1
                if accept:
                    for arr in [p,e,d,stat,labels,source]:
                        tmp=arr[i,wi].copy();arr[i,wi]=arr[j,wj];arr[j,wj]=tmp
        counts[r]=n;permutation[r]=source;labs[r+1]=labels;terminal[r]=p[:,:,-1]
        assert np.array_equal(np.sort(labels.ravel()),np.arange(G*W))
        assert np.array_equal(p,local_p.reshape(G*W,L+1)[source])
        assert np.array_equal(e,local_e.reshape(G*W,L)[source])
        if r in wanted:
            kept[r]=dict(local_paths=local_p,local_innovations=local_e,proposals=proposals,
                         control_paths=bp.copy(),control_proposals=control_proposal)
        if r in checked:
            for i,g in enumerate(gs):
                zz=np.zeros((W,L));zz[:,active]=(e[i,:,active].T-(g-1)*d[i,:,active].T)/np.sqrt(nu[active])
                replay,_,_=generate(p[i,:,0],zz,s,t,nu,c['eta'],g-1)
                replay_error=max(replay_error,float(np.max(abs(replay-p[i]))))
                np.testing.assert_allclose(replay,p[i],atol=2e-11,rtol=1e-11)
        if progress and (r+1)%4096==0:print('Frozen OPES ladder round',r+1,'/',R,flush=True)
    records=dict(terminal=terminal,control_terminal=base,local_terminal=localterm,
        labels=labs,source_for_destination=permutation,shoot=shoot,swaps=swaps,swap_counts=counts,
        gammas=gs,local_alpha=local_alpha,local_accepted=local_accepted,local_uniform=uniform,
        control_alpha=control_alpha,control_accepted=control_accepted)
    # Independent paths of the base sampler from the same start; weights exp(-V_0) give the biased reference.
    rrng=np.random.default_rng(c['seed']+cfg['seed_offset']+3);ref=[]
    for _ in range(cfg['reference_samples']//8192):
        pp,_,_=generate(np.repeat(x0[0],8192),rrng.normal(size=(8192,L)),s,t,nu,c['eta'],0.)
        ref.append(pp[:,-1])
    ref=np.concatenate(ref);ref_logw=-banks[0].bias(ref)
    verification=dict(prefix_exact=True,swap_path_unchanged=True,labels_permutation=True,
        swap_ratio_antisymmetry_error=maxanti,destination_replay_max_error=replay_error,
        biases_frozen_during_comparison=True,shared_frozen_input=float(x0[0]),
        matching_control_bias=True,matching_control_proposal_draws=True,swaps_regenerate_no_suffix=True)
    verification.update(verify_kept(c,records,frozen,initial,kept,checked))
    summary=analyze_ladder(c,records,pl,ref,reference_logweights=ref_logw,frozen_bias=frozen)
    summary['harmonic_check']=plain(harmonic);summary['verification']=plain(verification)
    return dict(records=records,summary=summary,frozen_bias=frozen,reference=ref,reference_logweights=ref_logw,
                adaptation=dict(alpha=aa,accepted=ac,uniform=au,prebias=ab,terminal=at,shoot=ak))


def verify_kept(c,f,bank,initial,kept,checked):
    """Cross-check stored decisions against full Gaussian and bias evaluations, at the rounds ``checked``."""
    cfg=c['replica_ladder'];s,t,nu=schedule(c);active=nu>0;G,W=initial.shape[:2]
    def V(i,x):return np.interp(x,bank['grid'],bank['V'][i],left=-cfg['opes_barrier'],right=-cfg['opes_barrier'])
    assert np.array_equal(f['local_accepted'],f['local_uniform']<f['local_alpha'])
    assert np.array_equal(f['control_accepted'],f['local_uniform'][:,0]<f['control_alpha'])
    max_local=0.;max_swap=0.
    for r in checked:
        hp=kept[r]['local_paths'];he=kept[r]['local_innovations'];proposals=kept[r]['proposals']
        old=initial if r==0 else kept[r-1]['local_paths'].reshape(G*W,-1)[f['source_for_destination'][r-1]]
        expected=np.where(f['local_accepted'][r,...,None],proposals,old)
        np.testing.assert_array_equal(hp,expected)
        for i in range(G):
            alpha=np.exp(np.minimum(0.,V(i,old[i,:,-1])-V(i,proposals[i,:,-1])))
            max_local=max(max_local,float(np.max(abs(alpha-f['local_alpha'][r,i]))))
        oldbase=initial[0] if r==0 else kept[r-1]['control_paths']
        alpha=np.exp(np.minimum(0.,V(0,oldbase[:,-1])-V(0,kept[r]['control_proposals'][:,-1])))
        max_local=max(max_local,float(np.max(abs(alpha-f['control_alpha'][r]))))
        dirs=np.zeros_like(he);dirs[...,1:]=nu[1:]*analytic_score(hp[...,:-2]+he[...,:-1],t[:-1])
        def logmu(i,j,w):
            residual=he[j,w,active]-(f['gammas'][i]-1)*dirs[j,w,active]
            return -.5*np.sum(residual**2/nu[active])
        for event in f['swaps'][r,:f['swap_counts'][r]]:
            i,wi,wj=map(int,event[:3]);j=i+1;a,b=hp[i,wi,-1],hp[j,wj,-1]
            direct=logmu(i,j,wj)+logmu(j,i,wi)-logmu(i,i,wi)-logmu(j,j,wj)-V(i,b)-V(j,a)+V(i,a)+V(j,b)
            max_swap=max(max_swap,abs(direct-event[3]))
            assert bool(event[6])==(event[5]<event[4])
            assert abs(event[4]-np.exp(min(0.,direct)))<1e-11
    assert max_local<1e-12 and max_swap<1e-10
    return dict(saved_local_bias_ratio_error=max_local,saved_full_gaussian_swap_ratio_error=max_swap,
                saved_rejections_preserve_paths=True,acceptance_uniforms_checked=True)


def figure_numbers(c,result):
    """Panels E and F of Figure 1 as numbers.

    E: terminal points of the display walker of the base replica, with exchange and in the control, as histograms
    after burn-in (bins of width 0.5) next to the reference weighted by exp(-V_0), with the barrier counts of the
    first ``trace_early_rounds`` and the last ``trace_late_rounds`` rounds.
    F: over the first ``assignment_rounds`` rounds, the replica that the highlighted walker sits on after every
    round, and for each of the ten walkers drawn (the one that starts on display slot ``display_walker`` of every
    replica) the number of rounds spent on each replica and the number of changes of replica.
    """
    cfg=c['replica_ladder'];f=result['records'];W=c['walkers'];G=len(f['gammas'])
    R=cfg['rounds'];w=cfg['display_walker'];early=cfg['trace_early_rounds'];late=R-cfg['trace_late_rounds']
    reference=result['reference'];logw=result['reference_logweights'];rw=np.exp(logw-logw.max())
    limit=max(4.,np.ceil(2*max(np.max(abs(f['terminal'][:,0,w])),np.max(abs(f['control_terminal'][:,w]))))/2)
    bins=np.arange(-limit,limit+.25,.5);panel_e={}
    for name,values in [('exchange',f['terminal'][:,0,w]),('control',f['control_terminal'][:,w])]:
        panel_e[name]=dict(histogram_after_burn_in=np.histogram(values[cfg['burn_in']:],bins=bins)[0].tolist(),
            early_barrier_count=int(np.sum(abs(values[:early])<.4)),
            late_barrier_count=int(np.sum(abs(values[late:])<.4)),
            early_sign_changes=int(np.sum(np.sign(values[1:early])!=np.sign(values[:early-1]))))
    panel_e['exchange']['early_rounds_with_arrival_by_exchange']=int(np.sum(f['source_for_destination'][:early,0,w]!=w))
    panel_e['reference_density']=np.histogram(reference,bins=bins,density=True,weights=rw)[0].tolist()
    n=cfg['assignment_rounds'];labels=f['labels'][:n+1].reshape(n+1,G*W)
    position=np.argsort(labels,axis=1)//W;identities=np.arange(G)*W+w
    panel_f=dict(assignment_rounds=n,identities=identities.tolist(),highlighted_identity=int(identities[0]),
                 gammas=f['gammas'].tolist(),
                 replica_of_highlighted_identity=position[:,identities[0]].tolist(),
                 rounds_on_each_replica={str(int(i)):np.bincount(position[:,i],minlength=G).tolist() for i in identities},
                 replica_changes={str(int(i)):int(np.sum(position[1:,i]!=position[:-1,i])) for i in identities})
    return plain(dict(panel_E=dict(display_slot=w,trace_windows_half_open=[[0,early],[late,R]],
        histogram_rounds=[cfg['burn_in'],R],histogram_bins=bins.tolist(),**panel_e),panel_F=panel_f))


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--output',type=Path,default=Path('build'))
    p.add_argument('--config',type=Path,default=HERE/'config.json')
    p.add_argument('--save-arrays',action='store_true',help='write the per-round records and the frozen biases as .npz')
    args=p.parse_args()
    c=json.loads(args.config.read_text());out=args.output;out.mkdir(parents=True,exist_ok=True)
    start=time.time()
    result=run_opes_ladder(c)
    write_json(out/'replica_ladder_opes_results.json',result['summary'])
    write_json(out/'figure1_ladder_numbers.json',figure_numbers(c,result))
    if args.save_arrays:
        np.savez_compressed(out/'replica_ladder_opes_records.npz',**result['records'])
        np.savez_compressed(out/'replica_ladder_opes_frozen_bias.npz',**result['frozen_bias'])
        np.savez_compressed(out/'replica_ladder_opes_reference.npz',terminal=result['reference'],
                            logweights=result['reference_logweights'])
    print('Replica-ladder results:',{k:result['summary'][k] for k in ['neighbor_acceptance','exchange','control']},flush=True)
    print('Finished in %.1f s'%(time.time()-start),flush=True)


if __name__=='__main__':main()
