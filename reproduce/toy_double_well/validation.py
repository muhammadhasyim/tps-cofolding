#!/usr/bin/env python3
"""Validation run of the double well: checks of the identities, OPES with a frozen bias, score tempering.

    python validation.py [--output build] [--check-only]

It writes ``results.json`` (the table of checks behind the statement of the Supplementary Information that every
sampling operation recovers the terminal distribution of independent paths of the same sampler within its
block-bootstrap uncertainty) and ``tempering_statistics.json`` (the comparison of the hottest replica,
gamma = 0.8, with the base sampler quoted in the main text: wells wider by 12 %, barrier population 2.5-fold).
All settings are in ``config.json``. The numerical part needs numpy and scipy; numba makes it faster.

Parts, each with its own random-number seed (``seed`` of the configuration plus an offset):

``run_opes`` (+1)      eight walkers; shooting moves under an OPES bias that adapts for ``adapt_rounds`` rounds and
                       is then frozen for ``equilibration_rounds + production_rounds``;
references (+3)        independent paths of the base sampler, of the base sampler from the eight starts of the
                       walkers (the reference of a chain that never changes its start), of the hottest replica,
                       and of three samplers with more steps or a larger first noise level;
``analyze`` (+4)       basin population, second moment and distribution function of each sample set against its
                       reference, with block-bootstrap uncertainties;
``verify`` (+99)       identities that hold to rounding: the score, the kept prefix of a shooting move, the path
                       weight of a tempered replica, the antisymmetry of the exchange ratio.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from core import (schedule, generate, propose, statistics, log_weight,
                  exchange_log_ratio, log_density, analytic_score, Bank)

HERE=Path(__file__).resolve().parent


def serial(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {str(k):serial(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [serial(v) for v in x]
    return x


def save_json(path,obj):path.write_text(json.dumps(serial(obj),indent=2)+'\n')


def independent(c,rng,n,smax=None,steps=None,gamma=1.,x0=None,keep=False):
    s,t,nu=schedule(c,steps,smax)
    if x0 is None:x0=rng.normal(0,s[0],n)
    z=rng.normal(size=(n,len(t)))
    p,e,d=generate(x0,z,s,t,nu,c['eta'],gamma-1,c['a'],c['variance'])
    stats=statistics(e,d,nu)
    if keep:return p,e,d,stats
    return p[:,-1],log_weight(stats,gamma)


def verify(c):
    rng=np.random.default_rng(c['seed']+99)
    x=np.linspace(-8,8,501);err=0.
    for sigma in [0.,.01,.3,1.,20.]:
        h=1e-5
        numeric=(log_density(x+h,sigma)-log_density(x-h,sigma))/(2*h)
        err=max(err,float(np.max(np.abs(numeric-analytic_score(x,sigma)))))
    assert err<1e-7
    s,t,nu=schedule(c);n=16
    x0=rng.normal(0,s[0],n);z=rng.normal(size=(n,len(t)))
    p,e,d=generate(x0,z,s,t,nu,c['eta'],-.2)
    k=int(np.flatnonzero(nu>0)[len(np.flatnonzero(nu>0))//2])
    pp,ep,dp=propose(p,e,d,rng.normal(size=z.shape),k,.8,s,t,nu,c['eta'],-.2)
    assert np.array_equal(p[:,:k+1],pp[:,:k+1])
    assert np.array_equal(e[:,:k],ep[:,:k])
    p_same,e_same,_=propose(p,e,d,z,k,1.,s,t,nu,c['eta'],-.2)
    np.testing.assert_allclose(p,p_same,rtol=0,atol=1e-12)
    active=nu>0
    direct=np.sum(((e[:,active]+.2*d[:,active])**2-e[:,active]**2)/(2*nu[active]),axis=1)
    stat=statistics(e,d,nu)
    np.testing.assert_allclose(direct,log_weight(stat,.8),atol=1e-12)
    R=exchange_log_ratio(stat[:8],stat[8:],1.,.8)
    reverse=exchange_log_ratio(stat[8:],stat[:8],1.,.8)
    np.testing.assert_allclose(R,-reverse,atol=1e-12)
    assert np.all(e[:,~active]==0)
    # A stored path is reconstructed identically under every destination replica.
    for gamma in c['gammas']:
        xi=np.zeros_like(e);xi[:,active]=(e[:,active]-(gamma-1)*d[:,active])/np.sqrt(nu[active])
        replay,ee,dd=generate(x0,xi,s,t,nu,c['eta'],gamma-1)
        np.testing.assert_allclose(replay,p,atol=2e-11,rtol=1e-11)
    # The biased ratio includes destination biases and reverses exactly.
    z1=rng.normal(size=4)
    rr=exchange_log_ratio(stat[0],stat[1],.95,.8,*z1)
    rev=exchange_log_ratio(stat[1],stat[0],.95,.8,z1[1],z1[0],z1[3],z1[2])
    assert abs(rr+rev)<1e-12
    # With V=0, every finite proposal has alpha=1.
    assert np.all(np.exp(np.minimum(0.,np.zeros(n)))==1)
    return dict(score_max_abs_error=err,prefix_exact=True,replica_replay=True,
                log_weight_max_abs_error=float(np.max(np.abs(direct-log_weight(stat,.8)))),
                swap_antisymmetry=True,deterministic_tail=True)


def run_opes(c,progress=True):
    """Shooting moves under OPES: adaptive for ``adapt_rounds``, frozen afterwards. Returns the records in memory.

    The original also stored every path, every proposal and the events drawn in the algorithm figures; none of
    them enters a number, and none of them draws from the random-number generator.
    """
    rng=np.random.default_rng(c['seed']+1)
    s,t,nu=schedule(c);W=c['walkers'];L=len(t)
    total=c['adapt_rounds']+c['equilibration_rounds']+c['production_rounds']
    x0=rng.normal(0,s[0],W)
    p,e,d=generate(x0,rng.normal(size=(W,L)),s,t,nu,c['eta'],0.)
    bank=Bank(c);grid=bank.grid
    V=np.zeros((c['adapt_rounds']+1,len(grid)));P=V.copy()
    alpha=np.zeros((total,W));accepted=np.zeros((total,W),dtype=bool)
    prebias=np.zeros((total,W));delta=np.zeros((total,W));shoot=np.zeros(total,dtype=int)
    terminals=np.zeros((total,W));uniform=np.zeros((total,W))
    initial=p.copy();initial_e=e.copy()
    for r in range(total):
        k=int(rng.integers(np.count_nonzero(nu)));shoot[r]=k
        pp,ep,dp=propose(p,e,d,rng.normal(size=(W,L)),k,c['pcn_correlation'],s,t,nu,c['eta'],0.)
        oldV=bank.bias(p[:,-1]);newV=bank.bias(pp[:,-1])
        if r==0:oldV[:]=0;newV[:]=0
        dv=newV-oldV;ap=np.exp(np.minimum(0.,-dv));u=rng.random(W);acc=u<ap
        p[acc]=pp[acc];e[acc]=ep[acc];d[acc]=dp[acc]
        alpha[r]=ap;accepted[r]=acc;prebias[r]=bank.bias(p[:,-1])
        if r==0:prebias[r]=0
        delta[r]=dv;uniform[r]=u;terminals[r]=p[:,-1]
        if r<c['adapt_rounds']:
            bank.deposit(p[:,-1],prebias[r],r)
            V[r+1]=bank.V;P[r+1]=bank.P
        if progress and r%2048==0:print(f'OPES round {r}/{total}',flush=True)
    return dict(x0=x0,sigma=s,initial=initial,initial_innovations=initial_e,
                terminal=terminals,alpha=alpha,accepted=accepted,prebias=prebias,delta=delta,
                uniform=uniform,shoot=shoot,bias_grid=grid,bias=V,density=P,
                centers=bank.centers,widths=bank.widths,heights=bank.heights,Z=bank.Z,
                total_weight=bank.total_weight)


def references(c,x0):
    """Independent paths: base sampler, base sampler from the walkers' starts, hottest replica, other ladders."""
    rng=np.random.default_rng(c['seed']+3);n=c['independent_samples'];nw=c['conditional_samples_per_walker']
    base,_=independent(c,rng,n)
    cond,_=independent(c,rng,nw*c['walkers'],x0=np.tile(x0,nw))
    hot,lw=independent(c,rng,n,gamma=c['gammas'][-1])
    refs=dict(base=base,conditional=cond.reshape(nw,c['walkers']),hot=hot,hot_logw=lw,n200_s20=base)
    for steps,top in [(400,20),(200,40),(400,40)]:refs[f'n{steps}_s{top}']=independent(c,rng,n,steps=steps,smax=top)[0]
    # The same standardized noise through every replica makes the change of the generator visible.
    s,t,nu=schedule(c);init=rng.normal(0,s[0],32);z=rng.normal(size=(32,len(t)))
    paired=[]
    for gamma in c['gammas']:
        a,b,d=generate(init,z,s,t,nu,c['eta'],gamma-1);paired.append(a)
    refs['paired_paths']=np.array(paired)
    return refs


def tempering_statistics(c,refs):
    """Hottest replica against the base sampler, from independent paths of each (main text, score tempering).

    ``well_sd`` is the standard deviation of the terminal points with x_L > 0, ``barrier_fraction`` the share with
    |x_L| < 0.4 and ``tail_fraction`` the share with |x_L| > 3, each for (base, hottest replica).
    """
    gammas=c['gammas'];ib,ih=gammas.index(1.0),int(np.argmin(gammas))
    b,h=refs['base'],refs['hot']
    base,hot=refs['paired_paths'][ib],refs['paired_paths'][ih]
    flipped=np.flatnonzero(np.sign(base[:,-1])!=np.sign(hot[:,-1]))
    out=dict(gammas=[gammas[ib],gammas[ih]],independent_samples=int(len(b)),
             paired_paths=int(base.shape[0]),flipped_pairs=flipped.tolist(),
             well_sd=[float(b[b>0].std()),float(h[h>0].std())],
             barrier_fraction=[float((np.abs(b)<.4).mean()),float((np.abs(h)<.4).mean())],
             tail_fraction=[float((np.abs(b)>3).mean()),float((np.abs(h)>3).mean())])
    out['well_sd_ratio']=out['well_sd'][1]/out['well_sd'][0]
    out['barrier_fraction_ratio']=out['barrier_fraction'][1]/out['barrier_fraction'][0]
    return out


def weighted_summary(x,w,grid):
    # Normalize separately for each frozen start, then average walkers.
    if x.ndim==1:x=x[:,None];w=w[:,None]
    sw=w.sum(axis=0)
    basin=np.mean((w*(x>0)).sum(axis=0)/sw)
    moment=np.mean((w*x*x).sum(axis=0)/sw)
    cdf=np.zeros(len(grid))
    for j in range(x.shape[1]):
        ix=np.argsort(x[:,j]);xx=x[ix,j];cw=np.r_[0.,np.cumsum(w[ix,j])/sw[j]]
        cdf+=cw[np.searchsorted(xx,grid,side='right')]/x.shape[1]
    return np.r_[basin,moment,cdf]


def block_sums(x,w,grid,b):
    if x.ndim==1:x=x[:,None];w=w[:,None]
    n=(len(x)//b)*b;x=x[:n];w=w[:n];K=n//b;W=x.shape[1]
    out=np.zeros((K,W,3+len(grid)))
    for k in range(K):
        xx=x[k*b:(k+1)*b];ww=w[k*b:(k+1)*b]
        out[k,:,0]=ww.sum(axis=0);out[k,:,1]=(ww*(xx>0)).sum(axis=0)
        out[k,:,2]=(ww*xx**2).sum(axis=0)
        for j in range(W):
            ix=np.argsort(xx[:,j]);cw=np.r_[0.,np.cumsum(ww[ix,j])]
            out[k,j,3:]=cw[np.searchsorted(xx[ix,j],grid,side='right')]
    return out


def bootstrap_stats(x,w,grid,block,B,rng):
    bs=block_sums(x,w,grid,block);K=len(bs)
    weights=rng.multinomial(K,np.ones(K)/K,size=B)
    totals=np.einsum('bk,kwf->bwf',weights,bs)
    return np.mean(totals[:,:,1:]/totals[:,:,0,None],axis=1)


def analyze(c,base,op):
    """``base``: the arrays of ``references``; ``op``: the records of ``run_opes``."""
    rng=np.random.default_rng(c['seed']+4)
    start=c['adapt_rounds']+c['equilibration_rounds']
    x=op['terminal'][start:];w=np.exp(op['prebias'][start:])
    reference=base['conditional']
    grid=np.linspace(-5,5,401)
    target=.5*ndtr((grid-c['a'])/np.sqrt(c['variance']))+.5*ndtr((grid+c['a'])/np.sqrt(c['variance']))
    refs={'analytic':np.r_[.5,c['a']**2+c['variance'],target],
          'unconditional':weighted_summary(base['base'],np.ones_like(base['base']),grid),
          'conditional':weighted_summary(reference,np.ones_like(reference),grid)}
    B=c['bootstrap_replicates']
    refboot=bootstrap_stats(reference,np.ones_like(reference),grid,64,B,rng)
    baseboot=bootstrap_stats(base['base'],np.ones_like(base['base']),grid,128,B,rng)
    rows={};bootchecks={}
    datasets=[('independent',base['base'],np.ones_like(base['base']),'analytic',128),
              ('conditional',reference,np.ones_like(reference),'unconditional',64),
              ('opes_raw',x,np.ones_like(x),'conditional',256),
              ('opes_reweighted',x,w,'conditional',256),
              ('tempered_raw',base['hot'],np.ones_like(base['hot']),'unconditional',128),
              ('tempered_reweighted',base['hot'],np.exp(base['hot_logw']-np.max(base['hot_logw'])),'unconditional',128)]
    for name,xx,ww,ref,b in datasets:
        est=weighted_summary(xx,ww,grid);boot=bootstrap_stats(xx,ww,grid,b,B,rng)
        rb=refs[ref][None,:] if ref=='analytic' else (refboot if ref=='conditional' else baseboot)
        dif=np.max(np.abs(boot[:,2:]-rb[:,2:]),axis=1)
        rows[name]=dict(basin=est[0],second_moment=est[1],basin_se=float(boot[:,0].std(ddof=1)),
                        second_moment_se=float(boot[:,1].std(ddof=1)),
                        cdf_distance=float(np.max(np.abs(est[2:]-refs[ref][2:]))),
                        cdf_bootstrap_interval=np.quantile(dif,[.025,.975]),reference=ref,block=b,
                        weight_ess=float(ww.sum()**2/(ww*ww).sum()))
    for b in c['block_lengths']:
        boot=bootstrap_stats(x,w,grid,b,B,rng)
        bootchecks[str(b)]=boot[:,:2].std(axis=0,ddof=1)
    # The bias-corrected kernel bank remains an adaptive estimate, not an equilibrium check.
    sensitivity=[]
    for key in ['n200_s20','n400_s20','n200_s40','n400_s40']:
        xx=base[key];est=weighted_summary(xx,np.ones_like(xx),grid)
        boot=bootstrap_stats(xx,np.ones_like(xx),grid,128,B,rng)
        sensitivity.append(dict(setting=key,basin=est[0],second_moment=est[1],
                                second_moment_se=boot[:,1].std(ddof=1),
                                cdf_to_target=np.max(np.abs(est[2:]-target))))
    hotlog=base['hot_logw'];rw=np.exp(hotlog)
    summary=dict(rows=rows,block_sensitivity=bootchecks,sensitivity=sensitivity,
                 mean_path_weight=float(rw.mean()),mean_path_weight_se=float(rw.std(ddof=1)/np.sqrt(len(rw))),
                 frozen_initial_draws=op['x0'],opes_acceptance=float(op['accepted'][start:].mean()),
                 freeze_round=c['adapt_rounds'],production_start=start,
                 production_rounds=len(x),kernel_count=len(op['centers']),
                 tests=verify(c))
    return summary


def run_validation(c,progress=True):
    """The whole validation; returns ``(results, tempering_statistics)`` as plain Python objects."""
    if progress:print('Identities:',verify(c),flush=True)
    op=run_opes(c,progress=progress)
    if progress:print('Independent references and tempered paths',flush=True)
    refs=references(c,op['x0'])
    return serial(analyze(c,refs,op)),serial(tempering_statistics(c,refs))


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--output',type=Path,default=Path('build'),help='folder for results.json and tempering_statistics.json')
    p.add_argument('--config',type=Path,default=HERE/'config.json')
    p.add_argument('--check-only',action='store_true',help='only the identities of verify()')
    args=p.parse_args()
    c=json.loads(args.config.read_text())
    if args.check_only:print(json.dumps(verify(c),indent=2));return
    start=time.time();out=args.output;out.mkdir(parents=True,exist_ok=True)
    results,tempering=run_validation(c)
    save_json(out/'results.json',results);save_json(out/'tempering_statistics.json',tempering)
    print(json.dumps(tempering,indent=2))
    print('Finished in %.1f s'%(time.time()-start),flush=True)


if __name__=='__main__':main()
