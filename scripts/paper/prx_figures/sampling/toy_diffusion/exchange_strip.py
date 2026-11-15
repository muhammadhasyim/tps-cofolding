"""A small two-replica trace for the inline exchange illustration.

Uses the first two frozen replica biases from the full ladder, with three local
TPS moves before each of five swaps. It is a separate pedagogical run, not a
subsequence of the five-replica experiment or a performance estimate. Shooting
indices are uniform on [70,110] to keep every branch visible in the small panel;
this state-independent restriction preserves the same invariant law.
"""
import json
import numpy as np
from core import schedule, generate, propose, statistics, exchange_log_ratio


def make_exchange_strip(c,out):
    cfg=c['exchange_illustration']
    rng=np.random.default_rng(c['seed']+cfg['seed_offset'])
    s,t,nu=schedule(c);L=len(t)
    ex=np.load(out/'exchange.npz')
    gammas=ex['gammas'][:2];bias=ex['bias'][-1,:2]
    grid=np.linspace(c['grid_min'],c['grid_max'],c['grid_points'])
    def V(i,x):return np.interp(x,grid,bias[i],left=-c['opes_barrier'],right=-c['opes_barrier'])
    parts=[generate(rng.normal(0,s[0],1),rng.normal(size=(1,L)),s,t,nu,c['eta'],g-1) for g in gammas]
    p,e,d=[np.concatenate([q[j] for q in parts]) for j in range(3)]
    labels=np.arange(2);initial=p.copy();initial_e=e.copy();records=[]
    for n in range(cfg['attempts']):
        rec={'before':p.copy(),'before_innovations':e.copy(),'labels_before':labels.copy(),'moves':[]}
        for r in range(cfg['local_moves']):
            k=int(rng.integers(cfg['shoot_min'],cfg['shoot_max']+1))
            assert nu[k]>0
            move={'shoot':k,'current':p.copy(),'current_innovations':e.copy()}
            proposals=[];innovations=[];alphas=[];decisions=[];uniforms=[]
            for i,g in enumerate(gammas):
                pp,ep,dp=propose(p[i:i+1],e[i:i+1],d[i:i+1],rng.normal(size=(1,L)),k,c['pcn_correlation'],s,t,nu,c['eta'],g-1)
                assert np.array_equal(pp[0,:k+1],p[i,:k+1])
                alpha=float(np.exp(min(0.,V(i,p[i,-1])-V(i,pp[0,-1]))))
                u=float(rng.random());acc=u<alpha
                proposals.append(pp[0].copy());innovations.append(ep[0].copy())
                alphas.append(alpha);decisions.append(acc);uniforms.append(u)
                if acc:p[i],e[i],d[i]=pp[0],ep[0],dp[0]
            move.update(proposal=np.array(proposals),proposal_innovations=np.array(innovations),
                        alpha=alphas,accepted=decisions,uniform=uniforms,retained=p.copy())
            rec['moves'].append(move)
        stats=statistics(e,d,nu);a,b=p[:,-1]
        terms=[V(0,a),V(0,b),V(1,a),V(1,b)]
        lr=float(exchange_log_ratio(stats[0],stats[1],*gammas,*terms))
        reverse=float(exchange_log_ratio(stats[1],stats[0],*gammas,terms[1],terms[0],terms[3],terms[2]))
        assert abs(lr+reverse)<1e-12
        alpha=float(np.exp(min(0.,lr)));u=float(rng.random());acc=u<alpha
        rec.update(pre_swap=p.copy(),pre_swap_innovations=e.copy(),stats=stats.copy(),
                   bias_terms=terms,log_ratio=lr,alpha=alpha,uniform=u,accepted=acc)
        if acc:p=p[::-1].copy();e=e[::-1].copy();d=d[::-1].copy();labels=labels[::-1].copy()
        assert np.array_equal(p,rec['pre_swap'][::-1] if acc else rec['pre_swap'])
        # Each transferred physical path replays under its destination seed law.
        for i,g in enumerate(gammas):
            z=np.zeros((1,L));active=nu>0
            z[0,active]=(e[i,active]-(g-1)*d[i,active])/np.sqrt(nu[active])
            replay,_,_=generate(p[i:i+1,0],z,s,t,nu,c['eta'],g-1)
            np.testing.assert_allclose(replay[0],p[i],atol=2e-11,rtol=1e-11)
        rec.update(after=p.copy(),after_innovations=e.copy(),labels_after=labels.copy());records.append(rec)
    def serial(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        if isinstance(x,dict):return {k:serial(v) for k,v in x.items()}
        if isinstance(x,list):return [serial(v) for v in x]
        return x
    result=serial(dict(seed=c['seed']+cfg['seed_offset'],gammas=gammas,sigma=s,
                       bias_grid=grid,bias=bias,initial=initial,initial_innovations=initial_e,
                       description=__doc__,config=cfg,attempts=records))
    (out/'exchange_strip.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
