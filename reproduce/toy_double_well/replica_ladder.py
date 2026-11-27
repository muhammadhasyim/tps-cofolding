"""Score-tempered replica ladder of the double well: its spacing and the analysis of an exchange run.

``plan`` spaces ten replicas between gamma = 1 and the gamma whose harmonic well is four times hotter, with the
same Kullback-Leibler divergence K between neighbors (K = (gamma_i - gamma_{i+1})^2 Q / 2, Q the mean quadratic
path statistic); ``analyze_ladder`` compares the base replica of an exchange run with a control that runs without
exchange. The driver is ``replica_ladder_opes.py``.
"""
import json
import numpy as np
from scipy.optimize import brentq
from scipy.special import erfc
from core import schedule, generate, statistics


def write_json(path,obj):
    def convert(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        raise TypeError(type(x))
    path.write_text(json.dumps(obj,default=convert,indent=2)+'\n')


def plain(obj):
    """``obj`` with arrays and NumPy scalars turned into lists and Python numbers."""
    def convert(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        raise TypeError(type(x))
    return json.loads(json.dumps(obj,default=convert))


def harmonic_variance(c,gamma,v=.5):
    """Terminal variance of the sampler on a single Gaussian well of variance ``v`` at score scale ``gamma``."""
    s,t,nu=schedule(c)
    k=1-c['eta']*(t-s[1:])*t/(v+t*t)
    delta=np.r_[0.,-nu[1:]/((v+t[:-1]**2)*k[:-1])]
    V=s[0]**2
    for j in range(len(t)):
        V=k[j]**2*((1+(gamma-1)*delta[j])**2*V+nu[j])
    return V


def verify_harmonic(c):
    s,t,nu=schedule(c);rng=np.random.default_rng(c['seed']+c['replica_ladder']['seed_offset']+4)
    x0=rng.normal(0,s[0],65536);z=rng.normal(size=(len(x0),len(t)))
    hot=brentq(lambda g:harmonic_variance(c,g)/harmonic_variance(c,1.)-c['replica_ladder']['hot_harmonic_temperature'],.05,1.)
    checks=[]
    for g in [1.,.6,hot]:
        p,_,_=generate(x0,z,s,t,nu,c['eta'],g-1,0.,.5)
        V=harmonic_variance(c,g);moment=np.mean(p[:,-1]**2)
        se=np.std(p[:,-1]**2,ddof=1)/np.sqrt(len(p))
        assert abs(moment-V)<4*se
        checks.append(dict(gamma=g,recursion_variance=V,generated_second_moment=moment,standard_error=se))
    return checks


def plan(c):
    cfg=c['replica_ladder'];G=cfg['replicas'];N=cfg['pilot_samples']
    s,t,nu=schedule(c);rng=np.random.default_rng(c['seed']+cfg['seed_offset'])
    V0=harmonic_variance(c,1.)
    hot=brentq(lambda g:harmonic_variance(c,g)/V0-cfg['hot_harmonic_temperature'],.05,1.)
    grid=np.linspace(hot,1,21);Q=[];Qse=[]
    for g in grid:
        p,e,d=generate(rng.normal(0,s[0],N),rng.normal(size=(N,len(t))),s,t,nu,c['eta'],g-1)
        q=statistics(e,d,nu)[:,2];Q.append(q.mean());Qse.append(q.std(ddof=1)/np.sqrt(N))
    def ladder(K):
        gs=[1.]
        for i in range(G-1):gs.append(gs[-1]-np.sqrt(2*K/np.interp(gs[-1],grid,Q)))
        return np.array(gs)
    K=brentq(lambda a:ladder(a)[-1]-hot,1e-9,2.)
    gs=ladder(K);actual_Q=[];ref=[]
    # Independent checks at the replicas of the ladder, separate from the planning pilot.
    for g in gs:
        p,e,d=generate(rng.normal(0,s[0],N),rng.normal(size=(N,len(t))),s,t,nu,c['eta'],g-1)
        q=statistics(e,d,nu)[:,2];actual_Q.append(q.mean());ref.append(p[:,-1])
    actual_Q=np.array(actual_Q);kl=.5*np.diff(gs)**2*actual_Q[:-1]
    result=dict(gammas=gs,harmonic_temperatures=[harmonic_variance(c,g)/V0 for g in gs],
        harmonic_variance=.5,hot_gamma=hot,K_star=K,predicted_acceptance=erfc(np.sqrt(K/2)),
        pilot_grid=grid,pilot_Q=Q,pilot_Q_se=Qse,validation_Q=actual_Q,validation_adjacent_KL=kl,
        pilot_samples_per_point=N,calibration='Harmonic v=1/2, finite-step variance ratio; not an exact temperature of the anharmonic mixture.')
    return plain(result)


def iact(x):
    """Integrated autocorrelation time (initial monotone sequence of paired autocovariances)."""
    x=np.asarray(x,float);x=x-x.mean();n=len(x)
    ac=np.fft.irfft(abs(np.fft.rfft(x,n=2*n))**2,n=2*n)[:n]/np.arange(n,0,-1)
    if ac[0]==0:return float('nan')
    ac/=ac[0];pairs=ac[:len(ac)//2*2].reshape(-1,2).sum(axis=1)
    first=np.flatnonzero(pairs<=0);end=first[0] if len(first) else len(pairs)
    return float(max(1.,-1+2*np.minimum.accumulate(pairs[:end]).sum()))


def analyze_ladder(c,f,pl,reference,reference_logweights=None,frozen_bias=None):
    """Base replica with exchange against the control without.

    ``f``: records of the run (``terminal``, ``control_terminal``, ``local_terminal``, ``labels``, ``swaps``,
    ``gammas`` and, under a bias, ``local_accepted`` and ``control_accepted``); ``pl``: the ladder of ``plan``;
    ``reference``: independent paths of the base sampler from the same start, with ``reference_logweights`` equal
    to minus the frozen bias when the run is biased; ``frozen_bias``: ``dict(grid=..., V=...)`` of the biases.
    """
    cfg=c['replica_ladder']
    R=cfg['rounds'];burn=cfg['burn_in']
    reference=np.asarray(reference).ravel();grid=np.linspace(-5,5,401)
    rw=np.ones(len(reference))
    biased=reference_logweights is not None
    if biased:
        logw=reference_logweights;rw=np.exp(logw-logw.max())
    order=np.argsort(reference);cumulative=np.r_[0.,np.cumsum(rw[order])/rw.sum()]
    refcdf=cumulative[np.searchsorted(reference[order],grid,side='right')]
    result=dict(rounds=R,burn_in=burn,replicas=len(f['gammas']),walkers=c['walkers'],schedule=pl,
                reference_basin=float(np.sum(rw*(reference>0))/rw.sum()),reference_second_moment=float(np.sum(rw*reference**2)/rw.sum()),
                biased=biased,reference_kish_ess=float(rw.sum()**2/np.sum(rw**2)))
    result['reference_basin_se']=float(np.sqrt(np.sum(rw**2*((reference>0)-result['reference_basin'])**2))/rw.sum())
    result['reference_second_moment_se']=float(np.sqrt(np.sum(rw**2*(reference**2-result['reference_second_moment'])**2))/rw.sum())
    for name,full in [('exchange',f['terminal'][:,0]),('control',f['control_terminal'])]:
        x=full[burn:];obs=(x>0).mean(axis=1);b=min(256,len(obs)//4);blocks=obs[:len(obs)//b*b].reshape(-1,b).mean(axis=1)
        pooled=np.sort(x.ravel());cdf=np.searchsorted(pooled,grid,side='right')/len(pooled)
        changes=(np.sign(full[1:])!=np.sign(full[:-1]))[burn-1:]
        # Basin-to-basin passages, with |s|<=1 excluded from state assignment.
        passages=[]
        for col in x.T:
            state=np.sign(col[np.abs(col)>1]);passages.append(int(np.sum(state[1:]!=state[:-1])))
        result[name]=dict(basin_probability=float(obs.mean()),basin_block_se=float(blocks.std(ddof=1)/np.sqrt(len(blocks))),
            second_moment=float(np.mean(x*x)),cdf_discrepancy=float(np.max(abs(cdf-refcdf))),
            barrier_probability=float(np.mean(abs(x)<.4)),sign_changes=int(changes.sum()),
            basin_passages_per_slot=passages,iact_basin_mean=iact(obs),
            samples=len(pooled),block_rounds=b)
        moments=(x*x).mean(axis=1);mb=moments[:len(moments)//b*b].reshape(-1,b).mean(axis=1)
        result[name]['second_moment_block_se']=float(mb.std(ddof=1)/np.sqrt(len(mb)))
        result[name]['batch_se_sensitivity']={}
        for size in [64,256,1024]:
            if len(obs)//size<2:continue
            means=obs[:len(obs)//size*size].reshape(-1,size).mean(axis=1)
            result[name]['batch_se_sensitivity'][str(size)]=float(means.std(ddof=1)/np.sqrt(len(means)))
    swap=f['swaps'];rates=[]
    for i in range(len(f['gammas'])-1):
        events=swap[burn:][swap[burn:,:,0]==i]
        rates.append(float(events[:,6].mean()))
    result['neighbor_acceptance']=rates
    # Persistent identities: round trips base -> hottest -> base.
    positions=np.argsort(f['labels'].reshape(R+1,-1),axis=1)//c['walkers'];trips=[]
    for col in positions.T:
        stage=0;count=0
        for i in col[burn:]:
            if stage==0 and i==0:stage=1
            elif stage==1 and i==cfg['replicas']-1:stage=2
            elif stage==2 and i==0:count+=1;stage=1
        trips.append(count)
    result['round_trips_per_identity']=trips
    # Attribute changes into the base to local updates and accepted exchanges.
    result['base_local_sign_changes']=int(np.sum(np.sign(f['local_terminal'][burn:,0])!=np.sign(f['terminal'][burn-1:-1,0])))
    result['base_swap_sign_changes']=int(np.sum(np.sign(f['terminal'][burn:,0])!=np.sign(f['local_terminal'][burn:,0])))
    if biased:
        bg=frozen_bias['grid'];bv=frozen_bias['V'][0]
        basecdf=np.searchsorted(np.sort(reference),grid,side='right')/len(reference)
        for name,full in [('exchange',f['terminal'][:,0]),('control',f['control_terminal'])]:
            values=full[burn:].ravel();bias=np.interp(values,bg,bv,left=-cfg['opes_barrier'],right=-cfg['opes_barrier'])
            weights=np.exp(bias-bias.max());order=np.argsort(values);cum=np.r_[0.,np.cumsum(weights[order])/weights.sum()]
            est=cum[np.searchsorted(values[order],grid,side='right')]
            result[name]['reweighted_basin']=float(np.sum(weights*(values>0))/weights.sum())
            result[name]['reweighted_second_moment']=float(np.sum(weights*values**2)/weights.sum())
            result[name]['reweighted_cdf_discrepancy']=float(np.max(abs(est-basecdf)))
            weights2=weights.reshape(full[burn:].shape);x=full[burn:];b=256;n=len(x)//b
            den=weights2[:n*b].reshape(n,-1).sum(axis=1)
            for observable,label in [(x>0,'basin'),(x*x,'second_moment')]:
                num=(weights2*observable)[:n*b].reshape(n,-1).sum(axis=1)
                influence=num-result[name]['reweighted_'+label]*den
                result[name]['reweighted_'+label+'_block_se']=float(influence.std(ddof=1)/np.sqrt(n)/den.mean())
        result['local_acceptance_per_replica']=f['local_accepted'][burn:].mean(axis=(0,2)).tolist()
        result['control_local_acceptance']=float(f['control_accepted'][burn:].mean())
    return plain(result)
