#!/usr/bin/env python3
"""Do the standalone double-well code and the sampler of the package run the same algorithm?

    python compare_with_package.py [--rounds 400] [--walkers 32] [--steps 64] [--kappa 1.0] [--output FILE]

Both run shooting moves on the sampler inputs of Algorithm 18 with the paper's parameters: the standalone
``core.py`` on one coordinate, and the study driver of ``tps_cofolding`` on the double well of
``tps_cofolding.backends.toy``. Two cases are compared, each from chains of ``walkers`` walkers:

``unbiased``   no bias, every shooting move is accepted;
``harmonic``   the static bias V(s) = kappa s^2 / 2 (in kT) on the well coordinate, the same in both codes, so that
               the acceptance probability min(1, exp(-dV)) of a shooting move is tested on a known bias.

For each case the script reports the acceptance rate of the shooting move, the rate of basin changes per round, the
mean of s^2 and the barrier occupancy (|s| < 0.4) after a burn-in of one fifth of the rounds, with a standard error
from the spread over walkers, and the difference of the two codes in units of its standard error. The shooting
index is drawn uniformly from 1 to the last noisy step in both codes (the package never shoots from step 0; the
paper's drivers draw from 0 to the last noisy step).

Needs ``tps_cofolding`` on the path besides numpy and scipy.
"""
import argparse
import copy
import json
import os
import sys
import tempfile
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
KBT=2.49434


def summarize(s,accepted,burn):
    """Per-walker statistics of ``s[round, walker]`` after ``burn`` rounds: mean and standard error over walkers."""
    x=s[burn:];acc=accepted[burn:]
    per=dict(acceptance=acc.mean(axis=0),
             basin_change=(np.sign(x[1:])!=np.sign(x[:-1])).mean(axis=0),
             second_moment=(x*x).mean(axis=0),
             barrier=(np.abs(x)<.4).mean(axis=0),
             right_basin=(x>0).mean(axis=0))
    return {k:dict(mean=float(v.mean()),se=float(v.std(ddof=1)/np.sqrt(len(v)))) for k,v in per.items()}


def standalone(c,rounds,walkers,kappa,seed):
    """Chains of the standalone code; returns ``(s, accepted)`` with shape ``(rounds, walkers)``."""
    from core import schedule,generate,propose
    rng=np.random.default_rng(seed)
    s,t,nu=schedule(c);L=len(t);noisy=int(np.count_nonzero(nu))
    p,e,d=generate(rng.normal(0,s[0],walkers),rng.normal(size=(walkers,L)),s,t,nu,c['eta'],0.,c['a'],c['variance'])
    out=np.empty((rounds,walkers));acc_all=np.empty((rounds,walkers),bool)
    for r in range(rounds):
        k=int(rng.integers(1,noisy))
        pp,ep,dp=propose(p,e,d,rng.normal(size=(walkers,L)),k,c['pcn_correlation'],s,t,nu,c['eta'],0.,c['a'],c['variance'])
        dv=.5*kappa*(pp[:,-1]**2-p[:,-1]**2)
        acc=rng.random(walkers)<np.exp(np.minimum(0.,-dv))
        p[acc]=pp[acc];e[acc]=ep[acc];d[acc]=dp[acc]
        out[r]=p[:,-1];acc_all[r]=acc
    return out,acc_all


def campaign(c,walkers,kappa,seed,rounds):
    """The same chain as a campaign of the package: uniform shooting index, one shooting move per round."""
    cfg={'name':'toy_compare',
         'system':{'benchmark':'toy_double_well','diffusion_steps':c['steps'],'energy_backend':'none',
                   'toy':{'a':c['a'],'variance':c['variance'],'spectator_variance':.5,'n_atoms':2,
                          'sampler':{'eta':c['eta'],'lambda':c['noise_scale'],'gamma_0':c['churn'],
                                     'gamma_min':c['churn_cutoff'],'rho':c['schedule_power'],
                                     'sigma_min':c['sigma_min'],'sigma_max':c['sigma_max'],'sigma_data':1.0}}},
         'rollout':{'n_sde_steps':c['steps'],'integrator':'af3'},
         'adjoint_sde':{'schedule_power':0.0},
         'study':{'seed':seed,'reshuffle_prob':0.0,'shoot_min_frac':0.0,
                  'checkpoint':{'enabled':True,'interval_rounds':rounds,'keep_last':1,'resume':'never','exact':True},
                  'fes':{'reweight_cv':'well','cv_names':['well'],'grid_min':-4.0,'grid_max':4.0,'n_bins':40,
                         'burnin_fraction':0.2},
                  'collect_replica0_interval':1,'pcn_prob':1.0,'shoot_index_mode':'uniform',
                  'move_schedule':'composed','pcn':{'rho':c['pcn_correlation'],'full_seed':False}},
         # A harmonic restraint of stiffness zero is the unbiased chain: the driver itself runs shooting chains
         # only under a bias, and refuses bias.method none unless every round draws new sampler inputs.
         'bias':{'engine':'torch','method':'restraint','kbt':KBT,'pace':1,'cvs':['well'],
                 'params':{'at':0.0,'kappa':kappa*KBT}},
         'replicas':{'mode':'mw','bias_sharing':'global','exchange_interval':0,
                     'configs':[{'kbt':KBT,'score_scale':1.0,'n_walkers':walkers}]}}
    return cfg


def package(c,rounds,walkers,kappa,seed):
    """Chains of the package's study driver on the toy backend; returns ``(s, accepted)``."""
    import torch
    import yaml
    from tps_cofolding.backends.toy import build_double_well
    from tps_cofolding.campaign.driver import run_oneopes_study
    cfg=campaign(c,walkers,kappa,seed,rounds)
    toy=build_double_well(cfg)
    well=lambda x:toy.cv_fn(x)[...,:1]
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)/'run';out.mkdir();yaml_path=Path(tmp)/'run.campaign.yaml'
        yaml_path.write_text(yaml.safe_dump(cfg))
        summary=run_oneopes_study(copy.deepcopy(cfg),kernel=toy.kernel,cv_fn=well,n_rounds=rounds,output_dir=out,
                                  device='cpu',seed=seed,integrator='af3',n_sde_steps=toy.n_steps,yaml_path=yaml_path)
        with np.load(out/'tps_terminal_ensemble.npz',allow_pickle=False) as z:
            coords=z['coords'];times=z['sample_times']
    # One terminal structure per walker and round, stored round by round in the order of the walkers.
    assert len(coords)==rounds*walkers and np.array_equal(times,np.repeat(np.arange(1,rounds+1),walkers))
    s=toy.model.well_coordinate(torch.as_tensor(coords,dtype=torch.float64)).numpy().reshape(rounds,walkers)
    # An accepted shooting move changes the terminal point; a rejected one repeats it.
    accepted=np.r_[np.ones((1,walkers),bool),s[1:]!=s[:-1]]
    progress=summary['progress']
    return s,accepted,progress['n_shoot_accepted']/progress['n_shoot']


def compare(c,rounds=400,walkers=32,kappa=1.0,seed=1):
    burn=rounds//5;result={}
    for case,k in [('unbiased',0.),('harmonic',float(kappa))]:
        s_a,acc_a=standalone(c,rounds,walkers,k,seed)
        s_b,acc_b,counted=package(c,rounds,walkers,k,seed)
        a=summarize(s_a,acc_a,burn);b=summarize(s_b,acc_b,burn);z={}
        for key in a:
            se=np.hypot(a[key]['se'],b[key]['se'])
            z[key]=float((a[key]['mean']-b[key]['mean'])/se) if se>0 else 0.
        result[case]=dict(kappa=k,standalone=a,package=b,difference_in_standard_errors=z,
                          package_acceptance_counted_by_driver=float(counted),
                          samples_per_code=int((rounds-burn)*walkers))
    return dict(rounds=rounds,burn_in=burn,walkers=walkers,steps=c['steps'],seed=seed,cases=result)


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--rounds',type=int,default=400);p.add_argument('--walkers',type=int,default=32)
    p.add_argument('--steps',type=int,default=64,help='steps of Algorithm 18 (the paper uses 200)')
    p.add_argument('--kappa',type=float,default=1.0,help='stiffness of the static bias, in kT')
    p.add_argument('--seed',type=int,default=1);p.add_argument('--output',type=Path,default=None)
    args=p.parse_args()
    os.environ.setdefault('CUDA_VISIBLE_DEVICES','');os.environ.setdefault('OMP_NUM_THREADS','1')
    os.environ.setdefault('TPS_CROSS_REPLICA_SHOOT_BATCH',str(max(64,args.walkers)))
    import logging
    logging.disable(logging.WARNING)
    c=dict(json.loads((HERE/'config.json').read_text()),steps=args.steps)
    result=compare(c,args.rounds,args.walkers,args.kappa,args.seed)
    text=json.dumps(result,indent=2)
    if args.output is not None:args.output.write_text(text+'\n')
    print(text)


if __name__=='__main__':
    sys.path.insert(0,str(HERE));main()
