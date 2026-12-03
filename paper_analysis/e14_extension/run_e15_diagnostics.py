"""E15 development diagnostics; not a new confirmatory performance experiment.

Run beside run_e14.py. Reconstruct selected data using the frozen E14 protocol,
then compare epoch checkpoints on exactly the same data and optimizer trajectory.
Validation trajectories come from a common initial policy, never enter training,
and their expert labels are separately accounted for. No historical tests used.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
import torch
from run_e14 import load_base, Selector, METHODS


def parse_ints(value):
    result=tuple(int(v) for v in value.split(','))
    if not result or len(set(result))!=len(result) or min(result)<0:
        raise argparse.ArgumentTypeError('Expected distinct nonnegative integers')
    return result

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def spearman(x,y):
    a=pd.Series(x).rank().to_numpy();b=pd.Series(y).rank().to_numpy()
    if np.std(a)==0 or np.std(b)==0:return float('nan')
    return float(np.corrcoef(a,b)[0,1])

def collect_validation(base,env,policy,scene_seeds):
    from navlab_mujoco.expert import ReacherExpert
    obs_list=[];actions=[];ids=[]
    for scene in scene_seeds:
        obs=env.reset(seed=int(scene));expert=ReacherExpert(env);expert.reset();done=False
        while not done:
            obs_list.append(obs.copy());actions.append(expert.act().copy());ids.append(scene)
            obs,_,done,_=env.step(policy.act(obs))
    return np.asarray(obs_list,dtype=np.float32),np.asarray(actions,dtype=np.float32),np.asarray(ids)


def fit_checkpoints(base,data,vobs,vact,cfg,seed,epochs,job,env,eval_seeds,trajectory_ids,n_boot):
    """Same initialization/minibatch RNG as base.train_bc; checkpoints share a prefix."""
    from navlab.model import MLPPolicy,EnsemblePolicy
    x=torch.as_tensor(data.obs);y=torch.as_tensor(data.act)
    vx=torch.as_tensor(vobs);vy=torch.as_tensor(vact)
    models=[];optimizers=[];rngs=[]
    for member in range(cfg.ensemble_size):
        ms=seed*100+member;torch.manual_seed(ms);np.random.seed(ms)
        model=MLPPolicy(x.shape[1],y.shape[1],hidden=256,v_max=1.)
        models.append(model);optimizers.append(torch.optim.Adam(model.parameters(),lr=.001))
        rngs.append(np.random.default_rng(ms))
    loss_fn=torch.nn.MSELoss();curve=[];performance=[];diagnostics=[];episodes=[];bins=[]
    started=time.perf_counter()
    for epoch in range(1,max(epochs)+1):
        for member,(model,opt,rng) in enumerate(zip(models,optimizers,rngs)):
            model.train()
            perm=rng.permutation(len(data))
            for start in range(0,len(data),256):
                ids=torch.as_tensor(perm[start:start+256],dtype=torch.long)
                loss=loss_fn(model(x[ids]),y[ids]);opt.zero_grad();loss.backward();opt.step()
            model.eval()
        ensemble=EnsemblePolicy(models)
        with torch.no_grad():
            train_pred=torch.stack([m(x) for m in models]);valid_pred=torch.stack([m(vx) for m in models])
            curve.append(dict(epoch=epoch,train_ensemble_mse=float(loss_fn(train_pred.mean(0),y)),
                              validation_ensemble_mse=float(loss_fn(valid_pred.mean(0),vy)),
                              train_member_mse=float(((train_pred-y)**2).mean()),
                              validation_member_mse=float(((valid_pred-vy)**2).mean())))
        if epoch not in epochs:continue
        prediction,uncertainty=ensemble.predict_with_uncertainty(vobs)
        error=np.mean((prediction-vact)**2,axis=1)
        state_diag=base.state_diagnostics(vobs)
        states=pd.DataFrame(dict(trajectory_seed=trajectory_ids,uncertainty=uncertainty,
                                 action_mse=error,joint_speed=state_diag['joint_speed'],
                                 target_distance=state_diag['distance']))
        states.to_csv(job/f'validation_states_epoch{epoch}.csv',index=False)
        groups=[np.flatnonzero(trajectory_ids==s) for s in np.unique(trajectory_ids)]
        boot=[];brng=np.random.default_rng(20261124+seed)
        for _ in range(n_boot):
            ids=np.concatenate([groups[i] for i in brng.integers(len(groups),size=len(groups))])
            boot.append(spearman(uncertainty[ids],error[ids]))
        boot=np.asarray(boot);finite=boot[np.isfinite(boot)]
        lo,hi=np.quantile(finite,[.025,.975]) if len(finite) else (np.nan,np.nan)
        diagnostics.append(dict(epoch=epoch,spearman=spearman(uncertainty,error),
                                trajectory_bootstrap_ci_low=lo,trajectory_bootstrap_ci_high=hi,
                                n_validation_trajectories=len(groups),n_states=len(states),
                                valid_bootstrap_replicates=len(finite),n_boot=n_boot))
        # Equal-frequency bins are descriptive. Equal scores stay in the same bin.
        if states.uncertainty.nunique()>1:
            states['bin']=pd.qcut(states.uncertainty,5,labels=False,duplicates='drop')
        else:states['bin']=0
        for b,g in states.groupby('bin'):
            bins.append(dict(epoch=epoch,bin=int(b),n_states=len(g),
                             uncertainty_mean=g.uncertainty.mean(),action_mse_mean=g.action_mse.mean(),
                             joint_speed_mean=g.joint_speed.mean(),target_distance_mean=g.target_distance.mean()))
        erows=base.evaluate_episodes(env,ensemble,eval_seeds)
        episodes.extend([dict(epoch=epoch,**r) for r in erows])
        performance.append(dict(epoch=epoch,**base.aggregate_episode_metrics(erows)))
        torch.save({'epoch':epoch,'members':[m.state_dict() for m in models]},job/f'epoch{epoch}.pt')
        print(f'  epoch={epoch} success={performance[-1]["success"]:.3f} rho={diagnostics[-1]["spearman"]:.3f}',flush=True)
    for name,rows in [('learning_curves',curve),('validation_performance',performance),
                      ('uncertainty_diagnostics',diagnostics),('uncertainty_bins',bins),('validation_episodes',episodes)]:
        pd.DataFrame(rows).to_csv(job/f'{name}.csv',index=False)
    return time.perf_counter()-started


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parents[2]/'experiment')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--methods',default=','.join(METHODS))
    parser.add_argument('--seeds',type=parse_ints,default=(210,211,212))
    parser.add_argument('--budget',type=int,default=2000)
    parser.add_argument('--epochs',type=parse_ints,default=(60,120,240))
    parser.add_argument('--validation-scenes',type=int,default=30)
    parser.add_argument('--eval-scenes',type=int,default=100)
    parser.add_argument('--bootstrap',type=int,default=2000)
    args=parser.parse_args()
    root=args.project_root.resolve();out=args.out.resolve()
    methods=tuple(args.methods.split(','));seeds=args.seeds;epochs=tuple(sorted(args.epochs))
    if not methods or set(methods)-set(METHODS) or len(set(methods))!=len(methods):parser.error('Invalid methods')
    if args.budget<1 or min(epochs)<1 or min(args.validation_scenes,args.eval_scenes,args.bootstrap)<1:parser.error('Counts must be positive')
    if args.smoke:
        seeds=(219,);epochs=(1,2);args.budget=150;args.validation_scenes=3;args.eval_scenes=3;args.bootstrap=20
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    base=load_base(root)
    # Preserve E14's intermediate checkpoint batch boundaries: stopping at 1000
    # changes the last query batch, so jumping directly to 2000 is not equivalent.
    acquisition_budgets=tuple(b for b in (1000,2000,3000) if b<args.budget)+(args.budget,)
    cfg=base.TransferConfig(seeds=seeds,methods=methods,budgets=acquisition_budgets,eval_episodes=args.eval_scenes)
    if args.smoke:cfg=replace(cfg,initial_demos=2,epochs=1,candidate_episodes=2,query_batch=50)
    # Explicitly separated, high-valued development scene namespaces.
    bank_seeds=list(range(1_500_000_000,1_500_000_000+args.validation_scenes))
    eval_seeds=list(range(1_600_000_000,1_600_000_000+args.eval_scenes))
    sources=[Path(__file__),Path(__file__).with_name('run_e14.py'),root/'scripts/15_mujoco_budget_transfer.py']
    sources+=sorted((root/'src/navlab').glob('*.py'))+sorted((root/'src/navlab_mujoco').glob('*.py'))
    sources+=sorted((root/'assets/mujoco').glob('*.xml'))
    config=dict(stage='smoke' if args.smoke else 'development_only',methods=methods,seeds=seeds,
                budget=args.budget,acquisition_checkpoints=acquisition_budgets,epoch_checkpoints=epochs,acquisition_epochs=cfg.epochs,
                validation_scene_seeds=bank_seeds,policy_evaluation_scene_seeds=eval_seeds,
                bootstrap=args.bootstrap,source_sha256={str(p):sha(p) for p in sources},
                budget_semantics='training labels only; validation and oracle cache separately counted',
                validation_distribution='frozen initial-policy trajectories shared across methods per seed',
                uncertainty_intervals='per-seed whole-trajectory cluster percentile bootstrap; descriptive, not probability calibration',
                versions=dict(torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__))
    config=json.loads(json.dumps(config))
    # Reject accidental reuse of training seeds already recorded in other studies.
    for path in (root/'results').rglob('config.json'):
        if path.resolve()==out/'config.json':continue
        try:old=json.loads(path.read_text())
        except (ValueError,OSError):continue
        if set(seeds)&set(old.get('seeds',[])) and not args.smoke:
            raise RuntimeError(f'Training seeds overlap {path}; choose new --seeds')
        for key in ('eval_seed_base','test_seed_base'):
            if key in old:
                n=old.get('eval_episodes',old.get('test_episodes',100))
                used=set(range(int(old[key]),int(old[key])+int(n)))
                if used & set(bank_seeds+eval_seeds):raise RuntimeError(f'Development scene collision: {path}')
    if out.exists():
        if not args.resume:raise FileExistsError(f'{out} exists; use a new directory or --resume')
        if json.loads((out/'config.json').read_text())!=config:raise RuntimeError('Resume configuration/source mismatch')
    else:
        out.mkdir(parents=True);(out/'config.json').write_text(json.dumps(config,indent=2))
    original_train=base.train_ensemble
    for seed in seeds:
        env=base.ReacherEnv()
        initial=base.collect_expert_demos(env,cfg.initial_demos,seed=seed)
        if len(initial)>=args.budget:raise RuntimeError('Initial demonstration labels exceed budget')
        init_policy=original_train(initial,cfg,seed)
        vobs,vact,trajectory_ids=collect_validation(base,env,init_policy,bank_seeds)
        np.savez_compressed(out/f'validation_seed{seed}.npz',obs=vobs,act=vact,trajectory_seed=trajectory_ids)
        for method in methods:
            job=out/f'{method}_seed{seed}'
            if (job/'complete.json').exists():continue
            job.mkdir(exist_ok=True)
            print(f'START {method} seed={seed}: reconstructing fixed data',flush=True)
            captured={}
            def capture(data,config,training_seed):
                captured['obs']=data.obs.copy();captured['act']=data.act.copy()
                return original_train(data,config,training_seed)
            selector=Selector(base,seed)
            base.train_ensemble=capture;base.select_for_method=selector
            try:base.run_method(method,seed,cfg,env,eval_seeds)
            finally:base.train_ensemble=original_train
            data=base.subset_dataset(initial,np.arange(len(initial)))
            data.obs=captured['obs'];data.act=captured['act'];assert len(data)==args.budget
            np.savez_compressed(job/'fixed_training_data.npz',obs=data.obs,act=data.act)
            print(f'FIXED DATA {method} seed={seed}: training checkpoints',flush=True)
            elapsed=fit_checkpoints(base,data,vobs,vact,cfg,seed,epochs,job,env,eval_seeds,trajectory_ids,args.bootstrap)
            (job/'complete.json').write_text(json.dumps(dict(training_labels=len(data),
                 acquisition_oracle_calls=len(initial)+sum(r['pool_size'] for r in selector.round_rows),
                 validation_bank_expert_labels=len(vobs),validation_bank_shared_across_methods=True,
                 fixed_dataset_sha256=sha(job/'fixed_training_data.npz'),diagnostic_seconds=elapsed),indent=2))
    for name in ['learning_curves','validation_performance','uncertainty_diagnostics','uncertainty_bins','validation_episodes']:
        frames=[]
        for seed in seeds:
            for method in methods:
                df=pd.read_csv(out/f'{method}_seed{seed}'/f'{name}.csv')
                df.insert(0,'seed',seed);df.insert(0,'method',method);frames.append(df)
        pd.concat(frames,ignore_index=True).to_csv(out/f'{name}.csv',index=False)
    perf=pd.read_csv(out/'validation_performance.csv')
    summary=perf.groupby(['method','epoch']).agg(n_seeds=('seed','nunique'),success_mean=('success','mean'),
              success_seed_std=('success','std'),final_distance_mean=('final_distance','mean')).reset_index()
    summary.to_csv(out/'summary.csv',index=False)
    (out/'complete.json').write_text(json.dumps(dict(status='completed',stage=config['stage'],jobs=len(seeds)*len(methods))))
    print(f'DONE {out}\nDevelopment diagnostics only. Do not pool with E14 or select by formal test performance.',flush=True)


if __name__=='__main__':main()
