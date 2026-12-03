"""E18 frozen confirmation: six methods, new seeds/scenes, 120 and 240 epochs.

Two primary success contrasts: SpeedCap minus RandomFilter at budget 2000,
one per duration. Bonferroni percentile 97.5% intervals control this two-test
family approximately at 95%. Other contrasts remain explicitly exploratory.
No stopping, seed addition, threshold tuning, or duration selection by outcome.
"""
from pathlib import Path
from dataclasses import asdict, replace
import argparse
import hashlib
import json
import platform
import tempfile
import time
import numpy as np
import pandas as pd
import torch
from run_e14 import METHODS, Selector, load_base, source_hashes, write_json
from run_e16_closed_loop_epochs import analyze, NAMES
from analyze_e14 import paired_bootstrap


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_unused(root, out, cfg):
    """Conservative check against recorded configurations, not a global registry."""
    scenes = set(range(cfg.eval_seed_base, cfg.eval_seed_base+cfg.eval_episodes))
    paths=[]
    for path in sorted((root/'results').rglob('config.json')):
        if path.is_relative_to(out):
            continue
        old=json.loads(path.read_text())
        if set(old.get('seeds',[])).intersection(cfg.seeds):
            raise ValueError(f'Training seed reuse: {path}')
        prior=set(old.get('validation_scene_seeds',[])) | set(old.get('policy_evaluation_scene_seeds',[]))
        if 'eval_seed_base' in old and 'eval_episodes' in old:
            prior.update(range(int(old['eval_seed_base']),int(old['eval_seed_base'])+int(old['eval_episodes'])))
        if scenes.intersection(prior):
            raise ValueError(f'Evaluation scene reuse: {path}')
        paths.append(str(path))
    return paths


def confirm_analysis(out, configs, epochs, nboot, smoke):
    analyze(out, configs, epochs, nboot)
    c=configs[epochs[0]]
    ep=pd.read_csv(out/'episodes.csv')
    paired=pd.read_csv(out/'paired_effects.csv')
    paired['inference_role']='secondary_exploratory_pointwise_unadjusted'
    paired['family_interval_low']=np.nan
    paired['family_interval_high']=np.nan
    paired['family_size']=np.nan
    rng=np.random.default_rng(20261124)
    ns,nc=len(c['seeds']),c['eval_episodes']
    sw=rng.multinomial(ns,np.full(ns,1/ns),nboot)/ns
    cw=rng.multinomial(nc,np.full(nc,1/nc),nboot)/nc
    budget=c['budgets'][1]
    for e in epochs:
        g=ep[(ep.epochs==e)&(ep.budget==budget)]
        def matrix(method):
            return g[g.method==method].pivot(index='training_seed',columns='episode_seed',values='success').loc[c['seeds']].to_numpy()
        diff=matrix('coverage_speed_cap')-matrix('coverage_random_filter')
        boot=paired_bootstrap(diff,sw,cw)
        mask=(paired.kind=='method')&(paired.epochs==e)&(paired.budget==budget)&(paired.metric=='success')&(paired.reference=='coverage_random_filter')&(paired.comparison=='coverage_speed_cap')
        assert mask.sum()==1
        paired.loc[mask,'family_interval_low']=np.quantile(boot,.0125)
        paired.loc[mask,'family_interval_high']=np.quantile(boot,.9875)
        paired.loc[mask,'family_size']=2
        paired.loc[mask,'inference_role']='smoke_only' if smoke else 'primary_two_duration_family'
    if smoke:
        paired['inference_role']='smoke_only'
    paired.to_csv(out/'paired_effects.csv',index=False)
    paired[paired.family_size==2].to_csv(out/'primary_comparisons.csv',index=False)
    audit=json.loads((out/'analysis_audit.json').read_text())
    audit.update(warning='SMOKE ONLY' if smoke else 'Five independent new training seeds remain limited. No equivalence or convergence claim. No pooling with development data.',
        intervals='All pointwise95 retained; two primary contrasts additionally have Bonferroni percentile97.5 intervals (approximate family95); all other comparisons exploratory.',
        primary='SpeedCap minus RandomFilter success at budget2000, separately at120 and240 epochs',
        decision='Use family_interval fields for primary evidence, not pointwise95. Values within1e-12 of zero count as zero. A cross-duration claim requires both primary lower bounds above zero; this does not imply superiority to Random.',
        registry='Protocol frozen locally in config before fitting; not an external preregistration.')
    write_json(out/'analysis_audit.json',audit)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root',type=Path,default=Path.cwd())
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--preflight-only',action='store_true')
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    root,out=args.project_root.resolve(),args.out.resolve()
    base=load_base(root)
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    epochs=(1,2) if args.smoke else (120,240)
    nboot=100 if args.smoke else 50000
    cfg=base.TransferConfig(methods=METHODS,seeds=tuple(range(300,305)),
        budgets=(1000,2000,3000),eval_seed_base=1_800_000_000,eval_episodes=100)
    if args.smoke:
        cfg=replace(cfg,seeds=(399,),initial_demos=2,budgets=(150,200),query_batch=50,
                    candidate_episodes=5,eval_episodes=3,eval_seed_base=1_900_000_000)
    check_unused(root,out,cfg)
    env=base.ReacherEnv()
    counts={str(s):len(base.collect_expert_demos(env,cfg.initial_demos,seed=s)) for s in cfg.seeds}
    if max(counts.values())>=cfg.budgets[0]:
        raise ValueError(f'Initial demos exhaust first budget: {counts}')
    hashes=source_hashes(root)
    for name in ('run_e18_frozen_confirmation.py','run_e16_closed_loop_epochs.py','analyze_e14.py'):
        hashes[name]=sha(Path(__file__).with_name(name))
    import mujoco
    config=dict(asdict(cfg),epochs=list(epochs),experiment='E18_frozen_confirmation_v1',
        stage='smoke' if args.smoke else 'independent_confirmation',initial_counts=counts,
        source_hashes=hashes,project_root=str(root),n_boot=nboot,threads=1,
        budget_semantics='expert_labels_used_not_total_oracle_calls',
        primary=dict(reference='coverage_random_filter',comparison='coverage_speed_cap',
                     metric='success',budget=cfg.budgets[1],epochs=list(epochs),family_size=2),
        statistics='pointwise95 for all; Bonferroni97.5 percentile for two primary contrasts; remaining contrasts exploratory',
        stopping_rule='complete all fixed seeds, methods, durations and budgets regardless of outcome',
        training='every fit including initialization starts from scratch; no validation-based early stopping',
        seed_check_scope='recorded configs under project results only',
        versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
                      torch=torch.__version__,mujoco=mujoco.__version__))
    # JSON-normalize tuples before comparing resume configuration.
    config=json.loads(json.dumps(config))
    print(json.dumps(dict(stage=config['stage'],seeds=cfg.seeds,epochs=epochs,
        budgets=cfg.budgets,initial_counts=counts,jobs=len(cfg.seeds)*len(METHODS)*2),indent=2),flush=True)
    if args.preflight_only:
        print('PREFLIGHT PASSED; no formal training performed'); return
    if out.exists():
        if not args.resume: raise FileExistsError('Output exists; use --resume only for unchanged protocol')
        if json.loads((out/'config.json').read_text())!=config: raise ValueError('Resume refused: config/source/runtime changed')
    else:
        out.mkdir(parents=True); write_json(out/'config.json',config)
    configs={}
    for epoch in epochs:
        current=replace(cfg,epochs=epoch)
        configs[epoch]=dict(config,epochs=epoch)
        folder=out/f'epochs{epoch}'; jobs=folder/'jobs'; jobs.mkdir(parents=True,exist_ok=True)
        write_json(folder/'config.json',configs[epoch])
        targets=[]
        for seed in cfg.seeds:
            for method in METHODS:
                target=jobs/f'{method}_seed{seed}'; targets.append(target)
                if (target/'complete.json').exists():
                    saved=json.loads((target/'complete.json').read_text())
                    if not all(sha(target/f'{n}.csv')==saved['sha256'][n] for n in NAMES):
                        raise ValueError(f'Completed output changed: {target}')
                    print('SKIP',epoch,target.name,flush=True); continue
                print('START',epoch,target.name,flush=True); start=time.perf_counter()
                selector=Selector(base,seed); base.select_for_method=selector
                rows,selection,episodes=base.run_method(method,seed,current,env,
                    list(range(cfg.eval_seed_base,cfg.eval_seed_base+cfg.eval_episodes)))
                rows=pd.DataFrame(rows); rows['labels_used']=rows.actual_queries
                rows['oracle_cache_calls_cumulative']=[counts[str(seed)]+sum(r['pool_size']
                    for r in selector.round_rows if r['round']<=n) for n in rows['rounds']]
                selected=pd.DataFrame(selection).merge(pd.DataFrame(selector.detail_rows),
                    on=['round','selection_order'],validate='one_to_one')
                frames=(rows,pd.DataFrame(episodes),selected,pd.DataFrame(selector.round_rows))
                temp=Path(tempfile.mkdtemp(prefix='.incomplete_',dir=jobs))
                for name,frame in zip(NAMES,frames): frame.to_csv(temp/f'{name}.csv',index=False)
                write_json(temp/'complete.json',dict(seconds=time.perf_counter()-start,
                    sha256={n:sha(temp/f'{n}.csv') for n in NAMES}))
                temp.rename(target)
        for name in NAMES:
            pd.concat([pd.read_csv(t/f'{name}.csv') for t in targets],ignore_index=True).to_csv(folder/f'{name}.csv.tmp',index=False)
            (folder/f'{name}.csv.tmp').replace(folder/f'{name}.csv')
    confirm_analysis(out,configs,epochs,nboot,args.smoke)
    write_json(out/'complete.json',dict(validation='passed',stage=config['stage'],
        completed_jobs=len(cfg.seeds)*len(METHODS)*2,
        analysis_sha256={n:sha(out/n) for n in ('summary.csv','paired_effects.csv','primary_comparisons.csv','analysis_audit.json')}))
    print('DONE',out,flush=True)


if __name__=='__main__':
    main()
