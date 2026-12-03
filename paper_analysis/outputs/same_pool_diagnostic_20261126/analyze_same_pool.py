"""Read-only first-round diagnostic. Does not import experiment runners or train."""
from pathlib import Path
from collections import Counter
import json, hashlib, argparse
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
parser=argparse.ArgumentParser()
parser.add_argument('--project',type=Path,default=ROOT/'experiment')
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args();args.project=args.project.resolve();R=args.project/'results';O=args.out.resolve()
if O.exists():raise SystemExit('Use a new output directory.')
if O==ROOT or ROOT in O.parents:raise SystemExit('Choose an output directory outside the package.')
O.mkdir(parents=True)
W=Path(__file__).resolve().parents[2]
METHODS=['random','coverage','coverage_random_filter','coverage_speed_cap']
METRICS={'joint_speed':'pool_joint_speed_mean','distance_to_target':'pool_distance_mean','selected_novelty':'pool_novelty_mean'}
manifest={};checks=[];inventory=[];poolrows=[];selectedrows=[];meanrows=[]
def readhash(p):
 manifest[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
def check(name,condition,**extra):
 checks.append(dict(check=name,passed=bool(condition),**extra))
 if not condition:raise AssertionError(name)

for cohort,folder,default_epoch in [('E14','e14_reacher_controls_10seed_20261123',60),('E18','e18_reacher_frozen_confirm_5seed_20261124',None)]:
 P=R/folder
 for name in ['config.json','selection_log.csv','round_audit.csv']:readhash(P/name)
 cfg=json.loads((P/'config.json').read_text())
 files=[p for p in P.rglob('*') if p.is_file()]
 inventory.append(dict(cohort=cohort,path=str(P),files=len(files),extensions=dict(Counter(p.suffix for p in files))))
 for rel,h in cfg['source_hashes'].items():
  q=W/'e14_extension/run_e14.py' if rel=='e14_runner' else (W/'e14_extension'/rel if '/' not in rel else args.project/rel)
  if q.exists():
   readhash(q);check(f'{cohort} source hash: {rel}',manifest[str(q)]==h)
  else:check(f'{cohort} source exists: {rel}',False)
 log=pd.read_csv(P/'selection_log.csv');audit=pd.read_csv(P/'round_audit.csv')
 if default_epoch is not None:log['epochs']=default_epoch;audit['epochs']=default_epoch
 first=log[log['round']==1].copy();af=audit[audit['round']==1].copy()
 check(f'{cohort} first-round configurations complete',len(af)==len(cfg['seeds'])*len(cfg['methods'])*(2 if cohort=='E18' else 1))
 for (epoch,seed),g in first.groupby(['epochs','training_seed'],sort=True):
  ident=f'{cohort}/{epoch}/{seed}';a=af[(af.epochs==epoch)&(af.training_seed==seed)]
  check(ident+' six methods',set(g.method)==set(cfg['methods']) and len(a)==6)
  for col in ['pool_obs_sha256','pool_size','density_bandwidth_squared','speed_threshold']:
   check(ident+' common '+col,a[col].nunique()==1)
  for col in ['pool_size','pool_uncertainty_mean','pool_novelty_mean','pool_distance_mean','pool_joint_speed_mean','query_before']:
   check(ident+' common logged '+col,g[col].nunique()==1)
  check(ident+' initial history count',g.query_before.iloc[0]==cfg['initial_counts'][str(seed)])
  n=int(a.pool_size.iloc[0]);initial=int(g.query_before.iloc[0])
  check(ident+' complete first batch',all(g.groupby('method').size()==100) and (a.selected_count==100).all())
  for method,mg in g.groupby('method'):
   check(ident+'/'+method+' unique valid indices',mg.selected_index.nunique()==100 and mg.selected_index.between(0,n-1).all() and set(mg.selection_order)==set(range(1,101)))
  # Exact index refers to the same state when the full pool byte hash matches.
  cols=['joint_speed','distance_to_target','selected_novelty','selected_uncertainty','selected_density','selected_dwu_score','expert_action_norm','joint_limit_margin']
  spans=g.groupby('selected_index')[cols].agg(lambda x:float(x.max()-x.min()))
  check(ident+' overlapping state diagnostics agree',np.isfinite(spans.to_numpy()).all() and np.max(np.abs(spans.to_numpy()))<1e-10)
  poolrows.append(dict(cohort=cohort,epochs=int(epoch),training_seed=int(seed),pool_size=n,initial_labels=initial,first_batch_labels=100,pool_obs_sha256=a.pool_obs_sha256.iloc[0],unique_logged_indices=int(g.selected_index.nunique()),all_six_methods_same_pool=True,common_initial_history_basis='same deterministic expert demonstration routine and seed; recorded initial count; history vectors not archived'))
  keep=g[g.method.isin(METHODS)].copy();keep.insert(0,'cohort',cohort);selectedrows.append(keep)
  for method in METHODS:
   mg=g[g.method==method]
   for metric,poolcol in METRICS.items():
    selected=float(mg[metric].mean());pool=float(mg[poolcol].iloc[0]);check(ident+'/'+metric+' positive pool mean',pool>0)
    meanrows.append(dict(cohort=cohort,epochs=int(epoch),training_seed=int(seed),method=method,metric=metric,selected_mean=selected,pool_mean=pool,selected_minus_pool=selected-pool,selected_to_pool_ratio=selected/pool,n_selected=100,pool_size=n))

means=pd.DataFrame(meanrows);pools=pd.DataFrame(poolrows);selected=pd.concat(selectedrows,ignore_index=True)
summary=means.groupby(['cohort','epochs','method','metric'],sort=False).agg(n_seeds=('training_seed','nunique'),selected_mean=('selected_mean','mean'),selected_seed_sd=('selected_mean','std'),pool_mean=('pool_mean','mean'),selected_minus_pool_mean=('selected_minus_pool','mean'),selected_to_pool_ratio_mean=('selected_to_pool_ratio','mean'),selected_to_pool_ratio_min=('selected_to_pool_ratio','min'),selected_to_pool_ratio_max=('selected_to_pool_ratio','max'),seeds_above_pool=('selected_minus_pool',lambda x:int((x>1e-12).sum())),seeds_equal_pool=('selected_minus_pool',lambda x:int((x.abs()<=1e-12).sum())),seeds_below_pool=('selected_minus_pool',lambda x:int((x< -1e-12).sum()))).reset_index()
paired=[]
for keys,g in means.groupby(['cohort','epochs','training_seed','metric']):
 cohort,epoch,seed,metric=keys;v=g.set_index('method')
 for comparison,reference in [('coverage','random'),('coverage_random_filter','random'),('coverage_speed_cap','coverage_random_filter')]:
  paired.append(dict(cohort=cohort,epochs=epoch,training_seed=seed,metric=metric,comparison=comparison,reference=reference,mean_difference=v.loc[comparison,'selected_mean']-v.loc[reference,'selected_mean'],pool_normalized_difference=(v.loc[comparison,'selected_mean']-v.loc[reference,'selected_mean'])/v.loc[reference,'pool_mean']))
paired=pd.DataFrame(paired)
pairsummary=paired.groupby(['cohort','epochs','comparison','reference','metric'],sort=False).agg(n_seeds=('training_seed','nunique'),mean_difference=('mean_difference','mean'),seed_sd=('mean_difference','std'),min_seed_difference=('mean_difference','min'),max_seed_difference=('mean_difference','max'),positive_seeds=('mean_difference',lambda x:int((x>1e-12).sum())),zero_seeds=('mean_difference',lambda x:int((x.abs()<=1e-12).sum())),negative_seeds=('mean_difference',lambda x:int((x< -1e-12).sum()))).reset_index()

# Inspect all archived E15 arrays safely; they are not acquisition candidate pools.
P=R/'e15_reacher_baseline_diagnostics_20261124';readhash(P/'config.json');e15=[]
for f in sorted(P.rglob('*.npz')):
 readhash(f)
 with np.load(f,allow_pickle=False) as z:e15.append(dict(path=str(f),arrays={k:dict(shape=list(z[k].shape),dtype=str(z[k].dtype)) for k in z.files}))
inventory.append(dict(cohort='E15',path=str(P),extensions=dict(Counter(f.suffix for f in P.rglob('*') if f.is_file())),arrays=e15))
check('20 within-cohort seed-duration common-pool groups',len(pools)==20)
check('no first-pool reconstruction from union of selected-state diagnostics',(pools.unique_logged_indices<pools.pool_size).all())
check('no original file changed',all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in manifest.items()))
for name,frame in [('common_pool_checks',pools),('first_round_selected_records',selected),('first_round_seed_means',means),('first_round_summary',summary),('first_round_paired_seed_differences',paired),('first_round_paired_summary',pairsummary)]:frame.to_csv(O/(name+'.csv'),index=False)
def relative_metadata(x):
 if isinstance(x,dict):return {k.replace(str(ROOT)+'/',''):relative_metadata(v) for k,v in x.items()}
 if isinstance(x,list):return [relative_metadata(v) for v in x]
 if isinstance(x,str):return x.replace(str(ROOT)+'/','')
 return x
for name,obj in [('checks',checks),('input_manifest',manifest),('artifact_inventory',inventory)]: (O/(name+'.json')).write_text(json.dumps(relative_metadata(obj),ensure_ascii=False,indent=2))
print(summary[summary.method.isin(['coverage','coverage_random_filter'])][['cohort','epochs','method','metric','selected_to_pool_ratio_mean','selected_to_pool_ratio_min','selected_to_pool_ratio_max','seeds_above_pool','n_seeds']].to_string(index=False))
print('\nPAIRED\n',pairsummary.to_string(index=False))
print('checks',len(checks),'all passed; pool groups',len(pools))
