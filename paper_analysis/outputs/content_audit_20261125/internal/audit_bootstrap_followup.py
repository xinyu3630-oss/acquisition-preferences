from pathlib import Path
import pandas as pd,numpy as np,json
import argparse
ROOT=Path(__file__).resolve().parents[4]
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
O=a.out.resolve()
if O.exists():raise SystemExit('Use a new output directory.')
if O==ROOT or ROOT in O.parents:raise SystemExit('Choose an output directory outside the package.')
O.mkdir(parents=True)
R=ROOT/'experiment/results'

allfx=pd.read_csv(Path(__file__).resolve().parent/'support_effects.csv');checks=[]
for lab,folder,seed in [('E10','e10_mujoco_cap_mechanism_5seed_20261107',20261107),('E6','e6_coverage_ablation_5seed',20261104),('E12-Nav','e12_nav_uncertainty_10seed_20261107',20261107)]:
 ep=pd.read_csv(R/folder/'episodes.csv');ix=allfx.index[allfx.cohort==lab];rng=np.random.default_rng(seed);oldpair=None;pairidx=-1;maxerr=0;maxbootmean=0
 for k in ix:
  row=allfx.loc[k];pair=(row.reference,row.comparison)
  if lab=='E12-Nav' and pair!=oldpair:
   pairidx+=1;rng=np.random.default_rng(seed+pairidx);oldpair=pair
  g=ep[ep.budget==row.budget];a=g[g.method==row.reference].pivot(index='training_seed',columns='episode_seed',values=row.metric);b=g[g.method==row.comparison].pivot(index='training_seed',columns='episode_seed',values=row.metric).loc[a.index,a.columns];diff=b.to_numpy()-a.to_numpy();ns,nc=diff.shape;boot=np.empty(20000)
  for j in range(20000):
   si=rng.choice(ns,ns,replace=True)
   if lab=='E10':boot[j]=diff[np.ix_(si,rng.integers(0,nc,nc))].mean()
   else:boot[j]=np.concatenate([rng.choice(diff[s],nc,replace=True) for s in si]).mean()
  lo,hi=np.quantile(boot,[.025,.975]);err=max(abs(lo-row.ci95_low),abs(hi-row.ci95_high));maxerr=max(maxerr,err)
  if lab!='E10':maxbootmean=max(maxbootmean,abs(boot.mean()-row.bootstrap_mean))
  allfx.loc[k,'recalc_ci95_low']=lo;allfx.loc[k,'recalc_ci95_high']=hi
  allfx.loc[k,'interval_check']='raw nested bootstrap replay' if lab!='E10' else 'raw crossed bootstrap replay; seed 20261107 reproduced'
  if row.metric=='success':print(lab,pair,row.budget,'maxerr',err,flush=True)
 checks.append({'cohort':lab,'seed':seed,'max_interval_error':float(maxerr),'max_bootstrap_mean_error':float(maxbootmean),'seed_provenance':'README' if lab=='E12-Nav' else 'not preserved in analysis config; matching replay, not proof of pre-specification','pass':bool(maxerr<1e-12 and maxbootmean<1e-12)})
 print('DONE',checks[-1],flush=True)
allfx.to_csv(O/'support_effects.csv',index=False);(O/'bootstrap_followup.json').write_text(json.dumps(checks,indent=2))
