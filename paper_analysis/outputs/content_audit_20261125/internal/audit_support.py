from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import pandas as pd,numpy as np,json,hashlib
import argparse
ROOT=Path(__file__).resolve().parents[4]
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
O=a.out.resolve()
if O.exists():raise SystemExit('Use a new output directory.')
if O==ROOT or ROOT in O.parents:raise SystemExit('Choose an output directory outside the package.')
O.mkdir(parents=True)
R=ROOT/'experiment/results'

runs={'E6':'e6_coverage_ablation_5seed','E9':'e9_mujoco_speedcap_threshold_5seed_20261106','E10':'e10_mujoco_cap_mechanism_5seed_20261107','E11':'e11_mujoco_pointmass_obstacle_5seed_20261106','E12-Nav':'e12_nav_uncertainty_10seed_20261107','E12-PM':'e12_pointmass_uncertainty_10seed_20261107'}
checks=[];ef=[];su=[];me=[];cf={}
for lab,folder in runs.items():
 p=R/folder
 if lab=='E9':
  cfg=json.loads((p/'threshold_analysis_config.json').read_text());d=[];rr=[];ll=[]
  for qdir in p.iterdir():
   if not qdir.is_dir() or not(qdir/'episodes.csv').exists():continue
   qcfg=json.loads((qdir/'config.json').read_text());q=qcfg['difficulty_quantile'];tag=f'speedcap_q{round(q*100)}'
   for name,out in [('episodes',d),('rows',rr),('selection_log',ll)]:
    x=pd.read_csv(qdir/f'{name}.csv');x['method']=x.method.replace({'coverage_speed_cap':tag});out.append(x)
  ep=pd.concat(d);rows=pd.concat(rr);logs=pd.concat(ll);fx=pd.read_csv(p/'paired_threshold.csv');seed=20261106
 else:
  cfg=json.loads((p/'config.json').read_text());ep=pd.read_csv(p/'episodes.csv');rows=pd.read_csv(p/'rows.csv');logs=pd.read_csv(p/'selection_log.csv');fx=pd.read_csv(p/('paired_intervention.csv' if lab=='E10' else 'paired_analysis.csv'));seed=20261106 if lab=='E10' else 20261107
 cf[lab]=cfg
 keys=['method','training_seed','budget','episode_seed'];checks.append({'check':lab+' no duplicate episode keys','pass':not ep.duplicated(keys).any()})
 actual=rows['actual_queries'];checks.append({'check':lab+' label budget exact','pass':bool((actual==rows.budget).all())})
 z=ep.groupby(['method','budget','training_seed']).success.mean().reset_index().rename(columns={'training_seed':'seed'}).merge(rows,on=['method','budget','seed'],suffixes=('_raw','_saved'));checks.append({'check':lab+' per-seed success from raw scenes','pass':bool(np.allclose(z.success_raw,z.success_saved,atol=1e-12))})
 calc=ep.groupby(['method','budget','training_seed'])[[m for m in ['success','timeout','final_distance'] if m in ep]].mean().groupby(['method','budget']).agg(['mean','std']);calc.columns=['_'.join(c) for c in calc.columns];calc=calc.reset_index();calc['cohort']=lab;su.append(calc)
 logs=logs.rename(columns={'seed':'training_seed'}) if 'training_seed' not in logs else logs
 metrics=[c for c in ['min_lidar_m','goal_distance_m','speed_norm','low_clearance','speed','joint_speed','clearance','distance_to_goal','distance_to_target','novelty','selected_novelty'] if c in logs]
 print(lab,'LOG_COLUMNS',logs.columns.tolist(),flush=True)
 if metrics:
  gm=logs.groupby(['method','checkpoint','training_seed'])[metrics].mean().groupby(['method','checkpoint']).agg(['mean','std']);gm.columns=['_'.join(c) for c in gm.columns];gm=gm.reset_index();gm['cohort']=lab;me.append(gm)
 # Independent re-evaluation of all paired point estimates; replay exact bootstrap stream where recorded/default seed is available.
 rng=np.random.default_rng(seed);prevpair=None;maxerr=0;maxmean=0
 for row in fx.to_dict('records'):
  pair=(row['reference'],row['comparison']);b=row['budget'];metric=row['metric'];g=ep[ep.budget==b]
  a=g[g.method==pair[0]].pivot(index='training_seed',columns='episode_seed',values=metric).sort_index();c=g[g.method==pair[1]].pivot(index='training_seed',columns='episode_seed',values=metric).loc[a.index,a.columns];diff=c.to_numpy()-a.to_numpy();ns,nc=diff.shape
  meanname='mean_diff' if 'mean_diff' in row else 'mean_diff_comparison_minus_reference';maxmean=max(maxmean,abs(diff.mean()-row[meanname]));row['cohort']=lab;row['source_file']=str((p/('paired_threshold.csv' if lab=='E9' else 'paired_intervention.csv' if lab=='E10' else 'paired_analysis.csv')).relative_to(ROOT));row['recalc_mean_diff']=diff.mean()
  if lab.startswith('E12-Nav') or lab=='E6':
   # PointNav is nested, not the MuJoCo crossed bootstrap. Preserve saved CI; no unrecorded bootstrap seed is assumed for E6.
   row['interval_check']='analysis code + saved interval (nested); raw mean independently recomputed'
  else:
   boots=np.empty(20000)
   for j in range(20000):
    si=rng.integers(0,ns,ns);ci=rng.integers(0,nc,nc);boots[j]=diff[np.ix_(si,ci)].mean()
   lo,hi=np.quantile(boots,[.025,.975]);maxerr=max(maxerr,abs(lo-row['ci95_low']),abs(hi-row['ci95_high']));row['recalc_ci95_low']=lo;row['recalc_ci95_high']=hi;row['interval_check']='raw two-way bootstrap replay'
  ef.append(row)
 checks.append({'check':lab+' all paired means','pass':maxmean<1e-12,'max_error':maxmean})
 if lab not in ['E6','E12-Nav']:checks.append({'check':lab+' all bootstrap intervals','pass':maxerr<1e-12,'max_error':maxerr})
 print(lab,'done','maxmean',maxmean,'maxCI',maxerr,flush=True)
pd.DataFrame(ef).to_csv(O/'support_effects.csv',index=False);pd.concat(su).to_csv(O/'support_summary.csv',index=False);pd.concat(me).to_csv(O/'support_mechanisms.csv',index=False)
(O/'support_checks.json').write_text(json.dumps(checks,indent=2));(O/'support_configs.json').write_text(json.dumps(cf,indent=2));print('FAILURES',[x for x in checks if not x['pass']])
