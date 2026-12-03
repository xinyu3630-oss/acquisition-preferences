from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import json,hashlib,itertools,sys
import pandas as pd,numpy as np
import argparse
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
if a.out.exists():raise SystemExit('Use a new output directory.')
O=a.out.resolve();O.mkdir(parents=True)
R=ROOT/'experiment';W=ROOT/'paper_analysis' 
sys.path.insert(0,str(W/'e14_extension'))
from analyze_e14 import validate
runs={'E14':'e14_reacher_controls_10seed_20261123','E16':'e16_reacher_closed_loop_epochs_dev_20261124','E17':'e17_reacher_epochs240_dev_20261124','E18':'e18_reacher_frozen_confirm_5seed_20261124'}
issues=[];checks=[];configs={};effects=[];summary_all=[];mechanisms=[];hashes={}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ck(test,label,detail=''):
 checks.append({'check':label,'pass':bool(test),'detail':str(detail)})
 if not test:issues.append(checks[-1])
for label,folder in runs.items():
 p=R/'results'/folder;cfg=json.loads((p/'config.json').read_text());configs[label]=cfg
 data={n:pd.read_csv(p/f'{n}.csv') for n in ['rows','episodes','selection_log','round_audit']}
 for n in ['config.json',*[f'{x}.csv' for x in data]]:hashes[str((p/n).relative_to(ROOT))]=sha(p/n)
 epochs=[60] if label=='E14' else cfg['epochs']
 for e in epochs:
  frames={n:df if label=='E14' else df[df.epochs==e].drop(columns='epochs') for n,df in data.items()}
  try:validate(dict(cfg,epochs=e),*(frames[n] for n in ['rows','episodes','selection_log','round_audit']));ck(True,f'{label}/{e} raw validation',f'{len(frames["episodes"])} episode rows; labels, seed-scene grid, selected indices, cache calls, caps')
  except Exception as ex:ck(False,f'{label}/{e} raw validation',repr(ex))
 ep=data['episodes'].copy();rows=data['rows'].copy();logs=data['selection_log'].copy()
 if label=='E14':
  for frame in [ep,rows,logs]:frame['epochs']=60
 calc=rows.groupby(['epochs','method','budget']).agg(success_mean=('success','mean'),success_std=('success','std'),final_distance_mean=('final_distance','mean'),final_distance_std=('final_distance','std')).reset_index()
 ap=R/'results/e14_reacher_controls_analysis_20261123' if label=='E14' else p
 saved=pd.read_csv(ap/'summary.csv')
 if label=='E14':saved['epochs']=60
 merged=calc.merge(saved,on=['epochs','method','budget'],suffixes=('_recalc','_saved'))
 err=max((merged[c+'_recalc']-merged[c+'_saved']).abs().max() for c in ['success_mean','success_std','final_distance_mean','final_distance_std'])
 ck(err<1e-12,f'{label} means/sample-SD',err);calc['cohort']=label;summary_all.append(calc)
 metrics=['joint_speed','distance_to_target','selected_novelty']
 per=logs.groupby(['epochs','method','checkpoint','training_seed'])[metrics].mean()
 mech=per.groupby(['epochs','method','checkpoint']).agg(['mean','std']);mech.columns=['_'.join(c) for c in mech.columns];mech=mech.reset_index()
 ms=pd.read_csv(ap/'selection_summary.csv')
 if label=='E14':ms['epochs']=60
 mm=mech.merge(ms,on=['epochs','method','checkpoint'],suffixes=('_recalc','_saved'))
 err=max((mm[c+'_recalc']-mm[c+'_saved']).abs().max() for c in mech.columns if c not in ['epochs','method','checkpoint'])
 ck(err<1e-12,f'{label} selection seed-first summaries',err);mech['cohort']=label;mechanisms.append(mech)
 # Recompute all supplied contrast rows independently from raw seed x scene matrices.
 fx=pd.read_csv(ap/('paired_analysis.csv' if label=='E14' else 'paired_effects.csv'))
 if label=='E14':fx['epochs']=60;fx['kind']='method'
 ns=len(cfg['seeds']);nc=cfg['eval_episodes'];nb=50000 if label in ['E14','E18'] else 10000
 rng=np.random.default_rng(20261123 if label=='E14' else 20261124)
 sw=rng.multinomial(ns,np.full(ns,1/ns),nb)/ns;cw=rng.multinomial(nc,np.full(nc,1/nc),nb)/nc
 matrices={}
 for (e,b,m),g in ep.groupby(['epochs','budget','method']):
  for metric in ['success','final_distance']:matrices[e,b,m,metric]=g.pivot(index='training_seed',columns='episode_seed',values=metric).loc[cfg['seeds']].to_numpy()
 maxerr=0
 for row in fx.to_dict('records'):
  b,metric=row['budget'],row['metric'];ref,cmp=row.get('reference'),row.get('comparison')
  def mat(e,m):return matrices[e,b,m,metric]
  if row['kind']=='method':diff=mat(row['epochs'],cmp)-mat(row['epochs'],ref)
  elif row['kind']=='duration':diff=mat(row['comparison_epochs'],row['method'])-mat(row['reference_epochs'],row['method'])
  else:diff=(mat(row['comparison_epochs'],cmp)-mat(row['comparison_epochs'],ref))-(mat(row['reference_epochs'],cmp)-mat(row['reference_epochs'],ref))
  # Multinomial row/column weights reproduce sampling with replacement without joining cohorts.
  boot=np.einsum('bi,ij,bj->b',sw,diff,cw,optimize=True)
  rec=dict(row,cohort=label,source_file=str((ap/('paired_analysis.csv' if label=='E14' else 'paired_effects.csv')).relative_to(ROOT)))
  for name,v in [('mean_diff',diff.mean()),('ci95_low',np.quantile(boot,.025)),('ci95_high',np.quantile(boot,.975))]:
   maxerr=max(maxerr,abs(v-row[name]));rec['recalc_'+name]=float(v)
  if label=='E14' or (label=='E18' and row.get('family_size')==2):
   tail=.025/int(row['family_size'])
   for name,q in [('family_interval_low',tail),('family_interval_high',1-tail)]:
    v=np.quantile(boot,q);maxerr=max(maxerr,abs(v-row[name]));rec['recalc_'+name]=float(v)
  effects.append(rec)
 ck(maxerr<1e-12,f'{label} ALL paired bootstrap contrasts',f'{len(fx)} rows; max abs delta {maxerr}')
 # Verify frozen code hashes and per-job manifests; do not execute training code.
 for name,h in cfg.get('source_hashes',{}).items():
  src=W/'e14_extension/run_e14.py' if name=='e14_runner' else (W/'e14_extension'/name if name.startswith(('run_e','analyze_e')) else R/name)
  ck(src.exists() and sha(src)==h,f'{label} source hash {name}')
 print(label,'finished',flush=True)
# 120-epoch development records are shared, not additional observations.
p16=R/'results'/runs['E16'];p17=R/'results'/runs['E17']
for n in ['rows','episodes','selection_log','round_audit']:
 a=pd.read_csv(p16/f'{n}.csv');b=pd.read_csv(p17/f'{n}.csv');a=a[a.epochs==120].reset_index(drop=True);b=b[b.epochs==120].reset_index(drop=True)
 ck(a.equals(b),f'E16/E17 120-epoch reuse identical {n}')
# Verify E18 train/evaluation seeds against recorded earlier cohorts.
for label in ['E14','E16','E17']:
 a=configs['E18'];b=configs[label]
 ck(not(set(a['seeds'])&set(b['seeds'])),f'E18 independent train seeds vs {label}')
 ck(not(set(range(a['eval_seed_base'],a['eval_seed_base']+a['eval_episodes']))&set(range(b['eval_seed_base'],b['eval_seed_base']+b['eval_episodes']))),f'E18 separate scenes vs {label}')
curves=pd.read_csv(p17/'learning_curves.csv');print('CURVE_COLUMNS',curves.columns.tolist(),flush=True)
pd.concat(summary_all).to_csv(O/'recomputed_summary.csv',index=False);pd.concat(mechanisms).to_csv(O/'recomputed_mechanisms.csv',index=False);pd.DataFrame(effects).to_csv(O/'recomputed_effects.csv',index=False)
(O/'core_checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2));(O/'source_hashes.json').write_text(json.dumps(hashes,ensure_ascii=False,indent=2));(O/'configs.json').write_text(json.dumps(configs,ensure_ascii=False,indent=2))
print('CHECKS',len(checks),'FAILURES',len(issues));print(json.dumps(issues,ensure_ascii=False))

if issues:raise SystemExit('Core statistical validation failed; see core_checks.json')
