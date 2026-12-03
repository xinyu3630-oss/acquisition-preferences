from pathlib import Path
import argparse,csv,json,hashlib,statistics
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
if args.out.exists():raise SystemExit('Use a new output directory.')
args.out.mkdir(parents=True)
R=ROOT/'experiment/results'
S=ROOT/'paper_analysis/outputs/same_pool_diagnostic_20261126'
def load(p):
 with p.open() as h:return list(csv.DictReader(h))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
dirs={
'E14':R/'e14_reacher_controls_10seed_20261123',
'E14A':R/'e14_reacher_controls_analysis_20261123',
'E15':R/'e15_reacher_baseline_diagnostics_20261124',
'E16':R/'e16_reacher_closed_loop_epochs_dev_20261124',
'E17':R/'e17_reacher_epochs240_dev_20261124',
'E18':R/'e18_reacher_frozen_confirm_5seed_20261124',
'E6':R/'e6_coverage_ablation_5seed',
'NAV':R/'e12_nav_uncertainty_10seed_20261107',
'PM':R/'e12_pointmass_uncertainty_10seed_20261107',
'PMCAP':R/'e11_mujoco_pointmass_obstacle_5seed_20261106',
'E9':R/'e9_mujoco_speedcap_threshold_5seed_20261106',
'E10':R/'e10_mujoco_cap_mechanism_5seed_20261107'}
tables={int(k):v for k,v in json.loads((ROOT/'provenance/table_reference.json').read_text())['tables'].items()}
method={'Random': 'random', 'Coverage': 'coverage', 'RandomFilter': 'coverage_random_filter', 'SpeedCap': 'coverage_speed_cap', 'Uncertainty': 'uncertainty', 'DWU-RBF': 'density_uncertainty'}
checks=[]
def check(name,passed,detail=None):checks.append(dict(check=name,passed=bool(passed),detail=detail))
def norm(s):return s.replace('−','-').replace('+','').replace(' ','')
def pairfmt(mean,sd,dp):return f'{mean:.{dp}f} ± {sd:.{dp}f}'
def by_seed(rows,keys,field):
 d=defaultdict(list)
 for row in rows:d[tuple(row[k] for k in keys)].append(float(row[field]))
 return {k:statistics.mean(v) for k,v in d.items()}
log=load(dirs['E14']/'selection_log.csv')
for row in tables[1]:
 m=method[row[0]]
 for j,field in enumerate(['joint_speed','distance_to_target','selected_novelty'],1):
  vals=list(by_seed([r for r in log if r['method']==m and r['checkpoint']=='2000'],['training_seed'],field).values())
  actual=pairfmt(statistics.mean(vals),statistics.stdev(vals),3)
  check(f'T1 {row[0]} {field}',norm(actual)==norm(row[j]),dict(manuscript=row[j],recomputed=actual))
episodes={k:load(dirs[k]/'episodes.csv') for k in ['E14','E16','E17','E18','E6','PM','PMCAP']}
for tn in [2,3,4]:
 for row in tables[tn]:
  m=method[row[0]]
  for j in range(1,len(row)):
   if tn==2:cohort='E14';budget=[1000,2000,3000][j-1];epoch=None
   elif tn==3:epoch=[60,120,240][j-1];cohort='E16' if epoch!=240 else 'E17';budget=2000
   else:epoch=[120,240][j-1];cohort='E18';budget=2000
   rr=[r for r in episodes[cohort] if r['method']==m and int(r['budget'])==budget and (epoch is None or int(r['epochs'])==epoch)]
   vals=list(by_seed(rr,['training_seed'],'success').values())
   actual=pairfmt(statistics.mean(vals)*100,statistics.stdev(vals)*100,1)
   check(f'T{tn} {row[0]} column{j}',norm(actual)==norm(row[j]),dict(manuscript=row[j],recomputed=actual))
for row in tables[5]:
 budget=int(row[1].replace(',',''))
 if row[0].startswith('PointNav'):cohort='E6';ref='coverage';cmp='coverage_history';sign=-1
 elif 'SpeedCap' in row[0]:cohort='PMCAP';ref='coverage';cmp='coverage_speed_cap';sign=1
 else:cohort='PM';ref='random';cmp='coverage';sign=1
 fx=next(x for x in load(dirs[cohort]/'paired_analysis.csv') if x['reference']==ref and x['comparison']==cmp and x['metric']=='success' and int(x['budget'])==budget)
 mean=float(fx.get('mean_diff',fx.get('mean_diff_comparison_minus_reference')))*100*sign
 lo,hi=float(fx['ci95_low'])*100,float(fx['ci95_high'])*100
 if sign<0:lo,hi=-hi,-lo
 check(f'T5 {row[0]} B{budget} mean',norm(f'{mean:.1f}')==norm(row[3]))
 check(f'T5 {row[0]} B{budget} interval',norm(f'[{lo:.1f}, {hi:.1f}]')==norm(row[4]))
 group=by_seed([x for x in episodes[cohort] if int(x['budget'])==budget and x['method'] in [ref,cmp]],['method','training_seed'],'success')
 seedids=sorted({k[1] for k in group})
 rawmean=statistics.mean([(group[(cmp,s)]-group[(ref,s)])*100*sign for s in seedids])
 check(f'T5 {row[0]} B{budget} raw mean',abs(rawmean-mean)<1e-10)
 check(f'T5 {row[0]} B{budget} seeds',len(seedids)==int(row[2]))

# A small set of trace-critical narrative checks; no new bootstrap or training.
first=load(S/'first_round_summary.csv')
for cohort,epochs,wants in [('E14',60,[2.56,1.45]),('E18',120,[2.65,1.46]),('E18',240,[2.78,1.48])]:
 for metric,want in zip(['joint_speed','distance_to_target'],wants):
  r=next(x for x in first if x['cohort']==cohort and int(x['epochs'])==epochs and x['method']=='coverage' and x['metric']==metric)
  check(f'R1 {cohort} {epochs} {metric}',f"{float(r['selected_to_pool_ratio_mean']):.2f}"==f'{want:.2f}')
audit=[x for x in load(dirs['E14']/'round_audit.csv') if x['method']=='coverage_speed_cap']
check('R2 retention min/max', [f'{v:.2f}' for v in [min(float(x['retained_fraction']) for x in audit)*100,max(float(x['retained_fraction']) for x in audit)*100]]==['79.84','80.04'])
check('R2 threshold violations',all(float(x['selected_above_speed_threshold'])==0 for x in audit))
curves=load(dirs['E17']/'learning_curves.csv')
for epoch,train,val in [(120,'0.04296','0.49088'),(240,'0.01142','0.51033')]:
 rr=[x for x in curves if x['method']=='coverage' and x['labels_used']=='2000' and int(x['epochs_per_fit'])==240 and int(x['epoch'])==epoch]
 check(f'R5 loss epoch{epoch}',[f"{statistics.mean(float(x[c]) for x in rr):.5f}" for c in ['train_ensemble_mse','validation_ensemble_mse']]==[train,val])

(args.out/'checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2))
if not all(x['passed'] for x in checks):raise SystemExit('Table or narrative check failed; see checks.json')
print(f'{len(checks)} table and narrative checks passed.')
