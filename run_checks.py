"""Reproduce saved-record analyses without training. Requires a new output directory."""
from pathlib import Path
import argparse,subprocess,sys,json,os,platform,importlib.metadata
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--skip-figures',action='store_true');a=p.parse_args()
root=Path(__file__).resolve().parent;out=a.out.resolve()
if out==root or root in out.parents:raise SystemExit('Choose an output directory outside the package.')
if out.exists():raise SystemExit('Use a new output directory.')
out.mkdir(parents=True)
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['PYTHONDONTWRITEBYTECODE']='1'
steps=[('source_integrity','analysis/verify_original_files.py',[]),
 ('tables','analysis/reproduce_tables.py',['--out',str(out/'tables')]),
 ('main_statistics','analysis/reproduce_main_statistics.py',['--out',str(out/'main_statistics')]),
 ('same_pool','paper_analysis/outputs/same_pool_diagnostic_20261126/reproduce_from_excerpt.py',['--out',str(out/'same_pool')]),
 ('sensitivity','paper_analysis/outputs/key_analysis_20261126/reproduce_sensitivity.py',['--out',str(out/'sensitivity.csv')])]
if not a.skip_figures:steps.append(('figures','analysis/plot_figures.py',['--out',str(out/'figures')]))
steps.append(('source_integrity_after','analysis/verify_original_files.py',[]))
record={'python':platform.python_version(),'packages':{},'steps':[],'scope':'saved-record analyses; no training; supporting-task confidence intervals are read from archived results, not rerun'}
for n in ['numpy','pandas','matplotlib']:
 try:record['packages'][n]=importlib.metadata.version(n)
 except importlib.metadata.PackageNotFoundError:record['packages'][n]='unavailable'
for name,script,opts in steps:
 print('Running '+name,flush=True)
 with (out/(name+'.log')).open('w') as log:
  r=subprocess.run([sys.executable,str(root/script),*opts],cwd=out,stdout=log,stderr=subprocess.STDOUT)
 record['steps'].append({'step':name,'returncode':r.returncode})
 (out/'validation.json').write_text(json.dumps(record,indent=2)+'\n')
 if r.returncode:raise SystemExit(f'{name} failed; inspect {name}.log')
print('All selected checks passed. Outputs: '+str(out))
