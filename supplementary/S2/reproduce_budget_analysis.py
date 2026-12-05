"""Replay the post hoc budget contrasts from archived paired outcome matrices.

Run: python reproduce_budget_analysis.py --out /path/to/new_results.csv
Requires NumPy and Python standard library. No training or network access.
The companion input_sha256.json identifies the original archived episode files.
"""
from pathlib import Path
import argparse, csv, json
import numpy as np

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--out',type=Path,required=True)
 a=p.parse_args()
 if a.out.exists():p.error('Choose a new output file to preserve existing results.')
 root=Path(__file__).resolve().parent
 spec=json.loads((root/'budget_analysis_spec.json').read_text())
 results=[]
 for condition in spec['cohorts']:
  co,e=condition['study'],condition['epochs']
  data=np.load(root/f'{co}_{e}_SC_RF_paired_matrices.npz')
  diff=data['differences'];n,c=diff.shape[1:]
  assert diff.shape==(3,n,c) and np.isfinite(diff).all()
  rng=np.random.default_rng(spec['rng_seed'])
  sw=rng.multinomial(n,np.ones(n)/n,spec['resamples'])/n
  cw=rng.multinomial(c,np.ones(c)/c,spec['resamples'])/c
  for low,high in spec['budget_contrasts']:
   delta=diff[np.flatnonzero(data['budgets']==low)[0]]-diff[np.flatnonzero(data['budgets']==high)[0]]
   boot=100*np.einsum('bi,ij,bj->b',sw,delta,cw,optimize=True)
   q=np.quantile(boot,[.025,.975,.025/6,1-.025/6])
   results.append(dict(cohort=co,epochs=e,lower_budget=low,higher_budget=high,mean_difference_of_differences_pp=100*delta.mean(),ci95_low_pp=q[0],ci95_high_pp=q[1],adjusted_low_pp=q[2],adjusted_high_pp=q[3],family_size=6,n_seeds=n,n_scenes=c,n_boot=50000))
 with a.out.open('w',newline='') as h:
  w=csv.DictWriter(h,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
 print(f'Wrote {len(results)} exploratory budget contrasts to {a.out}')
if __name__=='__main__':main()
