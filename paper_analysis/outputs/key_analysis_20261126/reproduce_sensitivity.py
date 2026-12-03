"""Recompute post hoc sensitivity checks from supplied paired matrices; no training.
Requires numpy and pandas. Run from any directory:
  python reproduce_sensitivity.py --out /path/to/new/recomputed.csv
The output path must not already exist. The source CSVs and matrices are read-only.
"""
from pathlib import Path
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse,itertools
import numpy as np,pandas as pd
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args()
if args.out.exists():raise SystemExit('Refusing to overwrite existing output')
root=Path(__file__).resolve().parent;rows=pd.read_csv(root/'bootstrap_sensitivity.csv');records=[]
for row in rows.itertuples():
 z=np.load(root/'internal'/(row.contrast_id+'_paired_matrix.npz'));d=z['difference'];n,m=d.shape
 assert (n,m)==(row.n_seeds,row.n_scenes)
 rng=np.random.default_rng(row.bootstrap_rng_seed)
 sw=rng.multinomial(n,np.full(n,1/n),row.n_boot)/n;cw=rng.multinomial(m,np.full(m,1/m),row.n_boot)/m
 two=np.einsum('bi,ij,bj->b',sw,d,cw,optimize=True);seed=sw@d.mean(axis=1)
 q=[.025,.975,row.lower_quantile,row.upper_quantile]
 tw=np.quantile(two,q,method='linear')*100;se=np.quantile(seed,q,method='linear')*100
 expectedtw=np.array([row.two_way_95_low_pp,row.two_way_95_high_pp,row.two_way_family_low_pp,row.two_way_family_high_pp])
 expectedse=np.array([row.seed_only_95_low_pp,row.seed_only_95_high_pp,row.seed_only_family_low_pp,row.seed_only_family_high_pp])
 assert np.allclose(tw,expectedtw,atol=1e-10,rtol=0)
 assert np.allclose(se,expectedse,atol=1e-10,rtol=0)
 assert abs(d.mean()*100-row.mean_diff_pp)<1e-10
 if n<=5:
  # Enumerate the probability distribution, using its generalized-inverse CDF.
  # Linear interpolation of only 27 enumerated draws is not its exact CDF quantile.
  idx=np.array(list(itertools.product(range(n),repeat=n)))
  exact=d.mean(axis=1)[idx].mean(axis=1)*100
  assert np.allclose(np.quantile(exact,q,method='inverted_cdf'),se,atol=1e-10,rtol=0)
 records.append({'contrast_id':row.contrast_id,'mean_pp':d.mean()*100,'two_way_95_low_pp':tw[0],'two_way_95_high_pp':tw[1],'seed_only_95_low_pp':se[0],'seed_only_95_high_pp':se[1],'two_way_family_low_pp':tw[2],'two_way_family_high_pp':tw[3],'seed_only_family_low_pp':se[2],'seed_only_family_high_pp':se[3],'matches_report':True})
args.out.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(records).to_csv(args.out,index=False)
print(f'All {len(records)} contrasts verified. Written: {args.out}')
