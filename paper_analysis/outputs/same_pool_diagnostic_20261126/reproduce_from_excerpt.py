"""Portable reconstruction from included first-round scalar records. No training.
Requires numpy and pandas. Use --out with a new directory.
"""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np

p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
if a.out.exists():raise SystemExit('Use a new output directory; refusing to overwrite.')
root=Path(__file__).resolve().parent
log=pd.read_csv(root/'first_round_selected_records.csv');records=[]
metrics={'joint_speed':'pool_joint_speed_mean','distance_to_target':'pool_distance_mean','selected_novelty':'pool_novelty_mean'}
assert set(log['round'])=={1}
keys=['cohort','epochs','training_seed','method']
for idx,g in log.groupby(keys):
 assert len(g)==100 and g.selected_index.nunique()==100
 for metric,poolcol in metrics.items():
  assert g[poolcol].nunique()==1
  selected=g[metric].sum()/100;pool=g[poolcol].iloc[0]
  records.append(dict(zip(keys,idx),metric=metric,selected_mean=selected,pool_mean=pool,selected_minus_pool=selected-pool,selected_to_pool_ratio=selected/pool,n_selected=len(g),pool_size=g.pool_size.iloc[0]))
computed=pd.DataFrame(records).sort_values(keys+['metric']).reset_index(drop=True)
expected=pd.read_csv(root/'first_round_seed_means.csv').sort_values(keys+['metric']).reset_index(drop=True)
pd.testing.assert_frame_equal(computed[expected.columns],expected,check_dtype=False,rtol=0,atol=1e-12)
pair=[]
for idx,g in computed.groupby(['cohort','epochs','training_seed','metric']):
 v=g.set_index('method')
 for cmp,ref in [('coverage','random'),('coverage_random_filter','random'),('coverage_speed_cap','coverage_random_filter')]:
  diff=v.loc[cmp,'selected_mean']-v.loc[ref,'selected_mean']
  pair.append(dict(zip(['cohort','epochs','training_seed','metric'],idx),comparison=cmp,reference=ref,mean_difference=diff,pool_normalized_difference=diff/v.loc[ref,'pool_mean']))
pair=pd.DataFrame(pair);sort=['cohort','epochs','training_seed','metric','comparison','reference']
expected_pair=pd.read_csv(root/'first_round_paired_seed_differences.csv').sort_values(sort).reset_index(drop=True)
pd.testing.assert_frame_equal(pair.sort_values(sort).reset_index(drop=True)[expected_pair.columns],expected_pair,check_dtype=False,rtol=0,atol=1e-12)
a.out.mkdir(parents=True);computed.to_csv(a.out/'first_round_seed_means.csv',index=False);pair.to_csv(a.out/'first_round_paired_seed_differences.csv',index=False)
print(f'Verified {len(computed)} seed-level metric rows and {len(pair)} paired differences. No training or rollouts.')
