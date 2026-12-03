from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np,pandas as pd,json,hashlib
import argparse
ROOT=Path(__file__).resolve().parents[4]
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
O=a.out.resolve()
if O.exists():raise SystemExit('Use a new output directory.')
if O==ROOT or ROOT in O.parents:raise SystemExit('Choose an output directory outside the package.')
O.mkdir(parents=True)
R=ROOT/'experiment/results'
I=O/'internal';I.mkdir()
cohorts={'E14':('e14_reacher_controls_10seed_20261123','e14_reacher_controls_analysis_20261123',20261123,50000),'E18':('e18_reacher_frozen_confirm_5seed_20261124','e18_reacher_frozen_confirm_5seed_20261124',20261124,50000),'E17':('e17_reacher_epochs240_dev_20261124','e17_reacher_epochs240_dev_20261124',20261124,10000)}
raw={};hashes={};checks=[];rec=[];seedrec=[];loorec=[]
def hashfile(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for label,(folder,analysis,bs,nboot) in cohorts.items():
 p=R/folder;ap=R/analysis
 for f in ['episodes.csv','rows.csv','config.json']:
  hashes[str(p/f)]=hashfile(p/f)
 cfg=json.loads((p/'config.json').read_text());ep=pd.read_csv(p/'episodes.csv');rows=pd.read_csv(p/'rows.csv')
 fxpath=ap/('paired_analysis.csv' if label=='E14' else 'paired_effects.csv');hashes[str(fxpath)]=hashfile(fxpath);fx=pd.read_csv(fxpath)
 if label=='E14':ep['epochs']=60;rows['epochs']=60;fx['epochs']=60;fx['kind']='method'
 keys=['epochs','method','training_seed','budget','episode_seed'];assert not ep.duplicated(keys).any()
 assert ep.success.isin([0,1]).all()
 seeds=cfg['seeds'];scenes=list(range(cfg['eval_seed_base'],cfg['eval_seed_base']+cfg['eval_episodes']))
 mats={}
 for (e,m,b),g in ep.groupby(['epochs','method','budget']):
  mat=g.pivot(index='training_seed',columns='episode_seed',values='success').loc[seeds,scenes]
  assert mat.shape==(len(seeds),len(scenes)) and not mat.isna().any().any()
  mats[int(e),m,int(b)]=mat.to_numpy()
  for i,s in enumerate(seeds):
   saved=rows[(rows.epochs==e)&(rows.method==m)&(rows.budget==b)&(rows.seed==s)].success
   assert len(saved)==1 and abs(saved.iloc[0]-mat.iloc[i].mean())<1e-12
 rng=np.random.default_rng(bs);ns=len(seeds);nc=len(scenes)
 sw=rng.multinomial(ns,np.full(ns,1/ns),nboot)/ns;cw=rng.multinomial(nc,np.full(nc,1/nc),nboot)/nc
 raw[label]=(cfg,fx,mats,sw,cw,bs,nboot,fxpath)
 checks.append({'check':label+' complete paired grid and episode-to-seed means','pass':True})
specs=[('E14',60,'coverage_random_filter'),('E18',120,'coverage_random_filter'),('E18',240,'coverage_random_filter'),('E14',60,'random'),('E18',120,'random'),('E18',240,'random'),('E17',240,'coverage')]
for label,epoch,ref in specs:
 cfg,fx,mats,sw,cw,bs,nboot,fxpath=raw[label];cmp='coverage_speed_cap';b=2000;seeds=cfg['seeds'];ns=len(seeds)
 mask=(fx.reference==ref)&(fx.comparison==cmp)&(fx.budget==b)&(fx.metric=='success')
 if label=='E17':
  mask &= (fx.kind=='interaction')&(fx.reference_epochs==120)&(fx.comparison_epochs==240)
  diff=(mats[240,cmp,b]-mats[240,ref,b])-(mats[120,cmp,b]-mats[120,ref,b]);id='E17_interaction_SC_Cov_240_minus_120';family=1
 else:
  mask &= (fx.kind=='method')&(fx.epochs==epoch)
  diff=mats[epoch,cmp,b]-mats[epoch,ref,b];id=f'{label}_{epoch}_SC_'+('RF' if ref=='coverage_random_filter' else 'Random')
  family=2 if label=='E18' and ref=='coverage_random_filter' else 41 if label=='E14' and ref=='random' else 1
 saved=fx.loc[mask];assert len(saved)==1,(id,len(saved));saved=saved.iloc[0]
 boot=np.einsum('bi,ij,bj->b',sw,diff,cw,optimize=True);seedmeans=diff.mean(axis=1);seedboot=sw@seedmeans
 q=[.025,.975,.025/family,1-.025/family]
 tq=np.quantile(boot,q,method='linear');sq=np.quantile(seedboot,q,method='linear')
 delta=max(abs(diff.mean()-saved.mean_diff),abs(tq[0]-saved.ci95_low),abs(tq[1]-saved.ci95_high))
 if family>1:
  delta=max(delta,abs(tq[2]-saved.family_interval_low),abs(tq[3]-saved.family_interval_high))
 assert delta<1e-12,(id,delta)
 checks.append({'check':id+' reproduces original intervals','pass':True,'max_abs_delta_fraction':float(delta)})
 primary=ref=='coverage_random_filter'
 row=dict(contrast_id=id,cohort=label,epochs=epoch,budget=b,metric='success',reference=ref,comparison=cmp,reference_epochs=120 if label=='E17' else None,n_seeds=ns,n_scenes=diff.shape[1],n_boot=nboot,bootstrap_rng_seed=bs,original_role='primary' if primary else 'secondary_exploratory' if label=='E14' else 'exploratory',family_size=family,mean_diff_pp=diff.mean()*100,two_way_95_low_pp=tq[0]*100,two_way_95_high_pp=tq[1]*100,seed_only_95_low_pp=sq[0]*100,seed_only_95_high_pp=sq[1]*100,two_way_family_low_pp=tq[2]*100,two_way_family_high_pp=tq[3]*100,seed_only_family_low_pp=sq[2]*100,seed_only_family_high_pp=sq[3]*100,lower_quantile=q[2],upper_quantile=q[3],positive_seeds=int((seedmeans>1e-12).sum()),zero_seeds=int((abs(seedmeans)<=1e-12).sum()),negative_seeds=int((seedmeans < -1e-12).sum()),seed_difference_sample_sd_pp=seedmeans.std(ddof=1)*100,source=str(fxpath.relative_to(ROOT)))
 loos=[]
 for i,s in enumerate(seeds):
  seedrec.append(dict(contrast_id=id,cohort=label,epochs=epoch,training_seed=s,mean_diff_pp=seedmeans[i]*100,n_scenes=diff.shape[1]))
  val=np.delete(seedmeans,i).mean()*100;loos.append(val)
  loorec.append(dict(contrast_id=id,omitted_training_seed=s,remaining_seeds=ns-1,mean_diff_pp=val,inference='descriptive only; no confidence interval'))
 row['leave_one_seed_out_mean_min_pp']=min(loos);row['leave_one_seed_out_mean_max_pp']=max(loos);rec.append(row)
 np.savez_compressed(I/(id+'_paired_matrix.npz'),difference=diff,training_seeds=np.array(seeds),scene_seeds=np.arange(cfg['eval_seed_base'],cfg['eval_seed_base']+cfg['eval_episodes']))
res=pd.DataFrame(rec);res.to_csv(O/'bootstrap_sensitivity.csv',index=False);pd.DataFrame(seedrec).to_csv(O/'paired_seed_differences.csv',index=False);pd.DataFrame(loorec).to_csv(O/'leave_one_seed_out.csv',index=False)
for p,h in hashes.items():assert hashfile(Path(p))==h
(I/'input_manifest.json').write_text(json.dumps({str(Path(p).relative_to(ROOT)):h for p,h in hashes.items()},indent=2,ensure_ascii=False))
(I/'checks.json').write_text(json.dumps(checks+[{'check':'all input hashes unchanged after analysis','pass':True}],indent=2))
print(res[['contrast_id','mean_diff_pp','two_way_95_low_pp','two_way_95_high_pp','seed_only_95_low_pp','seed_only_95_high_pp','seed_only_family_low_pp','seed_only_family_high_pp','positive_seeds','zero_seeds','negative_seeds','leave_one_seed_out_mean_min_pp','leave_one_seed_out_mean_max_pp']].to_string(index=False))
print('\nSEED DIFFERENCES\n',pd.DataFrame(seedrec).to_string(index=False))
