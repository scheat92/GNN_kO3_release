"""Paired differences in mean test-fold R2 conditional on the fitted models."""
import argparse
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import r2_score
def check(folder,out,replications=5000):
 orig=pd.read_csv(folder/'results/oof_predictions.csv').query("model=='GINE_full'")[['row_id','logk','parent_id','outer_fold','predicted']].rename(columns={'predicted':'pred_413'})
 data=orig
 for n in [408,407]:
  a=pd.read_csv(out/str(n)/'oof_predictions.csv')
  data=data.merge(a[['row_id','record_id','predicted']] if n==408 else a[['row_id','predicted']],on='row_id',validate='one_to_one').rename(columns={'predicted':f'pred_{n}'})
 assert len(data)==407 and data.parent_id.nunique()==332
 data.to_csv(out/'common407_predictions.csv',index=False)
 sizes=(407,408,413);rng=np.random.default_rng(261204);boots=np.zeros((replications,3));est=np.zeros(3)
 for fold,g in data.groupby('outer_fold'):
  group=g.groupby('parent_id',sort=True);stats=group.logk.agg(['count','sum']).assign(y2=g.assign(y2=g.logk**2).groupby('parent_id').y2.sum())
  for n in sizes:stats[str(n)]=g.assign(se=(g[f'pred_{n}']-g.logk)**2).groupby('parent_id').se.sum()
  t=stats.to_numpy();k=len(t);weights=rng.multinomial(k,np.ones(k)/k,size=replications)
  sums=weights@t;sst=sums[:,2]-sums[:,1]**2/sums[:,0]
  boots+=(1-sums[:,3:]/sst[:,None])/5
  est+=np.array([r2_score(g.logk,g[f'pred_{n}']) for n in sizes])/5
 records=[]
 for ni,nj in [(0,2),(1,2),(0,1)]:
  a=boots[:,ni]-boots[:,nj];l,h=np.quantile(a,[.025,.975])
  records.append(dict(dataset_A=sizes[ni],dataset_B=sizes[nj],evaluation_set='common407',delta_mean_test_R2=est[ni]-est[nj],cluster_bootstrap_95_lo=l,cluster_bootstrap_95_hi=h,resamples=replications))
 pd.DataFrame(records).to_csv(out/'paired_R2_differences.csv',index=False);print(pd.DataFrame(records).to_string(index=False))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model_dir',type=Path);p.add_argument('output_dir',type=Path);a=p.parse_args();check(a.model_dir,a.output_dir)

