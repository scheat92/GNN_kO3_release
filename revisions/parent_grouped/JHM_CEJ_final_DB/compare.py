"""Compare the mean of the five fold test R2 scores, keeping original rows paired."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error
F=Path(__file__).resolve().parent
OUT=F/'results';OLD=F/'comparison_389_corrected'
def fold_stats(p,training,test):
 rows=[]
 for (model,f),g in p.groupby(['model','outer_fold']):
  e=g.predicted.to_numpy()-g.logk.to_numpy()
  rows.append(dict(training_DB=training,test_population=test,model=model,outer_fold=f,rows=len(g),
    parents=g.parent_id.nunique(),R2=r2_score(g.logk,g.predicted),RMSE=np.sqrt(np.mean(e**2)),MAE=np.mean(abs(e))))
 return pd.DataFrame(rows)
def compare():
 a=pd.read_csv(OLD/'oof_predictions.csv');b=pd.read_csv(OUT/'oof_predictions.csv')
 bm=b[b.row_id.isin(a.row_id)].copy()
 keys=['model','row_id','outer_fold','parent_id'];z=a.merge(bm,on=keys,suffixes=('_389','_expanded'),validate='one_to_one')
 assert len(z)==len(a)==len(bm) and np.allclose(z.logk_389,z.logk_expanded,atol=1e-10,rtol=0)
 size=b.row_id.nunique()
 folds=pd.concat([fold_stats(a,389,'original_389'),fold_stats(b,size,'entire_expanded_DB'),fold_stats(bm,size,'original_389')],ignore_index=True)
 folds.to_csv(OUT/'comparison_by_fold.csv',index=False)
 m=folds.groupby(['training_DB','test_population','model'],as_index=False).agg(rows=('rows','sum'),parents=('parents','sum'),
  folds=('outer_fold','size'),R2_mean=('R2','mean'),R2_sd=('R2','std'),RMSE_mean=('RMSE','mean'),MAE_mean=('MAE','mean'))
 base=m[m.training_DB.eq(389)].set_index('model')
 m['delta_mean_R2_vs_389']=m.R2_mean-m.model.map(base.R2_mean)
 m.to_csv(OUT/'comparison.csv',index=False)
 old=pd.read_csv(OLD/'fold_metrics.csv').groupby('model').R2.mean().to_frame('R2_mean').loc[base.index]
 assert np.allclose(base.R2_mean,old.R2_mean,atol=1e-11,rtol=0)
 # Conditional uncertainty for differences on the same 389 out-of-fold rows.
 # Resample whole parents within each original test fold, evaluating both predictions on identical draws.
 intervals=[]
 for model,v in z.groupby('model'):
  rng=np.random.default_rng(20261204);deltas=[]
  for f,g in v.groupby('outer_fold'):
   g=g.assign(y2=g.logk_389**2,e1=(g.logk_389-g.predicted_389)**2,e2=(g.logk_389-g.predicted_expanded)**2)
   stats=g.groupby('parent_id').agg(n=('row_id','size'),y=('logk_389','sum'),y2=('y2','sum'),e1=('e1','sum'),e2=('e2','sum')).to_numpy()
   draws=rng.integers(0,len(stats),size=(5000,len(stats)))
   n,y,y2,e1,e2=stats[draws].sum(axis=1).T
   deltas.append((e1-e2)/(y2-y*y/n))
  lo,hi=np.quantile(np.mean(deltas,axis=0),[.025,.975])
  intervals.append(dict(model=model,paired_common_rows=389,replicates=5000,delta_R2=float(m[(m.training_DB==size)&(m.test_population=='original_389')&(m.model==model)].delta_mean_R2_vs_389.iloc[0]),conditional_p025=lo,conditional_p975=hi))
 pd.DataFrame(intervals).to_csv(OUT/'paired_common389_intervals.csv',index=False)
 print(m[m.model.isin(['GINE_full','GINE_graph'])].to_string(index=False))
 print(pd.DataFrame(intervals).query("model=='GINE_full'").to_string(index=False))
if __name__=='__main__':compare()

