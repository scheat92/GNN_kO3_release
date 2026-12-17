"""Re-fit the published full GINE with endpoint-based inclusion rules and the frozen parent folds."""
from pathlib import Path
import argparse,hashlib,json,sys,tempfile,time
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error
SUSPECT={'release-382','release-400','release-401','release-409'}
MIXED='release-32'
DIRECT='release-398'
RULES={408:SUSPECT|{MIXED},407:SUSPECT|{MIXED,DIRECT}}
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load_api(folder):
 sys.path.insert(0,str(folder))
 import run_final
 return run_final.training
def score(frame):
 y=frame.logk;p=frame.predicted
 return {'rows':len(frame),'parents':frame.parent_id.nunique(),'R2':r2_score(y,p),'RMSE':np.sqrt(mean_squared_error(y,p)),'MAE':mean_absolute_error(y,p)}
def fit(args):
 n,fold,folder,out,cache=args
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);T=load_api(folder)
 manifest=out/str(n)/'split_manifest.csv';m=pd.read_csv(manifest)
 tr=m[m.outer_fold!=fold];te=m[m.outer_fold==fold]
 assert not set(tr.parent_id)&set(te.parent_id)
 a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=912+fold).split(tr,groups=tr.parent_id))
 assert not set(tr.iloc[a].parent_id)&set(tr.iloc[b].parent_id)
 raw=torch.load(cache,map_location='cpu',weights_only=False)
 inner=T.run_fit(raw,tr.iloc[a].row_id.to_numpy(),tr.iloc[b].row_id.to_numpy(),'GINE_full',T.SEEDS[0],max(T.BUDGETS),True)
 ep=min(T.BUDGETS,key=lambda k:(inner[k],k));dest=out/str(n)/f'fold_{fold}';dest.mkdir(exist_ok=True)
 tr.assign(inner_role=np.where(tr.row_id.isin(tr.iloc[b].row_id),'validation','train')).to_csv(dest/'inner_split.csv',index=False)
 pd.DataFrame([{'epochs':k,'inner_RMSE':v,'selected':k==ep} for k,v in inner.items()]).to_csv(dest/'epochs.csv',index=False)
 print(f'{n} fold {fold}: inner validation selected {ep}',flush=True)
 test=te.copy();pred=[]
 for seed in T.SEEDS:
  v,ck=T.run_fit(raw,tr.row_id.to_numpy(),te.row_id.to_numpy(),'GINE_full',seed,ep,False)
  ck.update(manifest_sha256=digest(manifest),outer_fold=fold)
  path=dest/f'GINE_full_s{seed}.pt';torch.save(ck,path)
  net,scaler,name=T.load_checkpoint(path)
  with torch.inference_mode():
   v2=T.forward_batch(net,T.Batch.from_data_list([T.scale_graph(raw[i],scaler,name) for i in te.row_id])).numpy().flatten()
  np.testing.assert_allclose(v,v2,atol=1e-6,rtol=0);pred.append(v);test[f'pred_s{seed}']=v
 test['predicted']=np.mean(pred,axis=0,dtype=float);test.to_csv(dest/'oof.csv',index=False)
 return n,fold,ep
def main(folder,out,jobs):
 T=load_api(folder);db=pd.read_csv(folder/'final_DB.csv');full=T.read_manifest(folder/'results/split_manifest.csv')
 assert len(full)==413 and digest(folder/'final_DB.csv')=='3ab947fbb974324e238bbae520ce57bdb049086ee6557d41006a47b5e7bf2f7e' and digest(folder/'results/split_manifest.csv')=='6476f99f79328608748d0a23608703a0222e908b3707c0dfdd09e10c1213a012'
 out.mkdir(parents=True,exist_ok=True)
 for n,exclude in RULES.items():
  dest=out/str(n);dest.mkdir(exist_ok=True);df=db[~db.record_id.isin(exclude)].copy();m=full[~full.record_id.isin(exclude)].copy()
  assert len(df)==len(m)==n and set(df.record_id)==set(m.record_id) and m.groupby('parent_id').outer_fold.nunique().max()==1 and df.species_inchikey.is_unique
  if n==408:df.loc[df.record_id==DIRECT,'kinetic_doi']='10.1021/acs.est.4c07119'
  df.to_csv(dest/f'Ozone_DB_{n}.csv',index=False);m.to_csv(dest/'split_manifest.csv',index=False)
 with tempfile.TemporaryDirectory() as tmp:
  cache=Path(tmp)/'author_graphs.pt';torch.save(T.load_raw_graphs(full),cache)
  with ProcessPoolExecutor(max_workers=jobs) as pool:
   futures=[pool.submit(fit,(n,f,folder,out,cache)) for f in range(5) for n in RULES]
   for future in as_completed(futures):print('completed',*future.result(),flush=True)
 original=pd.read_csv(folder/'results/oof_predictions.csv').query("model=='GINE_full'")
 orig=full.merge(original[['row_id','predicted']],on='row_id',validate='one_to_one')
 data={413:orig}
 for n in RULES:
  data[n]=pd.concat([pd.read_csv(out/str(n)/f'fold_{f}/oof.csv') for f in range(5)]).sort_values('row_id')
  data[n].to_csv(out/str(n)/'oof_predictions.csv',index=False)
 common=set(data[407].record_id);rows=[]
 for n,df in data.items():
  for subset,h in [('own',df),('common407',df[df.record_id.isin(common)])]:
   for fold,g in h.groupby('outer_fold'):rows.append(dict(training_set=n,test_set=subset,fold=fold,**score(g)))
 tab=pd.DataFrame(rows);tab.to_csv(out/'fold_metrics.csv',index=False)
 avg=tab.groupby(['training_set','test_set'],as_index=False).agg(rows=('rows','sum'),parents=('parents','sum'),mean_test_R2=('R2','mean'),SD_test_R2=('R2','std'),mean_test_RMSE=('RMSE','mean'),mean_test_MAE=('MAE','mean'));avg.to_csv(out/'mean_fold_metrics.csv',index=False);print(avg.to_string(index=False),flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('model_dir',type=Path);ap.add_argument('output_dir',type=Path);ap.add_argument('--jobs',type=int,default=5);a=ap.parse_args();main(a.model_dir.resolve(),a.output_dir.resolve(),a.jobs)

