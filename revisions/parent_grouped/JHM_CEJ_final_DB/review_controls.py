"""Prespecified secondary comparisons. Seed-paired fits use the full GINE budget of each fold."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import math
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score
from torch_geometric.data import Batch
import run_final as rf
T=rf.training
R=rf.F/'results'
from alkene_mask import masked
original_scale=T.scale_graph
NAMES={'GINE_no_Fukui':'global_max_fukui','GINE_no_Hammett':'net_hammett_sigma'}
def scale(g,s,name):
 z=original_scale(g,s,name)
 if name in NAMES:z.tabular[:,T.TABULAR_FEATURE_NAMES_V23.index(NAMES[name])]=0
 return z
def fold_job(fold):
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);T.scale_graph=scale
 m=T.read_manifest(R/'split_manifest.csv'); raw=T.load_raw_graphs(m)
 train=m[m.outer_fold!=fold];test=m[m.outer_fold==fold];a=train.row_id.to_numpy();b=test.row_id.to_numpy(); folder=R/'fold_artifacts'/f'fold_{fold}'
 chosen=pd.read_csv(folder/'epoch_selection.csv');budget=int(chosen.query("model=='GINE_full' and selected").epochs.iloc[0])
 records=[]; controls=[]
 masks=pd.read_csv(R/'heldout_mask_predictions.csv')
 masks=masks[(masks.outer_fold==fold)&(masks.model=='GINE_full')&(masks.seed==17)&(masks['mask']=='all_incident')]
 for name in NAMES:
  ys=[]
  for seed in T.SEEDS:
   pred,state=T.run_fit(raw,a,b,name,seed,budget,False);ys.append(pred)
   net=T.ParentGINE(name);net.load_state_dict(state['weights']);net.eval()
   for row_id,group in masks.groupby('row_id'):
    graph=scale(raw[row_id],state['scaler'],name);intact=masked(net,graph,(),'all_incident')
    np.testing.assert_allclose(intact,pred[np.where(b==row_id)[0][0]],atol=2e-5,rtol=0)
    for row in group.itertuples():
     effect=intact-masked(net,graph,(int(row.i),int(row.j)),'all_incident')
     controls.append(dict(outer_fold=fold,seed=seed,model=name,parent_id=row.parent_id,row_id=row_id,fragment=row.fragment,i=row.i,j=row.j,delta=effect))
  records.extend(test.assign(configuration=name,predicted=np.mean(ys,axis=0,dtype=float))[['row_id','outer_fold','parent_id','logk','configuration','predicted']].to_dict('records'))
 perm=[]
 rng=np.random.default_rng(7031+fold)
 shuffles=[rng.permutation(len(b)) for i in range(50)]
 for seed in T.SEEDS:
  net,sc,_=T.load_checkpoint(folder/f'GINE_full_s{seed}.pt')
  batch=Batch.from_data_list([scale(raw[i],sc,'GINE_full') for i in b]);intact=batch.tabular.clone()
  with torch.inference_mode():
   for j,ix in enumerate(shuffles):
    batch.tabular=intact.clone();batch.tabular[:,T.CC]=intact[ix,T.CC]
    for i,v in zip(b,T.forward_batch(net,batch).tolist()):perm.append((fold,seed,j,i,v))
 # Separate interval model. Epoch budget fixed at 80 for all fits before examining calibration residuals.
 inner=pd.read_csv(folder/'inner_split.csv')
 proper=inner.query("inner_role=='train'").row_id.to_numpy();cal=inner.query("inner_role=='validation'").row_id.to_numpy()
 cq=m.set_index('row_id').loc[cal];assert not set(cq.parent_id)&set(train[train.row_id.isin(proper)].parent_id)
 y=np.mean([T.run_fit(raw,proper,np.r_[cal,b],'GINE_full',seed,80,False)[0] for seed in T.SEEDS],axis=0,dtype=float)
 maxima=cq.assign(error=abs(y[:len(cal)]-cq.logk)).groupby('parent_id').error.max().sort_values()
 radius=maxima.iloc[math.ceil(.90*(1+len(maxima)))-1]
 bounds=test.assign(prediction_interval_model=y[len(cal):],lower90=y[len(cal):]-radius,upper90=y[len(cal):]+radius,radius=radius,calibration_parents=len(maxima))
 return records,perm,bounds[['row_id','parent_id','outer_fold','logk','prediction_interval_model','lower90','upper90','radius','calibration_parents']],controls
def main():
 with ProcessPoolExecutor(max_workers=5) as pool: parts=list(pool.map(fold_job,range(5)))
 sensitivity=pd.DataFrame([item for part in parts for item in part[3]])
 sensitivity.to_csv(R/'alternative_ablation_masks.csv',index=False)
 original=pd.read_csv(R/'heldout_mask_predictions.csv').query("model=='GINE_full' and mask=='all_incident'")
 pooled=pd.concat([sensitivity,original],ignore_index=True)
 by_parent=pooled.groupby(['parent_id','row_id','fragment','model']).delta.mean().groupby(level=['parent_id','fragment','model']).mean().unstack('model')
 comparisons=[]
 for fragment in ['alkene','control']:
  sample=by_parent.xs(fragment,level='fragment')
  for name in NAMES:
   effects=(sample[name]-sample.GINE_full).to_numpy()
   rng=np.random.default_rng(5281)
   ci=np.quantile(rng.choice(effects,(10000,len(effects))).mean(axis=1),[.025,.975])
   comparisons.append(dict(fragment=fragment,model=name,parents=len(effects),mean_shift=effects.mean(),lower95=ci[0],upper95=ci[1]))
 pd.DataFrame(comparisons).to_csv(R/'alternative_ablation_mask_summary.csv',index=False)
 rec=pd.DataFrame([r for z in parts for r in z[0]]);rec.to_csv(R/'alternative_ablation_predictions.csv',index=False)
 perm=pd.DataFrame([r for z in parts for r in z[1]],columns=['fold','seed','shuffle','row_id','prediction'])
 p=perm.groupby(['fold','shuffle','row_id']).prediction.mean().reset_index()
 obs=pd.read_csv(R/'split_manifest.csv').set_index('row_id').logk;p['logk']=p.row_id.map(obs)
 metrics=[]
 for (fold,j),v in p.groupby(['fold','shuffle']):
  metrics.append(dict(outer_fold=fold,shuffle=j,R2=r2_score(v.logk,v.prediction),RMSE=np.sqrt(np.mean((v.logk-v.prediction)**2))))
 pd.DataFrame(metrics).to_csv(R/'permutation_metrics.csv',index=False)
 bounds=pd.concat([z[2] for z in parts]);bounds['covered']=bounds.logk.between(bounds.lower90,bounds.upper90);bounds.to_csv(R/'group_prediction_intervals.csv',index=False)
 print('Record and parent coverage',bounds.covered.mean(),bounds.groupby('parent_id').covered.all().mean())
if __name__=='__main__':main()

