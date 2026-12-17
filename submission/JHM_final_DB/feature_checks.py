"""Exact two-group Shapley decomposition for the hybridization channel and additional tabular baselines."""
import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.ensemble import GradientBoostingRegressor
import run_final as rf
T=rf.training;R=rf.F/'results'
@torch.inference_mode()
def main():
 torch.set_num_threads(1);m=T.read_manifest(R/'split_manifest.csv');raw=T.load_raw_graphs(m);obs=m.set_index('row_id').logk
 pairs=pd.read_csv(R/'heldout_mask_predictions.csv').query("fragment=='alkene'")[['row_id','i','j']].drop_duplicates()
 outputs=[];pred=[]
 for fold in range(5):
  test=m[m.outer_fold==fold];train=m[m.outer_fold!=fold]
  folder=R/'fold_artifacts'/f'fold_{fold}'
  inner=pd.read_csv(folder/'inner_split.csv');it=inner.query("inner_role=='train'").row_id;iv=inner.query("inner_role=='validation'").row_id
  def x(ids):return np.stack([raw[i].tabular.numpy().ravel() for i in ids])
  for label,options in [('SVR',[(c,make_pipeline(StandardScaler(),SVR(C=c,epsilon=.1))) for c in [1,10,100]]),('Gradient boosting',[(dep,GradientBoostingRegressor(max_depth=dep,n_estimators=150,learning_rate=.05,random_state=17)) for dep in [1,2,3]])]:
   errors=[np.mean((mdl.fit(x(it),obs.loc[it]).predict(x(iv))-obs.loc[iv])**2) for param,mdl in options]
   param,mdl=options[np.argmin(errors)];y=mdl.fit(x(train.row_id),train.logk).predict(x(test.row_id))
   pred.extend(test.assign(model=label,predicted=y,chosen_setting=param)[['row_id','outer_fold','parent_id','model','logk','predicted','chosen_setting']].to_dict('records'))
  for name in ['GINE_graph','GINE_full']:
   for seed in T.SEEDS:
    net,sc,_=T.load_checkpoint(folder/f'{name}_s{seed}.pt')
    for row in test.itertuples():
     marks=pairs[pairs.row_id==row.row_id]
     if marks.empty:continue
     graph=raw[row.row_id];alk=sorted(set(marks.i)|set(marks.j));sp2=set(torch.where(graph.x[:,11]==2)[0].tolist())
     group1=set(alk)&sp2;group2=sp2-set(alk)
     def value(on1,on2):
      g=graph.clone();off=(set() if on1 else group1)|(set() if on2 else group2)
      g.x[list(off),11]=3.
      return T.forward_batch(net,T.Batch.from_data_list([T.scale_graph(g,sc,name)])).item()
     v00=value(False,False);v10=value(True,False);v01=value(False,True);v11=value(True,True)
     phia=((v10-v00)+(v11-v01))/2;phib=((v01-v00)+(v11-v10))/2
     assert abs(phia+phib-(v11-v00))<1e-7
     outputs.append(dict(row_id=row.row_id,parent_id=row.parent_id,outer_fold=fold,model=name,seed=seed,alkene_sp2_atoms=len(group1),other_sp2_atoms=len(group2),alkene_phi=phia,other_phi=phib))
 pd.DataFrame(outputs).to_csv(R/'hybridization_group_shapley.csv',index=False)
 pd.DataFrame(pred).to_csv(R/'additional_tabular_predictions.csv',index=False)
if __name__=='__main__':main()

