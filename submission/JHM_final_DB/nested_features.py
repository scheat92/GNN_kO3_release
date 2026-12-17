"""Supplementary nested re-selection of descriptors within the fixed nine-feature candidate pool."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import run_final as rf
T=rf.training;R=rf.F/'results'
original=T.scale_graph
def descriptors(raw,ids):return np.stack([raw[i].tabular.numpy().ravel() for i in ids])
def rank(x,y):return np.argsort(-RandomForestRegressor(n_estimators=300,random_state=17,n_jobs=1).fit(x,y).feature_importances_,kind='stable')
def evaluate(fold):
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 m=T.read_manifest(R/'split_manifest.csv');raw=T.load_raw_graphs(m);obs=m.set_index('row_id').logk
 sub=R/'fold_artifacts'/f'fold_{fold}';inner=pd.read_csv(sub/'inner_split.csv')
 it=inner.query("inner_role=='train'").row_id.to_numpy();iv=inner.query("inner_role=='validation'").row_id.to_numpy()
 outer=m.query('outer_fold!=@fold').row_id.to_numpy();test=m.query('outer_fold==@fold');order=rank(descriptors(raw,it),obs.loc[it])
 active=np.arange(9)
 def select(g,sc,name):
  z=original(g,sc,name);z.tabular[:,np.setdiff1d(np.arange(9),active)]=0;return z
 T.scale_graph=select; scores=[]
 for k in (3,6,9):
  active=order[:k]
  for epochs,rmse in T.run_fit(raw,it,iv,'GINE_full',17,160,True).items():scores.append((rmse,k,epochs))
 err,k,epochs=min(scores);active=rank(descriptors(raw,outer),obs.loc[outer])[:k]
 pr=np.mean([T.run_fit(raw,outer,test.row_id.to_numpy(),'GINE_full',s,epochs,False)[0] for s in T.SEEDS],axis=0,dtype=float)
 out=test.assign(predicted=pr,features=k,epochs=epochs,selected_descriptors='|'.join(T.TABULAR_FEATURE_NAMES_V23[i] for i in active))
 grid=pd.DataFrame(scores,columns=['validation_RMSE','count','epochs']).assign(outer_fold=fold)
 return out,grid
if __name__=='__main__':
 with ProcessPoolExecutor(max_workers=5) as pool:results=list(pool.map(evaluate,range(5)))
 pd.concat([r[0] for r in results]).to_csv(R/'nested_feature_predictions.csv',index=False)
 pd.concat([r[1] for r in results]).to_csv(R/'nested_feature_selection.csv',index=False)

