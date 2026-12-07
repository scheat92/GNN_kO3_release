"""Evaluate the same 56 external observations with archived or refitted GINE checkpoints.
Arguments: JHM_CEJ_final_DB, JHM_analyses/external_provenance, refit output.
"""
import hashlib,json,sys,tempfile
from pathlib import Path
import numpy as np,pandas as pd,torch
from sklearn.metrics import r2_score
def main(model_dir,external_dir,out):
 sys.path.insert(0,str(model_dir));import frozen_panels as P
 torch.set_num_threads(1)
 oldmeta,graphs=P.inputs();d=oldmeta[['compound','state','parent_id']].copy();inputs=d.to_dict('records')
 bank=pd.read_csv(external_dir/'expected_external_scored.csv');quantum=json.loads((external_dir/'external_quantum.json').read_text(encoding='utf8'))
 with tempfile.TemporaryDirectory() as tmp:
  for q in quantum.values():
   parent=bank.loc[bank.compound==q['compound'],'parent_id'].unique();assert len(parent)==1
   graphs.append(P.amide.species_graph(q,tmp,expected_parent=parent[0]));inputs.append({'compound':q['compound'],'state':q['state'],'parent_id':parent[0]})
 meta=pd.DataFrame(inputs);assert len(graphs)==len(meta)==37 and not meta[['compound','state']].duplicated().any()
 original=P.observations();original['parent_id']=original.compound.map(oldmeta.set_index('compound').parent_id.to_dict());original['phase']='Initial25'
 new=bank.copy();new['kind']=np.where(new.scoring=='pH mixture','mix','neutral');new['pKa']=np.where(new.kind=='mix',11.1,np.nan);new['condition']=new.pH.astype(str);new['phase']='Additional31'
 obs=pd.concat([original,new],ignore_index=True)[['phase','study','compound','parent_id','condition','kind','pH','pKa','observed']];assert len(obs)==56 and obs.parent_id.nunique()==29
 allobs=[];allspecies=[]
 for n in (413,408,407):
  root=model_dir/'results' if n==413 else out/str(n);manifest=root/'split_manifest.csv';m=pd.read_csv(manifest)
  assert not set(obs.parent_id)&set(m.parent_id);pred=[]
  for fold in range(5):
   for seed in P.T.SEEDS:
    path=(root/'fold_artifacts' if n==413 else root)/f'fold_{fold}'/f'GINE_full_s{seed}.pt';state=torch.load(path,map_location='cpu',weights_only=True)
    assert state['manifest_sha256']==hashlib.sha256(manifest.read_bytes()).hexdigest() and set(state['train_ids'])==set(m[m.outer_fold!=fold].row_id) and set(state['test_ids'])==set(m[m.outer_fold==fold].row_id)
    net,sc,name=P.T.load_checkpoint(path);assert name=='GINE_full'
    with torch.inference_mode():v=P.T.forward_batch(net,P.T.Batch.from_data_list([P.T.scale_graph(g,sc,name) for g in graphs])).numpy().flatten()
    pred.append(meta.assign(dataset=n,fold=fold,seed=seed,logk=v))
  pr=pd.concat(pred);allspecies.append(pr)
  rates=10.**pr.groupby(['compound','state']).logk.mean().astype(float);cond=obs.copy();vals=[]
  for r in cond.itertuples():
   v=rates.loc[r.compound]
   if r.kind=='mix':
    a=1/(1+10**(r.pKa-r.pH));val=(1-a)*v.neutral+a*v.anion
   else:val=v.loc[r.kind]
   vals.append(val)
  cond['dataset']=n;cond['predicted']=vals;cond['ratio']=cond.predicted/cond.observed;cond['log_error']=np.log10(cond.ratio);allobs.append(cond)
  if n==413:
   refold=pd.read_csv(root/'frozen_external_conditions.csv',dtype={'condition':str}).query("model=='GINE_full'");match=cond[cond.phase=='Initial25'].merge(refold,on=['study','compound','condition'],validate='one_to_one',suffixes=('','_orig'));np.testing.assert_allclose(match.predicted,match.predicted_orig,rtol=3e-5);assert len(match)==25
   match=cond[cond.phase=='Additional31'].merge(bank,on=['study','compound','pH'],validate='one_to_one',suffixes=('','_orig'));np.testing.assert_allclose(match.predicted,match.predicted_orig,rtol=3e-5);assert len(match)==31
 results=pd.concat(allobs);results.to_csv(out/'external_56_predictions.csv',index=False);pd.concat(allspecies).to_csv(out/'external_state_predictions.csv',index=False)
 stats=[]
 for n,g in results.groupby('dataset'):
  for label,group in [('all56',g),('Initial25',g[g.phase=='Initial25']),('Additional31',g[g.phase=='Additional31'])]:
   err=group.log_error
   stats.append(dict(dataset=n,panel=label,conditions=len(group),parents=group.parent_id.nunique(),mean_abs_log_error=err.abs().mean(),parent_balanced_MAE=group.assign(ae=err.abs()).groupby('parent_id').ae.mean().mean(),bias=err.mean(),over100fold=int((err.abs()>2).sum())))
 pd.DataFrame(stats).to_csv(out/'external_summary.csv',index=False)
if __name__=='__main__':main(*(Path(x).resolve() for x in sys.argv[1:4]))

