"""Predict predeclared, state-resolved external observations with the 10 archived full-GINE checkpoints."""
import argparse,tempfile,sys,json,hashlib,math
from pathlib import Path
import numpy as np,pandas as pd,torch
from rdkit import Chem,RDLogger
RDLogger.DisableLog('rdApp.warning')
def run(f,dest,xtb=None):
 sys.path.insert(0,str(f));import frozen_panels as P
 A=P.amide;T=P.T;torch.set_num_threads(1)
 rows=json.loads((dest/'external_screen.json').read_text(encoding='utf8'));obs=[r for r in rows if r['scoring']!='bank only']
 inp={}
 for r in obs:
  name=r['compound'];inp[name,'neutral']=r['smiles']
  if r['scoring']=='pH mixture':
   m=Chem.RWMol(Chem.MolFromSmiles(r['smiles']));sites=[a for a in m.GetAtoms() if a.GetSymbol()=='N' and a.GetTotalNumHs()==1];assert len(sites)==1;a=sites[0];a.SetFormalCharge(-1);a.SetNumExplicitHs(0);a.SetNoImplicit(True);Chem.SanitizeMol(m)
   inp[name,'anion']=Chem.MolToSmiles(m)
 cachefile=dest/'external_quantum.json';cache={} if not cachefile.exists() or xtb else json.loads(cachefile.read_text(encoding='utf8'))
 graphs=[];ids=[]
 for (name,state),sm in inp.items():
  token=name+'|'+state
  pk=next(r['parent_id'] for r in obs if r['compound']==name)
  with tempfile.TemporaryDirectory() as tmp:
   if token not in cache:
    if not xtb:raise ValueError('Missing quantum inputs; supply --xtb')
    xyz=A.xyz_from_smiles(sm,Path(tmp));h,ff=A.quantum(xtb,xyz,sm);cache[token]=dict(compound=name,state=state,smiles=sm,xyz=xyz,homo_eV=h,fukui_minus_heavy=ff.tolist());cachefile.write_text(json.dumps(cache,indent=1),encoding='utf8')
   assert sm==cache[token]['smiles'];graphs.append(A.species_graph(cache[token],tmp,expected_parent=pk));ids.append((name,state))
 fits=[];manifest=f/'results/split_manifest.csv';mh=hashlib.sha256(manifest.read_bytes()).hexdigest();man=T.read_manifest(manifest)
 for fold in range(5):
  for seed in T.SEEDS:
   path=f/'results/fold_artifacts'/f'fold_{fold}'/f'GINE_full_s{seed}.pt';ck=torch.load(path,map_location='cpu',weights_only=True);assert ck['manifest_sha256']==mh and set(ck['train_ids'])==set(man[man.outer_fold!=fold].row_id)
   net,sc,_=T.load_checkpoint(path)
   with torch.inference_mode(): v=T.forward_batch(net,T.Batch.from_data_list([T.scale_graph(g,sc,'GINE_full') for g in graphs])).numpy()
   for (name,state),x in zip(ids,v):fits.append(dict(compound=name,state=state,fold=fold,seed=seed,logk=float(x)))
 fits=pd.DataFrame(fits);fits.to_csv(dest/'external_checkpoint_predictions.csv',index=False)
 mean=fits.groupby(['compound','state']).logk.mean()
 for r in obs:
  name=r['compound'];rate=10**mean[name,'neutral'];frac=0.
  if r['scoring']=='pH mixture':
   frac=1/(1+10**(11.1-r['pH']));rate=(1-frac)*rate+frac*10**mean[name,'anion']
  r.update(predicted=float(rate),anion_fraction=frac,ratio=float(rate/r['observed']),log_error=float(np.log10(rate/r['observed'])))
 pd.DataFrame(obs).to_csv(dest/'external_scored.csv',index=False)
 print(pd.DataFrame(obs).groupby('study').agg(n=('log_error','size'),parents=('parent_id','nunique'),bias=('log_error','mean'),MAE=('log_error',lambda x:np.abs(x).mean())))
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('model_dir',type=Path);a.add_argument('data_dir',type=Path);a.add_argument('--xtb',type=Path);s=a.parse_args();run(s.model_dir.resolve(),s.data_dir.resolve(),s.xtb)

