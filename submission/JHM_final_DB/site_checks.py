"""Literature-selected site masks, ring subclasses and in-sample sensitivity diagnostic."""
import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from pathlib import Path
import run_final as rf
from recovery_support import recovered_assets
from project_paths import DATASET2_V3_ASSET_MANIFEST_XLSX,DATASET2_V3_SDF_DIR
from alkene_mask import atom_pairs,masked
T=rf.training;R=rf.F/'results'
# Reference centers and competing motifs defined before inspecting these site scores.
SITES={'release-182':('10.1021/es050043l',{'alkene':'[CX3]=[CX3]','carboxamide':'N[C](=O)N','phenyl':'c1ccccc1'}),
       'W26-103':('10.1021/acs.est.8b00996',{'alkene':'[CX3]=[CX3]','protonated amine':'[N+;X4]','aryl ether':'c[O;X2]C','phenyl':'c1ccccc1'}),
       'W26-104':('10.1021/acs.est.8b00996',{'alkene':'[CX3]=[CX3]','protonated amine':'[N+;X4]','aryl ether':'c[O;X2]C','phenyl':'c1ccccc1'})}
def main():
 torch.set_num_threads(1)
 m=T.read_manifest(R/'split_manifest.csv'); raw=T.load_raw_graphs(m)
 assets=pd.read_excel(DATASET2_V3_ASSET_MANIFEST_XLSX).set_index('SMILES')
 paths={int(p.stem.rsplit('_',1)[1]):p for p in DATASET2_V3_SDF_DIR.glob('*.sdf')}
 assets=recovered_assets(assets,paths); site=[]; ring=[]; fit=[]
 tuples={}
 for r in m.itertuples():
  path=paths[int(assets.at[r.smiles,'DatasetIdx'])] if r.row_id<1000 else next(f/'added_features'/(r.record_id+'.sdf') for f in [rf.F,rf.PILOT] if (f/'added_features'/(r.record_id+'.sdf')).exists())
  mol=Chem.MolFromMolBlock(path.read_bytes().decode('latin1'),removeHs=True); candidates=[]
  if r.record_id in SITES:
   doi,patterns=SITES[r.record_id]
   for key,smarts in patterns.items():
    matches=mol.GetSubstructMatches(Chem.MolFromSmarts(smarts)); assert matches,(r.record_id,key)
    candidates.extend(('site',key,atoms) for atoms in matches)
  for atoms in mol.GetRingInfo().AtomRings():
   if len(atoms)==mol.GetNumAtoms() or not all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in atoms):continue
   elements={mol.GetAtomWithIdx(i).GetSymbol() for i in atoms}-{'C'}
   if elements:candidates.append(('ring',str(len(atoms))+'-member '+','.join(sorted(elements)),atoms))
  alk=[pair for tag,pair in atom_pairs(path,raw[r.row_id],r.row_id) if tag=='alkene']
  tuples[r.row_id]=(candidates,alk)
 for fold in range(5):
  for model in T.GNN_MODELS:
   for seed in T.SEEDS:
    net,sc,_=T.load_checkpoint(R/'fold_artifacts'/f'fold_{fold}'/f'{model}_s{seed}.pt')
    for r in m.itertuples():
     candidates,alk=tuples[r.row_id]; held=r.outer_fold==fold
     if not alk and not (held and candidates):continue
     g=T.scale_graph(raw[r.row_id],sc,model); intact=masked(net,g,(),'all_incident')
     if alk:
      shift=np.mean([intact-masked(net,g,pair,'all_incident') for pair in alk])
      fit.append((r.row_id,r.parent_id,fold,held,model,seed,shift))
     if held:
      for typ,key,atoms in candidates:
       row=(r.record_id,r.parent_id,r.compound,model,seed,key,','.join(map(str,atoms)),intact-masked(net,g,atoms,'all_incident'))
       (site if typ=='site' else ring).append(row)
 cols=['record_id','parent_id','compound','model','seed','motif','atom_indices','delta']
 for name,rows in [('site',site),('heteroring',ring)]:
  vals=pd.DataFrame(rows,columns=cols);vals.to_csv(R/(name+'_mask_details.csv'),index=False)
  keys=['record_id','parent_id','compound','model','motif']
  # All distinct rings/sites in a motif class are equally weighted within the record.
  members=vals.groupby(keys+['atom_indices']).delta.mean().groupby(level=keys).mean().reset_index()
  if name=='site':summary=members
  else:
   groups=members.groupby(['model','motif','parent_id']).delta.mean()
   summary=groups.groupby(level=['model','motif']).agg(['count','mean','median']).reset_index()
  summary.to_csv(R/(name+'_mask_summary.csv'),index=False)
 fit=pd.DataFrame(fit,columns=['row_id','parent_id','fit_fold','parent_held_out','model','seed','delta'])
 fit.to_csv(R/'allfit_mask_diagnostics.csv',index=False)
 summaries=[]
 for pop,v in [('held-out',fit[fit.parent_held_out]),('in training',fit[~fit.parent_held_out]),('all fits',fit)]:
  byrow=v.groupby(['model','parent_id','row_id']).delta.mean()
  byparent=byrow.groupby(level=['model','parent_id']).mean()
  for model,g in byparent.groupby(level='model'):summaries.append(dict(population=pop,model=model,parents=len(g),mean_delta=g.mean()))
 pd.DataFrame(summaries).to_csv(R/'allfit_mask_summary.csv',index=False)
if __name__=='__main__':main()

