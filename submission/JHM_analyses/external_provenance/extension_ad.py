"""Apply archived whole-parent and electronic-site thresholds with training parents only."""
import json,sys
from pathlib import Path
import numpy as np,pandas as pd
from rdkit import Chem,DataStructs
from rdkit.Chem import rdFingerprintGenerator as FG
f=Path(sys.argv[1]).resolve();local=Path(sys.argv[2]).resolve();p=Path(sys.argv[3]).resolve();sys.path.insert(0,str(local));import local_sites as L
m=L.P.T.read_manifest(f/'results/split_manifest.csv');raw=L.P.T.load_raw_graphs(m)
table=pd.read_excel(L.DATASET2_V3_ASSET_MANIFEST_XLSX).set_index('SMILES');paths={int(z.stem.rsplit('_',1)[1]):z for z in L.DATASET2_V3_SDF_DIR.glob('*.sdf')};table=L.recovered_assets(table,paths)
fp=FG.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
def representation(mol,ff,smi):
 sites=[(family,set(bits)) for family,_,bits in L.site_vectors(mol,L.quantum_sites(mol,np.array(ff)),3)]
 return fp.GetFingerprint(Chem.MolFromSmiles(L.structural_fields(smi)['parent_smiles'])),sites
train=[]
for r in m.itertuples():
 sf=paths[int(table.at[r.smiles,'DatasetIdx'])] if r.record_id.startswith('release-') else next(b/'added_features'/(r.record_id+'.sdf') for b in [f,L.P.release.PILOT] if (b/'added_features'/(r.record_id+'.sdf')).exists())
 mol=Chem.MolFromMolBlock(sf.read_bytes().decode('latin1'),removeHs=True);train.append(representation(mol,raw[r.row_id].x[:,15].numpy(),r.smiles))
def atom_sim(aa,bb):return max([len(aa[1]&bits)/len(aa[1]|bits) for kind,bits in bb if kind==aa[0]] or [0])
th=pd.read_csv(local/'training_thresholds.csv').query('quantile==10').set_index(['fold','method']).lower_bound
def score(name,state,sm,ff):
 out=[];whole,at=representation(Chem.MolFromSmiles(sm),ff,sm);g=m[['outer_fold','parent_id']].copy()
 g['parent']=DataStructs.BulkTanimotoSimilarity(whole,[t[0] for t in train])
 for i,a in enumerate(at):g[i]=[atom_sim(a,t[1]) for t in train]
 for fold in range(5):
  ref=g[g.outer_fold!=fold].groupby('parent_id').max();assert L.structural_fields(sm)['parent_id'] not in ref.index
  q=min(ref[i].nlargest(3).iloc[-1] for i in range(len(at)));w=ref.parent.max()
  out.append(dict(compound=name,state=state,fold=fold,parent=w,q3=q,parent_threshold=th[fold,'parent'],q3_threshold=th[fold,'q3'],parent_flag=w<th[fold,'parent'],q3_flag=q==0 or q<th[fold,'q3']))
 return out
old,graphs=L.P.inputs();check=pd.DataFrame([row for r,graph in zip(old.itertuples(),graphs) for row in score(r.compound,r.state,r.smiles,graph.x[:,15].numpy())]);prior=pd.read_csv(local/'support_scores.csv').query("source=='external'");z=check.merge(prior,on=['compound','state','fold'],validate='one_to_one');assert len(z)==90
for field in ['q3','parent']:np.testing.assert_allclose(z[field+'_x'],z[field+'_y'],atol=1e-7)
qn=json.loads((p/'external_quantum.json').read_text(encoding='utf8'))
out=pd.DataFrame([r for q in qn.values() for r in score(q['compound'],q['state'],q['smiles'],q['fukui_minus_heavy'])]);out.to_csv(p/'external_AD_folds.csv',index=False)
print(out.groupby(['compound','state']).q3_flag.sum().to_string())

