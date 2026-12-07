"""Use the 389 training code, adapting only the row and feature input layer."""
from pathlib import Path
import json, sys, tempfile
import numpy as np
import pandas as pd
import torch
F=Path(__file__).resolve().parent
BASE=F.parent/'JHM_CEJ_species_recovery'
PILOT=F.parent/'JHM_CEJ_DB_expansion'
sys.path.insert(0,str(BASE/'code'))
sys.path.insert(0,str(BASE/'code/revision'))
import evaluate_parent_gine as training
import external_ph as features
original_read=training.read_manifest
original_graphs=training.load_raw_graphs

def read_manifest(path,split_column='outer_fold'):
 if split_column!='outer_fold':raise ValueError('Expected frozen parent folds')
 m=pd.read_csv(path).sort_values('row_id').reset_index(drop=True)
 db=pd.read_csv(F/'final_DB.csv').set_index('record_id',verify_integrity=True)
 if len(m)!=len(db) or not m.record_id.is_unique or not m.row_id.is_unique or set(m.record_id)!=set(db.index):raise ValueError('Incomplete DB coverage')
 db=db.loc[m.record_id]
 for c in ['smiles','compound','parent_id']:
  if list(m[c])!=list(db[c]):raise ValueError('DB mismatch: '+c)
 if not np.allclose(m.logk,db.logk,atol=1e-10,rtol=0):raise ValueError('Endpoint mismatch')
 old=original_read(BASE/'results/split_manifest.csv').set_index('row_id')
 common=m[m.record_id.str.startswith('release-')].set_index('row_id')
 if not common.index.equals(old.index) or not common.outer_fold.equals(old.outer_fold):raise ValueError('Original folds changed')
 if m.groupby('parent_id').outer_fold.nunique().max()!=1 or set(m.outer_fold)!=set(range(5)):raise ValueError('Invalid folds')
 return m

def load_graphs(frame):
 old=original_read(BASE/'results/split_manifest.csv')
 raw=original_graphs(old)
 records={}
 for folder in [PILOT,F]:
  for r in json.loads((folder/'added_features/quantum.json').read_text(encoding='utf8')):
   if r['record_id'] in records:raise ValueError('Duplicate feature record')
   records[r['record_id']]=r
 new=frame[frame.record_id.str.startswith('W26-')]
 if set(records)!=set(new.record_id):raise ValueError('Feature coverage mismatch')
 with tempfile.TemporaryDirectory() as tmp:
  for r in new.itertuples():
   z=records[r.record_id]
   if z['smiles']!=r.smiles:raise ValueError('Electronic structure mismatch')
   graph=features.species_graph(dict(z,compound=r.compound,state='neutral' if z['formal_charge']==0 else 'ion'),tmp,expected_parent=r.parent_id)
   graph.y=torch.tensor([r.logk],dtype=torch.float32)
   raw[r.row_id]=graph
 if set(raw)!=set(frame.row_id):raise ValueError('Graph coverage mismatch')
 return raw

training.DEFAULT_RESULTS=F/'results'
training.read_manifest=read_manifest
training.load_raw_graphs=load_graphs
if __name__=='__main__':training.main()

