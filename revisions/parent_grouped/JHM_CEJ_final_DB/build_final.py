"""Lock experimentally verified additions and extend the original 389 outer-fold assignment."""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
F=Path(__file__).resolve().parent
P=F.parent/'JHM_CEJ_DB_expansion'
R=F.parent/'JHM_CEJ_species_recovery/results'
def digest(p):return hashlib.sha256(('20261204|'+p).encode()).hexdigest()
def lock():
 w=pd.read_csv(P/'screening_review.csv').set_index('wang_id')
 ids=json.loads((F/'identity.json').read_text())
 pilot=pd.read_csv(P/'ozone_DB_402.csv')
 reserved=set(pd.read_csv(R/'curation_ledger.csv').parent_id)
 for name in ['external_ph_validation','external_uv_predictions','external_biocide_validation']:
  reserved.update(pd.read_csv(R/(name+'.csv')).parent_id)
 rows=[]
 # Experimental point estimates; errors have the meaning defined in each paper.
 points=[
 (30,2.2e5,0.1e5,'7','','10.1016/j.jhazmat.2016.06.039','Jeon et al. section 2.3.2, Table 1 and section 3.1.2 (measured model compound)','2,5-dimethylfuran competes directly with ozone; nonionizable model compound.'),
 (72,10,2.3,'2','','10.1021/acs.est.6b04506','Lee et al. experimental ozone column; author report Chapter 4 Table 4.1 and Text S3','1,1,2,4,4 substitution; 95% CI.'),
 (83,300,60,'2','','10.1021/acs.est.6b04506','Lee et al. experimental ozone column; author report Chapter 4 Table 4.1 and Text S3','1,1,2,3 substitution; 95% CI.'),
 (84,270,40,'2','','10.1021/acs.est.6b04506','Lee et al. experimental ozone column; author report Chapter 4 Table 4.1 and Text S3','1,1,4,4 substitution; 95% CI.'),
 (103,1.57e4,1.63e3,'pH-series fit','','10.1021/acs.est.8b00996','Knoop et al. Table 1, k(MH+, O3), tamoxifen','Cationic tertiary amine, source precision retained, Z parent independently matched.'),
 (104,4.37e3,1.62e3,'pH-series fit','','10.1021/acs.est.8b00996','Knoop et al. Table 1, k(MH+, O3), toremifene','Wang DOI ending 00997 corrected to 00996. Cationic tertiary amine, Z parent independently matched.'),
 (112,200,None,'','20','10.1021/es035205x','Huber et al., results, ozone reaction of model compound ECH','Authors report their measured ECH rate at 20 C.'),
 (210,.60,.10,'7.2','22-24','10.1021/ja00335a038','Pryor et al. Table IV, N-methylacetamide row','Nonionizing amide at assay pH; distinguish from adjacent N,N-dimethylacetamide row.'),
 (401,10.**4.95,None,'~1.3','','10.1515/HF.1999.049','Ragnar et al. Table 1 and Fig. 5, authenticated 3,4-dimethoxytoluene','Source reports log10(k) = 4.95. Replaced the misnamed Wang row and non-aromatic drawing with PubChem CID 68126.'),
 (448,.45,.10,'2.1','22-24','10.1021/ja00335a038','Pryor et al. Table IV, ethanol, first acidic point','Same acidic-point convention as 402 pilot. Wang 0.41 pools sources; its component 0.45 is confirmed here.'),
 (477,10,None,'','','10.1021/jp022455b','Primary abstract, molecular ozone reaction of tetranitromethane (TNM)','Separate from hydrolysis and the faster reaction of nitroform anion; overall neutral TNM.')]
 for i,k,err,ph,temp,doi,section,note in points:
  r=w.loc[i]; ident=ids[str(i)]
  smiles=ident['SMILES'] if i==401 else r.smiles
  compound=ident['name'] if i==401 else r.species
  m=Chem.MolFromSmiles(smiles)
  neutral=rdMolStandardize.ChargeParent(m)
  assert Chem.MolToSmiles(neutral)==Chem.MolToSmiles(rdMolStandardize.ChargeParent(Chem.MolFromSmiles(ident['SMILES'])))
  parent=Chem.MolToInchiKey(neutral).split('-')[0]
  assert (parent==r.parent_id or i==401) and parent not in reserved|set(pilot.parent_id)
  assert Chem.GetFormalCharge(m)==(1 if i in (103,104) else 0)
  rows.append(dict(record_id=f'W26-{i:03}',wang_id=i,compound=compound,smiles=smiles,wang_species=r.species,wang_smiles=r.smiles,parent_id=parent,
   species_inchikey=Chem.MolToInchiKey(m),formal_charge=Chem.GetFormalCharge(m),k_M_inv_s_inv=k,logk=np.log10(k),
   source_plus_minus=err,selected_pH=ph,selected_temperature_C=temp,endpoint='species constant from pH fit' if i in (103,104) else 'direct aqueous ozone, neutral substrate',
   kinetic_doi=doi,source_locator=section,selection_note=note,pubchem_parent_CID=ident['CID'],wang_k=r.kabs,wang_source_rows=r.included_source_rows))
 add=pd.DataFrame(rows); add.to_csv(F/'verified_additions.csv',index=False,encoding='utf-8-sig')
 full=pd.concat([pilot,add.assign(source_set='additional_primary_verified',original_ref_ids='')[pilot.columns]],ignore_index=True)
 assert full.record_id.is_unique and add.species_inchikey.is_unique and full.iloc[:402].equals(pilot)
 full.to_csv(F/'final_DB.csv',index=False,encoding='utf-8-sig')
 old=pd.read_csv(R/'split_manifest.csv')
 cols=['row_id','compound','smiles','parent_id','logk','outer_fold','record_id']
 history=old.assign(record_id=old.row_id.map(lambda i:f'release-{i}'))[cols]
 ext=full[full.record_id.str.startswith('W26-')].copy()
 bins=old.groupby('outer_fold').size().reindex(range(5)).tolist()
 counts=ext.parent_id.value_counts().to_dict(); assignment={}
 for key in sorted(counts,key=lambda k:(-counts[k],digest(k))):
  fold=min(range(5),key=bins.__getitem__);assignment[key]=fold;bins[fold]+=counts[key]
 ext['row_id']=ext.record_id.str[4:].astype(int)+1000;ext['outer_fold']=ext.parent_id.map(assignment)
 manifest=pd.concat([history,ext[cols]],ignore_index=True).sort_values('row_id')
 assert manifest.row_id.is_unique and manifest.groupby('parent_id').outer_fold.nunique().eq(1).all()
 assert set(ext.parent_id).isdisjoint(reserved) and len(manifest)==len(full)
 assert np.isfinite(full.logk).all() and np.allclose(full.logk,np.log10(full.k_M_inv_s_inv),atol=1e-10,rtol=0)
 (F/'results').mkdir(exist_ok=True);manifest.to_csv(F/'results/split_manifest.csv',index=False)
 print(len(full),full.parent_id.nunique(),bins)
if __name__=='__main__':lock()


