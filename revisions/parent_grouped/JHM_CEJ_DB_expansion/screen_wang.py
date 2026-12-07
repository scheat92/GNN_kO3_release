"""Cross-match the pinned Wang et al. workbook against release, curated and external parents."""
from pathlib import Path
from collections import defaultdict
import hashlib
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize as std

BASE=Path(__file__).resolve().parent
OLD=BASE.parent/"JHM_CEJ_species_recovery"
workbook=BASE/"wang_source.xlsx"
w=load_workbook(workbook,read_only=True,data_only=True)
def fields(smiles):
    mol=Chem.MolFromSmiles(smiles)
    if mol is None: raise ValueError(f"Invalid SMILES: {smiles}")
    key=Chem.MolToInchiKey(std.ChargeParent(mol)).split("-")[0]
    return key,Chem.MolToSmiles(mol),Chem.MolToInchiKey(mol),Chem.GetFormalCharge(mol)
def norm(s):return " ".join(str(s).casefold().split())
release=pd.read_excel(OLD/"code/data/FullDataset_ready_v4.xlsx")
current=pd.read_csv(OLD/"results/split_manifest.csv")
raw=defaultdict(list); live=defaultdict(list)
for i,r in release.iterrows():raw[fields(r.SMILES)[0]].append((i,r.Compound))
for r in current.itertuples():
    p,s,sk,_=fields(r.smiles);assert r.parent_id==p
    live[p].append((r.row_id,s,sk,r.compound))
panels=["external_ph_validation.csv","external_biocide_validation.csv","external_uv_predictions.csv"]
external=set().union(*(set(pd.read_csv(OLD/"results"/f).parent_id) for f in panels))
src=defaultdict(list); name=None
for n,r in enumerate(w["Source data"].values,1):
    if r[8] not in ("included","excluded"):continue
    if r[0]:name=r[0]
    src[norm(name)].append((n,r[1],r[3],r[4],r[5],r[6],r[8]))
records=[]
for ix,r in enumerate(w["Dataset information"].values,1):
    if not isinstance(r[0],int): continue
    parent,smiles,sk,charge=fields(r[32]);matches=live[parent]
    exact=[str(i) for i,s,k,c in matches if s==smiles]
    eq=[str(i) for i,s,k,c in matches if k==sk]
    raw_rows=raw[parent]
    status=("curated_same_smiles" if exact else "curated_same_standard_inchikey" if eq else
            "curated_parent_other_representation_or_species" if matches else
            "parent_in_raw432_only" if raw_rows else "reserved_external_parent" if parent in external else "new_parent_candidate")
    refs=[x for x in src[norm(r[1])] if x[-1]=="included"]
    def joined(j): return " | ".join(dict.fromkeys(str(x[j]) for x in refs))
    records.append(dict(wang_id=r[0],dataset_sheet_row=ix,species=r[1],wang_compound=r[2],wang_compound_id=r[3],kabs=r[31],smiles=r[32],
                        canonical_smiles=smiles,parent_id=parent,species_inchikey=sk,charge=charge,status=status,
                        external_reserved=parent in external,raw_parent_rows=" | ".join(str(i) for i,c in raw_rows),
                        current_parent_rows=" | ".join(str(i) for i,s,k,c in matches),current_exact_rows=" | ".join(exact),
                        included_source_rows=joined(0),original_k=joined(1),reported_pH=joined(2),temperature_C=joined(3),
                        method=joined(4),source_dois=joined(5)))
tab=pd.DataFrame(records)
assert len(tab)==477 and tab.wang_id.is_unique
tab.to_csv(BASE/"wang477_crosswalk.csv",index=False,encoding="utf-8-sig")
print("source workbook sha256",hashlib.sha256(workbook.read_bytes()).hexdigest())
print(tab.groupby("status").agg(rows=("wang_id","size"),parents=("parent_id","nunique"))); print("all parent IDs",tab.parent_id.nunique(),"author compound IDs",tab.wang_compound_id.nunique(),"rows with no matched included source",sum(tab.included_source_rows==""))
new=tab[tab.status=="new_parent_candidate"]
print(new.groupby("source_dois").size().sort_values(ascending=False).head(20).to_string())
print(new[["wang_id","species","kabs","source_dois"]].to_string(index=False,max_rows=90))
