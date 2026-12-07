"""Build the pilot expansion from primary-source point estimates and checked chemical identities."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize as std
from rdkit.Chem import rdMolDescriptors

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/"JHM_CEJ_species_recovery"
w=pd.read_csv(HERE/"wang477_crosswalk.csv").set_index("wang_id")
identity={r["wang_id"]:r for r in json.loads((HERE/"identity_checks.json").read_text())}
# All decisions below precede model evaluation. Units M^-1 s^-1 and degree C.
# ID, reference k, reported +/- (definition remains paper-specific), pH and T for the selected measurement.
point=[
 (37,1.7e6,0.1e6,"7",""),(40,1.7e6,.2e6,"7",""),
 (49,4.1e5,.2e5,"","25"),(57,2.4e4,.1e4,"","25"),(66,4.4e4,.2e4,"","25"),
 (119,1.33e6,None,"pH-series fit",""),(121,1.30e3,None,"pH-series fit",""),
 (122,4.54e5,None,"pH-series fit",""),(124,7.20e2,None,"pH-series fit",""),
 (437,.60,.10,"2.1",""),(476,6.1,.4,"2.2",""),
 (451,.10,.03,"2","20-25"),(459,.35,.06,"2","20-25")]
parent_key=lambda m: Chem.MolToInchiKey(std.ChargeParent(m)).split("-")[0]
old=pd.read_csv(BASE/"results/split_manifest.csv")
raw_keys=set(pd.read_csv(BASE/"results/curation_ledger.csv").parent_id)
panels=["external_ph_validation.csv","external_biocide_validation.csv","external_uv_predictions.csv"]
reserved=set().union(*(set(pd.read_csv(BASE/"results"/f).parent_id) for f in panels))
records=[]
for i,k,err,ph,temp in point:
 r=w.loc[i]; reference=identity[{121:119,124:122}.get(i,i)]
 neutral=Chem.MolFromSmiles(reference["SMILES"])
 smiles=r.smiles
 if i==124:
    # Diprotonated relative to the monoanion: COOH and piperazinium (+1).
    # Wang's plus-one drawing instead keeps COO- and protonates the quinolone N.
    smiles="CCN1C=C(C(=O)C2=CC(=C(C=C21)N3CC[NH2+]CC3)F)C(=O)O"
 mol=Chem.MolFromSmiles(smiles)
 parent=parent_key(mol)
 assert Chem.MolToSmiles(std.ChargeParent(mol))==Chem.MolToSmiles(std.ChargeParent(neutral))
 assert parent not in raw_keys|reserved and parent not in set(old.parent_id)
 q=Chem.GetFormalCharge(mol)
 if i in [119,121,122,124]:
    assert q==(-1 if i in [119,122] else 1)
    assert mol.HasSubstructMatch(Chem.MolFromSmarts("C(=O)[O-]" if q<0 else "C(=O)[OH]"))
    if q>0: assert mol.HasSubstructMatch(Chem.MolFromSmarts("[N+;H1,H2]"))
    loc="Ling et al., primary abstract, species-specific ozone rates for the diprotonated and deprotonated states"
    endpoint="species constant from pH-dependent kinetics";note="Intermediate monoprotonated macrostate omitted."
    if i==124: note+=" Reassigned protonation sites to COOH and distal piperazinium."
 elif i in [37,40]:
    loc="Zoumpouli et al., Table 1, this-study column, neutral alcohol at pH 7"; endpoint="neutral species at experimental pH";note="Competition kinetics. Ionizable acids from this table require a separate speciation assessment."
 elif i in [49,57,66]:
    loc="Pedersen and Sehested, primary abstract, 25 C stopped-flow measurements";endpoint="aqueous ozone, neutral substrate";note="Used the primary paper's 25 C point; the Wang compilation lists a different temperature (20 C). No rate averaging across temperatures."
 elif i in [437,476]:
    loc="Pryor et al., Table IV, first (acidic) experimental pH for this substrate";endpoint="neutral species at experimental pH";note="One acidic point per substrate; other pH values are condition repeats and were not added."
 else:
    loc="Peter and von Gunten, primary abstract; author thesis Chapter 4 sections 4.2.3 and 4.3.2";endpoint="neutral species at experimental pH";note="Slow direct ozone reaction determined with hydroxyl radical scavenging. PubChem reference stereostructure; optical purity of kinetic standard not independently established."
 records.append(dict(record_id=f"W26-{i:03d}",wang_id=i,compound=r.species,smiles=smiles,formal_charge=q,parent_id=parent,
                     species_inchikey=Chem.MolToInchiKey(mol),k_M_inv_s_inv=k,logk=np.log10(k),source_plus_minus=err,
                     selected_pH=ph,selected_temperature_C=temp,endpoint=endpoint,kinetic_doi=r.source_dois.strip(),
                     source_locator=loc,selection_note=note,pubchem_parent_CID=reference["CID"],
                     wang_smiles=r.smiles,wang_k=r.kabs,wang_pH=r.reported_pH,wang_temperature_C=r.temperature_C,
                     wang_source_rows=r.included_source_rows))
extra=pd.DataFrame(records)
assert len(extra)==13 and extra.parent_id.nunique()==11 and extra.species_inchikey.is_unique
extra.to_csv(HERE/"verified_additions.csv",index=False,encoding="utf-8-sig")
common=["record_id","compound","smiles","parent_id","species_inchikey","formal_charge","k_M_inv_s_inv","logk","source_set","kinetic_doi","original_ref_ids"]
cross=pd.read_csv(BASE/"results/measurement_crosswalk.csv").set_index("row_id")
original=old.assign(record_id=old.row_id.map(lambda x:f"release-{x}"),k_M_inv_s_inv=np.power(10.,old.logk),source_set="curated389",kinetic_doi="",original_ref_ids=old.row_id.map(cross.original_kinetic_reference_ids))
additions=extra.assign(source_set="primary_verified_additions",original_ref_ids="")
full=pd.concat([original[common],additions[common]],ignore_index=True)
assert len(full)==402 and full.record_id.is_unique and full.parent_id.nunique()==324
assert np.allclose(full.logk,np.log10(full.k_M_inv_s_inv),rtol=0,atol=1e-10)
full.to_csv(HERE/"ozone_DB_402.csv",index=False,encoding="utf-8-sig")
# Record the distinction between automatic structural screening and evidence review.
queue=w.copy()
queue["review_outcome"]="not_individually_audited"
queue["review_detail"]=""
queue.loc[~queue.status.eq("new_parent_candidate"),"review_outcome"]="matched_or_previously_held_parent"
queue.loc[extra.wang_id,"review_outcome"]="included_verified_additions"
for row in extra.itertuples():
    queue.at[row.wang_id,"review_detail"]=row.selection_note
for i in [371,372]:
    queue.loc[i,["review_outcome","review_detail"]]=["censored_upper_bound","Chen et al. Table 2 reports <14, not a point estimate (10.1016/j.watres.2007.07.037)."]
queue.loc[132,["review_outcome","review_detail"]]=["identity_conflict","Arginine name paired with a one-nitrogen dicarboxylate drawing; the original release already contains an arginine record."]
assert parent_key(Chem.MolFromSmiles(identity[27]["SMILES"])) in set(old.parent_id)
queue.loc[27,["review_outcome","review_detail"]]=["existing_parent_after_identity_check","Diethyl vinylphosphonate has a P-C bond (PubChem CID 69629). The supplied P-O-vinyl drawing yields a spurious new parent."]
for i in [120,123]:queue.loc[i,["review_outcome","review_detail"]]=["unresolved_microspecies","Monoprotonated macrostate; unique microspecies rate has not been established."]
for i in [36,38,39,41,65]:queue.loc[i,["review_outcome","review_detail"]]=["pH_specific_source","Zoumpouli Table 1 reports pH 7 rates; quantitative speciation and structure require review."]
queue.loc[queue.included_source_rows.isna(),"review_detail"]="No source row flagged included for this name in Wang's Source data sheet; review all source rows."
queue.reset_index().to_csv(HERE/"screening_review.csv",index=False,encoding="utf-8-sig")
print('frozen parent groups, additions, total',old.parent_id.nunique(),extra.parent_id.nunique(),full.parent_id.nunique())
print('additions',len(extra),'combined',len(full))
