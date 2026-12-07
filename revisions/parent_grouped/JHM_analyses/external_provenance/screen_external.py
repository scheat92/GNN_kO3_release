"""Extract observed aqueous ozone endpoints and screen them without fitted predictions."""
import argparse,csv,json,math,sys,re,unicodedata
from pathlib import Path
from collections import Counter
import openpyxl
from rdkit import Chem,RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize as st
RDLogger.DisableLog('rdApp.warning')
def read(path):return list(csv.DictReader(path.open(encoding='utf-8-sig')))
def parent(m):return Chem.MolToInchiKey(st.ChargeParent(m)).split('-')[0]
def conservative_neutral(m):
    # Restricted constant-state monitor. Reject phenols, enols, acids, imides, heteroaromatic N, basic amines, ions and salts.
    if '.' in Chem.MolToSmiles(m) or any(a.GetFormalCharge() or a.GetSymbol() not in {'C','N','O','F','Cl','Br','I'} for a in m.GetAtoms()):return False
    if any(m.HasSubstructMatch(Chem.MolFromSmarts(q)) for q in ['[O;H1]-[c,C]=,:*','[O;H1]-[C](=[O,N])','[C](=O)[N][C](=O)','[O]-[O]','[C](=O)[CH1,CH2][C](=O)','[O;H1]-[N]','[nH]']):return False
    allowed=set(i[0] for pat in ['[N;X3]-[CX3](=[OX1])','[N;X1]#[C]'] for i in m.GetSubstructMatches(Chem.MolFromSmarts(pat)))
    return all(a.GetSymbol()!='N' or a.GetIdx() in allowed for a in m.GetAtoms())
def main(f,src,dest):
 w=openpyxl.load_workbook(next(src.glob('met*001.xlsx')),read_only=True,data_only=True)
 a1={r[0]:(i,r) for i,r in enumerate(w.worksheets[1].values,1) if r[0]}; a3=list(w.worksheets[3].values)
 def norm(x):return re.sub(r"[^a-z0-9']","",str(x).lower().replace("’","'"))
 aliases={"4-Hydroxypropanolol sulfate":"4-Hydroxypropanolol sulfate (HOPS)","4'-O-Demethyl-pantoprazole sulfide":"4'-O-Desmethylpantoprazole sulfide","Atenolol acid":"Atenolol acid/metoprolol acid","Desmethoxyiopromide":"Desmethoxyiopromid","Erithromycin":"Erythromycin","Omperazole":"Omeprazole","Sacubitrilat (LBQ657)":"Sacubitrilat"}
 aliaslist={norm(name):v for name,v in a1.items()}
 abbr={str(v[1][1]).strip().lower():v for v in a1.values() if v[1][1]}
 groups=[{r[col] for r in read(path)} for path,col in [(f/'final_DB.csv','parent_id'),(f/'results/curation_ledger.csv','parent_id'),(f.parent/'JHM_CEJ_DB_expansion/wang477_crosswalk.csv','parent_id'),(f/'results/external_overlap_audit.csv','parent')]]
 output=[]
 def add(study,doi,name,smiles,ink,ph,k,sd,locator,method,rule,notes,cid=''):
    mol=Chem.MolFromSmiles(smiles) if smiles else None
    key=parent(mol) if mol else ''; flags=[key in g for g in groups]
    same=bool(mol and ink and Chem.MolToInchiKey(mol)==ink.strip())
    numeric=isinstance(k,(float,int)) and k>0
    decision='bank' if numeric and same and not any(flags) else ('non-point' if not numeric else 'structure review' if not same else 'registered overlap')
    mode='bank only'
    if decision=='bank':
      if rule=='fixed neutral' or (rule=='structure rule' and conservative_neutral(mol)):mode='fixed neutral'
      if rule=='acid pKa 11.1':mode='pH mixture'
    output.append(dict(study=study,doi=doi,compound=name,parent_id=key,smiles=smiles,source_inchikey=ink,pH=ph,observed=k if numeric else None,reported_cell=str(k),SD=sd,locator=locator,method=method,final413=flags[0],raw432=flags[1],Wang477=flags[2],old_external=flags[3],decision=decision,scoring=mode,notes=notes,PubChem_CID=cid))
 for i,r in enumerate(a3[1:],2):
    if not r[0]:continue
    j,details=a1.get(r[0]) or aliaslist.get(norm(aliases.get(r[0],r[0]))) or abbr.get(r[0].lower()) or (0,[None]*17)
    details=list(details)
    sm=Chem.MolFromSmiles(details[6]) if details[6] else None
    original_inchi=Chem.MolFromInchi(details[7].strip()) if details[7] and str(details[7]).lstrip().startswith('InChI=') else None
    if sm and original_inchi and details[8] and Chem.MolToInchiKey(sm)!=details[8].strip() and Chem.MolToInchiKey(original_inchi)==details[8].strip() and parent(sm)==parent(original_inchi):
      details[6]=Chem.MolToSmiles(original_inchi)
      source_note='; stereochemistry/charge from SI-A1 InChI matched to its full InChIKey; same parent as SI-A1 SMILES'
    else:source_note=''
    add('Meyer','10.1021/acs.est.5c08128',r[0],details[6],details[8],7,r[5],r[6],f'SI-A3 F{i}/G{i}; SI-A1 G{j}/I{j}',f'Competition kinetics; mixture {r[8]}; comparator {r[7]}','structure rule',(r[4] or '')+source_note)
 insect=json.loads((src/'insect_structures.json').read_text())
 rates={'thiamethoxam':([21.8,23,24.9,23.3,20.4],[.3,.4,.5,.4,.5]),'imidacloprid':([2.7,3.1,8.3,26.6,160],[.2,.2,.4,.6,6]),'clothianidin':([89.7,89.6,114.4,116.4,118.4],[3.1,2.,3.4,3.8,6.3])}
 for n,d in insect.items():
    if n in rates:
     for i,(k,sd) in enumerate(zip(*rates[n]),5):add('Real','10.1016/j.seppur.2022.121975',n,d['SMILES'],d['InChIKey'],i,k,sd,f'Table 1, pH {i}','Direct ozone with radical scavenger','acid pKa 11.1' if n=='imidacloprid' else 'fixed neutral','Section 3.1.1 and Table 1',d['CID'])
    else:add('Real','10.1016/j.seppur.2022.121975',n,d['SMILES'],d['InChIKey'],None,'no numerical rate',None,'Section 3.1; omitted from Table 1','Negligible direct degradation','hold','No point estimate',d['CID'])
 d=insect['clothianidin']
 add('Sales-Alba','10.1016/j.seppur.2023.123735','clothianidin',d['SMILES'],d['InChIKey'],7,103,4,'Table 1 and conclusion, measured in this study','Direct kinetics; tert-butanol scavenger','fixed neutral','Independent repeat at pH 7; same parent as Real',d['CID'])
 (dest/'external_screen.json').write_text(json.dumps(output,ensure_ascii=False,indent=1),encoding='utf8')
 print(Counter((r['study'],r['decision'],r['scoring']) for r in output)); print([r['compound'] for r in output if r['study']=='Meyer' and r['scoring']=='fixed neutral'])
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('model_dir',type=Path);ap.add_argument('source_dir',type=Path);ap.add_argument('out_dir',type=Path);a=ap.parse_args();main(a.model_dir,a.source_dir,a.out_dir)

