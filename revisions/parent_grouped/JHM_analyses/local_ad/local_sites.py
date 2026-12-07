"""Compute outcome-blind local similarity from the released structures and raw atom f−.
Usage: python local_sites.py PATH/TO/JHM_CEJ_final_DB   [writes to this script's directory]
"""
import sys
import warnings
from pathlib import Path
from collections import defaultdict
import hashlib
import json
import numpy as np
import pandas as pd
from rdkit import Chem,DataStructs,rdBase
from rdkit.Chem import rdFingerprintGenerator as FG
from sklearn.feature_extraction import DictVectorizer
F=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(F))
import frozen_panels as P
from make_parent_splits import structural_fields
from recovery_support import recovered_assets
from project_paths import DATASET2_V3_ASSET_MANIFEST_XLSX,DATASET2_V3_SDF_DIR
H=Path(__file__).resolve().parent; R=F/'results'
# Marked atoms define the center; queries apply to all training and test species equally.
SMARTS={
 'phenol':'[O;H1;+0:1]-[c:2]', 'phenolate':'[O-:1]-[c:2]',
 'aryl ether':'[O;X2;H0;+0:1](-[c:2])-[#6]', 'nonaromatic alkene':'[C;!a:1]=[C;!a:2]',
 'alkyne':'[C:1]#[C:2]', 'neutral amine':'[N;X3;+0;!$(N-[C,S,P]=[O,S,N]);!$(N-[O,N,S]);!$(N~[!#6;!#1]):1]',
 'ammonium':'[N;X4;+:1]', 'amide':'[#7:1]~[#6:2](=[O:3])',
 'carboxylate':'[C:1](=[O:2])-[O-:3]', 'carboxylic acid':'[C:1](=[O:2])-[O;H1:3]',
 'carbonyl':'[#6:1]=[O:2]', 'nitrile':'[C:1]#[N:2]', 'neutral divalent sulfur':'[S;X2;+0:1]',
 'thiolate':'[S-:1]', 'aromatic sulfur':'[s:1]', 'aromatic nitrogen':'[n:1]', 'aromatic oxygen':'[o:1]',
 'anionic nitrogen':'[#7;-:1]'}
QUERIES={k:Chem.MolFromSmarts(s) for k,s in SMARTS.items()}
def quantum_sites(mol,values):
    # Keep symmetry-related maxima / numerical ties; molecular score uses the least supported.
    return [(root_type(mol,i),(int(i),)) for i in np.where(values>=values.max()-1e-6)[0]]
def root_type(mol,i):
    a=mol.GetAtomWithIdx(int(i));return f'f-:{a.GetSymbol()}:{a.GetFormalCharge()}:{int(a.GetIsAromatic())}'
def chem_sites(mol):
    hits=set()
    for name,q in QUERIES.items():
        marked=[a.GetIdx() for a in q.GetAtoms() if a.GetAtomMapNum()]
        for match in mol.GetSubstructMatches(q):
            if name=='carbonyl' and any(a.GetAtomicNum() in (7,8) and a.GetIdx()!=match[1] for a in mol.GetAtomWithIdx(match[0]).GetNeighbors()):continue
            hits.add((name,tuple(sorted(match[i] for i in marked))))
    return sorted(hits)
def site_vectors(mol,sites,Rmax):
    # Radius-tagged Morgan identifiers localized to a marked site. Binary token sets,
    # not a fragment canonicalized by cutting valences; no 2048-bit folding.
    gen=FG.GetMorganGenerator(radius=Rmax,includeRedundantEnvironments=True,includeChirality=False)
    info=FG.AdditionalOutput();info.AllocateBitInfoMap();gen.GetSparseCountFingerprint(mol,additionalOutput=info)
    tokens=defaultdict(list)
    for token,occ in info.GetBitInfoMap().items():
        for a,r in occ:tokens[a].append((r,token))
    dist=Chem.GetDistanceMatrix(mol);out=[]
    for key,atoms in sites:
        ds=dist[:,atoms].min(axis=1);bits={}
        for a in np.flatnonzero(ds<=Rmax):
            d=int(ds[a])
            for rad,h in tokens[a]:
                if rad+d<=Rmax:bits[f'{d}:{rad}:{h}']=1
        if not bits:raise ValueError('Empty local fingerprint.')
        out.append((key,atoms,bits))
    return out
def build():
    m=P.T.read_manifest(R/'split_manifest.csv');raw=P.T.load_raw_graphs(m);ext,gs=P.inputs()
    assert len(m)==413 and m.parent_id.nunique()==335
    assert hashlib.sha256((R/'split_manifest.csv').read_bytes()).hexdigest()=='6476f99f79328608748d0a23608703a0222e908b3707c0dfdd09e10c1213a012'
    assert hashlib.sha256((F/'final_DB.csv').read_bytes()).hexdigest()=='3ab947fbb974324e238bbae520ce57bdb049086ee6557d41006a47b5e7bf2f7e'
    table=pd.read_excel(DATASET2_V3_ASSET_MANIFEST_XLSX).set_index('SMILES');paths={int(p.stem.rsplit('_',1)[1]):p for p in DATASET2_V3_SDF_DIR.glob('*.sdf')};table=recovered_assets(table,paths)
    mols=[];graphs=[]
    for r in m.itertuples():
        path=paths[int(table.at[r.smiles,'DatasetIdx'])] if r.record_id.startswith('release-') else next(b/'added_features'/(r.record_id+'.sdf') for b in (F,P.release.PILOT) if (b/'added_features'/(r.record_id+'.sdf')).exists())
        mols.append(Chem.MolFromMolBlock(path.read_bytes().decode('latin1'),removeHs=True));graphs.append(raw[r.row_id])
    mols.extend(Chem.MolFromSmiles(sm) for sm in ext.smiles);graphs.extend(gs)
    meta=pd.concat([m.assign(source='OOF',state='encoded',study='development'),ext.assign(source='external',outer_fold=-1,row_id=-np.arange(1,len(ext)+1))],ignore_index=True)
    meta=meta[['row_id','source','outer_fold','parent_id','compound','state','study','smiles','record_id']]
    allsites=[];atom_rows=[];mol_fp=[];fpgen=FG.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
    for i,(r,mol,g) in enumerate(zip(meta.itertuples(),mols,graphs)):
        assert Chem.MolToInchiKey(mol)==Chem.MolToInchiKey(Chem.MolFromSmiles(r.smiles))
        assert mol.GetNumAtoms()==len(g.x) and [a.GetFormalCharge() for a in mol.GetAtoms()]==g.x[:,12].int().tolist()
        edges={tuple(sorted(z)) for z in g.edge_index.T.tolist() if z[0]!=z[1]}
        assert edges=={tuple(sorted((b.GetBeginAtomIdx(),b.GetEndAtomIdx()))) for b in mol.GetBonds()}
        qval=g.x[:,15].numpy();np.testing.assert_allclose(qval.max(),g.tabular.flatten().numpy()[P.T.TABULAR_FEATURE_NAMES_V23.index('global_max_fukui')],rtol=1e-5,atol=1e-6)
        qs=quantum_sites(mol,qval);cs=chem_sites(mol);mol_fp.append(fpgen.GetFingerprint(mol))
        allsites.append((mol,qs,cs))
        for key,atoms in qs+cs:atom_rows.append(dict(i=i,row_id=r.row_id,compound=r.compound,state=r.state,site_class=key,atom_indices_0based=','.join(map(str,atoms)),maximum_fminus=qval.max(),formal_charge=Chem.GetFormalCharge(mol)))
    keys=meta.parent_id.to_numpy();gfp={r.parent_id:fpgen.GetFingerprint(Chem.MolFromSmiles(structural_fields(r.smiles)['parent_smiles'])) for r in meta.itertuples()}
    arrays={'species_global':np.array([DataStructs.BulkTanimotoSimilarity(fp,mol_fp) for fp in mol_fp]),'parent_global':np.array([DataStructs.BulkTanimotoSimilarity(gfp[k],[gfp[h] for h in keys]) for k in keys])}
    meta.to_csv(H/'input_index.csv',index=False);pd.DataFrame(atom_rows).to_csv(H/'atom_candidates.csv',index=False)
    sites=[];vectors={}
    for rad in (2,3,4):
        records=[];dicts=[]
        for i,(mol,qs,cs) in enumerate(allsites):
            for name,atoms,fp in site_vectors(mol,qs+cs,rad):
                records.append((i,name,','.join(map(str,atoms)),name.startswith('f-:'),bool(cs)));dicts.append(fp)
        st=pd.DataFrame(records,columns=['i','family','atoms','quantum','has_chem'])
        if rad==3:st.to_csv(H/'site_index.csv',index=False)
        # Build local site → molecule similarity with a same-family best match.
        sim=np.zeros((len(st),len(meta)),np.float64);best_sites=np.full(sim.shape,-1,np.int32)
        for fam,h in st.groupby('family'):
            ix=h.index.to_numpy();x=DictVectorizer(dtype=np.float64).fit_transform([dicts[j] for j in ix])
            intersection=(x@x.T).toarray();sz=np.asarray(x.sum(axis=1)).ravel();denom=sz[:,None]+sz[None,:]-intersection
            jac=intersection/denom
            for molidx,jj in h.groupby('i').groups.items():
                jj=np.asarray(jj);pos=np.searchsorted(ix,jj);sub=jac[:,pos];arg=sub.argmax(axis=1)
                sim[ix,molidx]=sub[np.arange(len(ix)),arg];best_sites[ix,molidx]=jj[arg]
        arrays['sim'+str(rad)]=sim
        if rad==3:arrays['bestsite']=best_sites
    np.savez_compressed(H/'site_cache.npz',**arrays)
    (H/'encoding.json').write_text(json.dumps(dict(rdkit=rdBase.rdkitVersion,SMARTS=SMARTS),indent=2),encoding='utf8')
if __name__=='__main__':build()

