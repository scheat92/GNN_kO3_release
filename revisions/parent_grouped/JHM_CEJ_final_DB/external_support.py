"""External checkpoint variability and chemical support. Rates never enter domain construction."""
import numpy as np
import pandas as pd
from rdkit import Chem
from expanded_controls import descriptors, EXTRA
import frozen_panels as P
R=P.R
def main():
    df=P.T.read_manifest(R/'split_manifest.csv');ext,graphs=P.inputs()
    db=pd.read_csv(P.F/'final_DB.csv')
    patterns={'N-acyl alpha-amino acid':'[#6](=O)[#7]-[C;X4]-[C](=O)[O;H1,-1]','N-alkyl isothiazolinone':'[#6;!R]-[#7;R]1~[#6;R](=[O])~[#6;R]~[#6;R]~[#16;R]1','alkene with geminal nitrile and carbonyl':'[C;!a]=[C;!a]([C]#N)[C](=O)','ortho-hydroxy/phenoxide benzophenone':'[O;H1,-1]-c1ccccc1-C(=O)-c1ccccc1','paraben hydroxybenzoate ester':'[C;X4]-O-C(=O)-c1ccc([O;H1,-1])cc1'}
    rows=[]
    for name,sm in patterns.items():
        q=Chem.MolFromSmarts(sm)
        for cohort,v in [('development',db),('external',ext)]:
            h=v[v.smiles.map(lambda x:Chem.MolFromSmiles(x).HasSubstructMatch(q))]
            rows.append(dict(motif=name,smarts=sm,cohort=cohort,records=len(h),parents=h.parent_id.nunique(),compounds=' | '.join(h.compound.drop_duplicates())))
    pd.DataFrame(rows).to_csv(R/'local_motif_support.csv',index=False)
    x=np.stack([descriptors(sm) for sm in df.smiles]);rows=[]
    for i,n in enumerate(EXTRA):
        for fold in [-1,0,1,2,3,4]:
            hit=(df.outer_fold!=fold)&(x[:,i]!=0);rows.append(dict(variable=n,excluded_fold=fold,records=sum(hit),parents=df.loc[hit,'parent_id'].nunique()))
    pd.DataFrame(rows).to_csv(R/'expanded_support.csv',index=False)
    pred=pd.read_csv(R/'frozen_external_species.csv')
    obs=P.observations();rows=[]
    for (model,fold,seed),fit in pred.groupby(['model','fold','seed']):
        states=fit.pivot(index='compound',columns='state',values='log_rate')
        for v in obs.itertuples():
            state=states.loc[v.compound]
            if v.kind=='mix':
                a=1/(1+10**(v.pKa-v.pH));k=(1-a)*10**state.neutral+a*10**state.anion
            else:k=10**state[v.kind]
            rows.append(dict(model=model,fold=fold,seed=seed,study=v.study,compound=v.compound,condition=v.condition,observed=v.observed,predicted=k,log_error=np.log10(k/v.observed)))
    ind=pd.DataFrame(rows);ind.to_csv(R/'external_fit_conditions.csv',index=False)
    scores=[]
    for (model,fold,seed,study),h in ind.groupby(['model','fold','seed','study']):
        e=h.log_error;scores.append(dict(model=model,fold=fold,seed=seed,study=study,mae=e.abs().mean(),rmse=np.sqrt(np.mean(e**2)),bias=e.mean()))
    pd.DataFrame(scores).to_csv(R/'external_fit_summary.csv',index=False)
if __name__=='__main__':main()

