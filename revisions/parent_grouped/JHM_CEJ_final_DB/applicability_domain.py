"""Fold-local structural and descriptor support for the frozen full GINE."""
import numpy as np
import pandas as pd
import torch
from rdkit import Chem,DataStructs
from rdkit.Chem import rdFingerprintGenerator
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import frozen_panels as P
from make_parent_splits import structural_fields
T=P.T;R=P.R
BINS=[-np.inf,.3,.5,.7,np.inf];LABELS=['<0.30','0.30–<0.50','0.50–<0.70','≥0.70']
def domain_label(s,d):return np.select([s&d,s,d],['both flags','structural flag','descriptor flag'],default='within both')
def run():
    torch.set_num_threads(1);frame=T.read_manifest(R/'split_manifest.csv')
    raw=T.load_raw_graphs(frame);ext,eg=P.inputs()
    meta=pd.concat([frame.assign(source='OOF',state='encoded',study='development'),ext.assign(source='external',row_id=-np.arange(1,len(ext)+1),outer_fold=-1)],ignore_index=True)
    features=np.vstack([raw[i].tabular.numpy().ravel() for i in frame.row_id]+[g.tabular.numpy().ravel() for g in eg])
    parents=meta.parent_id.to_numpy();g=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
    molkey={r.parent_id:structural_fields(r.smiles)['parent_smiles'] for r in meta.itertuples()}
    fps={k:g.GetFingerprint(Chem.MolFromSmiles(v)) for k,v in molkey.items()}
    oof=pd.read_csv(R/'oof_predictions.csv').query("model=='GINE_full'").set_index('row_id')
    rows=[];limits=[];training_scores=[];trdiag=[]
    for fold in range(5):
        train=np.where((meta.source=='OOF')&(meta.outer_fold!=fold))[0]
        test=np.where((meta.source=='external')|(meta.outer_fold==fold))[0]
        keys=np.unique(parents[train]);assert not set(parents[test])&set(keys)
        lib=[fps[k] for k in keys]
        similarities=np.stack([DataStructs.BulkTanimotoSimilarity(fps[k],lib) for k in parents])
        zz=StandardScaler().fit(features[train]).transform(features)
        distance=cdist(zz,zz[train])/np.sqrt(features.shape[1])
        nearest_by_parent=np.column_stack([distance[:,parents[train]==k].min(axis=1) for k in keys])
        equal=parents[:,None]==keys[None,:]
        similarities[equal]=-np.inf;nearest_by_parent[equal]=np.inf
        best=similarities.argmax(axis=1);tanimoto=similarities.max(axis=1)
        fifth=np.partition(nearest_by_parent,4,axis=1)[:,4]
        leave=pd.DataFrame(dict(parent=parents[train],similarity=tanimoto[train],d5=fifth[train])).groupby('parent').agg(similarity=('similarity','first'),d5=('d5','max'))
        training_scores.append(leave.reset_index().assign(fold=fold))
        slo=float(leave.similarity.quantile(.05));dhi=float(leave.d5.quantile(.95))
        limits.append(dict(fold=fold,n_train_parents=len(keys),lower_similarity=slo,upper_distance=dhi))
        a=meta.iloc[test][['row_id','parent_id','compound','state','study','source','logk']].copy()
        a['fold']=fold;a['nearest_parent']=keys[best[test]];a['similarity']=tanimoto[test]
        a['descriptor_d5']=fifth[test];a['structural_flag']=tanimoto[test]<slo;a['descriptor_flag']=fifth[test]>dhi
        a['domain']=domain_label(a.structural_flag,a.descriptor_flag);a['bin']=pd.cut(a.similarity,BINS,labels=LABELS,right=False)
        a['predicted']=a.row_id.map(oof.predicted);rows.append(a)
        tr=meta.iloc[train];pred=[]
        for seed in T.SEEDS:
            n,sc,_=T.load_checkpoint(R/'fold_artifacts'/f'fold_{fold}'/f'GINE_full_s{seed}.pt')
            with torch.inference_mode():pred.append(T.forward_batch(n,T.Batch.from_data_list([T.scale_graph(raw[i],sc,'GINE_full') for i in tr.row_id])).numpy())
        trdiag.append(tr[['row_id','parent_id','compound','logk']].assign(fold=fold,predicted=np.mean(pred,axis=0,dtype=float)))
    full=pd.concat(rows);obs=full[full.source=='OOF'].copy()
    assert len(obs)==413 and obs.row_id.is_unique
    freq=full[full.source=='external'].groupby(['study','compound','state','parent_id']).agg(folds=('fold','size'),within_both=('domain',lambda x:sum(x=='within both')),structural_flags=('structural_flag','sum'),descriptor_flags=('descriptor_flag','sum'),min_tanimoto=('similarity','min'),max_tanimoto=('similarity','max'),min_d5=('descriptor_d5','min'),max_d5=('descriptor_d5','max')).reset_index()
    obs['error']=obs.predicted-obs.logk;obs['joint']=np.where(obs.domain=='within both','within both','any flag')
    def summarize(g):
        err=g.error.to_numpy();per=g.assign(ae=abs(g.error)).groupby('parent_id').ae.mean()
        return dict(n=len(g),parents=g.parent_id.nunique(),rmse=np.sqrt(np.mean(err**2)),mae=np.mean(abs(err)),bias=np.mean(err),parent_macro_mae=per.mean(),within_factor10=np.mean(abs(err)<=1))
    scores=[]
    for key in ['bin','domain','joint']:
        for label,h in obs.groupby(key,observed=True):
            scores.append(dict(by=key,group=label,**summarize(h)))
    score=pd.DataFrame(scores)
    # Paired parent multiplicities shared across groups including different species of a parent.
    rng=np.random.default_rng(20261204);tot=np.zeros((5000,4))
    for fold,h in obs.groupby('fold'):
        ind=pd.factorize(h.parent_id)[0];n=ind.max()+1;flags=(h.joint=='any flag').to_numpy()
        e=abs(h.error.to_numpy());table=np.zeros((n,4))
        np.add.at(table,ind,np.column_stack((~flags,(~flags)*e,flags,flags*e)))
        tot+=rng.multinomial(n,np.repeat(1/n,n),size=5000)@table
    diff=tot[:,3]/tot[:,2]-tot[:,1]/tot[:,0]
    by=score.query("by=='joint'").set_index('group').mae
    pd.DataFrame([dict(effect='flagged minus within MAE',difference=by['any flag']-by['within both'],lo95=np.quantile(diff,.025),hi95=np.quantile(diff,.975))]).to_csv(R/'ad_contrast.csv',index=False)
    for name,x in [('ad_fold_thresholds',pd.DataFrame(limits)),('ad_train_reference',pd.concat(training_scores)),('ad_species_fold',full),('ad_external_support',freq),('ad_internal_errors',score),('train_fit_predictions',pd.concat(trdiag))]:x.to_csv(R/(name+'.csv'),index=False)
    matched=pd.read_csv(R/'analysis_manifest.csv').set_index('row_id')
    np.testing.assert_allclose(obs.similarity,matched.loc[obs.row_id,'parent_nearest_train_tanimoto'],rtol=0,atol=1e-10)
    # Per-record averaging on in-training folds is visualization only.
    tr=pd.concat(trdiag).groupby('row_id').agg(logk=('logk','first'),predicted=('predicted','mean'))
    fig,ax=plt.subplots(1,3,figsize=(12.8,3.8),layout='constrained')
    ax[0].scatter(tr.logk,tr.predicted,s=9,c='#97a8b4',alpha=.48,label='In-training means')
    ax[0].scatter(obs.logk,obs.predicted,s=10,c='#17685f',alpha=.47,label='Held out')
    ax[0].plot([-2.7,10],[-2.7,10],lw=.9,c='#222');ax[0].legend(fontsize=7);ax[0].set(xlabel='Observed log₁₀ k',ylabel='Predicted log₁₀ k',title='A    Prediction')
    ax[1].scatter(obs.predicted,obs.error,s=10,c='#17685f',alpha=.5);ax[1].axhline(0,c='#222',lw=.8);ax[1].set(xlabel='Held-out predicted log₁₀ k',ylabel='Predicted − observed',title='B    Held-out residuals')
    bins=score.query("by=='bin'").set_index('group').loc[LABELS];x=np.arange(len(bins))
    ax[2].bar(x-.18,bins.rmse,.36,label='RMSE',color='#246c73');ax[2].bar(x+.18,bins.mae,.36,label='MAE',color='#cea267')
    ax[2].set_xticks(x,[v+'\nn='+str(n) for v,n in zip(LABELS,bins.n)],fontsize=7);ax[2].set(xlabel='Nearest training-parent Tanimoto',ylabel='Error (log₁₀ k)',title='C    Structural support');ax[2].legend(fontsize=8)
    fig.savefig(R/'Fig_S3_domain.png',dpi=250);plt.close(fig)
if __name__=='__main__':run()

