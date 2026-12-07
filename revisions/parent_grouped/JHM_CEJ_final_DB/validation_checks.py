"""All eligible two-atom control bonds, two-seed stability and external-support diagnostics."""
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import r2_score
import frozen_panels as P
from alkene_mask import masked
T=P.T; R=P.R
def random_controls():
    torch.set_num_threads(1);frame=T.read_manifest(R/'split_manifest.csv');graphs=T.load_raw_graphs(frame)
    masks=pd.read_csv(R/'heldout_mask_predictions.csv').query("fragment=='alkene' and mask=='all_incident' and model=='GINE_full' and seed==17")
    records=[]
    for fold,chosen in masks.groupby('outer_fold'):
        for model in ('GINE_full','GINE_no_CC','GINE_graph'):
            for seed in T.SEEDS:
                net,sc,_=T.load_checkpoint(R/'fold_artifacts'/f'fold_{fold}'/f'{model}_s{seed}.pt')
                for rid,alk in chosen.groupby('row_id'):
                    g=T.scale_graph(graphs[rid],sc,model);pairs={tuple(sorted((r.i,r.j))) for r in alk.itertuples()}
                    skip={i for pair in pairs for i in pair}
                    random=[e for e in sorted({tuple(sorted(edge)) for edge in g.edge_index.T.tolist()}) if not skip.intersection(e) and e[0]!=e[1]]
                    if not random:continue
                    y=masked(net,g,(),'all_incident')
                    for kind,sample in [('alkene',sorted(pairs)),('eligible control',random)]:
                        delta=np.asarray([y-masked(net,g,e,'all_incident') for e in sample]);records.append(dict(fold=fold,model=model,seed=seed,row_id=rid,parent_id=alk.parent_id.iloc[0],fragment=kind,bonds=len(sample),mean_delta=delta.mean()))
    z=pd.DataFrame(records);z.to_csv(R/'exhaustive_controls_by_record.csv',index=False)
    a=z.groupby(['model','parent_id','row_id','fragment']).mean_delta.mean().unstack().assign()
    effect=(a.alkene-a['eligible control']).groupby(['model','parent_id']).mean().unstack('model')
    rng=np.random.default_rng(9723);rows=[]
    for name,vec in [('full',effect.GINE_full),('graph',effect.GINE_graph),('no_CC',effect.GINE_no_CC),('no_CC minus full',effect.GINE_no_CC-effect.GINE_full)]:
        b=rng.choice(vec,(10000,len(vec)),replace=True).mean(axis=1);rows.append(dict(model=name,parents=len(vec),alkene_minus_uniform_control=vec.mean(),lo95=np.quantile(b,.025),hi95=np.quantile(b,.975)))
    pd.DataFrame(rows).to_csv(R/'exhaustive_controls_summary.csv',index=False)
    estimates=pd.read_csv(R/'heldout_mask_predictions.csv').query("fragment=='alkene' and mask=='all_incident'").groupby(['model','seed','parent_id','row_id']).delta.mean().groupby(['model','seed','parent_id']).mean().unstack('seed')
    pd.DataFrame([dict(model=m,parents=len(h),seed_spearman=spearmanr(h[17],h[53]).statistic,mean_absolute_difference=(h[17]-h[53]).abs().mean(),same_sign=np.mean(np.sign(h[17])==np.sign(h[53]))) for m,h in estimates.groupby('model')]).to_csv(R/'mask_seed_stability.csv',index=False)
def diagnostics():
    main=pd.read_csv(R/'frozen_external_conditions.csv');extra=pd.read_csv(R/'expanded_external_conditions.csv');x=pd.concat([main,extra],ignore_index=True)
    obs=pd.read_csv(R/'ad_external_support.csv');out=[]
    for row in main.query("model=='GINE_full'").itertuples():
        sub=obs[obs.compound==row.compound];sub=sub[sub.state==row.condition] if row.study=='Hopkins' else sub
        flags=pd.read_csv(R/'ad_species_fold.csv');flags=flags[(flags.compound==row.compound)&(flags.source=='external')&flags.state.isin(sub.state)]
        support=flags.groupby('fold').domain.apply(lambda s:(s=='within both').all())
        out.append(dict(study=row.study,compound=row.compound,condition=row.condition,rows_of_species=len(sub),folds_with_all_required_species_supported=int(support.sum()),n_folds=len(support),observed=row.observed,predicted=row.predicted,ratio=row.ratio,log_error=row.log_error))
    pd.DataFrame(out).to_csv(R/'ad_external_conditions.csv',index=False)
    rr=[]
    for model,v in x.groupby('model'):
        for label,h in [('original 13',v[v.study!='Tay']),*list(v.groupby('study')),*[('Tay pH '+str(ph),v[(v.study=='Tay')&(v.pH==ph)]) for ph in (2,6,12)]]:
            e=h.log_error;rr.append(dict(model=model,panel=label,conditions=len(h),parents=h.compound.nunique(),bias=e.mean(),mae=e.abs().mean(),rmse=np.sqrt(np.mean(e*e)),parent_equal_mae=h.assign(ae=e.abs()).groupby('compound').ae.mean().mean(),over=int((e>0).sum())))
    pd.DataFrame(rr).to_csv(R/'external_panel_summary.csv',index=False)
    ex=pd.read_csv(R/'expanded_oof.csv').groupby(['row_id','parent_id','outer_fold','model','logk'],as_index=False).predicted.mean()
    frames=[ex,pd.read_csv(R/'oof_predictions.csv')]
    metrics=[]
    for model,h in pd.concat(frames).groupby('model'):
        for fold,g in h.groupby('outer_fold'):
            e=g.predicted-g.logk;metrics.append(dict(model=model,fold=fold,R2=r2_score(g.logk,g.predicted),RMSE=np.sqrt(np.mean(e*e)),MAE=e.abs().mean()))
    pd.DataFrame(metrics).to_csv(R/'supplement_model_scores.csv',index=False)
    frame=T.read_manifest(R/'split_manifest.csv').merge(pd.read_csv(P.F/'final_DB.csv')[['record_id','source_set','formal_charge']],on='record_id')
    y=pd.read_csv(R/'oof_predictions.csv').query("model=='GINE_full'").merge(frame[['row_id','formal_charge','source_set']],on='row_id')
    e=y.predicted-y.logk;y['err']=e;y['ae']=e.abs();y['se']=e*e;y['charge']=np.where(y.formal_charge==0,'neutral',np.where(y.formal_charge>0,'positive','negative'))
    y['observed log rate']=pd.cut(y.logk,[-np.inf,2,4,6,np.inf])
    groups=[]
    for key in ['charge','observed log rate','source_set']:
        for val,h in y.groupby(key,observed=True):
            groups.append(dict(variable=key,group=str(val),records=len(h),parents=h.parent_id.nunique(),bias=h.err.mean(),mae=h.ae.mean(),rmse=np.sqrt(h.se.mean())))
    pd.DataFrame(groups).to_csv(R/'heldout_subgroups.csv',index=False)
if __name__=='__main__':random_controls();diagnostics()

