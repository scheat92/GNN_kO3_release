"""External audit for the ozone endpoint. Log-average species before mixing rates."""
from pathlib import Path
import json
import tempfile
import numpy as np
import pandas as pd
import torch
import run_final as release
import external_ph as amide
import external_biocide as bio
import external_uv_filters as uv
from make_parent_splits import structural_fields
T=release.training; F=release.F; R=F/'results'
PARABENS=[('methylparaben',8.27,[330,250000,1.02e9],[30,20000,.03e9]),('ethylparaben',8.29,[360,340000,1.17e9],[20,40000,.03e9]),('propylparaben',8.30,[390,410000,1.25e9],[10,20000,.05e9]),('butylparaben',8.32,[420,440000,1.38e9],[60,40000,.05e9])]
def inputs():
    items=json.loads(amide.ASSET.read_text(encoding='utf8'))['species']+json.loads(bio.ASSET.read_text(encoding='utf8'))['species']+uv.archived()+json.loads((F/'paraben_quantum.json').read_text(encoding='utf8'))
    studies=['Pryor']*4+['Rath']*2+['Hopkins']*4+['Tay']*8
    data=pd.DataFrame([dict(compound=r['compound'],state=r['state'],smiles=r['smiles'],parent_id=structural_fields(r['smiles'])['parent_id'],study=s) for r,s in zip(items,studies)])
    assert len(items)==len(data)==18 and data.parent_id.nunique()==11
    for path in [R/'split_manifest.csv',R/'curation_ledger.csv']:
        assert not set(pd.read_csv(path).parent_id.dropna())&set(data.parent_id)
    assert not set(data.query("study=='Tay'").parent_id)&set(pd.read_csv(F.parent/'JHM_CEJ_DB_expansion/wang477_crosswalk.csv').parent_id)
    with tempfile.TemporaryDirectory() as folder:
        graphs=[amide.species_graph(i,folder,expected_parent=k) for i,k in zip(items,data.parent_id)]
    return data,graphs
def observations():
    out=[]
    for name,c in amide.CASES.items():
        for ph,k,u in c['observations']:out.append(('Pryor',name,str(ph),'mix',ph,c['pka'],k,u))
    for i in pd.read_csv(R/'external_biocide_validation.csv').query("model=='GINE_full'").itertuples():out.append(('Rath',i.compound,str(i.pH),'neutral',i.pH,np.nan,i.published_kapp,i.published_plus_minus))
    for i in pd.read_csv(R/'external_uv_predictions.csv').query("model=='GINE_full'").itertuples():out.append(('Hopkins',i.compound,i.state,i.state,np.nan,np.nan,i.published_k,np.nan))
    for name,pka,obs,unc in PARABENS:
        for ph,k,u in zip([2,6,12],obs,unc):out.append(('Tay',name,str(ph),'mix',ph,pka,k,u))
    return pd.DataFrame(out,columns=['study','compound','condition','kind','pH','pKa','observed','published_plus_minus'])
def evaluate(pred,outname):
    obs=observations();rows=[]
    for (model,name),g in pred.groupby(['model','compound']):
        fit=g.pivot(index=['fold','seed'],columns='state',values='log_rate');mean=fit.mean()
        for v in obs[obs.compound==name].itertuples():
            def rate(est,offset=0):
                if v.kind!='mix':return 10**est[v.kind]
                alpha=1/(1+10**(v.pKa+offset-v.pH))
                return (1-alpha)*10**est.neutral+alpha*10**est.anion
            val=rate(mean);individual=rate(fit)
            rows.append(dict(model=model,study=v.study,compound=name,condition=v.condition,pH=v.pH,pKa=v.pKa,observed=v.observed,published_plus_minus=v.published_plus_minus,predicted=val,ratio=val/v.observed,log_error=np.log10(val/v.observed),fits_over=int((individual>v.observed).sum()),n_fits=len(individual),min_fit=individual.min(),max_fit=individual.max(),k_at_pka_minus_0p5=rate(mean,-.5),k_at_pka_plus_0p5=rate(mean,.5)))
    x=pd.DataFrame(rows);x.to_csv(R/(outname+'.csv'),index=False);return x
def run():
    import hashlib
    torch.set_num_threads(1);m=T.read_manifest(R/'split_manifest.csv');data,gs=inputs();records=[]
    for fold in range(5):
        for name in T.GNN_MODELS:
            for seed in T.SEEDS:
                path=R/'fold_artifacts'/f'fold_{fold}'/f'{name}_s{seed}.pt'
                state=torch.load(path,map_location='cpu',weights_only=True)
                assert state['manifest_sha256']==hashlib.sha256((R/'split_manifest.csv').read_bytes()).hexdigest() and set(state['train_ids'])==set(m[m.outer_fold!=fold].row_id) and state['seed']==seed and state['model_name']==name
                net,sc,_=T.load_checkpoint(path)
                with torch.inference_mode():v=T.forward_batch(net,T.Batch.from_data_list([T.scale_graph(g,sc,name) for g in gs])).numpy()
                records.append(data.assign(model=name,fold=fold,seed=seed,log_rate=v))
    pred=pd.concat(records,ignore_index=True);pred.to_csv(R/'frozen_external_species.csv',index=False)
    panels=evaluate(pred,'frozen_external_conditions')
    assert len(panels)==75
    for study,file in [('Pryor','external_ph_validation'),('Rath','external_biocide_validation'),('Hopkins','external_uv_predictions')]:
        orig=pd.read_csv(R/(file+'.csv'));orig['condition']=orig['state'] if study=='Hopkins' else orig.pH.astype(str)
        both=panels[panels.study==study].merge(orig,on=['compound','condition','model'],validate='one_to_one')
        assert len(both)==len(orig);np.testing.assert_allclose(both.predicted,both.predicted_k if study=='Hopkins' else both.kapp_pred,rtol=2e-5)
if __name__=='__main__':run()

