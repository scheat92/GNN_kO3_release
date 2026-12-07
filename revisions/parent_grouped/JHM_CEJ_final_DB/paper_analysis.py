"""Generate paper tables, figures, sensitivity results and independent-panel predictions."""
import os,sys,shutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import run_final as final
from make_parent_splits import structural_fields, nearest_parents
import analyze_parent_oof as a
import score_masks, apparent_rates, external_ph as ph, external_biocide as bio, external_uv_filters as uv, paper_figures as figures
F=final.F; R=F/'results'
def main():
 torch.set_num_threads(1)
 f,p=a.read_inputs(R); db=pd.read_csv(F/'final_DB.csv').set_index('record_id')
 f['formal_charge']=f.record_id.map(db.formal_charge)
 f['parent_smiles']=f.smiles.map(lambda s:structural_fields(s)['parent_smiles'])
 reps=f.drop_duplicates('parent_id').set_index('parent_id')
 f['parent_nearest_train_id'],f['parent_nearest_train_tanimoto']=zip(*nearest_parents(f,reps,'outer_fold'))
 f.to_csv(R/'analysis_manifest.csv')
 for name,df in zip(['mean_fold_metrics','mean_fold_parent_bootstrap_intervals'],a.fold_mean_evaluation(f,p)):df.to_csv(R/(name+'.csv'),index=False)
 a.applicability(f,p).to_csv(R/'applicability_by_similarity.csv',index=False)
 a.conditional_intervals(f,p).to_csv(R/'parent_bootstrap_intervals.csv',index=False)
 pairs,stats=a.species_pairs(f,p)
 pairs.to_csv(R/'species_contrasts.csv',index=False);stats.to_csv(R/'species_contrast_metrics.csv',index=False)
 a.conditional_intervals(pairs.rename(columns={'observed_delta':'logk'}),pairs[a.MODELS]).to_csv(R/'species_contrast_intervals.csv',index=False)
 a.draw_pairs(pairs,R)
 score_masks.score(R,'outer_fold',R)
 for key in ['curation_ledger','ledger_kinetic_references']:
  shutil.copyfile(final.BASE/'results'/(key+'.csv'),R/(key+'.csv'))
 ph.RESULTS=uv.RESULTS=apparent_rates.BASE=R
 assert uv.DOI.lower() not in ' '.join(db.kinetic_doi.dropna()).lower()
 uv.check_panel();ph.score();bio.score();uv.score();apparent_rates.main()
 figures.RES=R;figures.BASE=F;figures.OUT=F/'figures';figures.OUT.mkdir(exist_ok=True)
 figures.workflow(f);figures.distribution(f.reset_index());figures.performance();figures.sensitivity();figures.graphical_abstract(f);figures.external_ph()
 ext=pd.read_csv(R/'external_ph_species_predictions.csv')
 ref=pd.read_csv(R/'external_ph_validation.csv')
 out=[]
 for t in ref.itertuples():
  fit=ext[(ext.compound==t.compound)&(ext.model==t.model)].pivot(index=['fold','seed'],columns='state',values='predicted_logk')
  for delta in [0,-.5,.5]:
   alpha=1/(1+10**(t.pKa+delta-t.pH))
   rates=(1-alpha)*10**fit.neutral+alpha*10**fit.anion
   for (fold,seed),rate in rates.items():out.append(dict(compound=t.compound,model=t.model,pH=t.pH,pKa_offset=delta,fold=fold,seed=seed,kapp=rate,ozone_exposure_M_s=.001,direct_fraction_removed=-np.expm1(-rate*.001)))
 pd.DataFrame(out).to_csv(R/'external_uncertainty_scenario.csv',index=False)
if __name__=='__main__':main()


