"""Score locked predictions only after building the label-free support tables."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

H = Path(__file__).resolve().parent
R = Path(sys.argv[1]).resolve()/'results'
scores = pd.read_csv(H/'support_scores.csv')
pred = pd.read_csv(R/'oof_predictions.csv').query("model=='GINE_full'")
obs = scores.query("source=='OOF'").merge(pred[['row_id','parent_id','outer_fold','logk','predicted']],
                                         on=['row_id','parent_id','outer_fold'],validate='one_to_one')
assert len(obs)==413 and obs.parent_id.nunique()==335 and (obs.fold==obs.outer_fold).all()
obs['log_error'] = obs.predicted-obs.logk
obs['abs_error'] = obs.log_error.abs()
obs.to_csv(H/'heldout_errors.csv',index=False)
methods = ['parent','species','q2','q3','q4','q3top1','chem3','whole_site3','class_q3','old_joint','new_joint']
flags = ['legacy_flag','legacy_plus_local']+[f'{met}_flag{n}' for met in methods for n in (5,10,20)]

def flag_counts(data, methods, unit):
    out = []
    for flag in methods:
        mark = data[flag].astype(bool)
        for limit in (1,2):
            large = data.abs_error>limit
            tp, fp = (large&mark).sum(), (~large&mark).sum()
            out.append(dict(unit=unit,flag=flag,error_factor=10**limit,n=len(mark),flagged=mark.sum(),
                            large=large.sum(),detected=tp,missed=large.sum()-tp,false_positives=fp,
                            precision=tp/mark.sum() if mark.any() else np.nan,recall=tp/large.sum(),
                            fpr=fp/(~large).sum(),mae_flagged=data.abs_error[mark].mean(),
                            mae_unflagged=data.abs_error[~mark].mean()))
    return out

flag_out = flag_counts(obs,flags,'OOF species')
by_parent = obs.groupby('parent_id').agg({'abs_error':'max',**{flag:'max' for flag in flags}})
flag_out += flag_counts(by_parent,flags,'OOF parent ever flagged / ever large')
# Resample whole parents within the original test folds. Identical resamples for all methods.
rng = np.random.default_rng(4132026)
B = 3000
weights = np.empty((B,len(obs)),np.float64)
for _, frame in obs.groupby('fold'):
    idx = frame.index.to_numpy()
    code, unique = pd.factorize(frame.parent_id)
    n = len(unique)
    weights[:,idx] = rng.multinomial(n,np.full(n,1/n),size=B)[:,code]

def interval(arr):
    return np.quantile(arr,[.025,.975])

def bootstrap_auc(risk, event):
    ordering = np.argsort(risk,kind='stable')
    ranks = risk[ordering]
    starts = np.r_[0, np.flatnonzero(np.diff(ranks)!=0)+1]
    event = event[ordering]
    w = weights[:,ordering]
    pos = np.add.reduceat(w*event,starts,axis=1)
    neg = np.add.reduceat(w*(~event),starts,axis=1)
    return (pos*(neg.cumsum(axis=1)-neg/2)).sum(axis=1)/(pos.sum(axis=1)*neg.sum(axis=1))

disc, contrasts, matched = [], [], []
for limit in (1,2):
    event = (obs.abs_error>limit).to_numpy()
    boots, points = {}, {}
    for met in methods:
        # Both joint scores already share a percentile scale across folds.
        risk = -obs['pct_'+met].to_numpy()
        boot = bootstrap_auc(risk,event)
        auc = roc_auc_score(event,risk)
        boots[met], points[met] = boot, auc
        lo,hi = interval(boot)
        disc.append(dict(error_factor=10**limit,method=met,auc=auc,auc_lo=lo,auc_hi=hi,
            ap=average_precision_score(event,risk),base_rate=event.mean()))
        # Same warning count as primary local cutoff in each held-out fold.
        # Split mass on ties so rank order and record IDs cannot change this calculation.
        sel = np.zeros(len(obs))
        for fold, sub in obs.groupby('fold'):
            idx=sub.index.to_numpy(); n=sub.q3_flag10.sum()
            if not n: continue
            threshold=np.sort(risk[idx])[-n]
            above=risk[idx]>threshold; tied=risk[idx]==threshold
            sel[idx]=above + tied*(n-above.sum())/tied.sum()
        captured=np.sum(sel*event)
        matched.append(dict(method=met,error_factor=10**limit,n_alarms=sel.sum(),
                         captured_tie_weighted=captured,recall=captured/event.sum()))
    for met, ref in [('q3','parent'),('q3','species'),('q3','old_joint'),('new_joint','old_joint'),('chem3','old_joint'),('whole_site3','old_joint'),('class_q3','old_joint')]:
        lo,hi=interval(boots[met]-boots[ref])
        contrasts.append(dict(error_factor=10**limit,method=met,reference=ref,
                           auc_difference=points[met]-points[ref],lo=lo,hi=hi))
external = scores.query("source=='external'").copy()
conditions = pd.read_csv(R/'frozen_external_conditions.csv',dtype={'condition':str}).query("model=='GINE_full'")
species_pred = pd.read_csv(R/'frozen_external_species.csv').query("model=='GINE_full'").groupby(['study','compound','state']).log_rate.mean()
assert len(conditions)==25 and len(external)==90
all_external, condition_folds = [], []
for cond in conditions.itertuples():
    subset=external[(external.compound==cond.compound)&(external.study==cond.study)]
    if cond.study=='Hopkins':
        subset=subset[subset.state==cond.condition]
    combined=subset.groupby('fold')[flags].max()
    assert len(combined)==5 and len(subset) in (5,10)
    details=dict(study=cond.study,compound=cond.compound,condition=cond.condition,states='+'.join(sorted(subset.state.unique())),
                 parent_id=subset.parent_id.iloc[0],observed=cond.observed,predicted=cond.predicted,ratio=cond.ratio,
                 log_error=cond.log_error,abs_error=abs(cond.log_error),pH=cond.pH)
    row=dict(details)
    for flag in flags:
        row[flag+'_folds']=combined[flag].sum()
        row[flag]=combined[flag].sum()>=3
    # Secondary: retain only species contributing >=10% of the predicted mixed rate;
    # weights use published pKa and frozen predictions, independent of observed rate.
    selected=subset
    if len(subset)==10:
        frac_a=1/(1+10**(cond.pKa-cond.pH))
        neutral=10**species_pred.loc[(cond.study,cond.compound,'neutral')]*(1-frac_a)
        anion=10**species_pred.loc[(cond.study,cond.compound,'anion')]*frac_a
        selected=subset[subset.state.isin([s for s,v in [('neutral',neutral),('anion',anion)] if v/(neutral+anion)>=.10])]
    row['contributing_states']='+'.join(sorted(selected.state.unique()))
    row['contributor_q3_folds']=selected.groupby('fold').q3_flag10.max().sum()
    row['contributor_chem3_folds']=selected.groupby('fold').chem3_flag10.max().sum()
    row['contributor_whole_site3_folds']=selected.groupby('fold').whole_site3_flag10.max().sum()
    row['contributor_whole_site3']=row['contributor_whole_site3_folds']>=3
    all_external.append(row)
    condition_folds.extend([dict(details,fold=f,**v) for f,v in combined.to_dict('index').items()])
ext=pd.DataFrame(all_external)
ext.to_csv(H/'external_conditions.csv',index=False)
pd.DataFrame(condition_folds).to_csv(H/'external_conditions_folds.csv',index=False)
flag_out += flag_counts(ext,flags+['contributor_whole_site3'],'external condition')
ep=ext.groupby('parent_id').agg({'abs_error':'max', **{flag:'max' for flag in flags}})
flag_out += flag_counts(ep,flags,'external parent ever flagged / ever large')
pd.DataFrame(flag_out).to_csv(H/'flag_performance.csv',index=False)
pd.DataFrame(disc).to_csv(H/'discrimination.csv',index=False)
pd.DataFrame(contrasts).to_csv(H/'paired_auc_differences.csv',index=False)
pd.DataFrame(matched).to_csv(H/'equal_alert_budget.csv',index=False)
detail=external.groupby(['study','compound','state']).agg(
  parent_min=('parent','min'),parent_max=('parent','max'),species_min=('species','min'),species_max=('species','max'),
  q3_min=('q3','min'),q3_max=('q3','max'),q3_folds=('q3_flag10','sum'),chem3_min=('chem3','min'),
  chem3_max=('chem3','max'),chem3_folds=('chem3_flag10','sum'),legacy_folds=('legacy_flag','sum')).reset_index()
detail.to_csv(H/'external_species_summary.csv',index=False)
short=ext[['study','compound','condition','states','observed','predicted','ratio','legacy_flag_folds','q3_flag10_folds','chem3_flag10_folds','contributing_states','contributor_q3_folds','contributor_chem3_folds','whole_site3_flag10_folds','contributor_whole_site3_folds','class_q3_flag10_folds']]
short.to_csv(H/'external_25.csv',index=False)
print(pd.DataFrame(flag_out).query("unit in ['OOF species','external condition'] and error_factor==100 and flag in ['legacy_flag','legacy_plus_local','parent_flag10','q3_flag10','chem3_flag10','old_joint_flag10','new_joint_flag10']")[['unit','flag','flagged','large','detected','false_positives','mae_flagged','mae_unflagged']].round(3).to_string(index=False))
print(short[['compound','condition','ratio','q3_flag10_folds','chem3_flag10_folds']].round(2).to_string(index=False))
print(pd.DataFrame(disc).query('error_factor==100').round(3).to_string(index=False))
print(pd.DataFrame(contrasts).query('error_factor==100').round(3).to_string(index=False))

