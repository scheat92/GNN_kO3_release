"""Summary of the conventional baselines and their paired comparison with the nested-tuned GINE models.

Inputs  results/fold_metrics.csv                       (baselines.py)
        ../results/summary/fold_metrics_tuned.csv      (GINE_full, GINE_graph: saved-model refit)
Outputs results/summary_baselines.csv    mean ± SD, median and range of test R² / RMSE over the 30 folds
        results/tests_vs_gine.csv        GINE − baseline, corrected resampled t-test (Nadeau-Bengio), df 29
        results/selected_params.csv      how often each hyperparameter value was selected
"""
from pathlib import Path
import ast
import numpy as np, pandas as pd
from scipy import stats

W = Path(__file__).resolve().parent
R = W / 'results'
fm = pd.read_csv(R / 'fold_metrics.csv')
g = pd.read_csv(W.parent / 'results' / 'summary' / 'fold_metrics_tuned.csv')
g = g[g.model.isin(['GINE_full', 'GINE_graph'])]
allm = pd.concat([g, fm], ignore_index=True)
ORDER = ['GINE_full', 'GINE_graph'] + [f'{m}_{i}' for m in ('RF', 'SVR', 'GB') for i in ('desc', 'ecfp', 'desc_ecfp')]

summ = allm.groupby('model').agg(folds=('R2', 'size'), R2_mean=('R2', 'mean'), R2_sd=('R2', 'std'),
                                 R2_median=('R2', 'median'), R2_min=('R2', 'min'), R2_max=('R2', 'max'),
                                 RMSE_mean=('RMSE', 'mean'), RMSE_sd=('RMSE', 'std'),
                                 RMSE_median=('RMSE', 'median'), RMSE_min=('RMSE', 'min'),
                                 RMSE_max=('RMSE', 'max')).loc[ORDER]
assert (summ.folds == 30).all(), summ.folds
summ.to_csv(R / 'summary_baselines.csv')

J = 30
n_test = allm.n_test.mean(); n_train = 413 - n_test
rows = []
for a in ('GINE_full', 'GINE_graph'):
    for b in ORDER[2:]:
        for met in ('R2', 'RMSE'):
            x = allm[allm.model == a].set_index(['repeat', 'outer_fold'])[met]
            y = allm[allm.model == b].set_index(['repeat', 'outer_fold'])[met].loc[x.index]
            d = (x - y).to_numpy()
            se = np.sqrt((1 / J + n_test / n_train) * d.var(ddof=1))
            t = d.mean() / se; p = 2 * stats.t.sf(abs(t), J - 1); h = stats.t.ppf(.975, J - 1) * se
            better = (d > 0).sum() if met == 'R2' else (d < 0).sum()
            rows.append(dict(gnn=a, baseline=b, metric=met, mean_difference=d.mean(), ci95_low=d.mean() - h,
                             ci95_high=d.mean() + h, t=t, corrected_p=p, folds_gnn_better=int(better)))
tests = pd.DataFrame(rows)
tests.to_csv(R / 'tests_vs_gine.csv', index=False)

sel = pd.read_csv(R / 'selected.csv')
sel['params'] = sel.params.map(ast.literal_eval)
cnt = []
for (mo, inp), grp in sel.groupby(['model', 'input']):
    flat = pd.DataFrame(list(grp.params))
    for col in flat:
        vc = flat[col].astype(str).value_counts()
        cnt.append(dict(model=mo, input=inp, parameter=col, default_selected=int((grp.trial == 0).sum()),
                        values='; '.join(f'{k} ({v})' for k, v in vc.items()) if flat[col].nunique() <= 6 else
                        f'median {flat[col].median():.3g} [{flat[col].quantile(.25):.3g}–{flat[col].quantile(.75):.3g}]'))
pd.DataFrame(cnt).to_csv(R / 'selected_params.csv', index=False)

pd.set_option('display.width', 200)
print(summ[['R2_mean', 'R2_sd', 'R2_median', 'RMSE_mean', 'RMSE_sd']].round(3))
print(tests[tests.metric == 'R2'].round(4).to_string(index=False))
