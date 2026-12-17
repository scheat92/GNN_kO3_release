"""Numbers for JHM SI Tables S14-S16 (early-stopping rule, 6 x 5 repeated parent-grouped CV, n = 413).

S15: six GNN configurations, per-fold test R2 / RMSE over the 30 outer folds (mean, SD, median, range);
     no rank aggregation.
S16: GINE_full vs GINE_graph vs GINE_no_CC, paired over the same 30 folds, Nadeau-Bengio corrected
     resampled t-test (variance x (1/30 + n_test/n_train)), as in architecture_comparison/summarize_arch_es.py.
usage: python si_tables_s14_s16.py   (writes CSVs next to this script)
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import r2_score, mean_squared_error

W = Path(__file__).resolve().parent
R = W.parent
fm6 = pd.read_csv(R / 'architecture_comparison' / 'early_stopping' / 'summary' / 'fold_metrics_30_es.csv')

# GINE_no_CC: repeat 0 from early_stopping_sensitivity, repeats 1-5 from sme_cohorts/no_cc_runs
oof0 = pd.read_csv(R / 'early_stopping_sensitivity' / 'results' / 'oof_predictions.csv')
parts = [oof0[oof0.model == 'GINE_no_CC'].assign(repeat=0)]
parts += [pd.read_csv(p).assign(repeat=r) for r in range(1, 6)
          for p in sorted((R / 'sme_cohorts' / 'no_cc_runs' / f'repeat{r}').glob('fold_*/predictions_GINE_no_CC.csv'))]
nocc = pd.concat(parts, ignore_index=True)
assert len(nocc) == 6 * 413 and nocc.groupby('repeat').row_id.nunique().eq(413).all()
fm_nocc = (nocc.groupby(['repeat', 'outer_fold'])
           .apply(lambda g: pd.Series({'R2': r2_score(g.logk, g.predicted),
                                       'RMSE': mean_squared_error(g.logk, g.predicted) ** .5,
                                       'n_test': len(g)}), include_groups=False)
           .reset_index().assign(model='GINE_no_CC'))
fm = pd.concat([fm6, fm_nocc], ignore_index=True)
assert fm.groupby('model').size().eq(30).all()

MODELS = ['GINE_full', 'GINE_graph', 'MPNN_full', 'MPNN_graph', 'GAT_full', 'GAT_graph']
s15 = fm[fm.model.isin(MODELS)].groupby('model').agg(
    R2_mean=('R2', 'mean'), R2_sd=('R2', 'std'), R2_median=('R2', 'median'), R2_min=('R2', 'min'), R2_max=('R2', 'max'),
    RMSE_mean=('RMSE', 'mean'), RMSE_sd=('RMSE', 'std'), RMSE_median=('RMSE', 'median'),
    RMSE_min=('RMSE', 'min'), RMSE_max=('RMSE', 'max')).loc[MODELS]
s15.to_csv(W / 'table_s15_benchmark.csv')

J = 30
n_test = fm.n_test.mean(); n_train = 413 - n_test
rows = []
for metric in ('R2', 'RMSE'):
    for a, b in [('GINE_full', 'GINE_graph'), ('GINE_no_CC', 'GINE_graph'), ('GINE_full', 'GINE_no_CC')]:
        x = fm[fm.model == a].set_index(['repeat', 'outer_fold'])[metric].sort_index()
        y = fm[fm.model == b].set_index(['repeat', 'outer_fold'])[metric].loc[x.index]
        d = (x - y).to_numpy()
        se = np.sqrt((1 / J + n_test / n_train) * d.var(ddof=1))
        t = d.mean() / se; p = 2 * stats.t.sf(abs(t), J - 1); h = stats.t.ppf(.975, J - 1) * se
        better = (d > 0).sum() if metric == 'R2' else (d < 0).sum()
        rows.append(dict(metric=metric, A=a, B=b, mean_A=x.mean(), mean_B=y.mean(), mean_d=d.mean(),
                         ci_low=d.mean() - h, ci_high=d.mean() + h, t_corrected=t, p_corrected=p,
                         p_naive=stats.ttest_1samp(d, 0).pvalue, folds_favoring_A=int(better)))
s16 = pd.DataFrame(rows); s16.to_csv(W / 'table_s16_paired.csv', index=False)

# S14 facts
man = pd.concat([pd.read_csv(p).assign(repeat=int(p.stem[-1]))
                 for p in sorted((R / 'repeated_cv' / 'manifests').glob('split_manifest_repeat*.csv'))])
print('manifest columns', list(man.columns))
pd.set_option('display.width', 250)
print(s15.round(3).to_string()); print(); print(s16.round(4).to_string(index=False))
print('n_test mean', n_test, 'fold sizes', sorted(fm.n_test.unique()))
