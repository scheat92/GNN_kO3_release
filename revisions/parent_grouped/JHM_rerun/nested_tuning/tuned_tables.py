"""Numbers for JHM SI Tables S17 (benchmark) and S19 (paired GINE comparisons) with the nested-tuned models
as the main analysis. The output files keep the draft numbering (table_s15_tuned.csv = S17,
table_s16_tuned.csv = S19).

S15: GINE / MPNN / GAT (nested-tuned, results/summary/fold_metrics_tuned.csv) and KANO (upstream settings,
     ../kano_es/summary/fold_metrics_30_es_with_kano.csv): per-fold test R2 / RMSE over the 30 outer folds.
S16: GINE_full vs GINE_graph vs GINE_no_CC (results/models/*/test_predictions.csv), paired over the same folds.
All pairs of the eight configurations: pairwise_corrected_tests.csv (for the S15 notes and the main text).
Nadeau-Bengio corrected resampled t-test (variance x (1/J + n_test/n_train), df J - 1), as in summarize_tuning.py.
usage: python tuned_tables.py   (run summarize_tuning.py first; writes results/summary/table_s15_tuned.csv,
                                 table_s16_tuned.csv, pairwise_corrected_tests.csv)
"""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

W = Path(__file__).resolve().parent
S = W / 'results' / 'summary'
EIGHT = ['GINE_full', 'GINE_graph', 'MPNN_full', 'MPNN_graph', 'GAT_full', 'GAT_graph', 'KANO_full', 'KANO_graph']


def fold_metrics(p):
    def one(g):
        e = g.logk - g.predicted
        return pd.Series({'R2': 1 - (e ** 2).sum() / ((g.logk - g.logk.mean()) ** 2).sum(),
                          'RMSE': np.sqrt((e ** 2).mean()), 'n_test': len(g)})
    return p.groupby(['repeat', 'outer_fold']).apply(one, include_groups=False).reset_index()


tuned = pd.read_csv(S / 'fold_metrics_tuned.csv')
kano = pd.read_csv(W.parent / 'kano_es' / 'summary' / 'fold_metrics_30_es_with_kano.csv')
kano = kano[kano.model.str.startswith('KANO')][['model', 'repeat', 'outer_fold', 'R2', 'RMSE', 'n_test']]
nocc = fold_metrics(pd.read_csv(W / 'results' / 'models' / 'GINE_no_CC' / 'test_predictions.csv')).assign(model='GINE_no_CC')
fm = pd.concat([tuned, kano, nocc], ignore_index=True)
assert fm.groupby('model').size().eq(30).all() and set(EIGHT) <= set(fm.model)

s15 = fm[fm.model.isin(EIGHT)].groupby('model').agg(
    R2_mean=('R2', 'mean'), R2_sd=('R2', 'std'), R2_median=('R2', 'median'), R2_min=('R2', 'min'), R2_max=('R2', 'max'),
    RMSE_mean=('RMSE', 'mean'), RMSE_sd=('RMSE', 'std'), RMSE_median=('RMSE', 'median'),
    RMSE_min=('RMSE', 'min'), RMSE_max=('RMSE', 'max')).loc[EIGHT]
s15.to_csv(S / 'table_s15_tuned.csv')

J = 30
n_test = fm.n_test.mean(); n_train = 413 - n_test


def test(a, b, metric):
    x = fm[fm.model == a].set_index(['repeat', 'outer_fold'])[metric].sort_index()
    y = fm[fm.model == b].set_index(['repeat', 'outer_fold'])[metric].loc[x.index]
    d = (x - y).to_numpy()
    se = np.sqrt((1 / J + n_test / n_train) * d.var(ddof=1))
    t = d.mean() / se; h = stats.t.ppf(.975, J - 1) * se
    return {'metric': metric, 'A': a, 'B': b, 'mean_A': x.mean(), 'mean_B': y.mean(), 'mean_d': d.mean(),
            'ci_low': d.mean() - h, 'ci_high': d.mean() + h, 't_corrected': t,
            'p_corrected': 2 * stats.t.sf(abs(t), J - 1), 'p_naive': stats.ttest_rel(x, y).pvalue,
            'folds_favoring_A': int((d > 0).sum() if metric == 'R2' else (d < 0).sum())}


s16 = pd.DataFrame([test(a, b, m) for m in ('R2', 'RMSE')
                    for a, b in [('GINE_full', 'GINE_graph'), ('GINE_no_CC', 'GINE_graph'), ('GINE_full', 'GINE_no_CC')]])
s16.to_csv(S / 'table_s16_tuned.csv', index=False)
pw = pd.DataFrame([test(a, b, m) for m in ('R2', 'RMSE') for a, b in itertools.combinations(EIGHT, 2)])
pw.to_csv(S / 'pairwise_corrected_tests.csv', index=False)
pd.set_option('display.width', 200)
print(s15.round(3).to_string())
print(s16.round(3).to_string(index=False))
print('min p (R2) over the 28 pairs:', pw[pw.metric == 'R2'].p_corrected.min().round(3),
      '| RMSE pairs with p < 0.05:', pw[(pw.metric == 'RMSE') & (pw.p_corrected < .05)][['A', 'B', 'p_corrected']].round(3).values.tolist())
