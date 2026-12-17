"""Summarize 6 x 5 parent-grouped repeated CV (no rank aggregation).

Primary metric: mean +/- SD of the 30 test-fold R2 / RMSE.
Model comparisons: Nadeau-Bengio corrected resampled t-test on paired fold differences
(variance inflated by 1/J + n_test/n_train) and the per-repeat mean differences.
Parity: per record, the plain mean of its six held-out predictions (labels never used).
usage: python summarize_rcv.py REPEAT0_DIR OUT_DIR    (REPEAT0_DIR = archived results or rerun)
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import r2_score, mean_squared_error

W = Path(__file__).resolve().parent
rep0, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
dirs = {0: rep0, **{r: W / 'runs' / f'repeat{r}' for r in range(1, 6)}}
oof = pd.concat([pd.read_csv(d / 'oof_predictions.csv').assign(repeat=r) for r, d in dirs.items()], ignore_index=True)

fm = (oof.groupby(['model', 'repeat', 'outer_fold'])
      .apply(lambda g: pd.Series({'R2': r2_score(g.logk, g.predicted),
                                  'RMSE': mean_squared_error(g.logk, g.predicted) ** .5,
                                  'n_test': len(g)}), include_groups=False).reset_index())
fm.to_csv(out / 'fold_metrics_30.csv', index=False)

ORDER = ['GINE_full', 'GINE_graph', 'GINE_no_CC', 'RF_descriptors', 'RF_ECFP4', 'training_mean']
summ = fm.groupby('model').agg(folds=('R2', 'size'), R2_mean=('R2', 'mean'), R2_sd=('R2', 'std'),
                               RMSE_mean=('RMSE', 'mean'), RMSE_sd=('RMSE', 'std')).loc[ORDER]
per_rep = fm.groupby(['model', 'repeat']).R2.mean().unstack().loc[ORDER]
summ['R2_repeat_means_range'] = per_rep.min(1).round(3).astype(str) + '–' + per_rep.max(1).round(3).astype(str)

# parity / ensemble-of-six (secondary)
ens = oof.groupby(['model', 'row_id']).agg(logk=('logk', 'first'), parent_id=('parent_id', 'first'),
                                           predicted=('predicted', 'mean')).reset_index()
ens.to_csv(out / 'mean_of_six_predictions.csv', index=False)
summ['R2_mean_of_six'] = ens.groupby('model').apply(lambda g: r2_score(g.logk, g.predicted), include_groups=False)
summ.to_csv(out / 'summary_30fold.csv')
per_rep.to_csv(out / 'R2_by_repeat.csv')

# corrected resampled t-test
n_test = fm.n_test.mean(); n_train = 413 - n_test; J = 30
rows = []
for a, b in [('GINE_full', 'GINE_graph'), ('GINE_no_CC', 'GINE_full'), ('GINE_full', 'RF_descriptors'),
             ('GINE_graph', 'RF_descriptors'), ('GINE_full', 'RF_ECFP4')]:
    x = fm[fm.model == a].set_index(['repeat', 'outer_fold']).R2
    y = fm[fm.model == b].set_index(['repeat', 'outer_fold']).R2.loc[x.index]
    d = (x - y).to_numpy()
    se = np.sqrt((1 / J + n_test / n_train) * d.var(ddof=1))
    t = d.mean() / se; p = 2 * stats.t.sf(abs(t), J - 1); h = stats.t.ppf(.975, J - 1) * se
    naive_p = stats.ttest_1samp(d, 0).pvalue
    rows.append(dict(comparison=f'{a} − {b}', mean_dR2=d.mean(), ci95_low=d.mean() - h, ci95_high=d.mean() + h,
                     corrected_p=p, naive_paired_p=naive_p, folds_a_better=int((d > 0).sum())))
tests = pd.DataFrame(rows); tests.to_csv(out / 'corrected_tests.csv', index=False)

pd.set_option('display.width', 220)
print(summ.round(3).to_string()); print()
print('R2 by repeat (mean of 5 folds):'); print(per_rep.round(3).to_string()); print()
print(tests.round(4).to_string(index=False))
