"""Combine MPNN / GAT (this folder) with GINE (../repeated_cv) over the same 30 parent-grouped folds.

Primary metric: mean +/- SD of the 30 test-fold R2 / RMSE (no rank aggregation).
Comparisons: Nadeau-Bengio corrected resampled t-test on paired fold differences.
usage: python summarize_arch.py [OUT_DIR]   (default: ./summary)
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import r2_score, mean_squared_error

W = Path(__file__).resolve().parent
out = Path(sys.argv[1]) if len(sys.argv) > 1 else W / 'summary'
out.mkdir(parents=True, exist_ok=True)

new = pd.concat([pd.read_csv(W / 'runs' / f'repeat{r}' / 'oof_predictions.csv').assign(repeat=r)
                 for r in range(6)], ignore_index=True)
fm_new = (new.groupby(['model', 'repeat', 'outer_fold'])
          .apply(lambda g: pd.Series({'R2': r2_score(g.logk, g.predicted),
                                      'RMSE': mean_squared_error(g.logk, g.predicted) ** .5,
                                      'n_test': len(g)}), include_groups=False).reset_index())
fm_gine = pd.read_csv(W.parent / 'repeated_cv' / 'summary' / 'fold_metrics_30.csv')
fm = pd.concat([fm_gine, fm_new], ignore_index=True)
fm.to_csv(out / 'fold_metrics_30_all_architectures.csv', index=False)

ORDER = ['GINE_full', 'GINE_graph', 'MPNN_full', 'MPNN_graph', 'GAT_full', 'GAT_graph',
         'RF_descriptors', 'RF_ECFP4', 'training_mean']
summ = fm.groupby('model').agg(folds=('R2', 'size'), R2_mean=('R2', 'mean'), R2_sd=('R2', 'std'),
                               RMSE_mean=('RMSE', 'mean'), RMSE_sd=('RMSE', 'std')).loc[ORDER]
assert (summ.folds == 30).all(), summ.folds
per_rep = fm.groupby(['model', 'repeat']).R2.mean().unstack().loc[ORDER]
summ['R2_repeat_means_range'] = per_rep.min(1).round(3).astype(str) + '–' + per_rep.max(1).round(3).astype(str)

ens = new.groupby(['model', 'row_id']).agg(logk=('logk', 'first'), parent_id=('parent_id', 'first'),
                                           predicted=('predicted', 'mean')).reset_index()
ens = pd.concat([pd.read_csv(W.parent / 'repeated_cv' / 'summary' / 'mean_of_six_predictions.csv'), ens])
ens.to_csv(out / 'mean_of_six_predictions_all_architectures.csv', index=False)
summ['R2_mean_of_six'] = ens.groupby('model').apply(lambda g: r2_score(g.logk, g.predicted), include_groups=False)
summ.to_csv(out / 'summary_30fold_all_architectures.csv')
per_rep.to_csv(out / 'R2_by_repeat_all_architectures.csv')

n_test = fm.n_test.mean(); n_train = 413 - n_test; J = 30
rows = []
pairs = [('GINE_full', 'GINE_graph'), ('MPNN_full', 'MPNN_graph'), ('GAT_full', 'GAT_graph'),
         ('GINE_full', 'MPNN_full'), ('GINE_full', 'GAT_full'), ('GAT_full', 'MPNN_full'),
         ('GINE_graph', 'MPNN_graph'), ('GINE_graph', 'GAT_graph'),
         ('MPNN_full', 'RF_descriptors'), ('GAT_full', 'RF_descriptors')]
for a, b in pairs:
    x = fm[fm.model == a].set_index(['repeat', 'outer_fold']).R2
    y = fm[fm.model == b].set_index(['repeat', 'outer_fold']).R2.loc[x.index]
    d = (x - y).to_numpy()
    se = np.sqrt((1 / J + n_test / n_train) * d.var(ddof=1))
    t = d.mean() / se; p = 2 * stats.t.sf(abs(t), J - 1); h = stats.t.ppf(.975, J - 1) * se
    rows.append(dict(comparison=f'{a} − {b}', mean_dR2=d.mean(), ci95_low=d.mean() - h, ci95_high=d.mean() + h,
                     corrected_p=p, naive_paired_p=stats.ttest_1samp(d, 0).pvalue,
                     folds_a_better=int((d > 0).sum())))
tests = pd.DataFrame(rows); tests.to_csv(out / 'corrected_tests_all_architectures.csv', index=False)

sel = pd.concat([pd.read_csv(W / 'runs' / f'repeat{r}' / 'epoch_selection.csv') for r in range(6)])
sel[sel.selected].groupby(['model', 'epochs']).size().unstack(fill_value=0).to_csv(out / 'epoch_choices.csv')

pd.set_option('display.width', 220)
print(summ.round(3).to_string()); print()
print('R2 by repeat:'); print(per_rep.round(3).to_string()); print()
print(tests.round(4).to_string(index=False)); print()
print('Selected epoch budgets:'); print(pd.read_csv(out / 'epoch_choices.csv').to_string(index=False))
