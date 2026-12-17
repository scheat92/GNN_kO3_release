"""30-fold summary of the early-stopping fits (GINE / MPNN / GAT, full and graph-only).

Repeat 0: GINE from ../early_stopping_sensitivity/results, MPNN/GAT from early_stopping/repeat0.
Repeats 1-5: early_stopping/repeat{R} (all six models).
Primary metric: mean +/- SD of the 30 test-fold R2/RMSE; comparisons with the Nadeau-Bengio
corrected resampled t-test. The 80/160-epoch results (summary/) are listed alongside.
usage: python summarize_arch_es.py [OUT_DIR]   (default: early_stopping/summary)
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import r2_score, mean_squared_error

W = Path(__file__).resolve().parent
out = Path(sys.argv[1]) if len(sys.argv) > 1 else W / 'early_stopping' / 'summary'
out.mkdir(parents=True, exist_ok=True)
MODELS = ['GINE_full', 'GINE_graph', 'MPNN_full', 'MPNN_graph', 'GAT_full', 'GAT_graph']

parts = [pd.read_csv(W.parent / 'early_stopping_sensitivity' / 'results' / 'oof_predictions.csv').assign(repeat=0),
         pd.read_csv(W / 'early_stopping' / 'repeat0' / 'oof_predictions.csv').assign(repeat=0)]
parts += [pd.read_csv(W / 'early_stopping' / f'repeat{r}' / 'oof_predictions.csv').assign(repeat=r) for r in range(1, 6)]
oof = pd.concat(parts, ignore_index=True)
oof = oof[oof.model.isin(MODELS)]
assert oof.groupby('model').size().eq(6 * 413).all(), oof.groupby('model').size()

fm = (oof.groupby(['model', 'repeat', 'outer_fold'])
      .apply(lambda g: pd.Series({'R2': r2_score(g.logk, g.predicted),
                                  'RMSE': mean_squared_error(g.logk, g.predicted) ** .5,
                                  'n_test': len(g)}), include_groups=False).reset_index())
fm.to_csv(out / 'fold_metrics_30_es.csv', index=False)
summ = fm.groupby('model').agg(folds=('R2', 'size'), R2_mean=('R2', 'mean'), R2_sd=('R2', 'std'),
                               RMSE_mean=('RMSE', 'mean'), RMSE_sd=('RMSE', 'std')).loc[MODELS]
per_rep = fm.groupby(['model', 'repeat']).R2.mean().unstack().loc[MODELS]
summ['R2_repeat_means_range'] = per_rep.min(1).round(3).astype(str) + '–' + per_rep.max(1).round(3).astype(str)
old = pd.read_csv(W / 'summary' / 'summary_30fold_all_architectures.csv', index_col=0)
summ['R2_mean_80_160'] = old.loc[MODELS, 'R2_mean']
ens = oof.groupby(['model', 'row_id']).agg(logk=('logk', 'first'), parent_id=('parent_id', 'first'),
                                           predicted=('predicted', 'mean')).reset_index()
ens.to_csv(out / 'mean_of_six_predictions_es.csv', index=False)
summ['R2_mean_of_six'] = ens.groupby('model').apply(lambda g: r2_score(g.logk, g.predicted), include_groups=False)
summ.to_csv(out / 'summary_30fold_es.csv')
per_rep.to_csv(out / 'R2_by_repeat_es.csv')

n_test = fm.n_test.mean(); n_train = 413 - n_test; J = 30
rows = []
pairs = [('GINE_full', 'GINE_graph'), ('MPNN_full', 'MPNN_graph'), ('GAT_full', 'GAT_graph'),
         ('GINE_graph', 'MPNN_graph'), ('GINE_graph', 'GAT_graph'), ('MPNN_graph', 'GAT_graph'),
         ('GINE_full', 'MPNN_full'), ('GINE_full', 'GAT_full'), ('MPNN_full', 'GAT_full')]
for a, b in pairs:
    x = fm[fm.model == a].set_index(['repeat', 'outer_fold']).R2
    y = fm[fm.model == b].set_index(['repeat', 'outer_fold']).R2.loc[x.index]
    d = (x - y).to_numpy()
    se = np.sqrt((1 / J + n_test / n_train) * d.var(ddof=1))
    t = d.mean() / se; p = 2 * stats.t.sf(abs(t), J - 1); h = stats.t.ppf(.975, J - 1) * se
    rows.append(dict(comparison=f'{a} − {b}', mean_dR2=d.mean(), ci95_low=d.mean() - h, ci95_high=d.mean() + h,
                     corrected_p=p, naive_paired_p=stats.ttest_1samp(d, 0).pvalue, folds_a_better=int((d > 0).sum())))
tests = pd.DataFrame(rows); tests.to_csv(out / 'corrected_tests_es.csv', index=False)

sel = pd.concat([pd.read_csv(W.parent / 'early_stopping_sensitivity' / 'results' / 'epoch_selection.csv').assign(repeat=0),
                 pd.read_csv(W / 'early_stopping' / 'repeat0' / 'epoch_selection.csv').assign(repeat=0)] +
                [pd.read_csv(W / 'early_stopping' / f'repeat{r}' / 'epoch_selection.csv').assign(repeat=r) for r in range(1, 6)])
sel = sel[sel.model.isin(MODELS)]
ep = sel.groupby('model').epochs.describe()[['min', '25%', '50%', '75%', 'max']].loc[MODELS]
ep.to_csv(out / 'selected_epochs_es.csv')

pd.set_option('display.width', 220)
print(summ.round(3).to_string()); print()
print('R2 by repeat:'); print(per_rep.round(3).to_string()); print()
print(tests.round(4).to_string(index=False)); print()
print('Selected epochs:'); print(ep.round(0).to_string())
