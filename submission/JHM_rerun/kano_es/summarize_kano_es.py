"""30-fold summary of KANO (early stopping) next to GINE / MPNN / GAT.

Inputs: runs/repeat{0..5}/oof_predictions.csv (run_kano_es.py) and
../architecture_comparison/early_stopping/summary/fold_metrics_30_es.csv (the six other models).
Same metrics and Nadeau-Bengio corrected resampled t-test as summarize_arch_es.py.
usage: python summarize_kano_es.py [OUT_DIR]   (default: summary/)
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import r2_score, mean_squared_error

W = Path(__file__).resolve().parent
out = Path(sys.argv[1]) if len(sys.argv) > 1 else W / 'summary'
out.mkdir(parents=True, exist_ok=True)

oof = pd.concat([pd.read_csv(W / 'runs' / f'repeat{r}' / 'oof_predictions.csv').assign(repeat=r) for r in range(6)],
                ignore_index=True)
assert oof.groupby('model').size().eq(6 * 413).all(), oof.groupby('model').size()
fm_k = (oof.groupby(['model', 'repeat', 'outer_fold'])
        .apply(lambda g: pd.Series({'R2': r2_score(g.logk, g.predicted),
                                    'RMSE': mean_squared_error(g.logk, g.predicted) ** .5,
                                    'n_test': len(g)}), include_groups=False).reset_index())
fm = pd.concat([pd.read_csv(W.parent / 'architecture_comparison' / 'early_stopping' / 'summary' / 'fold_metrics_30_es.csv'),
                fm_k], ignore_index=True)
fm.to_csv(out / 'fold_metrics_30_es_with_kano.csv', index=False)

MODELS = ['GINE_full', 'GINE_graph', 'MPNN_full', 'MPNN_graph', 'GAT_full', 'GAT_graph', 'KANO_full', 'KANO_graph']
summ = fm.groupby('model').agg(folds=('R2', 'size'), R2_mean=('R2', 'mean'), R2_sd=('R2', 'std'),
                               R2_median=('R2', 'median'), R2_min=('R2', 'min'), R2_max=('R2', 'max'),
                               RMSE_mean=('RMSE', 'mean'), RMSE_sd=('RMSE', 'std'), RMSE_median=('RMSE', 'median'),
                               RMSE_min=('RMSE', 'min'), RMSE_max=('RMSE', 'max')).loc[MODELS]
summ.to_csv(out / 'summary_30fold_es_with_kano.csv')

n_test = fm.n_test.mean(); n_train = 413 - n_test; J = 30
rows = []
for a, b in [('KANO_full', 'KANO_graph'), ('GINE_full', 'KANO_full'), ('GINE_graph', 'KANO_graph'),
             ('MPNN_full', 'KANO_full'), ('GAT_full', 'KANO_full')]:
    x = fm[fm.model == a].set_index(['repeat', 'outer_fold']).R2.sort_index()
    y = fm[fm.model == b].set_index(['repeat', 'outer_fold']).R2.loc[x.index]
    d = (x - y).to_numpy()
    se = np.sqrt((1 / J + n_test / n_train) * d.var(ddof=1))
    t = d.mean() / se; p = 2 * stats.t.sf(abs(t), J - 1); h = stats.t.ppf(.975, J - 1) * se
    rows.append(dict(comparison=f'{a} − {b}', mean_dR2=d.mean(), ci95_low=d.mean() - h, ci95_high=d.mean() + h,
                     corrected_p=p, naive_paired_p=stats.ttest_1samp(d, 0).pvalue, folds_a_better=int((d > 0).sum())))
tests = pd.DataFrame(rows); tests.to_csv(out / 'corrected_tests_kano.csv', index=False)

sel = pd.concat([pd.read_csv(W / 'runs' / f'repeat{r}' / 'epoch_selection.csv').assign(repeat=r) for r in range(6)])
ep = sel.groupby('model').epochs.describe()[['min', '25%', '50%', '75%', 'max']]
ep.to_csv(out / 'selected_epochs_kano.csv')

pd.set_option('display.width', 220)
print(summ.round(3).to_string()); print()
print(tests.round(4).to_string(index=False)); print()
print('Selected epochs:'); print(ep.round(0).to_string())
