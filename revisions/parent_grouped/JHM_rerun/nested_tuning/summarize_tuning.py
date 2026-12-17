"""Nested-tuned vs fixed-template GNNs over the 30 outer folds.

Inputs: test predictions of the tuned models, selected.csv (tune.py) and the fixed-template
fold metrics ../architecture_comparison/early_stopping/summary/fold_metrics_30_es.csv.
Paired comparison per configuration with the Nadeau-Bengio corrected resampled t-test, exactly as in
summarize_arch_es.py / summarize_kano_es.py (variance x (1/J + n_test/n_train), df J - 1).
Outputs (results/summary/): fold_metrics_tuned.csv, tuned_vs_fixed.csv, selected_hyperparameters.csv
Test predictions: for GINE_full and GINE_graph those of the refit whose weights were saved
(results/models/{config}/test_predictions.csv, explain/refit_save.py), so that performance, SME and SHAP
all describe the same models; for the other configurations those of the tune.py refit
(results/{config}/test_predictions.csv). GPU training is not bit-reproducible: the two refits of GINE
differ by 0.28 log units per compound on average (seed 17 vs 53: 0.53) and by < 0.01 in mean R2.
usage: python summarize_tuning.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

W = Path(__file__).resolve().parent
CONFIGS = ['GINE_full', 'GINE_graph', 'MPNN_full', 'MPNN_graph', 'GAT_full', 'GAT_graph']
out = W / 'results' / 'summary'
out.mkdir(parents=True, exist_ok=True)

fixed = pd.read_csv(W.parent / 'architecture_comparison' / 'early_stopping' / 'summary' / 'fold_metrics_30_es.csv')


def fold_metrics(p):
    def one(g):
        e = g.logk - g.predicted
        return pd.Series({'R2': 1 - (e ** 2).sum() / ((g.logk - g.logk.mean()) ** 2).sum(),
                          'RMSE': np.sqrt((e ** 2).mean()), 'n_test': len(g)})
    return p.groupby(['repeat', 'outer_fold']).apply(one, include_groups=False).reset_index()


def predictions(c):
    saved = W / 'results' / 'models' / c / 'test_predictions.csv'
    return saved if saved.exists() else W / 'results' / c / 'test_predictions.csv'


fm, comp, hp = [], [], []
for c in CONFIGS:
    if not predictions(c).exists():
        print(f'{c}: not finished, skipped'); continue
    print(f'{c}: {predictions(c).relative_to(W)}')
    t = fold_metrics(pd.read_csv(predictions(c))).assign(model=c)
    assert len(t) == 30, (c, len(t))
    fm.append(t)
    f = fixed[fixed.model == c].set_index(['repeat', 'outer_fold'])
    t = t.set_index(['repeat', 'outer_fold']).loc[f.index]
    n_test = t.n_test.mean(); n_train = 413 - n_test; J = len(t)
    for m in ('R2', 'RMSE'):
        d = t[m] - f[m]
        se = np.sqrt((1 / J + n_test / n_train) * d.var(ddof=1))
        tt = d.mean() / se; h = stats.t.ppf(.975, J - 1) * se
        better = (d > 0).sum() if m == 'R2' else (d < 0).sum()
        comp.append({'model': c, 'metric': m, 'fixed_mean': f[m].mean(), 'fixed_sd': f[m].std(),
                     'tuned_mean': t[m].mean(), 'tuned_sd': t[m].std(), 'mean_delta': d.mean(),
                     'ci95_low': d.mean() - h, 'ci95_high': d.mean() + h, 't_corrected': tt,
                     'p_corrected': 2 * stats.t.sf(abs(tt), J - 1),
                     'p_naive_paired': stats.ttest_rel(t[m], f[m]).pvalue, 'folds_tuned_better': int(better)})
    s = pd.read_csv(W / 'results' / c / 'selected.csv')
    q = lambda x: (x.median(), x.quantile(.25), x.quantile(.75))
    row = {'model': c, 'template_selected': int(s.template.sum()),
           **{f'width_{w}': int((s.width == w).sum()) for w in (32, 64, 128)},
           **{f'batch_{b}': int((s.batch == b).sum()) for b in (32, 64)},
           **{f'heads_{h}': int((s.heads == h).sum()) if c.startswith('GAT') else np.nan for h in (2, 4)}}
    for k in ('lr', 'dropout', 'budget'):
        row[f'{k}_median'], row[f'{k}_q1'], row[f'{k}_q3'] = q(s[k])
    row['budget_min'], row['budget_max'] = s.budget.min(), s.budget.max()
    hp.append(row)

pd.concat(fm).to_csv(out / 'fold_metrics_tuned.csv', index=False)
comp = pd.DataFrame(comp); comp.to_csv(out / 'tuned_vs_fixed.csv', index=False)
hp = pd.DataFrame(hp); hp.to_csv(out / 'selected_hyperparameters.csv', index=False)
pd.set_option('display.width', 200)
print(comp.round(4).to_string(index=False))
print(hp.round(5).to_string(index=False))
