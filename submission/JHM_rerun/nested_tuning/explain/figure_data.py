"""Inputs of the tuned Figures 4-5 (and 8), in the layout of architecture_comparison/early_stopping/summary.

    fold_metrics_30_es.csv          model, repeat, outer_fold, R2, RMSE, n_test
        GINE_full / GINE_graph / GINE_no_CC: refit_save.py models (the ones explained by SME / SHAP)
        MPNN_* / GAT_*: tune.py refit (results/{config}/test_predictions.csv)
        KANO_*: kano_es (not tuned; upstream fine-tuning settings), for Figure 4
    mean_of_six_predictions_es.csv  model, row_id, logk, parent_id, predicted (plain mean of the six held-out
                                    predictions of each species, one per repeat)
usage: python figure_data.py      -> ../results/figure_data/
"""
from pathlib import Path
import numpy as np
import pandas as pd

W = Path(__file__).resolve().parent
RES = W.parent / 'results'
OUT = RES / 'figure_data'; OUT.mkdir(parents=True, exist_ok=True)
SRC = {'GINE_full': RES / 'models/GINE_full', 'GINE_graph': RES / 'models/GINE_graph',
       'GINE_no_CC': RES / 'models/GINE_no_CC', 'MPNN_full': RES / 'MPNN_full', 'MPNN_graph': RES / 'MPNN_graph',
       'GAT_full': RES / 'GAT_full', 'GAT_graph': RES / 'GAT_graph'}


def metrics(g):
    e = g.logk - g.predicted
    return pd.Series({'R2': 1 - (e ** 2).sum() / ((g.logk - g.logk.mean()) ** 2).sum(),
                      'RMSE': float(np.sqrt((e ** 2).mean())), 'n_test': len(g)})


preds = pd.concat([pd.read_csv(p / 'test_predictions.csv').assign(model=m) for m, p in SRC.items()], ignore_index=True)
assert preds.groupby('model').size().eq(6 * 413).all()
fm = preds.groupby(['model', 'repeat', 'outer_fold']).apply(metrics, include_groups=False).reset_index()
kano = pd.read_csv(W.parents[1] / 'kano_es/summary/fold_metrics_30_es_with_kano.csv')
fm = pd.concat([fm, kano[kano.model.str.startswith('KANO')][fm.columns]], ignore_index=True)
fm.to_csv(OUT / 'fold_metrics_30_es.csv', index=False)
six = preds.groupby(['model', 'row_id']).agg(logk=('logk', 'first'), parent_id=('parent_id', 'first'),
                                             predicted=('predicted', 'mean'), n=('repeat', 'size')).reset_index()
assert six.n.eq(6).all()
six.drop(columns='n').to_csv(OUT / 'mean_of_six_predictions_es.csv', index=False)
print(fm.groupby('model')[['R2', 'RMSE']].agg(['mean', 'std']).round(3).to_string())
