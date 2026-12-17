"""Archived package results vs full re-run on this machine: key numbers side by side.

usage: python compare_full.py ARCHIVED_RESULTS NEW_RESULTS RCV_REPEAT0_DIR OUT_CSV
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

A, N, R0, OUT = map(Path, sys.argv[1:5])
rows = []
def add(section, item, col_a, col_n):
    rows.append(dict(section=section, item=item, archived=col_a, rerun=col_n,
                     delta=(col_n - col_a) if isinstance(col_a, (int, float, np.floating)) else None))

def both(name):
    fa, fn = A / name, N / name
    return (pd.read_csv(fa) if fa.exists() else None), (pd.read_csv(fn) if fn.exists() else None)

# identity with repeated-CV repeat 0
n = pd.read_csv(N / 'oof_predictions.csv').set_index(['model', 'row_id'])
r = pd.read_csv(R0 / 'oof_predictions.csv').set_index(['model', 'row_id']).loc[n.index]
print('max |full-rerun - rcv repeat0| =', float((n.predicted - r.predicted).abs().max()))

a, b = both('mean_fold_metrics.csv')
for m in ['GINE_full', 'GINE_graph', 'GINE_no_CC', 'RF_descriptors']:
    add('performance (5-fold, repeat 0)', f'{m} mean R2', float(a.set_index('model').R2_mean[m]), float(b.set_index('model').R2_mean[m]))

a, b = both('mask_contrasts.csv')
for _, x in a.iterrows():
    y = b[(b['mask'] == x['mask']) & (b.fragment == x.fragment) & (b.a == x.a) & (b.b == x.b)].iloc[0]
    add('masking contrast', f"{x['mask']} {x.fragment} {x.a}−{x.b}", x.difference, y.difference)
    add('masking contrast', f"{x['mask']} {x.fragment} {x.a}−{x.b} CI low", x.ci_low, y.ci_low)

a, b = both('exhaustive_controls_summary.csv')
for _, x in a.iterrows():
    y = b.set_index('model').loc[x.model]
    add('alkene − uniform control', x.model, x.alkene_minus_uniform_control, y.alkene_minus_uniform_control)
    add('alkene − uniform control', x.model + ' CI low', x.lo95, y.lo95)

a, b = both('allfit_mask_summary.csv')
for _, x in a.iterrows():
    y = b.set_index(['population', 'model']).loc[(x.population, x.model)]
    add('alkene SME held-out vs in-training', f'{x.population} {x.model}', x.mean_delta, y.mean_delta)

a, b = both('alternative_ablation_mask_summary.csv')
for _, x in a.iterrows():
    y = b.set_index(['fragment', 'model']).loc[(x.fragment, x.model)]
    add('other-descriptor ablation', f'{x.fragment} {x.model}', x.mean_shift, y.mean_shift)

a, b = both('mask_seed_stability.csv')
for _, x in a.iterrows():
    add('seed stability (Spearman)', x.model, x.seed_spearman, b.set_index('model').seed_spearman[x.model])

a, b = both('species_contrast_metrics.csv')
for m in ['GINE_full', 'GINE_graph', 'GINE_no_CC']:
    add('within-parent species contrasts', f'{m} R2', float(a.set_index('model').R2[m]), float(b.set_index('model').R2[m]))
    add('within-parent species contrasts', f'{m} direction', float(a.set_index('model').direction_fraction[m]), float(b.set_index('model').direction_fraction[m]))

a, b = both('external_panel_summary.csv')
for m in ['GINE_full', 'GINE_graph']:
    for p in ['original 13', 'Tay', 'Hopkins', 'Pryor', 'Rath']:
        xa = a[(a.model == m) & (a.panel == p)]; xb = b[(b.model == m) & (b.panel == p)]
        if len(xa) and len(xb):
            add('external MAE (log k)', f'{m} {p}', float(xa.mae.iloc[0]), float(xb.mae.iloc[0]))

a, b = both('ad_internal_errors.csv')
for _, x in a[a.by == 'bin'].iterrows():
    add('AD: RMSE by similarity bin', x.group, x.rmse, float(b[(b.by == 'bin') & (b.group == x.group)].rmse.iloc[0]))

a, b = both('group_prediction_intervals.csv')
add('90% prediction interval', 'coverage', a.covered.mean(), b.covered.mean())
add('90% prediction interval', 'median half-width', a.radius.median(), b.radius.median())

d = pd.DataFrame(rows); d.to_csv(OUT, index=False)
pd.set_option('display.width', 200); pd.set_option('display.max_rows', 200)
print(d.round(3).to_string(index=False))
