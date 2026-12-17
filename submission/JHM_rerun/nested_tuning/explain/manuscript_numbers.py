"""Numbers quoted in the JHM manuscript text, tuned main analysis (and the fixed template for comparison).

Prints, for the nested-tuned GINE / MPNN / GAT plus KANO:
  dataset      species, parents, parents with >= 2 species, log kO3 range / median, cohort sizes
  performance  fold-level mean / SD / median / range for the eight configurations and GINE_no_CC;
               mean-of-six R2 (parity plots); every pairwise Nadeau-Bengio corrected test
  ionization   within-parent differences between co-occurring species: Pearson r of observed vs predicted
  SME          cohort medians of GINE_full / GINE_graph / GINE_no_CC; slope of max SME on log kO3
  SHAP         top-3 features per cohort of Figure 7 panels (a)-(c) with their direction glyph
  Figure S6    the multi-modal top moiety for the six Figure 8 compounds
usage: python manuscript_numbers.py [--fixed]    (--fixed: SME / SHAP of the fixed-template models)
"""
import itertools
import os
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

FIXED = '--fixed' in sys.argv
W = Path(__file__).resolve().parent
RERUN = W.parents[1]
REPO = next(p for p in W.parents if (p / 'submission').is_dir())
FD = RERUN / 'nested_tuning' / 'results' / 'figure_data'
SME = (RERUN / 'sme_cohorts' / 'results' if FIXED else RERUN / 'nested_tuning' / 'results' / 'sme') / 'sme_fragment_means.csv'
pd.set_option('display.width', 220)

# ---------------------------------------------------------------- dataset
mos = pd.read_csv(FD / 'mean_of_six_predictions_es.csv')
d = mos[mos.model == 'GINE_full']
per_parent = d.groupby('parent_id').size()
print(f'== dataset: {len(d)} species, {len(per_parent)} parents, parents with >= 2 species {int((per_parent >= 2).sum())} '
      f'(2: {int((per_parent == 2).sum())}, 3: {int((per_parent == 3).sum())}, >3: {int((per_parent > 3).sum())}); '
      f'log kO3 {d.logk.min():.2f} to {d.logk.max():.2f}, median {d.logk.median():.2f}')
fg = pd.read_excel(RERUN / 'nested_tuning' / 'results' / 'shap' / 'shap_values_oof_GINE_full.xlsx', 'Tabular_SHAP')
print('cohorts:', fg.FG_class.value_counts().to_dict())

# ---------------------------------------------------------------- performance
fm = pd.read_csv(FD / 'fold_metrics_30_es.csv')
nocc = pd.read_csv(RERUN / 'nested_tuning' / 'results' / 'models' / 'GINE_no_CC' / 'test_predictions.csv')


def fold(g):
    e = g.logk - g.predicted
    return pd.Series({'R2': 1 - (e ** 2).sum() / ((g.logk - g.logk.mean()) ** 2).sum(), 'RMSE': np.sqrt((e ** 2).mean()),
                      'n_test': len(g)})


fm = pd.concat([fm[fm.model != 'GINE_no_CC'],
                nocc.groupby(['repeat', 'outer_fold']).apply(fold, include_groups=False).reset_index().assign(model='GINE_no_CC')])
s = fm.groupby('model').agg(R2=('R2', 'mean'), R2_sd=('R2', 'std'), R2_med=('R2', 'median'), R2_min=('R2', 'min'),
                            R2_max=('R2', 'max'), RMSE=('RMSE', 'mean'), RMSE_sd=('RMSE', 'std'))
print('\n== fold-level performance (tuned GINE / MPNN / GAT, upstream KANO)\n', s.round(3).to_string())
pooled = mos.groupby('model').apply(lambda g: 1 - ((g.logk - g.predicted) ** 2).sum() / ((g.logk - g.logk.mean()) ** 2).sum(),
                                    include_groups=False)
print('mean-of-six R2:', pooled.round(3).to_dict())

J, n_te = 30, fm.n_test.mean()
n_tr = 413 - n_te


def corrected(a, b, m):
    x = fm[fm.model == a].set_index(['repeat', 'outer_fold'])[m].sort_index()
    y = fm[fm.model == b].set_index(['repeat', 'outer_fold'])[m].loc[x.index]
    dd = (x - y).to_numpy()
    se = np.sqrt((1 / J + n_te / n_tr) * dd.var(ddof=1))
    h = stats.t.ppf(.975, J - 1) * se
    return dd.mean(), dd.mean() - h, dd.mean() + h, dd.mean() / se, 2 * stats.t.sf(abs(dd.mean() / se), J - 1), \
        int((dd > 0).sum() if m == 'R2' else (dd < 0).sum())


rows = []
for a, b in itertools.combinations(['GINE_full', 'GINE_graph', 'MPNN_full', 'MPNN_graph', 'GAT_full', 'GAT_graph',
                                    'KANO_full', 'KANO_graph', 'GINE_no_CC'], 2):
    for m in ('R2', 'RMSE'):
        rows.append((a, b, m) + corrected(a, b, m))
ct = pd.DataFrame(rows, columns=['A', 'B', 'metric', 'mean_d', 'ci_low', 'ci_high', 't', 'p', 'folds_A_better'])
print('\n== corrected tests (all pairs)\n', ct.round(3).to_string(index=False))
six = ['GINE_full', 'GINE_graph', 'MPNN_full', 'MPNN_graph', 'GAT_full', 'GAT_graph']
sub = ct[ct.A.isin(six) & ct.B.isin(six)]
print('min p among the six tuned configurations:', sub.p.min().round(3))
print('min p of any pair without GINE_no_CC:', ct[(ct.A != 'GINE_no_CC') & (ct.B != 'GINE_no_CC')].p.min().round(3))

# ---------------------------------------------------------------- ionization pairs
print('\n== within-parent differences (all species pairs of one parent)')
for mdl in ('GINE_full', 'GINE_graph'):
    g = mos[mos.model == mdl]
    pairs = []
    for _, grp in g.groupby('parent_id'):
        for (_, r1), (_, r2) in itertools.combinations(grp.iterrows(), 2):
            pairs.append((r1.logk - r2.logk, r1.predicted - r2.predicted))
    pairs = np.array(pairs)
    print(f'{mdl}: {len(pairs)} pairs, Pearson r = {stats.pearsonr(pairs[:, 0], pairs[:, 1])[0]:.3f}')

# ---------------------------------------------------------------- SME
sme = pd.read_csv(SME)
print(f'\n== SME cohort medians ({SME.relative_to(RERUN)})')
mods = [c for c in ('GINE_full', 'GINE_graph', 'GINE_no_CC') if c in sme]
print(sme.groupby('cohort')[mods].median().round(2).assign(n=sme.groupby('cohort').size()).to_string())
print('All:', sme[mods].median().round(2).to_dict())
mx = sme.groupby('row_id').agg(logk=('logk', 'first'), **{m: (m, 'max') for m in mods})
for m in mods:
    r = stats.linregress(mx.logk, mx[m])
    print(f'max SME vs log kO3, {m}: slope {r.slope:.2f}, r {r.rvalue:.2f}, n {len(mx)}')

# ---------------------------------------------------------------- SHAP (Figure 7 cells)
print('\n== Figure 7 top-3 cells per cohort')
if not FIXED:
    os.environ['JHM_TUNED'] = '1'
else:
    os.environ.pop('JHM_TUNED', None)
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
plt.savefig = lambda *a, **k: None
matplotlib.figure.Figure.savefig = lambda *a, **k: None
g = runpy.run_path(str(REPO / 'figures' / 'JHM' / 'Figure_7_SHAP' / 'figure7_shap_heatmap.py'))
for key, p in g['panels'].items():
    print(f'({key})')
    for j, coh in enumerate(g['fg_labels_ord']):
        idx = np.where(p['topk'][:, j])[0]
        idx = idx[np.argsort(-p['mat'][idx, j])]
        cells = []
        for i in idx:
            dv = p['dir'][i, j]
            glyph = '*' if not p['mech'][i] else ('▲' if dv >= g['DIR_THR'] else '▼' if dv <= -g['DIR_THR'] else '○')
            cells.append(f"{p['names'][i]} {p['mat'][i, j]:.2f}{glyph}")
        print(f'  {coh:17s}', '; '.join(cells))

# ---------------------------------------------------------------- Figure S6 (multi-modal top moiety)
rows8 = pd.read_csv(REPO / 'figures' / 'JHM' / 'Figure_8_SME_examples' /
                    ('figure8_values.csv' if FIXED else 'figure8_values_tuned.csv')).row_id
print('\n== top moiety per compound (Figure 8 compounds): single-modal vs multi-modal')
for r in rows8:
    f = sme[sme.row_id == r]
    a, b = f.loc[f.GINE_graph.idxmax()], f.loc[f.GINE_full.idxmax()]
    print(f'  {a.compound:24s} single: {a.fg_name} {a.GINE_graph:.2f} | multi: {b.fg_name} {b.GINE_full:.2f}'
          f' (multi at the single-modal moiety {f.loc[f.GINE_graph.idxmax(), "GINE_full"]:.2f})')
