"""Build 6 x 5 parent-grouped outer partitions for repeated CV.

Repeat 0 = the frozen split_manifest.csv (unchanged; used by all downstream analyses).
Repeats 1-5 = the released assignment rule (make_parent_splits.grouped_folds: greedy row-count
balance over parents, outcome never read) with the hash tie-break seed changed per repeat.
usage: python make_repeats.py OUT_DIR
"""
import hashlib, sys
from pathlib import Path
import pandas as pd

W = Path(__file__).resolve().parent
FROZEN = W.parents[1] / 'JHM_CEJ_final_DB' / 'results' / 'split_manifest.csv'
N_FOLDS, BASE_SEED, REPEATS = 5, 20261204, 6
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)


def grouped_folds(frame, column, seed):
    """Same rule as make_parent_splits.grouped_folds; only the tie-break seed is a parameter."""
    sizes = frame.groupby(column).size().to_dict()
    tie = lambda key: hashlib.sha256(f'{seed}|{key}'.encode()).hexdigest()
    ordered = sorted(sizes, key=lambda key: (-sizes[key], tie(key)))
    counts, assign = [0] * N_FOLDS, {}
    for key in ordered:
        fold = min(range(N_FOLDS), key=counts.__getitem__)
        assign[key] = fold; counts[fold] += sizes[key]
    return frame[column].map(assign).astype(int)


frozen = pd.read_csv(FROZEN)
rows = []
for r in range(REPEATS):
    m = frozen.copy()
    if r > 0:
        m['outer_fold'] = grouped_folds(m, 'parent_id', BASE_SEED + 1000 * r)
    assert (m.groupby('parent_id').outer_fold.nunique() == 1).all()
    m.to_csv(out / f'split_manifest_repeat{r}.csv', index=False)
    for k, g in m.groupby('outer_fold'):
        rows.append(dict(repeat=r, fold=k, records=len(g), parents=g.parent_id.nunique()))
summary = pd.DataFrame(rows); summary.to_csv(out / 'fold_sizes.csv', index=False)
print(summary.pivot(index='repeat', columns='fold', values='records'))

# how different are the partitions? share of parent pairs placed together in both repeats
par = {r: pd.read_csv(out / f'split_manifest_repeat{r}.csv').drop_duplicates('parent_id').set_index('parent_id').outer_fold
       for r in range(REPEATS)}
import itertools, numpy as np
ids = par[0].index.to_numpy()
for r in range(1, REPEATS):
    same0 = par[0].loc[ids].to_numpy()[:, None] == par[0].loc[ids].to_numpy()[None, :]
    samer = par[r].loc[ids].to_numpy()[:, None] == par[r].loc[ids].to_numpy()[None, :]
    iu = np.triu_indices(len(ids), 1)
    print(f'repeat {r}: co-assigned parent pairs shared with repeat 0 = '
          f'{(same0[iu] & samer[iu]).sum() / same0[iu].sum():.2f} (random expectation 0.20)')
