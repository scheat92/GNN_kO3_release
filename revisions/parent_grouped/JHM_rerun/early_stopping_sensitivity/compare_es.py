"""Compare archived 80/160-epoch fits with the early-stopping refit; check train/test gap.

usage: python compare_es.py OLD_RESULTS NEW_RESULTS OUT_DIR
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.metrics import r2_score

W = Path(__file__).resolve().parent
F = W.parents[1] / 'JHM_CEJ_final_DB'
sys.path.insert(0, str(F))
import run_final  # noqa: E402
T = run_final.training
from torch_geometric.data import Batch  # noqa: E402

old, new, out = map(Path, sys.argv[1:4]); out.mkdir(exist_ok=True, parents=True)
torch.set_num_threads(1)
rmse = lambda y, p: float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))

def fold_table(path):
    d = pd.read_csv(path / 'oof_predictions.csv')
    return d, d.groupby(['model', 'outer_fold']).apply(
        lambda g: pd.Series({'R2': r2_score(g.logk, g.predicted), 'RMSE': rmse(g.logk, g.predicted)})).reset_index()

do, fo = fold_table(old); dn, fn = fold_table(new)
summary = []
for name, f in [('80/160 epochs (archived)', fo), ('early stopping (refit)', fn)]:
    for m, g in f.groupby('model'):
        summary.append(dict(run=name, model=m, R2_mean=g.R2.mean(), R2_sd=g.R2.std(), RMSE_mean=g.RMSE.mean(),
                            folds=' '.join(f'{x:.3f}' for x in g.R2)))
summary = pd.DataFrame(summary); summary.to_csv(out / 'summary.csv', index=False)

# paired parent bootstrap of mean-fold R2 difference (new - old), stratified by fold
rng = np.random.default_rng(20261208); B = 2000; rows = []
for m in ['GINE_full', 'GINE_graph', 'GINE_no_CC']:
    a = do[do.model == m].set_index('row_id'); b = dn[dn.model == m].set_index('row_id').loc[a.index]
    diffs = []
    groups = {k: g for k, g in a.groupby('outer_fold')}
    for _ in range(B):
        r_old, r_new = [], []
        for k, g in groups.items():
            parents = g.parent_id.unique(); pick = rng.choice(parents, len(parents))
            idx = np.concatenate([g.index[g.parent_id.to_numpy() == p] for p in pick])
            r_old.append(r2_score(a.loc[idx, 'logk'], a.loc[idx, 'predicted']))
            r_new.append(r2_score(b.loc[idx, 'logk'], b.loc[idx, 'predicted']))
        diffs.append(np.mean(r_new) - np.mean(r_old))
    point = fn[fn.model == m].R2.mean() - fo[fo.model == m].R2.mean()
    rows.append(dict(model=m, delta_meanfold_R2=point, lo95=np.quantile(diffs, .025), hi95=np.quantile(diffs, .975)))
pd.DataFrame(rows).to_csv(out / 'paired_delta.csv', index=False)

# train/test gap from checkpoints (seed-mean prediction, as for test)
manifest = T.read_manifest(F / 'results' / 'split_manifest.csv'); raw = T.load_raw_graphs(manifest)
gap = []; trainpred = []
for run, path in [('80/160 epochs (archived)', old), ('early stopping (refit)', new)]:
    for m in ['GINE_full', 'GINE_graph', 'GINE_no_CC']:
        for k in sorted(manifest.outer_fold.unique()):
            tr = manifest[manifest.outer_fold != k]; te = manifest[manifest.outer_fold == k]
            ptr, pte = [], []
            for s in T.SEEDS:
                net, sc, _ = T.load_checkpoint(path / 'fold_artifacts' / f'fold_{k}' / f'{m}_s{s}.pt')
                with torch.no_grad():
                    ptr.append(T.forward_batch(net, Batch.from_data_list([T.scale_graph(raw[i], sc, m) for i in tr.row_id])).numpy())
                    pte.append(T.forward_batch(net, Batch.from_data_list([T.scale_graph(raw[i], sc, m) for i in te.row_id])).numpy())
            ptr, pte = np.mean(ptr, 0), np.mean(pte, 0)
            gap.append(dict(run=run, model=m, fold=k, train_R2=r2_score(tr.logk, ptr), test_R2=r2_score(te.logk, pte),
                            train_RMSE=rmse(tr.logk, ptr), test_RMSE=rmse(te.logk, pte)))
            if run.startswith('early'):
                trainpred.append(tr[['row_id', 'parent_id', 'compound', 'logk']].assign(model=m, fold=k, predicted=ptr))
gap = pd.DataFrame(gap); gap.to_csv(out / 'train_test_gap_by_fold.csv', index=False)
pd.concat(trainpred).to_csv(out / 'train_fit_predictions_es.csv', index=False)
g = gap.groupby(['run', 'model'])[['train_R2', 'test_R2', 'train_RMSE', 'test_RMSE']].mean()
g['gap_R2'] = g.train_R2 - g.test_R2; g.to_csv(out / 'train_test_gap.csv')

pd.set_option('display.width', 200)
print(summary.to_string(index=False)); print(); print(pd.DataFrame(rows).round(3).to_string(index=False)); print()
print(g.round(3).to_string()); print()
print(pd.read_csv(new / 'epoch_selection.csv').to_string(index=False))
