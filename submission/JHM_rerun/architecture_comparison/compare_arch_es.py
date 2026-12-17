"""80/160-epoch rule vs early stopping, repeat 0, for GINE, MPNN and GAT (full and graph-only).

Both runs of every architecture were fitted on this machine:
  GINE 80/160 : ../rerun_413/results          GINE ES : ../early_stopping_sensitivity/results
  MPNN/GAT    : runs/repeat0                  ES      : early_stopping/repeat0
Reports the mean of the 5 fold test R2/RMSE and the train/test gap (seed-mean predictions
replayed from the saved checkpoints, as for the test folds).
usage: python compare_arch_es.py [OUT_DIR]   (default: early_stopping/comparison)
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.metrics import r2_score
from torch_geometric.data import Batch

import run_arch as A
T = A.T

W = Path(__file__).resolve().parent
out = Path(sys.argv[1]) if len(sys.argv) > 1 else W / 'early_stopping' / 'comparison'
out.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(1)
rmse = lambda y, p: float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))

RUNS = {
    'GINE': (W.parent / 'rerun_413' / 'results', W.parent / 'early_stopping_sensitivity' / 'results'),
    'MPNN': (W / 'runs' / 'repeat0', W / 'early_stopping' / 'repeat0'),
    'GAT': (W / 'runs' / 'repeat0', W / 'early_stopping' / 'repeat0'),
}
manifest = A.read_manifest(0)
raw = T.load_raw_graphs(manifest)


def load(path, name):
    """Checkpoint loader for either the released GINE or the patched MPNN/GAT class."""
    state = torch.load(path, map_location='cpu', weights_only=True)
    net = (A.ReleasedGINE if name.startswith('GINE') else A.ParentGNN)(name)
    net.load_state_dict(state['weights'])
    return net.eval(), state['scaler'], int(state['epochs'])


rows = []
for arch, (old, new) in RUNS.items():
    for kind in ('full', 'graph'):
        m = f'{arch}_{kind}'
        for rule, path in (('80/160 epochs', old), ('early stopping', new)):
            for k in range(5):
                tr = manifest[manifest.outer_fold != k]; te = manifest[manifest.outer_fold == k]
                ptr, pte, ep = [], [], []
                for s in T.SEEDS:
                    net, sc, e = load(path / 'fold_artifacts' / f'fold_{k}' / f'{m}_s{s}.pt', m)
                    with torch.no_grad():
                        ptr.append(T.forward_batch(net, Batch.from_data_list([T.scale_graph(raw[i], sc, m) for i in tr.row_id])).numpy())
                        pte.append(T.forward_batch(net, Batch.from_data_list([T.scale_graph(raw[i], sc, m) for i in te.row_id])).numpy())
                    ep.append(e)
                ptr, pte = np.mean(ptr, 0), np.mean(pte, 0)
                rows.append(dict(arch=arch, model=m, rule=rule, fold=k, epochs=ep[0],
                                 train_R2=r2_score(tr.logk, ptr), test_R2=r2_score(te.logk, pte),
                                 train_RMSE=rmse(tr.logk, ptr), test_RMSE=rmse(te.logk, pte)))
by_fold = pd.DataFrame(rows); by_fold.to_csv(out / 'es_by_fold.csv', index=False)

# replay check: test predictions from checkpoints must equal the stored OOF predictions
for arch, (old, new) in RUNS.items():
    for path in (old, new):
        st = pd.read_csv(path / 'oof_predictions.csv')
        st = st[st.model.str.startswith(arch + '_') & st.model.isin([f'{arch}_full', f'{arch}_graph'])]
        for (m, k), g in st.groupby(['model', 'outer_fold']):
            r = by_fold[(by_fold.model == m) & (by_fold.fold == k) &
                        (by_fold.rule == ('80/160 epochs' if path == old else 'early stopping'))].test_R2.iloc[0]
            assert abs(r2_score(g.logk, g.predicted) - r) < 1e-4, (path, m, k)

s = by_fold.groupby(['model', 'rule']).agg(epochs_median=('epochs', 'median'), train_R2=('train_R2', 'mean'),
                                           test_R2=('test_R2', 'mean'), test_R2_sd=('test_R2', 'std'),
                                           test_RMSE=('test_RMSE', 'mean'))
s['gap_R2'] = s.train_R2 - s.test_R2
s.to_csv(out / 'es_summary.csv')
d = by_fold.pivot_table(index=['model', 'fold'], columns='rule', values='test_R2')
delta = (d['early stopping'] - d['80/160 epochs']).groupby('model').agg(['mean', 'min', 'max', lambda x: int((x > 0).sum())])
delta.columns = ['dR2_mean', 'dR2_min', 'dR2_max', 'folds_ES_better']
delta.to_csv(out / 'es_delta.csv')
pd.set_option('display.width', 200)
print(s.round(3).to_string()); print(); print(delta.round(3).to_string())
