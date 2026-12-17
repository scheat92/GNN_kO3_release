"""MPNN and GAT, single- and multi-modal, under the exact GINE parent-grouped protocol.

Everything except the message-passing operator is taken from the released GINE trainer
(JHM_CEJ_species_recovery/code/evaluate_parent_gine.py, patched for the 413 records by
JHM_CEJ_final_DB/run_final.py):
  same 413 records, 19 atom / 4 bond / 9 descriptor features, min-max scaling fitted on the
  training fold, repeat-R outer folds (../repeated_cv/manifests), inner parent-grouped 20 %
  validation split (seed 912 + fold + 1000*R), epoch budget chosen from (80, 160) on that split,
  SWA over the last 30 epochs, Adam lr 1e-3, batch 64, seeds 17 and 53 averaged.

Shared template (identical to ParentGINE): Linear(19->64) encoder -> conv1 -> ReLU -> dropout 0.15
-> Linear(64->64) bridge -> conv2 -> ReLU -> [mean pool | max pool | descriptors] -> 128 -> 64 -> 1.
Only conv1/conv2 differ:
  MPNN : edge-conditioned message passing of the original MPNN model (EdgeConvLayer,
         message = ReLU(W [h_j || e_ij]), mean aggregation with self-loops), 64 -> 64.
  GAT  : GATv2Conv with edge features, 4 heads x 16 channels concatenated (= 64) in conv1,
         4 heads averaged to 64 in conv2, attention dropout 0.
'_full' = graph + 9 descriptors (multi-modal), '_graph' = graph only (single-modal).
Hyperparameters are deliberately NOT re-tuned per architecture, so that the comparison isolates
the operator; the original per-architecture hyperopt values were tuned on species-level splits.

usage: python run_arch.py R OUT_DIR [--jobs N] [--archs MPNN GAT]
"""
import argparse
import hashlib
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(__file__).resolve().parent
F = W.parents[1] / 'JHM_CEJ_final_DB'
sys.path.insert(0, str(F))
import run_final  # noqa: E402  (patches the 413-record inputs into the released trainer)
T = run_final.training

import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch_geometric.nn import GATv2Conv, MessagePassing, global_max_pool, global_mean_pool  # noqa: E402
from torch_geometric.utils import add_self_loops  # noqa: E402

FROZEN = F / 'results' / 'split_manifest.csv'
MANIFESTS = W.parent / 'repeated_cv' / 'manifests'


class EdgeConvLayer(MessagePassing):
    """Message function of the original MPNN (models/GNN/.../GNN_ImplicitH_Kekule_Multi_v4.py)."""
    def __init__(self, in_channels, out_channels, edge_dim=4):
        super().__init__(aggr='mean')
        self.linear = nn.Linear(in_channels + edge_dim, out_channels)

    def forward(self, x, edge_index, edge_attr):
        n = x.size(0)
        ei, _ = add_self_loops(edge_index, num_nodes=n)
        ea = torch.cat([edge_attr, torch.zeros(n, edge_attr.size(1), device=x.device)], dim=0)
        return self.propagate(ei, x=x, edge_attr=ea)

    def message(self, x_j, edge_attr):
        return torch.relu(self.linear(torch.cat([x_j, edge_attr], dim=-1)))


def make_conv(arch, layer):
    if arch == 'MPNN':
        return EdgeConvLayer(64, 64, 4)
    if arch == 'GAT':
        if layer == 1:
            return GATv2Conv(64, 16, heads=4, concat=True, edge_dim=4, dropout=0.0, add_self_loops=True, fill_value=0.0)
        return GATv2Conv(64, 64, heads=4, concat=False, edge_dim=4, dropout=0.0, add_self_loops=True, fill_value=0.0)
    raise ValueError(arch)


class ParentGNN(nn.Module):
    """ParentGINE with the two GINEConv layers replaced; name = '<ARCH>_full' or '<ARCH>_graph'."""
    def __init__(self, model_name):
        super().__init__()
        arch, kind = model_name.split('_')
        tab_dim = 0 if kind == 'graph' else 9
        self.node_encoder = nn.Linear(19, 64)
        self.conv1 = make_conv(arch, 1)
        self.bridge = nn.Linear(64, 64)
        self.conv2 = make_conv(arch, 2)
        self.dropout = nn.Dropout(0.15)
        self.fc1 = nn.Linear(128 + tab_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc_out = nn.Linear(64, 1)

    def forward(self, x, edge_index, edge_attr, batch, tabular):
        x = self.dropout(self.conv1(self.node_encoder(x), edge_index, edge_attr).relu())
        x = self.conv2(self.bridge(x), edge_index, edge_attr).relu()
        pooled = torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch), tabular], dim=1)
        return self.fc_out(self.fc2(self.dropout(self.fc1(pooled).relu())).relu()).flatten()


_scale = T.scale_graph


def scale_graph(graph, scaler, model_name):
    # descriptor handling identical to GINE_full / GINE_graph
    return _scale(graph, scaler, 'GINE_graph' if model_name.endswith('_graph') else 'GINE_full')


ReleasedGINE = T.ParentGINE       # the released GINE class, unchanged


def make_model(model_name):
    """'GINE_*' -> released ParentGINE; 'MPNN_*' / 'GAT_*' -> ParentGNN."""
    return ReleasedGINE(model_name) if model_name.startswith('GINE') else ParentGNN(model_name)


T.ParentGINE = make_model         # run_fit looks these up at call time
T.scale_graph = scale_graph


def read_manifest(R):
    base = run_final.read_manifest(FROZEN, 'outer_fold')        # all DB/endpoint checks
    rep = pd.read_csv(MANIFESTS / f'split_manifest_repeat{R}.csv').set_index('record_id')
    if set(rep.index) != set(base.record_id):
        raise ValueError('Repeat manifest covers a different record set')
    m = base.copy(); m['outer_fold'] = rep.loc[m.record_id, 'outer_fold'].to_numpy()
    if m.groupby('parent_id').outer_fold.nunique().max() != 1 or set(m.outer_fold) != set(range(5)):
        raise ValueError('Invalid repeat folds')
    return m


def run_fold(job):
    R, fold, out, archs = job
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = read_manifest(R)
    raw = T.load_raw_graphs(data)
    train = data.loc[data.outer_fold != fold]
    test = data.loc[data.outer_fold == fold]
    train_ids, test_ids = train.row_id.to_numpy(), test.row_id.to_numpy()
    split = T.GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=912 + fold + 1000 * R)
    inner_train, inner_val = next(split.split(train_ids, groups=train['parent_id']))
    inner, val = train.iloc[inner_train], train.iloc[inner_val]
    if set(inner.parent_id) & set(val.parent_id) or set(train.parent_id) & set(test.parent_id):
        raise ValueError('Parent group leakage')
    folder = out / 'fold_artifacts' / f'fold_{fold}'
    folder.mkdir(parents=True, exist_ok=True)
    variants = [f'{a}_{k}' for a in archs for k in ('full', 'graph')]
    tuning, predictions = [], []
    for variant in variants:
        scores = T.run_fit(raw, inner.row_id.to_numpy(), val.row_id.to_numpy(), variant, T.SEEDS[0], max(T.BUDGETS), True)
        choice = min(T.BUDGETS, key=lambda n: (scores[n], n))
        tuning += [{'model': variant, 'repeat': R, 'outer_fold': fold, 'epochs': n, 'inner_rmse': s,
                    'selected': n == choice} for n, s in scores.items()]
        pred = []
        for seed in T.SEEDS:
            p, state = T.run_fit(raw, train_ids, test_ids, variant, seed, choice, False)
            state.update(repeat=R, outer_fold=int(fold),
                         manifest_sha256=hashlib.sha256((MANIFESTS / f'split_manifest_repeat{R}.csv').read_bytes()).hexdigest())
            path = folder / f'{variant}_s{seed}.pt'
            torch.save(state, path.with_suffix('.partial')); os.replace(path.with_suffix('.partial'), path)
            pred.append(p)
        predictions.append(test.assign(model=variant, repeat=R, predicted_s17=pred[0], predicted_s53=pred[1],
                                       predicted=np.asarray(pred, dtype=np.float64).mean(axis=0)))
    T.write_csv(pd.DataFrame(tuning), folder / 'epoch_selection.csv')
    cols = ['repeat', 'row_id', 'compound', 'smiles', 'parent_id', 'outer_fold', 'logk', 'model',
            'predicted', 'predicted_s17', 'predicted_s53']
    T.write_csv(pd.concat(predictions, ignore_index=True)[cols], folder / 'predictions.csv')
    print(f'repeat {R} fold {fold} done', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('R', type=int)
    ap.add_argument('out', type=Path)
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--archs', nargs='+', default=['MPNN', 'GAT'])
    ap.add_argument('--folds', nargs='+', type=int, default=list(range(5)))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(a.R, k, a.out, a.archs) for k in a.folds]
    if a.jobs == 1:
        for j in jobs:
            run_fold(j)
    else:
        with ProcessPoolExecutor(max_workers=a.jobs) as pool:
            list(pool.map(run_fold, jobs))
    src = a.out / 'fold_artifacts'
    done = sorted(p for p in src.glob('fold_*/predictions.csv'))
    pred = pd.concat([pd.read_csv(p) for p in done], ignore_index=True)
    T.write_csv(pred.sort_values(['model', 'row_id']), a.out / 'oof_predictions.csv')
    T.write_csv(pd.concat([pd.read_csv(p.with_name('epoch_selection.csv')) for p in done]), a.out / 'epoch_selection.csv')
    fm = pd.DataFrame([{'model': m, 'repeat': a.R, 'outer_fold': f, **T.metrics(g)}
                       for (m, f), g in pred.groupby(['model', 'outer_fold'])])
    T.write_csv(fm, a.out / 'fold_metrics.csv')
    print(fm.groupby('model')[['R2', 'RMSE']].mean().round(3).to_string())


if __name__ == '__main__':
    main()
