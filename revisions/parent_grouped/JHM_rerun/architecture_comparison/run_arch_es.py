"""Early-stopping refit for GINE / MPNN / GAT over the repeated parent-grouped CV, same rule as the GINE check in
../early_stopping_sensitivity/early_stopping.patch:

  inner parent-grouped 20 % split (seed 912 + fold), seed 17, up to 3000 epochs, stop after
  300 epochs without a lower inner-validation RMSE; chosen budget = max(best epoch, 50);
  outer refit on the whole training fold for that budget with SWA over the last 50 epochs,
  seeds 17 and 53 averaged.  Model definitions and all other settings: run_arch.py.

Repeat R uses the repeat-R outer folds and inner seed 912 + fold + 1000*R (as ../repeated_cv).
GINE uses the released ParentGINE class unchanged; its repeat-0 result is
../early_stopping_sensitivity/results (same rule, released trainer + early_stopping.patch).
Jobs are (repeat, fold, model) triples so that all workers stay busy.
usage: python run_arch_es.py OUT_ROOT [--repeats 0 1 ...] [--jobs N] [--archs GINE MPNN GAT]
       results go to OUT_ROOT/repeat{R}
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch_geometric.data import Batch

import run_arch as A          # applies the MPNN/GAT patches to the released trainer
T = A.T

MAX_EPOCHS, PATIENCE = 3000, 300
T.SWA = 50                    # run_fit reads SWA at call time


def select_epoch(raw, train, evaluate, variant, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    scaler = T.fit_scaler(raw, train)
    tr = {i: T.scale_graph(raw[i], scaler, variant) for i in train}
    ev = Batch.from_data_list([T.scale_graph(raw[i], scaler, variant) for i in evaluate])
    model = T.ParentGINE(variant)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    best, best_epoch, curve = np.inf, 0, []
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        shuffle = rng.permutation(train)
        for start in range(0, len(train), T.BATCH_SIZE):
            batch = Batch.from_data_list([tr[i] for i in shuffle[start:start + T.BATCH_SIZE]])
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(T.forward_batch(model, batch), batch.y)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            score = T.rmse(ev.y.numpy(), T.forward_batch(model, ev).numpy())
        curve.append(score)
        if score < best:
            best, best_epoch = score, epoch
        if epoch - best_epoch >= PATIENCE:
            break
    return best_epoch, best, epoch, curve


def run_job(job):
    R, fold, variant, out = job
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = A.read_manifest(R)
    raw = T.load_raw_graphs(data)
    train, test = data.loc[data.outer_fold != fold], data.loc[data.outer_fold == fold]
    train_ids, test_ids = train.row_id.to_numpy(), test.row_id.to_numpy()
    split = T.GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=912 + fold + 1000 * R)
    i_tr, i_val = next(split.split(train_ids, groups=train['parent_id']))
    inner, val = train.iloc[i_tr], train.iloc[i_val]
    if set(inner.parent_id) & set(val.parent_id) or set(train.parent_id) & set(test.parent_id):
        raise ValueError('Parent group leakage')
    folder = out / 'fold_artifacts' / f'fold_{fold}'
    folder.mkdir(parents=True, exist_ok=True)
    best_epoch, best, stopped, curve = select_epoch(raw, inner.row_id.to_numpy(), val.row_id.to_numpy(),
                                                    variant, T.SEEDS[0])
    choice = max(int(best_epoch), T.SWA)
    pred = []
    for seed in T.SEEDS:
        p, state = T.run_fit(raw, train_ids, test_ids, variant, seed, choice, False)
        state.update(repeat=R, outer_fold=int(fold), swa=T.SWA, rule='early_stopping')
        path = folder / f'{variant}_s{seed}.pt'
        torch.save(state, path.with_suffix('.partial')); os.replace(path.with_suffix('.partial'), path)
        pred.append(p)
    T.write_csv(test.assign(model=variant, repeat=R, predicted_s17=pred[0], predicted_s53=pred[1],
                            predicted=np.asarray(pred, dtype=np.float64).mean(axis=0))
                [['repeat', 'row_id', 'compound', 'smiles', 'parent_id', 'outer_fold', 'logk', 'model',
                  'predicted', 'predicted_s17', 'predicted_s53']], folder / f'predictions_{variant}.csv')
    T.write_csv(pd.DataFrame([{'model': variant, 'outer_fold': fold, 'epochs': choice, 'inner_rmse': best,
                               'stopped_epoch': stopped}]), folder / f'epoch_selection_{variant}.csv')
    T.write_csv(pd.DataFrame({'epoch': np.arange(1, len(curve) + 1), 'inner_rmse': curve}),
                folder / f'curve_{variant}.csv')
    print(f'repeat {R} fold {fold} {variant}: best epoch {best_epoch}, stopped {stopped}', flush=True)


def assemble(out, R):
    src = out / 'fold_artifacts'
    pred = pd.concat([pd.read_csv(p) for p in sorted(src.glob('fold_*/predictions_*.csv'))], ignore_index=True)
    T.write_csv(pred.sort_values(['model', 'row_id']), out / 'oof_predictions.csv')
    T.write_csv(pd.concat([pd.read_csv(p) for p in sorted(src.glob('fold_*/epoch_selection_*.csv'))]),
                out / 'epoch_selection.csv')
    fm = pd.DataFrame([{'model': m, 'repeat': R, 'outer_fold': f, **T.metrics(g)}
                       for (m, f), g in pred.groupby(['model', 'outer_fold'])])
    T.write_csv(fm, out / 'fold_metrics.csv')
    print(f'repeat {R}:'); print(fm.groupby('model')[['R2', 'RMSE']].mean().round(3).to_string(), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('--repeats', nargs='+', type=int, default=[0])
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--archs', nargs='+', default=['MPNN', 'GAT'])
    a = ap.parse_args()
    variants = [f'{x}_{k}' for x in a.archs for k in ('full', 'graph')]
    jobs = []
    for R in a.repeats:
        (a.out / f'repeat{R}').mkdir(parents=True, exist_ok=True)
        for f in range(5):
            for v in variants:
                if not (a.out / f'repeat{R}' / 'fold_artifacts' / f'fold_{f}' / f'predictions_{v}.csv').exists():
                    jobs.append((R, f, v, a.out / f'repeat{R}'))   # resumable
    print(f'{len(jobs)} jobs', flush=True)
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        list(pool.map(run_job, jobs))
    for R in a.repeats:
        assemble(a.out / f'repeat{R}', R)


if __name__ == '__main__':
    main()
