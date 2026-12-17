"""Fit GINE_no_CC (C=C-count descriptor zeroed after scaling) for repeats 1-5 of the repeated
parent-grouped CV, with the early-stopping budget of GINE_full in the same fold (the released
trainer also gives GINE_no_CC the GINE_full budget). SWA 50, seeds 17 and 53.

Repeat 0 is already in ../early_stopping_sensitivity/results/fold_artifacts (released trainer +
early_stopping.patch); `--check` refits repeat 0 fold 0 here and compares the held-out predictions.

usage: python train_no_cc.py OUT [--repeats 1 2 3 4 5] [--jobs 4] [--check]
       checkpoints and predictions go to OUT/repeat{R}/fold_{k}/
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(__file__).resolve().parent
RERUN = W.parent
F = RERUN.parent / 'JHM_CEJ_final_DB'
sys.path.insert(0, str(F))
import run_final  # noqa: E402  (413-record inputs; no MPNN/GAT patches)
import torch  # noqa: E402

T = run_final.training
T.SWA = 50
FROZEN = F / 'results' / 'split_manifest.csv'
MANIFESTS = RERUN / 'repeated_cv' / 'manifests'
ES_REPEATS = RERUN / 'architecture_comparison' / 'early_stopping'
ES_REPEAT0 = RERUN / 'early_stopping_sensitivity' / 'results'
VARIANT = 'GINE_no_CC'


def read_manifest(R):
    """Same as architecture_comparison/run_arch.read_manifest, without importing its patches."""
    base = run_final.read_manifest(FROZEN, 'outer_fold')
    rep = pd.read_csv(MANIFESTS / f'split_manifest_repeat{R}.csv').set_index('record_id')
    if set(rep.index) != set(base.record_id):
        raise ValueError('Repeat manifest covers a different record set')
    m = base.copy()
    m['outer_fold'] = rep.loc[m.record_id, 'outer_fold'].to_numpy()
    if m.groupby('parent_id').outer_fold.nunique().max() != 1 or set(m.outer_fold) != set(range(5)):
        raise ValueError('Invalid repeat folds')
    return m


def budget(R, fold):
    if R == 0:
        sel = pd.read_csv(ES_REPEAT0 / 'fold_artifacts' / f'fold_{fold}' / 'epoch_selection.csv')
        return int(sel.query("model == 'GINE_full' and selected").epochs.item())
    sel = pd.read_csv(ES_REPEATS / f'repeat{R}' / 'fold_artifacts' / f'fold_{fold}' / 'epoch_selection_GINE_full.csv')
    return int(sel.epochs.item())


def run_job(job):
    R, fold, out = job
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = read_manifest(R)
    raw = T.load_raw_graphs(data)
    train, test = data.loc[data.outer_fold != fold], data.loc[data.outer_fold == fold]
    n = budget(R, fold)
    folder = out / f'repeat{R}' / f'fold_{fold}'
    folder.mkdir(parents=True, exist_ok=True)
    pred = []
    for seed in T.SEEDS:
        p, state = T.run_fit(raw, train.row_id.to_numpy(), test.row_id.to_numpy(), VARIANT, seed, n, False)
        state.update(repeat=R, outer_fold=int(fold), swa=T.SWA, rule='early_stopping (GINE_full budget)')
        path = folder / f'{VARIANT}_s{seed}.pt'
        torch.save(state, path.with_suffix('.partial'))
        os.replace(path.with_suffix('.partial'), path)
        pred.append(p)
    T.write_csv(test.assign(model=VARIANT, repeat=R, epochs=n, predicted_s17=pred[0], predicted_s53=pred[1],
                            predicted=np.asarray(pred, dtype=np.float64).mean(axis=0))
                [['repeat', 'row_id', 'parent_id', 'outer_fold', 'logk', 'model', 'epochs',
                  'predicted', 'predicted_s17', 'predicted_s53']], folder / f'predictions_{VARIANT}.csv')
    print(f'repeat {R} fold {fold}: {n} epochs', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('--repeats', nargs='+', type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    if a.check:
        run_job((0, 0, a.out))
        new = pd.read_csv(a.out / 'repeat0' / 'fold_0' / f'predictions_{VARIANT}.csv').set_index('row_id')
        old = pd.read_csv(ES_REPEAT0 / 'oof_predictions.csv').query('model == @VARIANT').set_index('row_id')
        d = (new.predicted - old.loc[new.index, 'predicted']).abs().max()
        print(f'repeat 0 fold 0 check: max |difference| = {d:.2e} over {len(new)} records')
        return
    jobs = [(R, f, a.out) for R in a.repeats for f in range(5)
            if not (a.out / f'repeat{R}' / f'fold_{f}' / f'predictions_{VARIANT}.csv').exists()]
    print(f'{len(jobs)} jobs', flush=True)
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        list(pool.map(run_job, jobs))


if __name__ == '__main__':
    main()
