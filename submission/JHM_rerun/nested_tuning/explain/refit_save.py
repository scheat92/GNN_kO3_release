"""Refit the nested-tuned GINE models and keep their weights, for SME / SHAP / Figures 4-8 (tuned version).

tune.py refit kept only the test-fold predictions. This repeats that refit for
    GINE_full   (multi-modal)      hyperparameters and budget of results/GINE_full/selected.csv
    GINE_graph  (single-modal)     results/GINE_graph/selected.csv
    GINE_no_CC  (multi-modal, aliphatic C=C count zeroed after scaling) with the hyperparameters and budget
                selected for GINE_full in the same fold (main-analysis rule: the ablated model inherits the
                full model's settings; it is not tuned itself)
and saves every SWA model (30 folds x seeds 17 and 53) as a checkpoint in the format of
evaluate_parent_gine (keys of ParentGINE, plus 'width'), loadable with tuned_models.load_checkpoint.

The refit is the one of tune.py (pop.Pop on the GPU, SWA over the last 50 epochs); the population
grouping can differ from tune.py's, so GPU float summation order differs and the predictions are compared
with results/{config}/test_predictions.csv (expected agreement ~1e-3 or better, not bit-identity).

usage: python refit_save.py [GINE_full GINE_graph GINE_no_CC] [--dev cuda] [--K 48]
outputs: results/models/{config}/repeat{R}/fold_{f}/{config}_s{seed}.pt
         results/models/{config}/test_predictions.csv  (model, repeat, outer_fold, row_id, ..., predicted_s17/_s53)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

W = Path(__file__).resolve().parent
sys.path.insert(0, str(W.parent))
import tune  # noqa: E402
import pop  # noqa: E402

A, T = tune.A, tune.T
OUT = tune.OUT / 'models'
CONFIGS = ('GINE_full', 'GINE_graph', 'GINE_no_CC')
SOURCE = {'GINE_full': 'GINE_full', 'GINE_graph': 'GINE_graph', 'GINE_no_CC': 'GINE_full'}


def build_store(config, dev):
    """tune.build_store(phase='refit'), with the descriptor handling of the released trainer
    (A._scale = evaluate_parent_gine.scale_graph, which zeroes the C=C count for GINE_no_CC)."""
    lists, index, scalers = [], {}, {}
    for R, f in tune.all_folds():
        raw, tr, te, _, _ = tune.fold_data(R, f)
        sc = T.fit_scaler(raw, tr)
        scalers[(R, f)] = sc
        lists.append([A._scale(raw[i], sc, config) for i in np.concatenate([tr, te])])
        index[(R, f)] = (len(tr), len(te), tr, te)
    S = pop.Store(lists, False, dev)
    gid = {}
    for j, (R, f) in enumerate(tune.all_folds()):
        nf, ne, tr, te = index[(R, f)]
        o = S.offsets[j]
        gid[(R, f)] = (np.arange(o, o + nf), np.arange(o + nf, o + nf + ne), tr, te)
    return S, gid, scalers


class SavingRunner(tune.Runner):
    """tune.Runner whose refit callback also receives the SWA weights of the finished slot."""
    @torch.no_grad()
    def swa_step(self, P, slot, swa, fill, done_cb):
        names = list(P.p.keys())
        finished = []
        for k, s in enumerate(slot):
            if not s: continue
            n = s['epoch'] - (s['job']['budget'] - tune.SWA)
            if n >= 1:
                cur = {nm: P.p[nm][k].detach().clone() for nm in names}
                if swa[k] is None: swa[k] = cur
                else:
                    for nm in names: swa[k][nm] += (cur[nm] - swa[k][nm]) / n
            if s['epoch'] == s['job']['budget']: finished.append(k)
        if not finished: return
        backup = {nm: P.p[nm].detach().clone() for nm in names}
        for k in finished:
            for nm in names: P.p[nm].data[k] = swa[k][nm]
        P.eval()
        b = self.eval_batch(slot, 'ev')
        pr = P(b, torch.zeros(len(slot), device=self.dev)).cpu().numpy()
        for nm in names: P.p[nm].data.copy_(backup[nm])
        for k in finished:
            s = slot[k]
            done_cb(s['job'], dict(pred=pr[k, :len(s['ev'])].astype(np.float64),
                                   weights={nm.replace('__', '.'): swa[k][nm].cpu() for nm in names}))
            fill(k)


def to_parent_gine(wt):
    """pop GINE parameter names -> evaluate_parent_gine.ParentGINE state_dict (inverse of test_pop.copy_weights)."""
    sd = {'node_encoder.weight': wt['enc.W'].T, 'node_encoder.bias': wt['enc.b'],
          'bridge.weight': wt['bridge.W'].T, 'bridge.bias': wt['bridge.b'],
          'fc1.weight': wt['fc1.W'].T, 'fc1.bias': wt['fc1.b'], 'fc2.weight': wt['fc2.W'].T, 'fc2.bias': wt['fc2.b'],
          'fc_out.weight': wt['out.W'].T, 'fc_out.bias': wt['out.b']}
    for c, conv in (('c1', 'conv1'), ('c2', 'conv2')):
        sd.update({f'{conv}.eps': wt[f'{c}.eps'].reshape(1), f'{conv}.lin.weight': wt[f'{c}.edge.W'].T,
                   f'{conv}.lin.bias': wt[f'{c}.edge.b'], f'{conv}.nn.0.weight': wt[f'{c}.m1.W'].T,
                   f'{conv}.nn.0.bias': wt[f'{c}.m1.b'], f'{conv}.nn.3.weight': wt[f'{c}.m2.W'].T,
                   f'{conv}.nn.3.bias': wt[f'{c}.m2.b']})
    return {k: v.contiguous().clone() for k, v in sd.items()}


def refit_save(config, dev, K):
    sel = tune.select(SOURCE[config])
    S, gid, scalers = build_store(config, dev)
    preds = {}

    def cb(job, res):
        R, f, seed = job['R'], job['f'], job['seed']
        preds[(R, f, seed)] = res['pred']
        folder = OUT / config / f'repeat{R}' / f'fold_{f}'
        folder.mkdir(parents=True, exist_ok=True)
        tr, te = gid[(R, f)][2], gid[(R, f)][3]
        state = {'weights': to_parent_gine(res['weights']), 'scaler': scalers[(R, f)], 'model_name': config,
                 'width': int(job['width']), 'seed': int(seed), 'epochs': int(job['budget']),
                 'batch': int(job['batch']), 'lr': float(job['lr']), 'dropout': float(job['dropout']),
                 'train_ids': list(map(int, tr)), 'test_ids': list(map(int, te)), 'repeat': int(R),
                 'outer_fold': int(f), 'swa': tune.SWA, 'rule': 'nested_tuned_early_stopping',
                 'hyperparameters_from': SOURCE[config]}
        path = folder / f'{config}_s{seed}.pt'
        torch.save(state, path)

    jobs = [dict(R=r.repeat, f=r.outer_fold, width=r.width, batch=r.batch, heads=r.heads, lr=r.lr, dropout=r.dropout,
                 seed=s, budget=int(r.budget)) for r in sel.itertuples() for s in tune.SEEDS]
    groups = {}
    for j in jobs: groups.setdefault((j['width'], j['batch'], j['heads']), []).append(j)
    for g, js in groups.items():
        SavingRunner(config, S, gid, tune.pop_size(config, g[0], g[2], K), dev, 'refit').run(js, cb)
    rows = []
    for r in sel.itertuples():
        m, _ = tune._cache[r.repeat]
        te = gid[(r.repeat, r.outer_fold)][3]
        p17, p53 = preds[(r.repeat, r.outer_fold, 17)], preds[(r.repeat, r.outer_fold, 53)]
        sub = m.set_index('row_id').loc[te]
        rows.append(pd.DataFrame(dict(model=config, repeat=r.repeat, outer_fold=r.outer_fold, row_id=te,
                                      parent_id=sub.parent_id.to_numpy(), logk=sub.logk.to_numpy(),
                                      predicted_s17=p17, predicted_s53=p53, predicted=(p17 + p53) / 2)))
    pred = pd.concat(rows, ignore_index=True)
    T.write_csv(pred, OUT / config / 'test_predictions.csv')
    fm = pred.groupby(['repeat', 'outer_fold']).apply(lambda g: pd.Series(T.metrics(g)), include_groups=False)
    msg = f'{config}: tuned test R2 {fm.R2.mean():.4f} +- {fm.R2.std():.4f}'
    ref = tune.OUT / config / 'test_predictions.csv'
    if ref.exists():
        old = pd.read_csv(ref).set_index(['repeat', 'row_id']).predicted
        new = pred.set_index(['repeat', 'row_id']).predicted
        msg += f'; max |pred - tune.py refit| {np.abs(new - old.loc[new.index]).max():.2e}'
    print(msg, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('configs', nargs='*', default=list(CONFIGS))
    ap.add_argument('--dev', default='cuda')
    ap.add_argument('--K', type=int, default=48)
    a = ap.parse_args()
    torch.set_num_threads(1)
    for c in a.configs:
        assert c in CONFIGS, c
        if (OUT / c / 'test_predictions.csv').exists():
            print(f'{c}: done, skipped', flush=True); continue
        refit_save(c, a.dev, a.K)


if __name__ == '__main__':
    main()
