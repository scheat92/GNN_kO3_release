"""Nested hyperparameter search for GINE / MPNN / GAT (multi- and single-modal) on the 30 parent-grouped
outer folds, then refit and test. Main analysis of the JHM manuscript (the fixed shared template is
reported as a sensitivity analysis).

Per outer fold (repeat R, fold f) and configuration:
  * data: the inner parent-grouped split of the main protocol (GroupShuffleSplit 20 %, seed 912+f+1000R);
    scaling fitted on the inner training set; the outer test fold is never read.
  * 13 trials: the fixed template (width 64, batch 64, lr 1e-3, dropout 0.15, GAT 4 heads) plus 12 random
    trials stratified over the categorical choices:
        GINE, MPNN: width {32, 64, 128} x batch {32, 64}, 2 draws per cell
        GAT:        width {32, 64} x batch {32, 64}, 3 draws per cell, heads drawn from {2, 4}
                    (width 128 left out: a GTX 750 Ti cannot hold it at useful population sizes)
        lr ~ log-uniform [1e-4, 3e-3], dropout ~ uniform [0, 0.5]
    Each trial is trained with the early-stopping rule of the main protocol (up to 3000 epochs, patience
    300 on the inner validation RMSE).
  * selection: lowest inner validation RMSE; epoch budget = max(best epoch, 50).
  * refit: full outer training fold, seeds 17 and 53, SWA over the last 50 epochs (equal average of the
    epoch-end weights, as torch AveragedModel); prediction of the outer test fold = mean of the two seeds.
Training uses pop.Pop (K stacked models; equivalence with the reference PyG models in test_pop.py).

usage: python tune.py search CONFIG [--dev cuda] [--K 48]      CONFIG e.g. GINE_full
       (run_all.sh runs search + refit for all six configurations)
       python tune.py refit CONFIG [--dev cuda]
       python tune.py summary
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

W = Path(__file__).resolve().parent
sys.path.insert(0, str(W.parent / 'architecture_comparison'))
import run_arch as A  # noqa: E402
T = A.T
import pop  # noqa: E402

OUT = W / 'results'
import os
MAX_EPOCHS, PATIENCE, SWA, MIN_BUDGET = int(os.environ.get('TUNE_MAX_EPOCHS', 3000)), 300, 50, 50
SEEDS = (17, 53)
TEMPLATE = dict(width=64, batch=64, heads=4, lr=1e-3, dropout=0.15)
CONFIGS = [f'{a}_{k}' for a in ('GINE', 'MPNN', 'GAT') for k in ('full', 'graph')]


# ----------------------------------------------------------------------------- data

_cache = {}


def fold_data(R, f):
    """manifest rows of repeat R: outer train / test, inner train / validation (main-protocol split)."""
    if R not in _cache:
        m = A.read_manifest(R)
        _cache[R] = (m, T.load_raw_graphs(m))
    m, raw = _cache[R]
    train = m.loc[m.outer_fold != f]; test = m.loc[m.outer_fold == f]
    split = T.GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=912 + f + 1000 * R)
    it, iv = next(split.split(train.row_id.to_numpy(), groups=train['parent_id']))
    inner, val = train.iloc[it], train.iloc[iv]
    if set(inner.parent_id) & set(val.parent_id) or set(train.parent_id) & set(test.parent_id):
        raise ValueError('Parent group leakage')
    return raw, train.row_id.to_numpy(), test.row_id.to_numpy(), inner.row_id.to_numpy(), val.row_id.to_numpy()


def build_store(config, folds, phase, dev):
    """phase 'search': dataset (R,f) = inner train + validation graphs, scaled on inner train.
       phase 'refit' : dataset (R,f) = outer train + test graphs, scaled on outer train.
    Returns Store, and per (R,f) the global ids of the fitting and evaluation graphs."""
    arch = config.split('_')[0]
    lists, index = [], {}
    for R, f in folds:
        raw, tr, te, inner, val = fold_data(R, f)
        fit_ids, ev_ids = (inner, val) if phase == 'search' else (tr, te)
        sc = T.fit_scaler(raw, fit_ids)
        lists.append([A.scale_graph(raw[i], sc, config) for i in np.concatenate([fit_ids, ev_ids])])
        index[(R, f)] = (len(fit_ids), len(ev_ids), fit_ids, ev_ids)
    S = pop.Store(lists, arch != 'GINE', dev)
    gid = {}
    for j, (R, f) in enumerate(folds):
        nf, ne, fit_ids, ev_ids = index[(R, f)]
        o = S.offsets[j]
        gid[(R, f)] = (np.arange(o, o + nf), np.arange(o + nf, o + nf + ne), fit_ids, ev_ids)
    return S, gid


def all_folds():
    return [(R, f) for R in range(6) for f in range(5)]


# ----------------------------------------------------------------------------- trials

def make_trials(config):
    arch = config.split('_')[0]
    rows = []
    for R, f in all_folds():
        rng = np.random.default_rng([R, f, CONFIGS.index(config), 20261214])
        trials = [dict(TEMPLATE, template=True)]
        if arch == 'GAT':
            for w, b in [(w, b) for w in (32, 64) for b in (32, 64)]:
                for _ in range(3):
                    trials.append(dict(width=w, batch=b, heads=int(rng.choice([2, 4])),
                                       lr=float(10 ** rng.uniform(-4, np.log10(3e-3))),
                                       dropout=float(rng.uniform(0, 0.5)), template=False))
        else:
            for w, b in [(w, b) for w in (32, 64, 128) for b in (32, 64)]:
                for _ in range(2):
                    trials.append(dict(width=w, batch=b, heads=4, lr=float(10 ** rng.uniform(-4, np.log10(3e-3))),
                                       dropout=float(rng.uniform(0, 0.5)), template=False))
        for t, tr in enumerate(trials):
            rows.append(dict(config=config, repeat=R, outer_fold=f, trial=t, seed=int(1000 * R + 100 * f + t), **tr))
    return pd.DataFrame(rows)


def pop_size(config, width, heads, K):
    """GAT attention tensors are [K, edges, heads, width]; halve the population when they would not fit."""
    return K // 2 if config.startswith('GAT') and width * heads >= 256 else K


# ----------------------------------------------------------------------------- population run

class Runner:
    """Fixed-size population; a slot that finishes is refilled with the next job of the same shape.
    job = dict(key, R, f, width, batch, heads, lr, dropout, seed, budget (refit) or None (search))."""
    def __init__(self, config, S, gid, K, dev, phase):
        self.config, self.S, self.gid, self.K, self.dev, self.phase = config, S, gid, K, dev, phase
        self.arch = config.split('_')[0]

    def run(self, jobs, done_cb):
        if not jobs: return
        j0 = jobs[0]
        K = min(self.K, len(jobs))
        P = pop.Pop(self.arch, K, j0['width'], j0['heads'], self.S.tdim, self.dev)
        opt = pop.Adam(P.parameters(), K, self.dev)
        drop = torch.zeros(K, device=self.dev)
        queue = list(jobs)
        slot = [None] * K
        swa = None if self.phase == 'search' else [None] * K

        def fill(k):
            if not queue:
                slot[k] = None; opt.lr[k] = 0; drop[k] = 0; return
            j = queue.pop(0)
            fit, ev, _, _ = self.gid[(j['R'], j['f'])]
            P.init_slot(k, j['seed']); opt.reset(k)
            opt.lr[k] = j['lr']; drop[k] = j['dropout']
            torch.manual_seed(j['seed'])
            slot[k] = dict(job=j, fit=fit, ev=ev, rng=np.random.default_rng(j['seed']), epoch=0,
                           best=np.inf, best_epoch=0, curve=[])
            if swa is not None: swa[k] = None

        for k in range(K): fill(k)
        B = j0['batch']
        while any(s is not None for s in slot):
            P.train()
            perms = [s['fit'][s['rng'].permutation(len(s['fit']))] if s else np.array([], int) for s in slot]
            steps = max(-(-len(p) // B) for p in perms)
            for st in range(steps):
                g = np.full((K, B), -1)
                act = np.zeros(K, dtype=np.float32)
                for k, p in enumerate(perms):
                    part = p[st * B:(st + 1) * B]
                    if len(part): g[k, :len(part)] = part; act[k] = 1
                b = self.S.batch(torch.as_tensor(g, device=self.dev))
                for prm in P.parameters(): prm.grad = None
                pr = P(b, drop)
                msk = b['gmask']
                loss = ((((pr - b['Y']) ** 2) * msk).sum(1) / msk.sum(1).clamp(min=1)).sum()
                loss.backward()
                opt.step(torch.as_tensor(act, device=self.dev))
            for s in slot:
                if s: s['epoch'] += 1
            if self.phase == 'search':
                self.validate(P, slot, fill, done_cb)
            else:
                self.swa_step(P, slot, swa, fill, done_cb)

    def eval_batch(self, slot, which):
        G = max(len(s[which]) for s in slot if s)
        g = np.full((len(slot), G), -1)
        for k, s in enumerate(slot):
            if s: g[k, :len(s[which])] = s[which]
        return self.S.batch(torch.as_tensor(g, device=self.dev))

    @torch.no_grad()
    def validate(self, P, slot, fill, done_cb):
        P.eval()
        b = self.eval_batch(slot, 'ev')
        pr = P(b, torch.zeros(len(slot), device=self.dev))
        msk = b['gmask']
        rmse = (((pr - b['Y']) ** 2 * msk).sum(1) / msk.sum(1).clamp(min=1)).sqrt().cpu().numpy()
        for k, s in enumerate(slot):
            if not s: continue
            if rmse[k] < s['best']: s['best'], s['best_epoch'] = float(rmse[k]), s['epoch']
            if s['epoch'] - s['best_epoch'] >= PATIENCE or s['epoch'] >= MAX_EPOCHS:
                done_cb(s['job'], dict(best_rmse=s['best'], best_epoch=s['best_epoch'], stopped_epoch=s['epoch']))
                fill(k)

    @torch.no_grad()
    def swa_step(self, P, slot, swa, fill, done_cb):
        names = list(P.p.keys())
        finished = []
        for k, s in enumerate(slot):
            if not s: continue
            n = s['epoch'] - (s['job']['budget'] - SWA)          # 1 .. SWA inside the window
            if n >= 1:
                cur = {nm: P.p[nm][k].detach().clone() for nm in names}
                if swa[k] is None: swa[k] = cur
                else:
                    for nm in names: swa[k][nm] += (cur[nm] - swa[k][nm]) / n
            if s['epoch'] == s['job']['budget']: finished.append(k)
        if not finished: return
        # predict the test fold with the averaged weights of the finished slots
        backup = {nm: P.p[nm].detach().clone() for nm in names}
        for k in finished:
            for nm in names: P.p[nm].data[k] = swa[k][nm]
        P.eval()
        b = self.eval_batch(slot, 'ev')
        pr = P(b, torch.zeros(len(slot), device=self.dev)).cpu().numpy()
        for nm in names: P.p[nm].data.copy_(backup[nm])
        for k in finished:
            s = slot[k]
            done_cb(s['job'], dict(pred=pr[k, :len(s['ev'])].astype(np.float64)))
            fill(k)


# ----------------------------------------------------------------------------- commands

def search(config, dev, K):
    out = OUT / config; out.mkdir(parents=True, exist_ok=True)
    path = out / 'trials.csv'
    trials = make_trials(config)
    done = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=['repeat', 'outer_fold', 'trial'])
    finished = set(zip(done.repeat, done.outer_fold, done.trial))
    todo = trials[[(r, f, t) not in finished for r, f, t in zip(trials.repeat, trials.outer_fold, trials.trial)]]
    print(f'{config}: {len(todo)} of {len(trials)} trials to run', flush=True)
    if todo.empty: return
    S, gid = build_store(config, all_folds(), 'search', dev)
    rows, t0 = [], time.time()

    def cb(job, res):
        rows.append(dict(job['row'], **res))
        if len(rows) % 25 == 0 or len(rows) == len(todo):
            frame = pd.concat([done, pd.DataFrame(rows)], ignore_index=True) if len(done) else pd.DataFrame(rows)
            T.write_csv(frame, path)
            print(f'  {len(rows)}/{len(todo)} trials, {(time.time() - t0) / 60:.1f} min', flush=True)

    for (w, bsz, h), grp in todo.groupby(['width', 'batch', 'heads']):
        jobs = [dict(row=r, R=r['repeat'], f=r['outer_fold'], width=w, batch=bsz, heads=h, lr=r['lr'],
                     dropout=r['dropout'], seed=r['seed']) for r in grp.to_dict('records')]
        Runner(config, S, gid, pop_size(config, w, h, K), dev, 'search').run(jobs, cb)
    frame = pd.concat([done, pd.DataFrame(rows)], ignore_index=True) if len(done) else pd.DataFrame(rows)
    T.write_csv(frame, path)


def select(config):
    tr = pd.read_csv(OUT / config / 'trials.csv')
    if len(tr) != len(make_trials(config)): raise SystemExit(f'{config}: search incomplete ({len(tr)} trials)')
    best = tr.sort_values(['best_rmse', 'trial']).groupby(['repeat', 'outer_fold']).head(1).copy()
    best['budget'] = best.best_epoch.clip(lower=MIN_BUDGET)
    return best.sort_values(['repeat', 'outer_fold'])


def refit(config, dev, K):
    sel = select(config)
    S, gid = build_store(config, all_folds(), 'refit', dev)
    preds = {}

    def cb(job, res): preds[(job['R'], job['f'], job['seed'])] = res['pred']

    jobs = [dict(R=r.repeat, f=r.outer_fold, width=r.width, batch=r.batch, heads=r.heads, lr=r.lr, dropout=r.dropout,
                 seed=s, budget=int(r.budget)) for r in sel.itertuples() for s in SEEDS]
    groups = {}
    for j in jobs: groups.setdefault((j['width'], j['batch'], j['heads']), []).append(j)
    for g, js in groups.items():
        Runner(config, S, gid, pop_size(config, g[0], g[2], K), dev, 'refit').run(js, cb)
    rows = []
    for r in sel.itertuples():
        m, _ = _cache[r.repeat]
        ev_ids = gid[(r.repeat, r.outer_fold)][3]
        p17, p53 = preds[(r.repeat, r.outer_fold, 17)], preds[(r.repeat, r.outer_fold, 53)]
        sub = m.set_index('row_id').loc[ev_ids]
        rows.append(pd.DataFrame(dict(model=config, repeat=r.repeat, outer_fold=r.outer_fold, row_id=ev_ids,
                                      parent_id=sub.parent_id.to_numpy(), logk=sub.logk.to_numpy(), predicted_s17=p17, predicted_s53=p53,
                                      predicted=(p17 + p53) / 2)))
    pred = pd.concat(rows, ignore_index=True)
    T.write_csv(pred, OUT / config / 'test_predictions.csv')
    T.write_csv(sel, OUT / config / 'selected.csv')
    fm = pred.groupby(['repeat', 'outer_fold']).apply(lambda g: pd.Series(T.metrics(g)), include_groups=False)
    print(config, 'tuned test R2 %.3f +- %.3f' % (fm.R2.mean(), fm.R2.std()), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['search', 'refit'])
    ap.add_argument('config', choices=CONFIGS)
    ap.add_argument('--dev', default='cuda')
    ap.add_argument('--K', type=int, default=48)
    a = ap.parse_args()
    torch.set_num_threads(1)
    (search if a.cmd == 'search' else refit)(a.config, a.dev, a.K)


if __name__ == '__main__':
    main()
