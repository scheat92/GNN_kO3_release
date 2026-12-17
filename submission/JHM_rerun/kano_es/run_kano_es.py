"""KANO (fine-tuned from the pretrained CMPN encoder) under the GINE early-stopping protocol.

Protocol, identical to ../architecture_comparison/run_arch_es.py (GINE / MPNN / GAT):
  same 413 records and repeat-R parent-grouped outer folds (../repeated_cv/manifests); inner
  parent-grouped 20 % split (seed 912 + fold + 1000*R); model seed 17 for epoch selection, up to
  3000 epochs, stop after 300 epochs without a lower inner-validation RMSE; budget = max(best epoch, 50);
  refit on the whole training fold for that budget with SWA over the last 50 epochs (same snapshot rule
  as evaluate_parent_gine.run_fit), seeds 17 and 53 averaged. Multi-modal descriptors: the same 9
  values as GINE_full (evaluate_parent_gine.load_raw_graphs), min-max scaled on the training fold
  (evaluate_parent_gine.scale_graph).

KANO itself is the unmodified upstream code (https://github.com/HICAI-ZJU/KANO, KANO_DIR, default
~/projects/KANO) with its fine-tuning defaults: functional-prompt step, pretrained encoder
dumped/pretrained_graph_encoder/original_CMPN_0623_1350_14000th_epoch.pkl, hidden size 300, depth 3,
dropout 0, 2-layer FFN, batch size 50 (last incomplete batch dropped, as in chemprop.train.train),
Adam with the prompt generator at 5 x lr, Noam schedule (init 1e-4, max 1e-3, final 1e-4, 2 warm-up
epochs), training targets standardised. Input: the record's (corrected) SMILES, featurised by KANO.
Changes made here, outside the KANO clone:
  * the Noam decay horizon is fixed at 100 epochs (KANO's fine-tuning length) for both the selection
    run and the refit, so that the learning rate at a given epoch is the same in both; after 100 epochs
    the learning rate stays at final_lr (the scheduler's own behaviour past total_steps);
  * multi-modal: the 9 descriptors are concatenated to the pooled molecule vector before the FFN
    (upstream sizes the FFN for features but its CMPN encoder never uses them);
  * CPU: upstream calls .cuda() unconditionally, so Tensor.cuda is made a no-op in this process;
  * tensorboardX / torch_scatter / unidecode are only imported, not used, on this path: stubbed if missing;
  * molecule graphs are cached per SMILES (upstream rebuilds them every batch; BatchMolGraph only
    reads them).

usage: python run_kano_es.py OUT_ROOT [--repeats 0] [--folds 0 1 2 3 4] [--variants KANO_full KANO_graph]
                             [--jobs N] [--threads T] [--max-epochs 3000] [--patience 300]
       results go to OUT_ROOT/repeat{R} in the layout of run_arch_es.py
"""
import argparse
import os
import random
import sys
import time
import types
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel

W = Path(__file__).resolve().parent
sys.path.insert(0, str(W.parent / 'architecture_comparison'))
import run_arch_es as E  # noqa: E402  (manifests, 413-record loader, assemble)
A, T = E.A, E.T

KANO_DIR = Path(os.environ.get('KANO_DIR', Path.home() / 'projects' / 'KANO')).resolve()
CHECKPOINT = KANO_DIR / 'dumped' / 'pretrained_graph_encoder' / 'original_CMPN_0623_1350_14000th_epoch.pkl'
VARIANTS = ('KANO_full', 'KANO_graph')
MAX_EPOCHS, PATIENCE, SWA, MIN_BUDGET = 3000, 300, 50, 50
NOAM_EPOCHS = 100
BATCH = 50


# ---- KANO import (unmodified clone) ----------------------------------------------------------
def _stub(name, **attrs):
    if name not in sys.modules:
        try:
            __import__(name)
        except ImportError:
            sys.modules[name] = types.SimpleNamespace(**attrs)


class _NoWriter:
    def __init__(self, *a, **k): pass
    def add_scalar(self, *a, **k): pass


def _scatter_add(src, index, dim=0, out=None, dim_size=None):   # not reached by the functional-prompt step
    size = list(src.shape); size[dim] = int(index.max()) + 1 if dim_size is None else dim_size
    return torch.zeros(size, dtype=src.dtype).index_add_(dim, index, src)


_stub('tensorboardX', SummaryWriter=_NoWriter)
_stub('torch_scatter', scatter_add=_scatter_add)
_stub('unidecode', unidecode=lambda text: text)
torch.Tensor.cuda = lambda self, *a, **k: self          # CPU only (see docstring)
_cwd = os.getcwd()
os.chdir(KANO_DIR)                                      # featurization.py opens initial/*.pkl relative to cwd
sys.path.insert(0, str(KANO_DIR))
from chemprop.parsing import add_train_args  # noqa: E402
from chemprop.models import build_model, add_functional_prompt  # noqa: E402
from chemprop.utils import build_optimizer, build_lr_scheduler  # noqa: E402
from chemprop.data import StandardScaler  # noqa: E402
import chemprop.models.cmpn as _cmpn  # noqa: E402
import chemprop.features.featurization as _feat  # noqa: E402
os.chdir(_cwd)

_GRAPHS = {}


def _cached_mol2graph(smiles_batch, args, prompt):
    graphs = []
    for smi in smiles_batch:
        key = (smi, bool(prompt))
        if key not in _GRAPHS:
            _GRAPHS[key] = _feat.MolGraph(smi, args, prompt)
        graphs.append(_GRAPHS[key])
    return _feat.BatchMolGraph(graphs, args)


_cmpn.mol2graph = _cached_mol2graph


def kano_args(variant, n_train):
    p = ArgumentParser()
    add_train_args(p)
    a = p.parse_args(['--dataset_type', 'regression', '--checkpoint_path', str(CHECKPOINT),
                      '--step', 'functional_prompt', '--batch_size', str(BATCH), '--init_lr', '1e-4',
                      '--epochs', str(NOAM_EPOCHS), '--no_cuda',
                      '--exp_name', 'kO3_KANO_es', '--exp_id', variant])
    a.cuda = False
    a.features_scaling = False
    a.metric, a.minimize_score, a.num_lrs = 'rmse', True, 1
    a.ffn_hidden_size = a.ffn_hidden_size or a.hidden_size
    a.use_input_features = variant == 'KANO_full'
    a.features_dim = 9 if a.use_input_features else 0
    a.features_size = a.features_dim
    a.num_tasks, a.task_names = 1, ['logk']
    a.train_data_size = n_train
    a.encoder_name = 'CMPNN'
    return a


class FusedKANO(nn.Module):
    """KANO MoleculeModel; multi-modal: [mean-pooled CMPN vector | 9 descriptors] -> FFN."""
    def __init__(self, model, use_tab):
        super().__init__()
        self.model, self.use_tab = model, use_tab

    def forward(self, smiles, tab):
        h = self.model.encoder('finetune', False, smiles, None)
        if self.use_tab:
            h = torch.cat([h, tab], dim=1)
        return self.model.ffn(h).flatten()


def build(args, seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    model = build_model(args, encoder_name='CMPNN')
    state = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    missing, unexpected = model.encoder.load_state_dict(state, strict=False)
    if unexpected or set(missing) - {'encoder.cls', 'encoder.W_i_atom_new.weight'}:
        raise RuntimeError(f'pretrained encoder did not load: missing {missing}, unexpected {unexpected}')
    add_functional_prompt(model, args)
    return FusedKANO(model, args.use_input_features)


# ---- data -------------------------------------------------------------------------------------
def tabular(raw, scaler, ids):
    return torch.cat([T.scale_graph(raw[i], scaler, 'GINE_full').tabular for i in ids]).float()


class Fit:
    """Everything one training run needs: SMILES, scaled descriptors, standardised targets."""
    def __init__(self, raw, smiles, train, evaluate, variant):
        scaler = T.fit_scaler(raw, train)
        self.tr_smi = [smiles[i] for i in train]
        self.ev_smi = [smiles[i] for i in evaluate]
        self.tr_tab, self.ev_tab = tabular(raw, scaler, train), tabular(raw, scaler, evaluate)
        y = np.array([float(raw[i].y) for i in train])[:, None]
        self.y_scaler = StandardScaler().fit(y.tolist())
        self.tr_y = torch.tensor(np.asarray(self.y_scaler.transform(y.tolist()), float).ravel(), dtype=torch.float32)
        self.ev_y = np.array([float(raw[i].y) for i in evaluate])
        self.args = kano_args(variant, len(train))
        self.scaler = scaler

    def model(self, seed):
        m = build(self.args, seed)
        opt = build_optimizer(m, self.args)
        sched = build_lr_scheduler(opt, self.args, total_epochs=[NOAM_EPOCHS])
        return m, opt, sched

    def epoch(self, m, opt, sched, rng):
        m.train()
        order = rng.permutation(len(self.tr_smi))
        for s in range(0, len(order) // BATCH * BATCH, BATCH):
            idx = order[s:s + BATCH]
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(m([self.tr_smi[i] for i in idx], self.tr_tab[idx]), self.tr_y[idx])
            loss.backward()
            opt.step()
            sched.step()

    def predict(self, m):
        m.eval()
        out = []
        with torch.no_grad():
            for s in range(0, len(self.ev_smi), BATCH):
                out.append(m(self.ev_smi[s:s + BATCH], self.ev_tab[s:s + BATCH]).numpy())
        z = np.concatenate(out)[:, None]
        return np.asarray(self.y_scaler.inverse_transform(z.tolist()), float).ravel()


def select_epoch(fit, seed, max_epochs, patience, tag=''):
    m, opt, sched = fit.model(seed)
    rng = np.random.default_rng(seed)
    best, best_epoch, curve = np.inf, 0, []
    for epoch in range(1, max_epochs + 1):
        fit.epoch(m, opt, sched, rng)
        score = T.rmse(fit.ev_y, fit.predict(m))
        curve.append(score)
        if score < best:
            best, best_epoch = score, epoch
        if epoch % 100 == 0:
            print(f'{tag} selection epoch {epoch}: best {best:.3f} at {best_epoch}', flush=True)
        if epoch - best_epoch >= patience:
            break
    return best_epoch, best, epoch, curve


def refit(fit, seed, budget):
    m, opt, sched = fit.model(seed)
    rng = np.random.default_rng(seed)
    swa = None
    for epoch in range(1, budget + 1):
        fit.epoch(m, opt, sched, rng)
        if epoch == budget - SWA + 1:
            swa = AveragedModel(m)
        if budget - SWA < epoch:
            swa.update_parameters(m)
    final = swa.module
    return fit.predict(final), final


# ---- jobs -------------------------------------------------------------------------------------
def run_job(job):
    R, fold, variant, out, threads, max_epochs, patience = job
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    t0 = time.time()
    data = A.read_manifest(R)
    raw = T.load_raw_graphs(data)
    smiles = dict(zip(data.row_id, data.smiles))
    train, test = data.loc[data.outer_fold != fold], data.loc[data.outer_fold == fold]
    train_ids, test_ids = train.row_id.to_numpy(), test.row_id.to_numpy()
    split = T.GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=912 + fold + 1000 * R)
    i_tr, i_val = next(split.split(train_ids, groups=train['parent_id']))
    inner, val = train.iloc[i_tr], train.iloc[i_val]
    if set(inner.parent_id) & set(val.parent_id) or set(train.parent_id) & set(test.parent_id):
        raise ValueError('Parent group leakage')
    folder = out / 'fold_artifacts' / f'fold_{fold}'
    folder.mkdir(parents=True, exist_ok=True)

    sel = Fit(raw, smiles, inner.row_id.to_numpy(), val.row_id.to_numpy(), variant)
    tag = f'repeat {R} fold {fold} {variant}:'
    best_epoch, best, stopped, curve = select_epoch(sel, T.SEEDS[0], max_epochs, patience, tag)
    t_sel = time.time() - t0
    choice = max(int(best_epoch), MIN_BUDGET)
    print(f'{tag} selected {choice} epochs (best {best_epoch}, stopped {stopped}); refitting', flush=True)
    outer = Fit(raw, smiles, train_ids, test_ids, variant)
    pred = []
    for seed in T.SEEDS:
        p, model = refit(outer, seed, choice)
        state = {'weights': model.state_dict(), 'scaler': outer.scaler, 'y_mean': outer.y_scaler.means,
                 'y_std': outer.y_scaler.stds, 'model_name': variant, 'seed': seed, 'epochs': choice,
                 'train_ids': list(map(int, train_ids)), 'test_ids': list(map(int, test_ids)),
                 'repeat': R, 'outer_fold': int(fold), 'swa': SWA, 'rule': 'early_stopping',
                 'noam_epochs': NOAM_EPOCHS, 'kano_checkpoint': CHECKPOINT.name}
        path = folder / f'{variant}_s{seed}.pt'
        torch.save(state, path.with_suffix('.partial')); os.replace(path.with_suffix('.partial'), path)
        pred.append(p)
    T.write_csv(test.assign(model=variant, repeat=R, predicted_s17=pred[0], predicted_s53=pred[1],
                            predicted=np.asarray(pred, dtype=np.float64).mean(axis=0))
                [['repeat', 'row_id', 'compound', 'smiles', 'parent_id', 'outer_fold', 'logk', 'model',
                  'predicted', 'predicted_s17', 'predicted_s53']], folder / f'predictions_{variant}.csv')
    T.write_csv(pd.DataFrame([{'model': variant, 'outer_fold': fold, 'epochs': choice, 'inner_rmse': best,
                               'stopped_epoch': stopped, 'seconds_selection': round(t_sel),
                               'seconds_total': round(time.time() - t0)}]),
                folder / f'epoch_selection_{variant}.csv')
    T.write_csv(pd.DataFrame({'epoch': np.arange(1, len(curve) + 1), 'inner_rmse': curve}),
                folder / f'curve_{variant}.csv')
    r2 = 1 - np.sum((test.logk - pred[0] / 2 - pred[1] / 2) ** 2) / np.sum((test.logk - test.logk.mean()) ** 2)
    print(f'repeat {R} fold {fold} {variant}: best epoch {best_epoch}, stopped {stopped}, '
          f'test R2 {r2:.3f}, {time.time() - t0:.0f} s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('--repeats', nargs='+', type=int, default=[0])
    ap.add_argument('--folds', nargs='+', type=int, default=list(range(5)))
    ap.add_argument('--variants', nargs='+', default=list(VARIANTS), choices=VARIANTS)
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--max-epochs', type=int, default=MAX_EPOCHS)
    ap.add_argument('--patience', type=int, default=PATIENCE)
    a = ap.parse_args()
    out = a.out.resolve()
    jobs = []
    for R in a.repeats:
        (out / f'repeat{R}').mkdir(parents=True, exist_ok=True)
        for f in a.folds:
            for v in a.variants:
                if not (out / f'repeat{R}' / 'fold_artifacts' / f'fold_{f}' / f'predictions_{v}.csv').exists():
                    jobs.append((R, f, v, out / f'repeat{R}', a.threads, a.max_epochs, a.patience))   # resumable
    print(f'{len(jobs)} jobs', flush=True)
    if a.jobs == 1:
        for j in jobs:
            run_job(j)
    else:
        with ProcessPoolExecutor(max_workers=a.jobs) as pool:
            list(pool.map(run_job, jobs))
    for R in a.repeats:
        if len(list((out / f'repeat{R}' / 'fold_artifacts').glob('fold_*/predictions_*.csv'))) == 5 * len(VARIANTS):
            E.assemble(out / f'repeat{R}', R)


if __name__ == '__main__':
    main()
