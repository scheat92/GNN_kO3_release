"""Conventional machine-learning baselines under the same nested protocol as the tuned GNNs (Reviewer 1, comment 3).

Models  RF  random forest (300 trees)
        SVR support vector regression, RBF kernel, on standardized inputs
        GB  gradient boosting (scikit-learn GradientBoostingRegressor)
Inputs  desc       the nine molecular descriptors of the multi-modal GNNs (raw values, as stored with the graphs)
        ecfp       ECFP4: RDKit Morgan fingerprint, radius 2, 2048 bits, of the species SMILES (charges included)
        desc_ecfp  both, concatenated
Protocol, per outer fold (6 repeats x 5 parent-grouped folds, the GNN partitions):
  * the inner parent-grouped split of the GNN search (tune.fold_data: GroupShuffleSplit 20 %, seed 912+f+1000R);
  * 13 candidates = scikit-learn-style default + 12 random draws (rng seeded per repeat, fold, model and input);
    each is fitted on the inner training set and scored by RMSE on the inner validation set;
  * the best candidate is refitted on the full outer training fold and predicts the outer test fold once
    (RF and GB: mean of seeds 17 and 53, as the GNN refits; SVR is deterministic).
The outer test fold is never used for selection. Standardization (SVR) is fitted on the data each model is fitted on.

usage: python baselines.py [N_WORKERS]     resumable: one CSV per job in results/jobs/
outputs (results/): trials.csv, selected.csv, test_predictions.csv, fold_metrics.csv
"""
import os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd

W = Path(__file__).resolve().parent
OUT = W / 'results'; JOBS = OUT / 'jobs'
MODELS = ('RF', 'SVR', 'GB')
INPUTS = ('desc', 'ecfp', 'desc_ecfp')
N_RANDOM = 12
SEARCH_SEED, REFIT_SEEDS = 17, (17, 53)


# ----------------------------------------------------------------------------- features and partitions
def load():
    sys.path.insert(0, str(W.parent))
    import tune
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    folds = {}
    for R in range(6):
        for f in range(5):
            raw, tr, te, inner, val = tune.fold_data(R, f)
            folds[(R, f)] = dict(train=tr, test=te, inner=inner, val=val)
    m = tune._cache[0][0].set_index('row_id').sort_index()
    raw = tune._cache[0][1]
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    desc = np.stack([raw[i].tabular.numpy().ravel() for i in m.index]).astype(np.float64)
    ecfp = np.stack([gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in m.smiles]).astype(np.float64)
    X = {'desc': desc, 'ecfp': ecfp, 'desc_ecfp': np.hstack([desc, ecfp])}
    return m, X, folds


# ----------------------------------------------------------------------------- models
def candidates(model, rng):
    """default first, then N_RANDOM draws"""
    if model == 'RF':
        out = [dict(max_features=1.0, min_samples_leaf=1, max_depth=None)]
        for _ in range(N_RANDOM):
            out.append(dict(max_features=rng.choice(['1.0', '0.5', '0.33', 'sqrt']).item(),
                            min_samples_leaf=int(rng.choice([1, 2, 3, 5])),
                            max_depth=rng.choice(['None', '8', '16']).item()))
        for c in out:
            c['max_features'] = c['max_features'] if c['max_features'] == 'sqrt' else float(c['max_features'])
            c['max_depth'] = None if c['max_depth'] in (None, 'None') else int(c['max_depth'])
    elif model == 'SVR':        # gamma as a multiple of 'scale' = 1 / (n_features * Var(X)) on standardized X
        out = [dict(C=10.0, gamma_mult=1.0, epsilon=0.1)]
        for _ in range(N_RANDOM):
            out.append(dict(C=float(10 ** rng.uniform(-1, 3)), gamma_mult=float(10 ** rng.uniform(-1.5, 1.5)),
                            epsilon=float(rng.uniform(0.01, 0.5))))
    else:
        out = [dict(n_estimators=100, learning_rate=0.1, max_depth=3, subsample=1.0, min_samples_leaf=1,
                    max_features=None)]
        for _ in range(N_RANDOM):
            out.append(dict(n_estimators=int(rng.choice([100, 200, 400, 800])),
                            learning_rate=float(10 ** rng.uniform(-2, np.log10(0.2))),
                            max_depth=int(rng.choice([2, 3, 4, 5])), subsample=float(rng.uniform(0.5, 1.0)),
                            min_samples_leaf=int(rng.choice([1, 3, 5, 10])),
                            max_features=rng.choice(['None', '0.3', 'sqrt']).item()))
        for c in out:
            mf = c['max_features']
            c['max_features'] = None if mf in (None, 'None') else (mf if mf == 'sqrt' else float(mf))
    return out


def fit_predict(model, p, Xtr, ytr, Xte, seed):
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVR
    if model == 'RF':
        est = RandomForestRegressor(n_estimators=300, n_jobs=1, random_state=seed, **p)
        return est.fit(Xtr, ytr).predict(Xte)
    if model == 'GB':
        est = GradientBoostingRegressor(random_state=seed, **p)
        return est.fit(Xtr, ytr).predict(Xte)
    sc = StandardScaler().fit(Xtr)
    A, B = sc.transform(Xtr), sc.transform(Xte)
    gamma = p['gamma_mult'] / (A.shape[1] * A.var())
    return SVR(kernel='rbf', C=p['C'], gamma=gamma, epsilon=p['epsilon']).fit(A, ytr).predict(B)


# ----------------------------------------------------------------------------- one job = model x input x fold
def run_job(job):
    model, inp, R, f = job
    path = JOBS / f'{model}_{inp}_r{R}_f{f}.csv'
    if path.exists():
        return path
    m, X, folds = STATE
    X = X[inp]; y = m.logk.to_numpy(); pos = {r: i for i, r in enumerate(m.index)}
    idx = {k: np.array([pos[r] for r in v]) for k, v in folds[(R, f)].items()}
    rng = np.random.default_rng(10_000 + 1000 * R + 100 * f + 10 * MODELS.index(model) + INPUTS.index(inp))
    rows, t0 = [], time.time()
    for t, p in enumerate(candidates(model, rng)):
        pv = fit_predict(model, p, X[idx['inner']], y[idx['inner']], X[idx['val']], SEARCH_SEED)
        rmse = float(np.sqrt(np.mean((pv - y[idx['val']]) ** 2)))
        rows.append(dict(model=model, input=inp, repeat=R, outer_fold=f, trial=t, params=repr(p), val_rmse=rmse))
    trials = pd.DataFrame(rows)
    best = trials.sort_values(['val_rmse', 'trial']).iloc[0]
    p = candidates(model, np.random.default_rng(10_000 + 1000 * R + 100 * f + 10 * MODELS.index(model)
                                                 + INPUTS.index(inp)))[int(best.trial)]
    seeds = (SEARCH_SEED,) if model == 'SVR' else REFIT_SEEDS
    pred = np.mean([fit_predict(model, p, X[idx['train']], y[idx['train']], X[idx['test']], s) for s in seeds], 0)
    test = m.iloc[idx['test']]
    trials['selected'] = trials.trial == best.trial
    trials['seconds'] = time.time() - t0
    trials['test_predictions'] = ''
    trials.loc[trials.selected, 'test_predictions'] = ';'.join(f'{r}:{v:.6f}' for r, v in zip(test.index, pred))
    tmp = path.with_suffix('.partial')
    trials.to_csv(tmp, index=False); os.replace(tmp, path)
    return path


def init():
    global STATE
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    STATE = load()


def collect():
    from sklearn.metrics import r2_score
    tr = pd.concat([pd.read_csv(p) for p in sorted(JOBS.glob('*.csv'))], ignore_index=True)
    assert len(tr) == len(MODELS) * len(INPUTS) * 30 * (N_RANDOM + 1), len(tr)
    tr.drop(columns='test_predictions').to_csv(OUT / 'trials.csv', index=False)
    sel = tr[tr.selected].copy()
    sel.drop(columns='test_predictions').to_csv(OUT / 'selected.csv', index=False)
    m = load()[0]
    preds = []
    for r in sel.itertuples():
        for item in r.test_predictions.split(';'):
            rid, v = item.split(':')
            preds.append(dict(model=f'{r.model}_{r.input}', repeat=r.repeat, outer_fold=r.outer_fold,
                              row_id=int(rid), predicted=float(v)))
    pr = pd.DataFrame(preds).merge(m[['logk', 'parent_id']], left_on='row_id', right_index=True)
    pr.to_csv(OUT / 'test_predictions.csv', index=False)
    fm = (pr.groupby(['model', 'repeat', 'outer_fold'])
          .apply(lambda g: pd.Series(dict(R2=r2_score(g.logk, g.predicted),
                                          RMSE=float(np.sqrt(np.mean((g.logk - g.predicted) ** 2))),
                                          n_test=len(g))), include_groups=False).reset_index())
    fm.to_csv(OUT / 'fold_metrics.csv', index=False)
    print(fm.groupby('model')[['R2', 'RMSE']].agg(['mean', 'std']).round(3))


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    JOBS.mkdir(parents=True, exist_ok=True)
    jobs = [(mo, i, R, f) for mo in MODELS for i in INPUTS for R in range(6) for f in range(5)]
    # heaviest first (RF / GB on fingerprints) so the pool ends evenly
    jobs.sort(key=lambda j: (j[0] == 'SVR', j[1] == 'desc'))
    todo = [j for j in jobs if not (JOBS / f'{j[0]}_{j[1]}_r{j[2]}_f{j[3]}.csv').exists()]
    print(f'{len(todo)} of {len(jobs)} jobs to run with {n} workers', flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(n, initializer=init) as ex:
        for k, p in enumerate(ex.map(run_job, todo), 1):
            if k % 10 == 0 or k == len(todo):
                print(f'{k}/{len(todo)} done, {time.time() - t0:.0f} s', flush=True)
    collect()
