"""GradientSHAP for JHM Figure 7 with held-out models only (early-stopping budget).

Same estimator and settings as the original analysis (explain/GINE_ImplicitH_Kekule_{Multi,Single}_v4/
shap_ig_*.py): 50 baselines, each a random interpolation point between the input and a baseline drawn
from the training fold of the model (atom rows / bond rows / descriptor rows of the training species);
node attributions summed over atoms, edge attributions summed over directed edges and halved, descriptor
attributions per descriptor. Feature values: fold-scaled atom / bond means and scaled descriptors.

What changed: each species is explained only by the models for which it was held out, 6 repeats x
seeds 17 and 53 = 12 models per species and model type (original: the held-out model of each repeat).
GINE_full = multi-modal, GINE_graph = single-modal. The intact prediction of every model is checked
against its stored held-out prediction.

usage: python shap_cohorts.py [--jobs 4] [--out results]
Outputs: results/jobs/*.csv (per repeat x fold x model, resumable), results/shap_by_model.csv,
         results/shap_values_oof_{GINE_full,GINE_graph}.xlsx (same sheets/columns as the originals)
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(__file__).resolve().parent
RERUN = W.parent
sys.path.insert(0, str(RERUN / 'sme_cohorts'))
import train_no_cc as NC  # noqa: E402  (read_manifest, checkpoint folders; imports run_final)
import sme_cohorts as SM  # noqa: E402  (checkpoint(), stored_predictions())
import torch  # noqa: E402

T = NC.T
from mol_features_GINE_ImplicitH_Kekule_Multi_v4 import ATOMIC_FEATURE_NAMES  # noqa: E402

MODELS = ('GINE_full', 'GINE_graph')
EDGE_NAMES = ['Bond Order (norm)', 'Is Conjugated', 'Ring Size (norm)', 'E/Z Flag']
TAB_NAMES = list(T.TABULAR_FEATURE_NAMES_V23)
N_BASELINES, BASE_SEED = 50, 42
_raw = None


def raw_graphs():
    global _raw
    if _raw is None:
        torch.set_num_threads(1)
        _raw = T.load_raw_graphs(NC.read_manifest(0))
    return _raw


def gradient_shap(model, g, pools, rng):
    """Returns (node attribution per feature, edge attribution per feature, descriptor attribution)."""
    x, ei, ea, tab = g.x, g.edge_index, g.edge_attr, g.tabular
    b = torch.zeros(x.size(0), dtype=torch.long)
    out = []
    for part in ('node', 'edge', 'tab'):
        act = {'node': x, 'edge': ea, 'tab': tab}[part]
        if act.numel() == 0:
            out.append(np.zeros(act.shape[-1], dtype=np.float64))
            continue
        pool = pools[part]
        total = torch.zeros_like(act)
        for _ in range(N_BASELINES):
            if part == 'tab':
                base = pool[rng.integers(0, pool.shape[0])].unsqueeze(0)
            else:
                base = pool[rng.integers(0, pool.shape[0], size=act.size(0))]
            alpha = float(rng.uniform(0.0, 1.0))
            z = (base + alpha * (act - base)).detach().requires_grad_(True)
            args = {'node': (z, ei, ea, b, tab), 'edge': (x, ei, z, b, tab), 'tab': (x, ei, ea, b, z)}[part]
            model.zero_grad()
            model(*args).sum().backward()
            total += (act - base) * z.grad.detach()
        attr = (total / N_BASELINES).numpy().astype(np.float64)
        out.append(attr.sum(axis=0) / (2.0 if part == 'edge' else 1.0) if part != 'tab' else attr.squeeze(0))
    return out


def run_job(job):
    R, fold, model_name, out = job
    path = out / 'jobs' / f'R{R}_F{fold}_{model_name}.csv'
    if path.exists():
        return
    torch.use_deterministic_algorithms(True)
    raw = raw_graphs()
    m = NC.read_manifest(R)
    train = m.loc[m.outer_fold != fold, 'row_id'].to_numpy()
    test = m.loc[m.outer_fold == fold, 'row_id'].to_numpy()
    stored = SM.stored_predictions(R, model_name)
    rows = []
    for seed in T.SEEDS:
        net, sc, name = T.load_checkpoint(SM.checkpoint(R, fold, model_name, seed))
        assert name == model_name
        for p in net.parameters():
            p.requires_grad_(False)
        scaled = {i: T.scale_graph(raw[i], sc, model_name) for i in np.r_[train, test]}
        pools = {'node': torch.cat([scaled[i].x for i in train]),
                 'edge': torch.cat([scaled[i].edge_attr for i in train]),
                 'tab': torch.cat([scaled[i].tabular for i in train])}
        rng = np.random.default_rng([BASE_SEED, R, fold, seed])
        for i in test:
            g = scaled[i]
            with torch.no_grad():
                intact = net(g.x, g.edge_index, g.edge_attr, torch.zeros(g.x.size(0), dtype=torch.long),
                             g.tabular).item()
            ref = stored.at[i, f'predicted_s{seed}']
            if abs(intact - ref) > 2e-5:
                raise ValueError(f'Intact mismatch R{R} F{fold} {model_name} s{seed} row {i}: {intact} vs {ref}')
            node, edge, tab = gradient_shap(net, g, pools, rng)
            row = dict(repeat=R, outer_fold=fold, model=model_name, seed=seed, row_id=int(i), intact=intact)
            row.update({f'node_SHAP_{n}': v for n, v in zip(ATOMIC_FEATURE_NAMES, node)})
            row.update({f'edge_SHAP_{n}': v for n, v in zip(EDGE_NAMES, edge)})
            row.update({f'node_fv_{n}': v for n, v in zip(ATOMIC_FEATURE_NAMES, g.x.numpy().mean(axis=0))})
            row.update({f'edge_fv_{n}': v for n, v in zip(EDGE_NAMES, g.edge_attr.numpy().mean(axis=0))})
            if model_name != 'GINE_graph':
                row.update({f'tab_SHAP_{n}': v for n, v in zip(TAB_NAMES, tab)})
                row.update({f'tab_fv_{n}': v for n, v in zip(TAB_NAMES, g.tabular.numpy().ravel())})
            rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path.with_suffix('.partial'), index=False)
    path.with_suffix('.partial').rename(path)
    print(f'R{R} F{fold} {model_name} done', flush=True)


def write_workbook(mean, frame, model_name, path):
    base = frame[['row_id', 'compound', 'logk', 'cohort']].rename(
        columns={'row_id': 'SampleIdx', 'compound': 'Compound', 'logk': 'Observed', 'cohort': 'FG_class'})
    d = base.merge(mean, left_on='SampleIdx', right_index=True, validate='one_to_one')
    sheets = [('Node_SHAP', 'node_SHAP_'), ('Edge_SHAP', 'edge_SHAP_'), ('Node_FeatVal', 'node_fv_'),
              ('Edge_FeatVal', 'edge_fv_')]
    if model_name != 'GINE_graph':
        sheets[2:2] = [('Tabular_SHAP', 'tab_SHAP_')]
        sheets.append(('Tab_FeatVal', 'tab_fv_'))
    with pd.ExcelWriter(path) as xw:
        for sheet, prefix in sheets:
            cols = [c for c in mean.columns if c.startswith(prefix)]
            d[list(base.columns) + cols].to_excel(xw, sheet_name=sheet, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--out', type=Path, default=W / 'results')
    a = ap.parse_args()
    jobs = [(R, f, mdl, a.out) for R in range(6) for f in range(5) for mdl in MODELS]
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        list(pool.map(run_job, jobs))
    long = pd.concat([pd.read_csv(p) for p in sorted((a.out / 'jobs').glob('*.csv'))], ignore_index=True)
    long.to_csv(a.out / 'shap_by_model.csv', index=False)
    frame = NC.read_manifest(0)
    cohorts = pd.read_csv(RERUN / 'rerun_413' / 'results' / 'cohort_distribution.csv').set_index('row_id').cohort
    frame['cohort'] = frame.row_id.map(cohorts)
    for mdl in MODELS:
        sub = long[long.model == mdl]
        n = sub.groupby('row_id').size()
        assert len(n) == 413 and (n == 12).all(), (mdl, n.value_counts())
        mean = sub.drop(columns=['repeat', 'outer_fold', 'model', 'seed']).groupby('row_id').mean()
        write_workbook(mean, frame, mdl, a.out / f'shap_values_oof_{mdl}.xlsx')
        print(mdl, 'mean |SHAP| top 5:',
              mean.filter(like='_SHAP_').abs().mean().sort_values(ascending=False).head(5).round(3).to_dict())


if __name__ == '__main__':
    main()
