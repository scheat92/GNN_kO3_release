"""Cohort-level substructure masking (SME) with held-out models only, for JHM Figure 6.

Masking rule = the original SME (explain/*/sme_true_*.py, after Wu et al. 2023): the atoms of one
functional-group instance are left out of the mean and max pools, edges with both ends inside the
instance are removed before message passing, and the nine global descriptors are kept as they are.
This is alkene_mask.masked(..., mode='internal_only') applied to the whole instance.
Attribution = intact prediction - masked prediction (log kO3 units).

Fragments and cohorts are those of the original Figure 6: utils/fg_profiler SMARTS (Table S4), the
cohort-defining FG ids of compare_sme_fg_single_vs_multi.py, one instance per (fg_id, atom set),
cohorts from ../rerun_413/results/cohort_distribution.csv ("Others" not plotted).

What changed: each species is masked only with the models for which it was held out. Six repeats of
the parent-grouped 5-fold CV x seeds 17 and 53 = 12 models per species and model type, all fitted with
the early-stopping budget. Model types: GINE_full (multi-modal), GINE_graph (single-modal), GINE_no_CC
(multi-modal, C=C-count descriptor zeroed). The intact prediction of every model is checked against the
stored held-out prediction.

usage: python sme_cohorts.py [--out results]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

W = Path(__file__).resolve().parent
RERUN = W.parent
F = RERUN.parent / 'JHM_CEJ_final_DB'
sys.path.insert(0, str(F))
import run_final as rf  # noqa: E402
import torch  # noqa: E402
from rdkit import Chem  # noqa: E402

from alkene_mask import masked  # noqa: E402  (JHM_CEJ_species_recovery/code/revision)
from project_paths import DATASET2_V3_ASSET_MANIFEST_XLSX, DATASET2_V3_SDF_DIR  # noqa: E402
from recovery_support import recovered_assets  # noqa: E402
from utils.fg_profiler import FG_NAME_MAP, _COMPILED  # noqa: E402

import train_no_cc as NC  # noqa: E402  (read_manifest for repeats; sets SWA 50, irrelevant here)

T = rf.training
MODELS = ('GINE_full', 'GINE_graph', 'GINE_no_CC')
COHORT_FG_IDS = {
    'Phenol/Phenoxide': {1, 2},
    'Arylamine': {3, 4, 23},
    'Alkylamine': {5, 6},
    'Aryl Ether': {25},
    'Aliphatic S': {12, 13},
    'Alkene': {15},
    'Heteroaromatic': {8, 9, 10, 11, 14, 24, 30, 31},
}
COHORT_ORDER = ['Phenol/Phenoxide', 'Arylamine', 'Heteroaromatic', 'Alkene', 'Aliphatic S',
                'Aryl Ether', 'Alkylamine']
COMPARISONS = [('GINE_full', 'GINE_graph'), ('GINE_no_CC', 'GINE_full')]
N_BOOT, BOOT_SEED = 10000, 5281


def checkpoint(R, fold, model, seed):
    if R == 0:
        return NC.ES_REPEAT0 / 'fold_artifacts' / f'fold_{fold}' / f'{model}_s{seed}.pt'
    if model == 'GINE_no_CC':
        return W / 'no_cc_runs' / f'repeat{R}' / f'fold_{fold}' / f'{model}_s{seed}.pt'
    return NC.ES_REPEATS / f'repeat{R}' / 'fold_artifacts' / f'fold_{fold}' / f'{model}_s{seed}.pt'


def stored_predictions(R, model):
    if R == 0:
        p = pd.read_csv(NC.ES_REPEAT0 / 'oof_predictions.csv').query('model == @model')
    elif model == 'GINE_no_CC':
        p = pd.concat([pd.read_csv(W / 'no_cc_runs' / f'repeat{R}' / f'fold_{k}' / f'predictions_{model}.csv')
                       for k in range(5)])
    else:
        p = pd.concat([pd.read_csv(NC.ES_REPEATS / f'repeat{R}' / 'fold_artifacts' / f'fold_{k}' /
                                   f'predictions_{model}.csv') for k in range(5)])
    assert len(p) == 413 and p.row_id.is_unique, (R, model, len(p))
    return p.set_index('row_id')


def sdf_paths(m):
    assets = pd.read_excel(DATASET2_V3_ASSET_MANIFEST_XLSX).set_index('SMILES')
    paths = {int(p.stem.rsplit('_', 1)[1]): p for p in DATASET2_V3_SDF_DIR.glob('*.sdf')}
    assets = recovered_assets(assets, paths)
    out = {}
    for r in m.itertuples():   # same resolution as JHM_CEJ_final_DB/site_checks.py
        out[r.row_id] = (paths[int(assets.at[r.smiles, 'DatasetIdx'])] if r.row_id < 1000 else
                         next(f / 'added_features' / (r.record_id + '.sdf') for f in [rf.F, rf.PILOT]
                              if (f / 'added_features' / (r.record_id + '.sdf')).exists()))
    return out


def fragments(m, raw, cohorts):
    paths = sdf_paths(m)
    rows = []
    for r in m.itertuples():
        cohort = cohorts[r.row_id]
        if cohort not in COHORT_FG_IDS:
            continue
        g = raw[r.row_id]
        mol = Chem.MolFromMolBlock(paths[r.row_id].read_bytes().decode('latin-1'), removeHs=True, sanitize=True)
        if mol is None or mol.GetNumAtoms() != g.x.shape[0]:
            raise ValueError(f'SDF atom mismatch at row {r.row_id}')
        bonds = {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in mol.GetBonds()}
        if bonds != {tuple(sorted(e)) for e in g.edge_index.T.tolist() if e[0] != e[1]}:
            raise ValueError(f'SDF adjacency mismatch at row {r.row_id}')
        seen = set()
        for fg in sorted(COHORT_FG_IDS[cohort]):
            for match in mol.GetSubstructMatches(_COMPILED[fg]):
                atoms = tuple(sorted({int(a) for a in match}))
                if (fg, atoms) in seen:
                    continue
                seen.add((fg, atoms))
                rows.append(dict(row_id=r.row_id, record_id=r.record_id, compound=r.compound,
                                 parent_id=r.parent_id, logk=r.logk, cohort=cohort, fg_id=fg,
                                 fg_name=FG_NAME_MAP[fg], atoms=' '.join(map(str, atoms)),
                                 n_atoms=len(atoms), whole_molecule=len(atoms) == mol.GetNumAtoms()))
    return pd.DataFrame(rows)


def score(frags, raw, repeats):
    long = []
    for R in repeats:
        m = NC.read_manifest(R)
        fold_of = m.set_index('row_id').outer_fold
        for model in MODELS:
            stored = stored_predictions(R, model)
            for fold in range(5):
                sub = frags[frags.row_id.map(fold_of) == fold]
                for seed in T.SEEDS:
                    net, sc, name = T.load_checkpoint(checkpoint(R, fold, model, seed))
                    assert name == model
                    for row_id, group in sub.groupby('row_id'):
                        g = T.scale_graph(raw[row_id], sc, model)
                        intact = masked(net, g, (), 'internal_only')
                        ref = stored.at[row_id, f'predicted_s{seed}']
                        if abs(intact - ref) > 2e-5:
                            raise ValueError(f'Intact mismatch R{R} {model} s{seed} row {row_id}: {intact} vs {ref}')
                        for fr in group.itertuples():
                            if fr.whole_molecule:
                                continue
                            atoms = tuple(int(a) for a in fr.atoms.split())
                            long.append((fr.Index, R, fold, model, seed, intact,
                                         intact - masked(net, g, atoms, 'internal_only')))
        print(f'repeat {R} done', flush=True)
    return pd.DataFrame(long, columns=['fragment', 'repeat', 'outer_fold', 'model', 'seed', 'intact', 'delta'])


def contrasts(wide):
    rng = np.random.default_rng(BOOT_SEED)
    out = []
    groups = [('All', wide)] + [(c, wide[wide.cohort == c]) for c in COHORT_ORDER]
    for cohort, d in groups:
        parents = d.parent_id.unique()
        idx = {p: np.flatnonzero(d.parent_id.to_numpy() == p) for p in parents}
        draws = [np.concatenate([idx[p] for p in rng.choice(parents, len(parents))]) for _ in range(N_BOOT)]
        for a, b in COMPARISONS:
            diff = (d[a] - d[b]).to_numpy()
            boot = np.array([diff[i].mean() for i in draws])
            out.append(dict(cohort=cohort, a=a, b=b, fragments=len(d), species=d.row_id.nunique(),
                            parents=len(parents), mean_a=d[a].mean(), mean_b=d[b].mean(),
                            median_a=d[a].median(), median_b=d[b].median(), mean_difference=diff.mean(),
                            ci95_low=np.quantile(boot, .025), ci95_high=np.quantile(boot, .975),
                            wilcoxon_p=wilcoxon(diff).pvalue if len(d) > 1 else np.nan))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=W / 'results')
    ap.add_argument('--repeats', nargs='+', type=int, default=list(range(6)))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    m = NC.read_manifest(0)
    raw = T.load_raw_graphs(m)
    cohorts = pd.read_csv(RERUN / 'rerun_413' / 'results' / 'cohort_distribution.csv').set_index('row_id').cohort
    frags = fragments(m, raw, cohorts)
    T.write_csv(frags.rename_axis('fragment').reset_index(), a.out / 'sme_fragments.csv')
    print(f'{len(frags)} fragment instances in {frags.row_id.nunique()} species '
          f'({int(frags.whole_molecule.sum())} cover the whole molecule and are skipped)', flush=True)
    long = score(frags, raw, a.repeats)
    T.write_csv(long, a.out / 'sme_by_model.csv')
    n = long.groupby(['fragment', 'model']).size()
    assert (n == 2 * len(a.repeats)).all(), n.value_counts()
    wide = long.groupby(['fragment', 'model']).delta.mean().unstack('model')
    wide = frags.join(wide, how='inner')
    T.write_csv(wide.rename_axis('fragment').reset_index(), a.out / 'sme_fragment_means.csv')
    c = contrasts(wide)
    T.write_csv(c, a.out / 'sme_cohort_contrasts.csv')
    print(c.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
