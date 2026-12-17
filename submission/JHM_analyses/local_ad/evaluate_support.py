"""Derive all support scores and cutoffs without using measured rates or residuals."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

H = Path(__file__).resolve().parent
R = Path(sys.argv[1]).resolve() / 'results'
meta = pd.read_csv(H/'input_index.csv')
sites = pd.read_csv(H/'site_index.csv', dtype={'atoms': str})
cache = dict(np.load(H/'site_cache.npz'))
parents = meta.parent_id.to_numpy()
site_owner = sites.i.to_numpy()
site_groups = [list(g.index) for _, g in sites.groupby('i', sort=True)]
legacy = pd.read_csv(R/'ad_species_fold.csv', usecols=['row_id','fold','similarity','descriptor_d5','structural_flag','descriptor_flag'])
legacy_train = pd.read_csv(R/'ad_train_reference.csv')
metrics = ['parent','species','q2','q3','q4','q3top1','chem3','whole_site3','class_q3','old_joint','new_joint']
levels = (5, 10, 20)

def rank_support(values, reference):
    ref = np.sort(reference)
    return (np.searchsorted(ref, values, side='left') + np.searchsorted(ref, values, side='right')) / (2*len(ref))

def parent_matrix(matrix, owner, keys, groups):
    out = np.column_stack([matrix[:, rows].max(axis=1) for rows in groups])
    out[parents[owner,None] == keys[None,:]] = -np.inf
    return out

def group_min(values, groups):
    return np.array([values[rows].min() for rows in groups])

def choose_sites(matrix, k, chemistry):
    kth = np.partition(matrix, -k, axis=1)[:, -k]
    scores, roots = [], []
    quantum = sites.quantum.to_numpy()
    for rows in site_groups:
        rows = np.asarray(rows)
        wanted = rows[~quantum[rows]] if chemistry else rows[quantum[rows]]
        if len(wanted) == 0:
            wanted = rows[quantum[rows]]
        best = wanted[kth[wanted].argmin()]
        scores.append(kth[best])
        roots.append(best)
    return np.array(scores), np.array(roots)

rows_out, threshold_out, cal_out, neighbors, co_matches = [], [], [], [], []
for fold in range(5):
    train = (meta.source.eq('OOF') & meta.outer_fold.ne(fold)).to_numpy()
    test = np.flatnonzero(~train)
    keys = np.unique(parents[train])
    groups = [np.flatnonzero(train & (parents == k)) for k in keys]
    assert not set(keys) & set(parents[test])
    old = legacy.query('fold == @fold').set_index('row_id').loc[meta.row_id.iloc[test]]
    reference = legacy_train.query('fold == @fold').set_index('parent').loc[keys]
    test_rows = meta.iloc[test].copy().reset_index(drop=True)
    test_rows['fold'] = fold
    test_rows['legacy_flag'] = (old.structural_flag | old.descriptor_flag).to_numpy()
    cal = pd.DataFrame({'parent_id': keys, 'fold': fold})
    for met, key in [('parent','parent_global'), ('species','species_global')]:
        M = parent_matrix(cache[key], np.arange(len(meta)), keys, groups)
        all_values = M.max(axis=1)
        test_rows[met] = all_values[test]
        cal[met] = group_min(all_values, groups)
    np.testing.assert_allclose(cal.parent, reference.similarity, atol=1e-12, rtol=0)
    np.testing.assert_allclose(test_rows.parent, old.similarity, atol=1e-12, rtol=0)
    for radius in (2,3,4):
        site_sim = cache['sim'+str(radius)]
        M = parent_matrix(site_sim, site_owner, keys, groups)
        configs = [(f'q{radius}',3,False)]
        if radius == 3:
            configs += [('q3top1',1,False),('chem3',3,True)]
        for met, k, chem in configs:
            all_values, roots = choose_sites(M, k, chem)
            test_rows[met] = all_values[test]
            cal[met] = group_min(all_values, groups)
            if met not in ('q3','chem3'):
                continue
            for idx in test:
                root = roots[idx]
                ordered = np.argsort(-M[root], kind='stable')[:3]
                for rank, pos in enumerate(ordered, 1):
                    score = M[root,pos]
                    lib_rows = groups[pos]
                    ref = lib_rows[site_sim[root,lib_rows].argmax()]
                    ref_site = cache['bestsite'][root, ref]
                    matched = ref_site >= 0
                    neighbors.append(dict(fold=fold,row_id=meta.row_id[idx],method=met,
                        compound=meta.compound[idx],state=meta.state[idx],query_parent=parents[idx],
                        query_site_class=sites.family[root],query_atoms=sites.atoms[root],rank=rank,
                        tanimoto=score,neighbor_parent=keys[pos] if matched else '',
                        neighbor_row_id=meta.row_id[ref] if matched else None,
                        neighbor_compound=meta.compound[ref] if matched else '',
                        neighbor_smiles=meta.smiles[ref] if matched else '',
                        neighbor_atoms=sites.atoms[ref_site] if matched else ''))
    # Exploratory: require the SAME encoded reference molecule to match the Fukui
    # center and all dictionary sites. Different sites may match independently
    # within that molecule. Missing site classes have zero support.
    z = cache['sim3']
    copair = np.vstack([z[rows].min(axis=0) for rows in site_groups])
    same_parent_scores = parent_matrix(copair, np.arange(len(meta)), keys, groups)
    co_values = np.partition(same_parent_scores,-3,axis=1)[:,-3]
    n_matches = (same_parent_scores>0).sum(axis=1)
    test_rows['whole_site3_positive_parents'] = n_matches[test]
    test_rows['whole_site3'] = co_values[test]
    for idx in test:
        for rank, pos in enumerate(np.argsort(-same_parent_scores[idx], kind='stable')[:3],1):
            lib = groups[pos]
            nearest = lib[copair[idx,lib].argmax()]
            exists = same_parent_scores[idx,pos]>0
            co_matches.append(dict(fold=fold,row_id=meta.row_id[idx],compound=meta.compound[idx],
                state=meta.state[idx],query_parent=parents[idx],required_site_classes=' | '.join(sorted(set(sites.loc[site_groups[idx],'family']))),
                qualifying_parents=n_matches[idx],rank=rank,bottleneck_similarity=same_parent_scores[idx,pos],
                neighbor_parent=keys[pos] if exists else '',neighbor_compound=meta.compound[nearest] if exists else '',
                neighbor_row_id=meta.row_id[nearest] if exists else None))
    cal['whole_site3'] = group_min(co_values,groups)
    # Exploratory: calibrate local support within a Fukui center class when at
    # least 20 distinct training parents in that class are available.
    qmatrix = parent_matrix(z, site_owner, keys, groups)
    qal, roots = choose_sites(qmatrix,3,False)
    cls = sites.family.to_numpy()[roots]
    pool = cal.q3.to_numpy()
    class_pct = np.empty(len(meta))
    class_n = np.empty(len(meta),int)
    for root_class in np.unique(cls):
        in_class = (cls==root_class)
        vals = pd.DataFrame({'p':parents[train&in_class],'v':qal[train&in_class]}).groupby('p').v.min().to_numpy()
        class_n[in_class]=len(vals)
        if len(vals)<20:
            vals=pool
        class_pct[in_class] = rank_support(qal[in_class],vals)
    test_rows['class_q3'] = class_pct[test]
    test_rows['fukui_class'] = cls[test]
    test_rows['class_reference_parents'] = class_n[test]
    cal['class_q3'] = group_min(class_pct,groups)
    # Higher values are always better supported. The archived descriptor scores are
    # already the most distant encoded species for each training parent.
    test_rows['descriptor_d5'] = old.descriptor_d5.to_numpy()
    cal['descriptor_d5'] = reference.d5.to_numpy()
    for target in (test_rows, cal):
        for met in metrics[:-2]:
            target['pct_'+met] = rank_support(target[met], cal[met])
        target['old_joint'] = np.minimum(target.pct_parent, 1-rank_support(target.descriptor_d5,cal.descriptor_d5))
        target['new_joint'] = np.minimum(target.old_joint, target.pct_q3)
    for met in metrics:
        if met in ('old_joint','new_joint'):
            test_rows['pct_'+met] = rank_support(test_rows[met], cal[met])
        for level in levels:
            bound = np.quantile(cal[met],level/100)
            # For local scores, a zero also means fewer than k comparable parents.
            unsupported = test_rows[met].eq(0) if met in ('q2','q3','q4','q3top1','chem3','whole_site3') else False
            test_rows[f'{met}_flag{level}'] = test_rows[met].lt(bound) | unsupported
            threshold_out.append(dict(fold=fold,method=met,quantile=level,n_train_parents=len(keys),
                                      lower_bound=bound,n_train_below=(cal[met]<bound).sum(),
                                      n_train_zero=cal[met].eq(0).sum()))
    test_rows['legacy_plus_local'] = test_rows.legacy_flag | test_rows.q3_flag10
    rows_out.append(test_rows)
    cal_out.append(cal)
out = pd.concat(rows_out,ignore_index=True)
assert len(out)==503 and out.query("source=='OOF'").row_id.nunique()==413
out.to_csv(H/'support_scores.csv',index=False)
pd.DataFrame(threshold_out).to_csv(H/'training_thresholds.csv',index=False)
pd.concat(cal_out).to_csv(H/'training_parent_reference.csv',index=False)
pd.DataFrame(neighbors).to_csv(H/'site_neighbors.csv',index=False)
pd.DataFrame(co_matches).to_csv(H/'combined_site_neighbors.csv',index=False)

