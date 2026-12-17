"""Store.batch must equal collate() (the loop version checked against PyG in test_pop.py)."""
import sys; from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'architecture_comparison'))
import run_arch as A; T = A.T
import pop
m = A.read_manifest(1); raw = T.load_raw_graphs(m)
lists = []
for f in range(3):
    ids = m.query('outer_fold != @f').row_id.to_numpy(); sc = T.fit_scaler(raw, ids)
    lists.append([A.scale_graph(raw[i], sc, 'GINE_full') for i in ids])
for loops in (False, True):
    for dev in ('cpu', 'cuda'):
        S = pop.Store(lists, loops, dev); D = [pop.SlotData(l, loops) for l in lists]
        rng = np.random.default_rng(0)
        pos = [rng.choice(len(l), s, replace=False) for l, s in zip(lists, (64, 40, 0))]
        G = 64
        gids = torch.full((3, G), -1, dtype=torch.long)
        for k, p in enumerate(pos): gids[k, :len(p)] = torch.as_tensor(p + S.offsets[k])
        a = S.batch(gids.to(dev)); b = pop.collate(list(zip(D, pos)), 'cpu')
        bad = [k for k in ('X', 'EA', 'src', 'dst', 'gidx', 'TAB', 'Y', 'gmask') if not torch.equal(a[k].cpu(), b[k].cpu())]
        print(loops, dev, 'shapes', (a['N'], a['E']), (b['N'], b['E']), 'mismatch:', bad)
