"""Export check: a Pop slot refit (short budget) exported with to_parent_gine and loaded into TunedGINE
gives the same test-fold predictions on the CPU (PyG forward and alkene_mask.masked with no mask)."""
import sys
from pathlib import Path
import numpy as np, torch
W = Path(__file__).resolve().parent
sys.path.insert(0, str(W))
import refit_save as RS  # noqa: E402
import tuned_models as TM  # noqa: E402
from torch_geometric.data import Batch  # noqa: E402
sys.path.insert(0, str(W.parent.parent.parent / 'JHM_CEJ_species_recovery' / 'code' / 'revision'))
from alkene_mask import masked  # noqa: E402

tune, A, T = RS.tune, RS.A, RS.T
torch.set_num_threads(1)
worst = 0
for config, width in (('GINE_full', 128), ('GINE_graph', 32), ('GINE_no_CC', 64)):
    S, gid, scalers = RS.build_store(config, 'cuda')
    out = {}
    jobs = [dict(R=0, f=0, width=width, batch=32, heads=4, lr=1e-3, dropout=0.2, seed=s, budget=60) for s in (17, 53)]
    RS.SavingRunner(config, S, gid, 2, 'cuda', 'refit').run(jobs, lambda j, r: out.__setitem__(j['seed'], r))
    raw = tune._cache[0][1]; te = gid[(0, 0)][3]
    for seed, res in out.items():
        net = TM.TunedGINE(config, width); net.load_state_dict(RS.to_parent_gine(res['weights'])); net.eval()
        gs = [A._scale(raw[i], scalers[(0, 0)], config) for i in te]
        bb = Batch.from_data_list(gs)
        with torch.no_grad():
            p = net(bb.x, bb.edge_index, bb.edge_attr, bb.batch, bb.tabular).numpy()
            pm = np.array([masked(net, g, (), 'internal_only') for g in gs[:20]])
        d1 = np.abs(p - res['pred']).max(); d2 = np.abs(pm - res['pred'][:20]).max()
        if config == 'GINE_no_CC': assert all(float(g.tabular[0, T.CC]) == 0 for g in gs)
        worst = max(worst, d1, d2)
        print(f'{config} w{width} s{seed}: max|PyG - pop| {d1:.2e}, max|masked - pop| {d2:.2e}, R2-ish pred sd {p.std():.2f}')
print('WORST', worst)
