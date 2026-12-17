"""Training-path equivalence: one slot vs the reference PyG model + torch.optim.Adam, same initial
weights, same minibatch order, dropout off; compare validation RMSE over 40 epochs."""
import sys; from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tune, pop
from test_pop import copy_weights
from torch_geometric.data import Batch
A, T = tune.A, tune.T
dev = sys.argv[1] if len(sys.argv) > 1 else 'cpu'
for config in ('GINE_full', 'MPNN_full', 'GAT_full'):
    arch = config.split('_')[0]
    S, gid = tune.build_store(config, [(0, 1)], 'search', dev)
    fit, ev, fit_ids, ev_ids = gid[(0, 1)]
    raw = tune._cache[0][1]; sc = T.fit_scaler(raw, fit_ids)
    tr = {i: A.scale_graph(raw[i], sc, config) for i in fit_ids}
    evb = Batch.from_data_list([A.scale_graph(raw[i], sc, config) for i in ev_ids])
    torch.manual_seed(17); ref = A.make_model(config); ref.dropout.p = 0.0
    P = pop.Pop(arch, 1, 64, 4, S.tdim, dev); copy_weights(ref, P, 0, arch)
    opt_r = torch.optim.Adam(ref.parameters(), lr=1e-3); opt_p = pop.Adam(P.parameters(), 1, dev); opt_p.lr[:] = 1e-3
    rng = np.random.default_rng(17); worst = 0
    for ep in range(40):
        perm = rng.permutation(len(fit_ids))
        ref.train(); P.train()
        for s in range(0, len(perm), 64):
            p = perm[s:s + 64]
            bb = Batch.from_data_list([tr[fit_ids[i]] for i in p])
            opt_r.zero_grad(); torch.nn.functional.mse_loss(ref(bb.x, bb.edge_index, bb.edge_attr, bb.batch, bb.tabular), bb.y).backward(); opt_r.step()
            b = S.batch(torch.as_tensor(fit[p], device=dev).unsqueeze(0))
            for q in P.parameters(): q.grad = None
            pr = P(b, torch.zeros(1, device=dev)); ((pr - b['Y']) ** 2).mean().backward(); opt_p.step(torch.ones(1, device=dev))
        ref.eval(); P.eval()
        with torch.no_grad():
            r1 = float(torch.sqrt(((ref(evb.x, evb.edge_index, evb.edge_attr, evb.batch, evb.tabular) - evb.y) ** 2).mean()))
            b = S.batch(torch.as_tensor(ev, device=dev).unsqueeze(0))
            r2 = float(torch.sqrt(((P(b, torch.zeros(1, device=dev)) - b['Y']) ** 2).mean()))
        worst = max(worst, abs(r1 - r2))
        if ep in (0, 9, 39): print(f'{config} epoch {ep+1}: ref {r1:.6f} pop {r2:.6f}')
    print(config, 'max |ΔRMSE| over 40 epochs', f'{worst:.2e}', flush=True)
