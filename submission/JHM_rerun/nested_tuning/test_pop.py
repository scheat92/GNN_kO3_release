"""Equivalence check: Pop slots loaded with the weights of reference PyG models give the same
predictions and gradients on the same minibatches (GINE, MPNN, GAT; full and graph)."""
import sys, time
from pathlib import Path
import numpy as np, torch
W = Path(__file__).resolve().parent
sys.path.insert(0, str(W.parent / 'architecture_comparison'))
import run_arch as A          # noqa: E402  patches the 413-record inputs; ParentGNN, make_model
T = A.T
from torch_geometric.data import Batch  # noqa: E402
import pop  # noqa: E402

def copy_weights(ref, P, k, arch):
    @torch.no_grad()
    def put(name, t): P.P(name)[k] = t.detach().to(P.P(name).device).reshape(P.P(name)[k].shape)
    put('enc.W', ref.node_encoder.weight.T); put('enc.b', ref.node_encoder.bias)
    put('bridge.W', ref.bridge.weight.T); put('bridge.b', ref.bridge.bias)
    put('fc1.W', ref.fc1.weight.T); put('fc1.b', ref.fc1.bias); put('fc2.W', ref.fc2.weight.T); put('fc2.b', ref.fc2.bias)
    put('out.W', ref.fc_out.weight.T); put('out.b', ref.fc_out.bias)
    for c, conv in (('c1', ref.conv1), ('c2', ref.conv2)):
        if arch == 'GINE':
            put(f'{c}.eps', conv.eps); put(f'{c}.edge.W', conv.lin.weight.T); put(f'{c}.edge.b', conv.lin.bias)
            put(f'{c}.m1.W', conv.nn[0].weight.T); put(f'{c}.m1.b', conv.nn[0].bias)
            put(f'{c}.m2.W', conv.nn[3].weight.T); put(f'{c}.m2.b', conv.nn[3].bias)
        elif arch == 'MPNN':
            Wt = conv.linear.weight; w = Wt.size(0)
            put(f'{c}.Wx', Wt[:, :w].T); put(f'{c}.We', Wt[:, w:].T); put(f'{c}.b', conv.linear.bias)
        else:
            put(f'{c}.l.W', conv.lin_l.weight.T); put(f'{c}.l.b', conv.lin_l.bias)
            put(f'{c}.r.W', conv.lin_r.weight.T); put(f'{c}.r.b', conv.lin_r.bias)
            put(f'{c}.e.W', conv.lin_edge.weight.T); put(f'{c}.att', conv.att); put(f'{c}.bias', conv.bias)

def main(dev):
    torch.manual_seed(0)
    m = A.read_manifest(1); raw = T.load_raw_graphs(m)
    worst = 0
    for arch in ('GINE', 'MPNN', 'GAT'):
        for kind in ('full', 'graph'):
            name = f'{arch}_{kind}'
            folds = [0, 2, 4]                       # three slots with different training sets
            data, refs, graphs = [], [], []
            for f in folds:
                ids = m.query('outer_fold != @f').row_id.to_numpy()
                sc = T.fit_scaler(raw, ids)
                g = [A.scale_graph(raw[i], sc, name) for i in ids]
                graphs.append(g); data.append(pop.SlotData(g, self_loops=arch != 'GINE'))
                torch.manual_seed(f); refs.append(A.make_model(name).train())
            P = pop.Pop(arch, 3, 64, 4, 9 if kind == 'full' else 0, dev)
            for k, r in enumerate(refs): copy_weights(r, P, k, arch)
            rng = np.random.default_rng(1)
            pos = [rng.choice(len(g), 64 - 7 * k, replace=False) for k, g in enumerate(graphs)]   # unequal batches
            b = pop.collate([(d, p) for d, p in zip(data, pos)], dev)
            P.eval(); pr = P(b, torch.zeros(3, device=dev))
            y = b['Y']; mask = b['gmask']
            loss = (((pr - y) ** 2 * mask).sum(1) / mask.sum(1)).sum(); loss.backward()
            for k, (r, g, p) in enumerate(zip(refs, graphs, pos)):
                r.eval(); bb = Batch.from_data_list([g[i] for i in p])
                out = r(bb.x, bb.edge_index, bb.edge_attr, bb.batch, bb.tabular)
                torch.nn.functional.mse_loss(out, bb.y).backward()
                d_pred = (out.detach() - pr[k, :len(p)].cpu()).abs().max().item()
                gref = r.fc1.weight.grad.T; gpop = P.P('fc1.W').grad[k].cpu()
                gref2 = r.node_encoder.weight.grad.T; gpop2 = P.P('enc.W').grad[k].cpu()
                d_grad = max((gref - gpop).abs().max().item() / gref.abs().max().item(),
                             (gref2 - gpop2).abs().max().item() / gref2.abs().max().item())
                worst = max(worst, d_pred, d_grad)
                print(f'{name:11s} slot {k}: max|Δpred| {d_pred:.2e}  rel|Δgrad| {d_grad:.2e}')
    print('WORST', worst)

if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'cpu')
