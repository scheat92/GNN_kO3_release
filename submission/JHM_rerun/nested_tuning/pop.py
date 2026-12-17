"""Population trainer: K independent GINE / MPNN / GAT models trained in one set of tensor ops.

Why: the models are tiny (tens of thousands of parameters, ~1,200 atoms per minibatch), so one fit is
bound by Python and kernel-launch overhead, and a GPU gives no speed-up for a single model. Stacking K
models (same layer shapes, own weights, own data, own learning rate and dropout) makes every op K times
larger at about the same overhead.

Each slot k has its own training set (outer fold / inner split), its own minibatch order, its own
learning rate and dropout rate, and its own early-stopping state. All slots of one population share
the layer shapes: architecture, width, heads (GAT), batch size and descriptor width (full / graph).

Layers mirror the reference implementations exactly (verified in test_pop.py by copying weights):
  ParentGINE (evaluate_parent_gine.py), ParentGNN MPNN / GAT (architecture_comparison/run_arch.py):
  Linear(19->w) -> conv1 -> ReLU -> dropout -> Linear(w->w) -> conv2 -> ReLU -> [mean | max | tab]
  -> Linear(2w+t -> 2w) -> ReLU -> dropout -> Linear(2w -> w) -> ReLU -> Linear(w -> 1)
Layout: nodes [K, N, d] padded per slot; the last node row of every slot is a dummy that absorbs
padding edges; edges hold flattened node indices (k * N + local).
"""
import math
import numpy as np
import torch

# ----------------------------------------------------------------------------- data

class SlotData:
    """Pre-scaled graphs of one dataset (one fold / inner split / variant), concatenated."""
    def __init__(self, graphs, self_loops):
        self.n = np.array([g.num_nodes for g in graphs])
        xs, eis, eas = [], [], []
        for g in graphs:
            ei, ea = g.edge_index, g.edge_attr
            if self_loops:
                loop = torch.arange(g.num_nodes)
                ei = torch.cat([ei, torch.stack([loop, loop])], 1)
                ea = torch.cat([ea, torch.zeros(g.num_nodes, ea.size(1))], 0)
            xs.append(g.x); eis.append(ei); eas.append(ea)
        self.e = np.array([ei.size(1) for ei in eis])
        self.no = np.concatenate([[0], np.cumsum(self.n)]); self.eo = np.concatenate([[0], np.cumsum(self.e)])
        self.X = torch.cat(xs).float(); self.EI = torch.cat(eis, 1); self.EA = torch.cat(eas).float()
        self.TAB = torch.cat([g.tabular for g in graphs]).float(); self.Y = torch.cat([g.y for g in graphs]).float()
        self.size = len(graphs)


def collate(slots, dev):
    """slots: list of (SlotData, positions) per population slot (positions may be empty).
    Returns padded tensors + masks for one step."""
    K = len(slots)
    G = max(1, max(len(p) for _, p in slots))
    N = max(int(d.n[p].sum()) if len(p) else 0 for d, p in slots) + 1      # +1 dummy row
    E = max(int(d.e[p].sum()) if len(p) else 0 for d, p in slots)
    E = max(E, 1)
    tdim = slots[0][0].TAB.size(1)
    X = torch.zeros(K, N, 19); EA = torch.zeros(K, E, slots[0][0].EA.size(1))
    src = torch.full((K, E), N - 1, dtype=torch.long); dst = torch.full((K, E), N - 1, dtype=torch.long)
    gidx = torch.full((K, N), G, dtype=torch.long)              # graph slot per node, G = dummy graph
    TAB = torch.zeros(K, G, tdim); Y = torch.zeros(K, G); gmask = torch.zeros(K, G)
    for k, (d, pos) in enumerate(slots):
        if not len(pos): continue
        nidx = np.concatenate([np.arange(d.no[p], d.no[p + 1]) for p in pos])
        eidx = np.concatenate([np.arange(d.eo[p], d.eo[p + 1]) for p in pos])
        nn_ = d.n[pos]; ne = d.e[pos]
        shift = np.repeat(np.concatenate([[0], np.cumsum(nn_)[:-1]]), ne)
        nk, ek = len(nidx), len(eidx)
        X[k, :nk] = d.X[nidx]
        ei = d.EI[:, eidx] + torch.from_numpy(shift)
        src[k, :ek] = ei[0]; dst[k, :ek] = ei[1]; EA[k, :ek] = d.EA[eidx]
        gidx[k, :nk] = torch.from_numpy(np.repeat(np.arange(len(pos)), nn_))
        TAB[k, :len(pos)] = d.TAB[pos]; Y[k, :len(pos)] = d.Y[pos]; gmask[k, :len(pos)] = 1
    off = (torch.arange(K) * N).unsqueeze(1)
    b = dict(X=X, EA=EA, src=(src + off), dst=(dst + off), gidx=(gidx + torch.arange(K).unsqueeze(1) * (G + 1)),
             TAB=TAB, Y=Y, gmask=gmask)
    b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
    b.update(K=K, N=N, G=G, E=E)
    return b

# ----------------------------------------------------------------------------- layers

def lin(x, W, B=None):
    """x [K, M, i] @ W [K, i, o] + B [K, o]"""
    y = torch.bmm(x, W)
    return y if B is None else y + B.unsqueeze(1)


def gather(x, idx):
    """x [K, N, d], idx flattened [K, E] -> [K, E, d]"""
    K, N, d = x.shape
    return x.reshape(K * N, d)[idx.reshape(-1)].reshape(idx.size(0), idx.size(1), d)


def scatter_add(msg, dst, K, N):
    d = msg.shape[2:]
    out = torch.zeros((K * N,) + tuple(d), device=msg.device, dtype=msg.dtype)
    out.index_add_(0, dst.reshape(-1), msg.reshape((-1,) + tuple(d)))
    return out.reshape((K, N) + tuple(d))


class Pop(torch.nn.Module):
    def __init__(self, arch, K, width, heads, tdim, dev):
        super().__init__()
        self.arch, self.K, self.w, self.h, self.t, self.dev = arch, K, width, heads, tdim, dev
        w = width
        self.shapes = {'enc.W': (19, w), 'enc.b': (w,), 'bridge.W': (w, w), 'bridge.b': (w,),
                       'fc1.W': (2 * w + tdim, 2 * w), 'fc1.b': (2 * w,), 'fc2.W': (2 * w, w), 'fc2.b': (w,),
                       'out.W': (w, 1), 'out.b': (1,)}
        for c in ('c1', 'c2'):
            if arch == 'GINE':
                self.shapes.update({f'{c}.eps': (1,), f'{c}.edge.W': (4, w), f'{c}.edge.b': (w,),
                                    f'{c}.m1.W': (w, w), f'{c}.m1.b': (w,), f'{c}.m2.W': (w, w), f'{c}.m2.b': (w,)})
            elif arch == 'MPNN':
                self.shapes.update({f'{c}.Wx': (w, w), f'{c}.We': (4, w), f'{c}.b': (w,)})
            elif arch == 'GAT':
                C = w // heads if c == 'c1' else w
                self.shapes.update({f'{c}.l.W': (w, heads * C), f'{c}.l.b': (heads * C,),
                                    f'{c}.r.W': (w, heads * C), f'{c}.r.b': (heads * C,),
                                    f'{c}.e.W': (4, heads * C), f'{c}.att': (heads, C),
                                    f'{c}.bias': (heads * C if c == 'c1' else C,)})
        self.p = torch.nn.ParameterDict({k.replace('.', '__'): torch.nn.Parameter(torch.zeros((K,) + s, device=dev))
                                         for k, s in self.shapes.items()})

    def P(self, name): return self.p[name.replace('.', '__')]

    @torch.no_grad()
    def init_slot(self, k, seed):
        """Default initialisations of the reference layers (torch Linear: kaiming-uniform a=sqrt(5) and
        uniform bias; PyG GATv2: glorot weights / att, zero biases; GINE eps 0)."""
        g = torch.Generator().manual_seed(int(seed))
        def kaiming(fan_in, shape):
            bound = 1 / math.sqrt(fan_in)
            return (torch.rand(shape, generator=g) * 2 - 1) * bound
        def glorot(fan_in, fan_out, shape):
            a = math.sqrt(6.0 / (fan_in + fan_out))
            return (torch.rand(shape, generator=g) * 2 - 1) * a
        for name, s in self.shapes.items():
            P = self.P(name)
            if name.endswith('.eps') or name.endswith('.bias') or (self.arch == 'GAT' and name.split('.')[-1] == 'b'
                                                                     and name.split('.')[1] in ('l', 'r')):
                v = torch.zeros(s)
            elif name.endswith('.att'):
                v = glorot(s[1], s[0], s)          # PyG glorot on [1, H, C]: fan = (H, C)
            elif self.arch == 'GAT' and name.split('.')[0] in ('c1', 'c2') and name.endswith('.W'):
                v = glorot(s[0], s[1], s)
            elif name.endswith('.W') or name.endswith('.Wx') or name.endswith('.We'):
                fan = s[0] + (4 if name.endswith('.Wx') else 0) + (self.w if name.endswith('.We') else 0)
                v = kaiming(fan, s)
            else:   # bias of a torch Linear: fan_in of its weight
                base = name.rsplit('.', 1)[0]
                if self.arch == 'MPNN' and base in ('c1', 'c2'):
                    fan = self.w + 4
                else:
                    fan = self.shapes[base + '.W'][0]
                v = kaiming(fan, s)
            P[k] = v.to(self.dev)

    def conv(self, c, x, b):
        K, N = b['K'], b['N']
        if self.arch == 'GINE':
            e = lin(b['EA'], self.P(f'{c}.edge.W'), self.P(f'{c}.edge.b'))
            m = torch.relu(gather(x, b['src']) + e)
            agg = scatter_add(m, b['dst'], K, N)
            h = (1 + self.P(f'{c}.eps')).view(K, 1, 1) * x + agg
            h = torch.relu(lin(h, self.P(f'{c}.m1.W'), self.P(f'{c}.m1.b')))
            return lin(h, self.P(f'{c}.m2.W'), self.P(f'{c}.m2.b'))
        if self.arch == 'MPNN':      # mean of ReLU(W [x_j || e]) over incoming edges incl. self loops
            m = torch.relu(gather(lin(x, self.P(f'{c}.Wx')), b['src']) + lin(b['EA'], self.P(f'{c}.We'), self.P(f'{c}.b')))
            agg = scatter_add(m, b['dst'], K, N)
            deg = scatter_add(torch.ones(K, b['E'], 1, device=x.device), b['dst'], K, N).clamp(min=1)
            return agg / deg
        # GATv2 (self loops with zero edge attributes are in the data)
        H = self.h; C = self.shapes[f'{c}.att'][1]
        xl = lin(x, self.P(f'{c}.l.W'), self.P(f'{c}.l.b')).view(K, N, H, C)
        xr = lin(x, self.P(f'{c}.r.W'), self.P(f'{c}.r.b')).view(K, N, H, C)
        E = b['E']
        xj = xl.reshape(K * N, H, C)[b['src'].reshape(-1)].view(K, E, H, C)
        xi = xr.reshape(K * N, H, C)[b['dst'].reshape(-1)].view(K, E, H, C)
        ee = lin(b['EA'], self.P(f'{c}.e.W')).view(K, E, H, C)
        a = torch.nn.functional.leaky_relu(xi + xj + ee, 0.2)
        a = (a * self.P(f'{c}.att').view(K, 1, H, C)).sum(-1)                      # [K, E, H]
        dstf = b['dst'].reshape(-1)
        amax = torch.full((K * N, H), -float('inf'), device=x.device).scatter_reduce(
            0, dstf.unsqueeze(1).expand(-1, H), a.reshape(-1, H), 'amax', include_self=True)
        ex = torch.exp(a.reshape(-1, H) - amax[dstf])
        den = torch.zeros(K * N, H, device=x.device).index_add_(0, dstf, ex)
        alpha = (ex / (den[dstf] + 1e-16)).view(K, E, H, 1)
        out = scatter_add(xj * alpha, b['dst'], K, N)                                  # [K, N, H, C]
        out = out.reshape(K, N, H * C) if c == 'c1' else out.mean(2)
        return out + self.P(f'{c}.bias').unsqueeze(1)

    def forward(self, b, drop):
        """drop: [K] dropout rates (zeros in eval). Returns predictions [K, G]."""
        K, N, G = b['K'], b['N'], b['G']
        def dropout(h):
            if not self.training: return h
            keep = (1 - drop).view(K, *([1] * (h.dim() - 1)))
            return h * (torch.rand_like(h) < keep) / keep
        x = lin(b['X'], self.P('enc.W'), self.P('enc.b'))
        x = dropout(torch.relu(self.conv('c1', x, b)))
        x = lin(x, self.P('bridge.W'), self.P('bridge.b'))
        x = torch.relu(self.conv('c2', x, b))
        d = x.size(2); gi = b['gidx'].reshape(-1)
        flat = x.reshape(K * N, d)
        mean = torch.zeros(K * (G + 1), d, device=x.device).scatter_reduce(
            0, gi.unsqueeze(1).expand(-1, d), flat, 'mean', include_self=False)
        mx = torch.zeros(K * (G + 1), d, device=x.device).scatter_reduce(
            0, gi.unsqueeze(1).expand(-1, d), flat, 'amax', include_self=False)
        pooled = torch.cat([mean.view(K, G + 1, d)[:, :G], mx.view(K, G + 1, d)[:, :G], b['TAB']], 2)
        h = dropout(torch.relu(lin(pooled, self.P('fc1.W'), self.P('fc1.b'))))
        h = torch.relu(lin(h, self.P('fc2.W'), self.P('fc2.b')))
        return lin(h, self.P('out.W'), self.P('out.b')).squeeze(2)


class Adam:
    """torch.optim.Adam (no weight decay, amsgrad off), per-slot learning rate and step counter;
    slots with active == 0 are not updated at this step."""
    def __init__(self, params, K, dev, betas=(0.9, 0.999), eps=1e-8):
        self.params = list(params); self.b1, self.b2 = betas; self.eps = eps
        self.m = [torch.zeros_like(p) for p in self.params]; self.v = [torch.zeros_like(p) for p in self.params]
        self.t = torch.zeros(K, device=dev); self.lr = torch.zeros(K, device=dev)

    def reset(self, k):
        for m, v in zip(self.m, self.v): m[k] = 0; v[k] = 0
        self.t[k] = 0

    @torch.no_grad()
    def step(self, active):
        self.t += active
        t = self.t.clamp(min=1)
        bc1 = 1 - self.b1 ** t; bc2 = 1 - self.b2 ** t
        for p, m, v in zip(self.params, self.m, self.v):
            if p.grad is None: continue
            sh = (-1,) + (1,) * (p.dim() - 1)
            a = active.view(sh)
            g = p.grad
            m.mul_(1 - a * (1 - self.b1)).add_(a * (1 - self.b1) * g)
            v.mul_(1 - a * (1 - self.b2)).add_(a * (1 - self.b2) * g * g)
            step = (self.lr / bc1).view(sh) * m / ((v / bc2.view(sh)).sqrt() + self.eps)
            p.sub_(a * step)


# ----------------------------------------------------------------------------- fast device-side batching

class Store:
    """Every graph of every dataset, concatenated once on the device. A minibatch for all K slots is
    built with vectorised index arithmetic (no Python loop over slots or graphs)."""
    def __init__(self, graph_lists, self_loops, dev):
        self.dev = dev
        allg = [g for gl in graph_lists for g in gl]
        d = SlotData(allg, self_loops)
        self.offsets = np.concatenate([[0], np.cumsum([len(gl) for gl in graph_lists])])  # dataset -> first gid
        t = lambda a: torch.as_tensor(a, device=dev)
        self.n, self.e = t(d.n), t(d.e)
        self.no, self.eo = t(d.no[:-1]), t(d.eo[:-1])
        self.X, self.EA, self.TAB, self.Y = d.X.to(dev), d.EA.to(dev), d.TAB.to(dev), d.Y.to(dev)
        self.EI = d.EI.to(dev)                                   # local (per-graph) node indices
        self.tdim = d.TAB.size(1)

    def batch(self, gids):
        """gids: LongTensor [K, G] of global graph ids, -1 = empty."""
        dev = self.dev
        K, G = gids.shape
        real = gids >= 0
        ks, gs = real.nonzero(as_tuple=True)                    # slot / position of every real graph
        gid = gids[ks, gs]
        n, e = self.n[gid], self.e[gid]
        # node layout: position of each graph's first node within its slot
        cs = torch.cumsum(n, 0) - n
        first = torch.zeros(K, dtype=torch.long, device=dev).scatter_reduce(
            0, ks, cs, 'amin', include_self=False)
        lstart = cs - first[ks]
        per_slot = torch.zeros(K, dtype=torch.long, device=dev).index_add_(0, ks, n)
        N = int(per_slot.max().item()) + 1
        ng = torch.repeat_interleave(torch.arange(len(gid), device=dev), n)
        within = torch.arange(len(ng), device=dev) - cs[ng]
        nslot, nlocal = ks[ng], lstart[ng] + within
        X = torch.zeros(K, N, self.X.size(1), device=dev)
        X[nslot, nlocal] = self.X[self.no[gid][ng] + within]
        gidx = torch.full((K, N), G, dtype=torch.long, device=dev)
        gidx[nslot, nlocal] = gs[ng]
        # edges
        ce = torch.cumsum(e, 0) - e
        efirst = torch.zeros(K, dtype=torch.long, device=dev).scatter_reduce(0, ks, ce, 'amin', include_self=False)
        per_slot_e = torch.zeros(K, dtype=torch.long, device=dev).index_add_(0, ks, e)
        E = max(int(per_slot_e.max().item()), 1)
        eg = torch.repeat_interleave(torch.arange(len(gid), device=dev), e)
        ewithin = torch.arange(len(eg), device=dev) - ce[eg]
        eslot, elocal = ks[eg], (ce - efirst[ks])[eg] + ewithin
        sidx = self.eo[gid][eg] + ewithin
        src = torch.full((K, E), N - 1, dtype=torch.long, device=dev); dst = src.clone()
        src[eslot, elocal] = self.EI[0, sidx] + lstart[eg]
        dst[eslot, elocal] = self.EI[1, sidx] + lstart[eg]
        EA = torch.zeros(K, E, self.EA.size(1), device=dev)
        EA[eslot, elocal] = self.EA[sidx]
        TAB = torch.zeros(K, G, self.tdim, device=dev); TAB[ks, gs] = self.TAB[gid]
        Y = torch.zeros(K, G, device=dev); Y[ks, gs] = self.Y[gid]
        off = (torch.arange(K, device=dev) * N).unsqueeze(1)
        return dict(X=X, EA=EA, src=src + off, dst=dst + off,
                    gidx=gidx + (torch.arange(K, device=dev) * (G + 1)).unsqueeze(1),
                    TAB=TAB, Y=Y, gmask=real.float(), K=K, N=N, G=G, E=E)
