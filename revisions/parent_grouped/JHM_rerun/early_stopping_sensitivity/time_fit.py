"""Timing + learning-curve probe for one inner fit (outer fold 0, GINE_full, seed 17).

Reuses the released training code unchanged (run_final patches inputs to the 413-record DB).
Records wall time per epoch and validation RMSE (raw model, no SWA) every `step` epochs.
usage: python time_fit.py MAX_EPOCHS STEP OUT_CSV [VARIANT] [FOLD]
"""
import sys, time, csv
from pathlib import Path
import numpy as np, torch
from torch import nn
from sklearn.model_selection import GroupShuffleSplit

F = Path(__file__).resolve().parents[2] / 'JHM_CEJ_final_DB'
sys.path.insert(0, str(F))
import run_final  # noqa: E402  (patches training.read_manifest / load_raw_graphs)
T = run_final.training
from torch_geometric.data import Batch  # noqa: E402

max_ep, step, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
variant = sys.argv[4] if len(sys.argv) > 4 else 'GINE_full'
fold = int(sys.argv[5]) if len(sys.argv) > 5 else 0
torch.set_num_threads(1); torch.use_deterministic_algorithms(True)

data = T.read_manifest(F / 'results' / 'split_manifest.csv')
raw = T.load_raw_graphs(data)
train = data.loc[data.outer_fold != fold]
split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=912 + fold)
it, iv = next(split.split(train.row_id.to_numpy(), groups=train['parent_id']))
inner, val = train.iloc[it].row_id.to_numpy(), train.iloc[iv].row_id.to_numpy()

seed = T.SEEDS[0]
torch.manual_seed(seed); rng = np.random.default_rng(seed)
scaler = T.fit_scaler(raw, inner)
tr = {i: T.scale_graph(raw[i], scaler, variant) for i in inner}
ev = Batch.from_data_list([T.scale_graph(raw[i], scaler, variant) for i in val])
model = T.ParentGINE(variant)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
rows = []; t0 = time.perf_counter()
for epoch in range(1, max_ep + 1):
    model.train()
    for start in range(0, len(inner), T.BATCH_SIZE):
        sh = rng.permutation(inner) if start == 0 else sh
        b = Batch.from_data_list([tr[i] for i in sh[start:start + T.BATCH_SIZE]])
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(T.forward_batch(model, b), b.y); loss.backward(); opt.step()
    if epoch % step == 0 or epoch == 1:
        model.eval()
        with torch.no_grad():
            v = T.rmse(ev.y.numpy(), T.forward_batch(model, ev).numpy())
        rows.append(dict(epoch=epoch, val_rmse=v, elapsed_s=time.perf_counter() - t0))
        print(f'epoch {epoch:5d}  val_rmse {v:.3f}  elapsed {rows[-1]["elapsed_s"]:.1f}s', flush=True)
with open(out, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
print(f'inner={len(inner)} val={len(val)}  sec/epoch={rows[-1]["elapsed_s"] / max_ep:.3f}')
