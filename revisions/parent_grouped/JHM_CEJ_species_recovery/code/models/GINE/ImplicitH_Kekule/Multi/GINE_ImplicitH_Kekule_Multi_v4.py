"""
GINE_ImplicitH_Kekule_Multi_v4.py
=============================================================
Benchmark combo: GINE / ImplicitH / Kekule / Multi-modal.

v4 combines:
  - v3 dataset update: FullDataset_ready_v4.xlsx
  - v4_29 OMP sigma node features: ortho/meta/para Hammett sigma
  - v4_30 corrected tabular Hammett sigma values
  - ImplicitH + Kekule aromatic bond encoding (explicit integer bond orders)

Architecture (what lives where)
--------------------------------
  utils/common.py                                - pure helpers
  mol_features_GINE_ImplicitH_Kekule_Multi_v4.py - feature extraction
                                                    (Kekule integer bond orders,
                                                     OMP sigma,
                                                     corrected sigma)
  utils/fg_profiler.py                           - RDKit SMARTS FG detection
  THIS FILE                                      - model + training loop

Model: EdgeGIN_v417 (v4_12 baseline, no BatchNorm)
  - NODE_DIM=19, EDGE_DIM=4, TAB_DIM=9
  - 2-layer GINEConv + global mean/max pool + tabular early-fusion
  - SWA on last 50 epochs of outer training

Dataset: FullDataset_ready_v4.xlsx
  Training artifacts: results_GINE_ImplicitH_Kekule_Multi_v4/
  FG outputs:         results_GINE_ImplicitH_Kekule_Multi_v4_FGs/
"""

# --- repository paths --------------------------------------------------------
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
from project_paths import REPO_ROOT, RESULTS_ROOT, FULLDATASET_V4_XLSX, model_dir  # noqa: E402,F401
# -----------------------------------------------------------------------------
import os
import pickle
import re
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from hyperopt import STATUS_OK, Trials, fmin, hp, space_eval, tpe
from rdkit import RDLogger
from torch import nn
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GINEConv, global_max_pool, global_mean_pool

RDLogger.DisableLog("rdApp.*")

# - Project imports -
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = str(REPO_ROOT)
for _p in [ROOT_DIR, BASE_DIR]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from project_paths import (
    ATOMIC_FEATURES_XLSX,
    DATASET2_V3_ASSET_MANIFEST_XLSX,
    DATASET2_V3_FUKUI_BY_INDEX_PKL,
    DATASET2_V3_SDF_DIR,
    FULLDATASET_V4_XLSX,
    HOMO_DATASET2_V3_BY_INDEX_PKL,
    HOMO_GLOBAL_PKL,
)
from utils.common import (
    get_swa_start_epoch, load_json, load_norm_params_json, load_tab_scaler_json,
    make_norm_params, make_tab_scaler, metric_row, normalize_node_features,
    normalized_weights, safe_name, safe_pearson_r2, safe_r2, safe_rmse,
    save_json, save_norm_params_json, save_tab_scaler_json,
    scale_tabular_with_minmax, weighted_rank_ensemble,
)
from mol_features_GINE_ImplicitH_Kekule_Multi_v4 import (
    ATOMIC_FEATURE_NAMES, NORM_INDICES, TABULAR_FEATURE_NAMES_V23,
    compute_tabular_features_v23, get_atom_features_raw, read_sdf_graph,
)
from utils.fg_profiler import (
    FG_DICT, FG_NAME_MAP, FG_TIER_MAP, RULEBOOK_VERSION,
    build_fg_wide_df, profile_smiles,
)

# - Paths -
SDF_DIR      = str(DATASET2_V3_SDF_DIR)
DATASET_PATH = str(FULLDATASET_V4_XLSX)
FUKUI_PKL_PATH      = str(DATASET2_V3_FUKUI_BY_INDEX_PKL)
HOMO_PKL_PATH       = str(HOMO_GLOBAL_PKL)
HOMO_INDEX_PKL_PATH = str(HOMO_DATASET2_V3_BY_INDEX_PKL)

RESULTS_DIR = os.path.join(str(RESULTS_ROOT), "results_GINE_ImplicitH_Kekule_Multi_v4")
MODEL_DIR  = os.path.join(RESULTS_DIR, "fold_models")
NORM_DIR   = os.path.join(RESULTS_DIR, "fold_norms")
SCALER_DIR = os.path.join(RESULTS_DIR, "fold_scalers")
META_DIR   = os.path.join(RESULTS_DIR, "fold_meta")
for _d in [RESULTS_DIR, MODEL_DIR, NORM_DIR, SCALER_DIR, META_DIR]:
    os.makedirs(_d, exist_ok=True)

FG_RESULTS_DIR = os.path.join(str(RESULTS_ROOT), "results_GINE_ImplicitH_Kekule_Multi_v4_FGs")
os.makedirs(FG_RESULTS_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
print(f"Training artifacts dir : {RESULTS_DIR}")
print(f"FG output dir          : {FG_RESULTS_DIR}")

# - Hyperparameters / CV config -
EDGE_DIM       = 4
TAB_DIM        = 9
HYPEROPT_SEED  = 42
MAX_EVALS      = 150
HO_EPOCHS      = 50
N_SPLITS       = 5
N_REPEATS      = 6
TOTAL_FOLDS    = N_SPLITS * N_REPEATS
INNER_SPLITS   = 5
INNER_PATIENCE = 300
SWA_LAST_EPOCHS = 50

GIN_TRAIN_EPS   = True
GIN_MLP_DROPOUT = 0.0

# - Output file paths -
HYPERPARAMS_PATH      = os.path.join(RESULTS_DIR,    "best_params_global.json")
SUMMARY_PATH          = os.path.join(RESULTS_DIR,    "GINE_ImplicitH_Kekule_Multi_v4_Results_Summary.xlsx")
PRED_PATH             = os.path.join(RESULTS_DIR,    "GINE_ImplicitH_Kekule_Multi_v4_Results_Prediction.xlsx")
REGISTRY_PATH         = os.path.join(RESULTS_DIR,    "Fold_Model_Registry.xlsx")
ENSEMBLE_PATH         = os.path.join(FG_RESULTS_DIR, "CrossValidation_Ensemble_Predictions.xlsx")
ENSEMBLE_SUMMARY_PATH = os.path.join(FG_RESULTS_DIR, "CrossValidation_Ensemble_Summary.xlsx")
FG_PROFILE_JSON_PATH  = os.path.join(FG_RESULTS_DIR, "FG_Profile_per_compound.json")
FG_WIDE_XLSX_PATH     = os.path.join(FG_RESULTS_DIR, "FG_Profile_wide.xlsx")

# -
# Data loading
# -
with open(FUKUI_PKL_PATH, "rb") as f:
    fukui_dict = pickle.load(f)
print(f"Fukui f- loaded: {len(fukui_dict)}")

with open(HOMO_PKL_PATH, "rb") as f:
    homo_dict = pickle.load(f)
homo_by_index = {}
if os.path.exists(HOMO_INDEX_PKL_PATH):
    with open(HOMO_INDEX_PKL_PATH, "rb") as f:
        homo_by_index = pickle.load(f)
print(f"HOMO loaded: {len(homo_dict)} compound-keyed, {len(homo_by_index)} index-keyed")

homo_norm_dict = {}
for _name, _value in homo_dict.items():
    _k = safe_name(_name).lower()
    if _k not in homo_norm_dict:
        homo_norm_dict[_k] = float(_value)

df_raw = pd.read_excel(DATASET_PATH, sheet_name="Sheet1")
df_raw = df_raw[["Compound", "logk", "SMILES"]].dropna(subset=["logk", "SMILES"]).reset_index(drop=True)
_manifest = pd.read_excel(str(DATASET2_V3_ASSET_MANIFEST_XLSX))
_smiles_to_idx = _manifest.set_index("SMILES")["DatasetIdx"].to_dict()  # to_dict() handles duplicate SMILES in manifest
df_raw["DatasetIdx"] = df_raw["SMILES"].map(_smiles_to_idx).astype(int)
print(f"Dataset loaded: {len(df_raw)} compounds")

print("Building graphs + tabular features...")
adjacency_raw_list, atom_features_raw_list, tabular_raw_list, valid_mask = [], [], [], []
skipped_fukui = skipped_homo = 0
homo_hits = {"index": 0, "name": 0, "norm": 0}


def resolve_sdf_path(compound_name, dataset_idx):
    candidates = [str(compound_name).strip()]
    base_name = re.sub(r"\s*\((anion|cation|protonated|deprotonated|monoanion|dianion)\)\s*$",
                       "", candidates[0], flags=re.IGNORECASE)
    if base_name != candidates[0]:
        candidates.append(base_name)
    for name in candidates:
        sdf_path = os.path.join(SDF_DIR, f"{safe_name(name)}_{dataset_idx}.sdf")
        if os.path.exists(sdf_path):
            return sdf_path
    return os.path.join(SDF_DIR, f"{safe_name(candidates[0])}_{dataset_idx}.sdf")

for i, row in df_raw.iterrows():
    cname       = str(row["Compound"])
    dataset_idx = int(row["DatasetIdx"])
    sdf_path    = resolve_sdf_path(cname, dataset_idx)
    if not os.path.exists(sdf_path):
        continue
    if dataset_idx not in fukui_dict:
        skipped_fukui += 1
        continue

    homo_value = None
    if dataset_idx in homo_by_index:
        homo_value = float(homo_by_index[dataset_idx]); homo_hits["index"] += 1
    elif cname in homo_dict:
        homo_value = float(homo_dict[cname]); homo_hits["name"] += 1
    else:
        _k = safe_name(cname).lower()
        if _k in homo_norm_dict:
            homo_value = float(homo_norm_dict[_k]); homo_hits["norm"] += 1
    if homo_value is None:
        skipped_homo += 1; continue

    try:
        atom_nums, ei_list, ef_list, mol_ob = read_sdf_graph(sdf_path)
        feat_raw = get_atom_features_raw(atom_nums, mol_ob, fukui_dict[dataset_idx], sdf_path)
        tab_feat = compute_tabular_features_v23(row["SMILES"], homo_value, fukui_dict[dataset_idx])
        if len(atom_nums) > 0 and feat_raw.shape[0] == len(atom_nums):
            adjacency_raw_list.append((ei_list, ef_list))
            atom_features_raw_list.append(feat_raw)
            tabular_raw_list.append(tab_feat)
            valid_mask.append(i)
    except Exception as e:
        print(f"  [SKIP] {cname}: {e}")

df                = df_raw.loc[valid_mask].reset_index(drop=True)
df["ValidIndex"]  = np.arange(len(df))
target_y          = df["logk"].values.astype(np.float64)
N                 = len(adjacency_raw_list)
NODE_DIM          = atom_features_raw_list[0].shape[1]  # 19 (16 base + ortho/meta/para sigma)
tabular_raw_array = np.array(tabular_raw_list, dtype=np.float32)
print(f"Graphs built: {N} | node_dim={NODE_DIM} | skipped: fukui={skipped_fukui} homo={skipped_homo}")
print(f"HOMO hits -> {homo_hits}")

# -
# Dataset / DataLoader
# -

class GraphDataset(Dataset):
    def __init__(self, adj_list, feat_list, tab_list, y_list, sample_indices):
        self.data_list = []
        for sample_idx, (ei_list, ef_list), feat, tab, y in zip(
            sample_indices, adj_list, feat_list, tab_list, y_list
        ):
            ei_t = (torch.zeros((2, 1), dtype=torch.long) if not ei_list
                    else torch.tensor(ei_list, dtype=torch.long).t().contiguous())
            ea_t = (torch.zeros((1, EDGE_DIM), dtype=torch.float32) if not ei_list
                    else torch.tensor(ef_list, dtype=torch.float32))
            self.data_list.append(Data(
                x=torch.tensor(feat, dtype=torch.float32),
                edge_index=ei_t, edge_attr=ea_t,
                tabular=torch.tensor(tab, dtype=torch.float32).unsqueeze(0),
                y=torch.tensor(y, dtype=torch.float32),
                sample_idx=torch.tensor(sample_idx, dtype=torch.long),
            ))

    def __len__(self):  return len(self.data_list)
    def __getitem__(self, idx): return self.data_list[idx]


def collate_fn(batch):
    return Batch.from_data_list(batch)


def make_ds(indices, norm_params, tab_scaler):
    tab_scaled = tab_scaler.transform(tabular_raw_array[indices])
    return GraphDataset(
        [adjacency_raw_list[i] for i in indices],
        [normalize_node_features(atom_features_raw_list[i], norm_params) for i in indices],
        [tab_scaled[j] for j in range(len(indices))],
        [target_y[i] for i in indices],
        indices,
    )


def make_ds_with_saved_scaler(indices, norm_params, tab_min, tab_max):
    tab_scaled = [scale_tabular_with_minmax(tabular_raw_array[i], tab_min, tab_max) for i in indices]
    return GraphDataset(
        [adjacency_raw_list[i] for i in indices],
        [normalize_node_features(atom_features_raw_list[i], norm_params) for i in indices],
        tab_scaled, [target_y[i] for i in indices], indices,
    )


# -
# Model - EdgeGIN_v417  (v4_12 baseline: no BatchNorm)
# Architecture changes between versions live here, not in utils.
# -

def make_gine_mlp(hidden_dim):
    return nn.Sequential(
        nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        nn.Dropout(GIN_MLP_DROPOUT),
        nn.Linear(hidden_dim, hidden_dim),
    )


class EdgeGIN_v417(nn.Module):
    def __init__(self, node_dim, edge_dim, conv_dims, tab_dim, hidden_dims, dropout):
        super().__init__()
        self.node_encoder = nn.Linear(node_dim, conv_dims[0])
        self.conv1  = GINEConv(make_gine_mlp(conv_dims[0]), eps=0.0, train_eps=GIN_TRAIN_EPS, edge_dim=edge_dim)
        self.bridge = nn.Linear(conv_dims[0], conv_dims[1])
        self.conv2  = GINEConv(make_gine_mlp(conv_dims[1]), eps=0.0, train_eps=GIN_TRAIN_EPS, edge_dim=edge_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc1     = nn.Linear(conv_dims[1] * 2 + tab_dim, hidden_dims[0])
        self.fc2     = nn.Linear(hidden_dims[0], hidden_dims[1])
        self.fc_out  = nn.Linear(hidden_dims[1], 1)

    def forward(self, x, edge_index, edge_attr, batch, tabular):
        x = F.relu(self.conv1(self.node_encoder(x), edge_index, edge_attr))
        x = self.dropout(x)
        x = F.relu(self.conv2(self.bridge(x), edge_index, edge_attr))
        x = torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch), tabular], dim=-1)
        x = self.dropout(F.relu(self.fc1(x)))
        return self.fc_out(F.relu(self.fc2(x))).squeeze(-1)


def new_model(params):
    return EdgeGIN_v417(
        node_dim=NODE_DIM, edge_dim=EDGE_DIM,
        conv_dims=[int(params["conv1_dim"]), int(params["conv2_dim"])],
        tab_dim=TAB_DIM,
        hidden_dims=[int(params["hidden1"]), int(params["hidden2"])],
        dropout=float(params["dropout"]),
    ).to(device)


# -
# Training utilities
# -

def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total = 0.0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        loss = criterion(model(batch.x, batch.edge_index, batch.edge_attr, batch.batch, batch.tabular).view(-1), batch.y)
        loss.backward(); optimizer.step()
        total += loss.item()
    return total / len(loader)


def evaluate(model, loader, criterion):
    model.eval()
    preds, trues, sidx, total = [], [], [], 0.0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            pred = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch, batch.tabular).view(-1)
            total += criterion(pred, batch.y).item()
            preds.extend(pred.cpu().numpy().tolist())
            trues.extend(batch.y.cpu().numpy().tolist())
            sidx.extend(batch.sample_idx.cpu().numpy().tolist())
    return total / len(loader), preds, trues, sidx


def predict_indices_with_artifact(model_path, norm_path, scaler_path, indices, params, batch_size):
    norm_params      = load_norm_params_json(norm_path)
    tab_min, tab_max = load_tab_scaler_json(scaler_path)
    loader = DataLoader(
        make_ds_with_saved_scaler(indices, norm_params, tab_min, tab_max),
        batch_size=batch_size, shuffle=False, collate_fn=collate_fn,
    )
    sd = torch.load(model_path, map_location=device)
    inferred_params = dict(params)
    inferred_params["conv1_dim"] = float(sd["node_encoder.weight"].shape[0])
    inferred_params["conv2_dim"] = float(sd["bridge.weight"].shape[0])
    inferred_params["hidden1"]   = float(sd["fc1.weight"].shape[0])
    inferred_params["hidden2"]   = float(sd["fc2.weight"].shape[0])
    model = new_model(inferred_params)
    model.load_state_dict(sd)
    _, preds, trues, sidx = evaluate(model, loader, nn.MSELoss())
    return np.asarray(preds, float), np.asarray(trues, float), np.asarray(sidx, int)


def artifacts_exist_for_row(row):
    paths = [
        row.get("ModelPath"),
        row.get("NormPath"),
        row.get("ScalerPath"),
        row.get("MetaPath"),
    ]
    return all(isinstance(path, str) and os.path.exists(path) for path in paths)


# -
# STEP 1 - One-time Hyperopt
# -
SPACE = {
    "conv1_dim":  hp.quniform("conv1_dim",  32, 256, 1),
    "conv2_dim":  hp.quniform("conv2_dim",  16, 128, 1),
    "hidden1":    hp.quniform("hidden1",    64, 512, 1),
    "hidden2":    hp.quniform("hidden2",    32, 256, 1),
    "dropout":    hp.uniform("dropout", 0, 0.5),
    "lr":         hp.loguniform("lr", -9, -4),
    "batch_size": hp.choice("batch_size", [32, 64, 128, 256]),
}

if os.path.exists(HYPERPARAMS_PATH):
    best_params_global = load_json(HYPERPARAMS_PATH)
    print(f"[Hyperopt] Loaded: {HYPERPARAMS_PATH}")
else:
    print(f"[Hyperopt] Running ({MAX_EVALS} evals, inner {INNER_SPLITS}-fold) ...")
    idx_all_ho = list(range(N))
    ho_kf      = __import__("sklearn.model_selection", fromlist=["KFold"]).KFold(
        n_splits=INNER_SPLITS, shuffle=True, random_state=HYPEROPT_SEED
    )

    def objective(params):
        crit, r2_list = nn.MSELoss(), []
        for tr_l, te_l in ho_kf.split(idx_all_ho):
            tr = [idx_all_ho[i] for i in tr_l]
            te = [idx_all_ho[i] for i in te_l]
            nm = make_norm_params(tr, atom_features_raw_list, NORM_INDICES)
            sc = make_tab_scaler(tr, tabular_raw_array)
            tl = DataLoader(make_ds(tr, nm, sc), batch_size=int(params["batch_size"]), shuffle=True,  collate_fn=collate_fn)
            vl = DataLoader(make_ds(te, nm, sc), batch_size=int(params["batch_size"]), shuffle=False, collate_fn=collate_fn)
            m  = new_model(params)
            op = torch.optim.Adam(m.parameters(), lr=params["lr"])
            for _ in range(HO_EPOCHS):
                train_one_epoch(m, tl, crit, op)
            _, preds, trues, _ = evaluate(m, vl, crit)
            r2_list.append(safe_r2(trues, preds))
        return {"loss": -np.nanmean(r2_list), "status": STATUS_OK}

    best_params_global = space_eval(
        SPACE, fmin(objective, SPACE, algo=tpe.suggest, max_evals=MAX_EVALS, trials=Trials(), verbose=False)
    )
    save_json(HYPERPARAMS_PATH, best_params_global)

print("[Hyperopt] params:", {k: (int(v) if k != "dropout" and k != "lr" else round(v, 4))
                              for k, v in best_params_global.items()})

# -
# STEP 2 - 30-fold nested CV training
# -
from sklearn.model_selection import KFold  # noqa: E402 (after sys.path setup)

if os.path.exists(SUMMARY_PATH) and os.path.exists(PRED_PATH) and os.path.exists(REGISTRY_PATH):
    summary_df  = pd.read_excel(SUMMARY_PATH)
    pred_df_in  = pd.read_excel(PRED_PATH)
    registry_df = pd.read_excel(REGISTRY_PATH)

    registry_records = []
    stale_folds = []
    for row in registry_df.to_dict("records"):
        fold_key = (int(row["Repeat"]), int(row["Fold"]))
        if artifacts_exist_for_row(row):
            registry_records.append(row)
        else:
            stale_folds.append(fold_key)

    done_folds = {(int(r["Repeat"]), int(r["Fold"])) for r in registry_records}
    summary_list = [
        r for r in summary_df.to_dict("records")
        if (int(r["Repeat"]), int(r["Fold"])) in done_folds
    ]
    if done_folds:
        keep_mask = [
            (int(rep), int(fold)) in done_folds
            for rep, fold in zip(pred_df_in["Repeat"], pred_df_in["Fold"])
        ]
        pred_df_in = pred_df_in.loc[keep_mask].reset_index(drop=True)
        pred_list = [pred_df_in]
    else:
        pred_df_in = pred_df_in.iloc[0:0].copy()
        pred_list = []

    if stale_folds:
        print(f"[STEP 2] Found {len(stale_folds)} stale fold(s) with missing artifacts.")
        print("  Retraining:", ", ".join(f"R{r}F{f}" for r, f in stale_folds))
        pd.DataFrame(summary_list).to_excel(SUMMARY_PATH, index=False)
        pred_df_in.to_excel(PRED_PATH, index=False)
        pd.DataFrame(sorted(registry_records, key=lambda r: (r["Repeat"], r["Fold"]))).to_excel(REGISTRY_PATH, index=False)

    print(f"[STEP 2] Resuming - {len(done_folds)}/{TOTAL_FOLDS} folds done")
else:
    summary_list, pred_list, done_folds = [], [], set()
    registry_records = []
registry_index   = {(int(r["Repeat"]), int(r["Fold"])): r for r in registry_records}

best_test_r2_global, best_fold_info = -np.inf, {}
if summary_list:
    best_row           = max(summary_list, key=lambda r: r["Test_R2"])
    best_test_r2_global = float(best_row["Test_R2"])
    best_fold_info     = {"repeat": int(best_row["Repeat"]), "fold": int(best_row["Fold"]),
                          "fold_id": int(best_row["FoldID"]), "epoch": int(best_row["FinalEpoch"]),
                          "test_r2": float(best_row["Test_R2"])}

idx_all   = list(range(N))
criterion = nn.MSELoss()
bs        = int(best_params_global["batch_size"])

for repeat in range(N_REPEATS):
    outer_kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=repeat)
    for fold_idx, (outer_tr_idx, outer_te_idx) in enumerate(outer_kf.split(idx_all)):
        if (repeat, fold_idx) in done_folds:
            print(f"  [SKIP] R{repeat}F{fold_idx}"); continue

        fold_id       = repeat * N_SPLITS + fold_idx
        outer_tr_idx  = list(outer_tr_idx)
        outer_te_idx  = list(outer_te_idx)
        print(f"\n=== R{repeat} F{fold_idx} (FoldID {fold_id}) | train={len(outer_tr_idx)} test={len(outer_te_idx)} ===")

        # Inner CV to determine final_epoch
        inner_kf     = KFold(n_splits=INNER_SPLITS, shuffle=True, random_state=fold_id)
        inner_epochs = []
        for inner_num, (in_tr_l, in_te_l) in enumerate(inner_kf.split(outer_tr_idx)):
            in_tr = [outer_tr_idx[i] for i in in_tr_l]
            in_te = [outer_tr_idx[i] for i in in_te_l]
            nm = make_norm_params(in_tr, atom_features_raw_list, NORM_INDICES)
            sc = make_tab_scaler(in_tr, tabular_raw_array)
            tl = DataLoader(make_ds(in_tr, nm, sc), batch_size=bs, shuffle=True,  collate_fn=collate_fn)
            vl = DataLoader(make_ds(in_te, nm, sc), batch_size=bs, shuffle=False, collate_fn=collate_fn)
            m   = new_model(best_params_global)
            opt = torch.optim.Adam(m.parameters(), lr=best_params_global["lr"])
            best_r2_in, best_ep_in, no_imp = -np.inf, 0, 0
            for epoch in range(5000):
                train_one_epoch(m, tl, criterion, opt)
                _, p, t, _ = evaluate(m, vl, criterion)
                r2 = safe_r2(t, p)
                if np.isnan(r2): r2 = -np.inf
                if r2 > best_r2_in: best_r2_in, best_ep_in, no_imp = r2, epoch, 0
                else: no_imp += 1
                if no_imp >= INNER_PATIENCE: break
            inner_epochs.append(best_ep_in)
            print(f"  [Inner {inner_num}] best_epoch={best_ep_in}  R2={best_r2_in:.4f}")

        final_epoch = max(1, int(np.mean(inner_epochs)))
        print(f"  final_epoch={final_epoch} (inner: {inner_epochs})")

        # Outer training with SWA
        norm_params  = make_norm_params(outer_tr_idx, atom_features_raw_list, NORM_INDICES)
        tab_scaler   = make_tab_scaler(outer_tr_idx, tabular_raw_array)
        train_loader = DataLoader(make_ds(outer_tr_idx, norm_params, tab_scaler), batch_size=bs, shuffle=True,  collate_fn=collate_fn)
        test_loader  = DataLoader(make_ds(outer_te_idx, norm_params, tab_scaler), batch_size=bs, shuffle=False, collate_fn=collate_fn)

        model       = new_model(best_params_global)
        optimizer   = torch.optim.Adam(model.parameters(), lr=best_params_global["lr"])
        swa_start   = get_swa_start_epoch(final_epoch, SWA_LAST_EPOCHS)
        swa_model   = AveragedModel(model)
        swa_updates = 0

        for epoch in range(final_epoch):
            train_one_epoch(model, train_loader, criterion, optimizer)
            if epoch >= swa_start:
                swa_model.update_parameters(model); swa_updates += 1
            if epoch % 100 == 0:
                print(f"  epoch {epoch}/{final_epoch}")

        if swa_updates > 0:
            swa_model.train()
            with torch.no_grad():
                for _b in train_loader:
                    _b = _b.to(device)
                    swa_model(_b.x, _b.edge_index, _b.edge_attr, _b.batch, _b.tabular)
            final_model = swa_model.module
        else:
            final_model = model

        _, tr_preds, tr_trues, tr_sidx = evaluate(final_model, train_loader, criterion)
        _, te_preds, te_trues, te_sidx = evaluate(final_model, test_loader,  criterion)

        tr_r2, te_r2   = safe_r2(tr_trues, tr_preds),          safe_r2(te_trues, te_preds)
        tr_pr2, te_pr2 = safe_pearson_r2(tr_trues, tr_preds),  safe_pearson_r2(te_trues, te_preds)
        print(f"  Train R2={tr_r2:.4f} PR2={tr_pr2:.4f} | Test R2={te_r2:.4f} PR2={te_pr2:.4f}")

        # Persist artifacts
        model_path  = os.path.join(MODEL_DIR,  f"GINE_ImplicitH_Kekule_Multi_v4_R{repeat}F{fold_idx}_epoch{final_epoch}_swa.pth")
        norm_path   = os.path.join(NORM_DIR,   f"norm_params_R{repeat}F{fold_idx}.json")
        scaler_path = os.path.join(SCALER_DIR, f"tab_scaler_R{repeat}F{fold_idx}.json")
        meta_path   = os.path.join(META_DIR,   f"fold_meta_R{repeat}F{fold_idx}.json")

        torch.save(final_model.state_dict(), model_path)
        save_norm_params_json(norm_params, norm_path, ATOMIC_FEATURE_NAMES)
        save_tab_scaler_json(tab_scaler, scaler_path, TABULAR_FEATURE_NAMES_V23)
        save_json(meta_path, {
            "Repeat": repeat, "Fold": fold_idx, "FoldID": fold_id,
            "InnerEpochs": inner_epochs, "FinalEpoch": final_epoch,
            "SWA_StartEpoch": swa_start, "SWA_NumModels": swa_updates,
            "Use_SWA": bool(swa_updates > 0),
            "TrainIndices": [int(x) for x in outer_tr_idx],
            "TestIndices":  [int(x) for x in outer_te_idx],
            "TrainCompounds": df.loc[outer_tr_idx, "Compound"].tolist(),
            "TestCompounds":  df.loc[outer_te_idx, "Compound"].tolist(),
        })

        summary_list.append({
            "Repeat": repeat, "Fold": fold_idx, "FoldID": fold_id,
            "InnerMeanEpoch": int(np.mean(inner_epochs)), "FinalEpoch": final_epoch,
            "SWA_StartEpoch": swa_start, "SWA_NumModels": swa_updates, "Use_SWA": bool(swa_updates > 0),
            "Train_R2": tr_r2, "Train_RMSE": safe_rmse(tr_trues, tr_preds), "Train_Pearson_R2": tr_pr2,
            "Test_R2":  te_r2, "Test_RMSE":  safe_rmse(te_trues, te_preds), "Test_Pearson_R2":  te_pr2,
            "n_train": len(outer_tr_idx), "n_test": len(outer_te_idx),
        })
        pred_list.append(pd.concat([
            pd.DataFrame({"Repeat": repeat, "Fold": fold_idx, "FoldID": fold_id, "Dataset": "Train",
                          "SampleIdx": tr_sidx, "Compound": df.loc[tr_sidx, "Compound"].values,
                          "Observed": tr_trues, "Predicted": tr_preds}),
            pd.DataFrame({"Repeat": repeat, "Fold": fold_idx, "FoldID": fold_id, "Dataset": "Test",
                          "SampleIdx": te_sidx, "Compound": df.loc[te_sidx, "Compound"].values,
                          "Observed": te_trues, "Predicted": te_preds}),
        ], ignore_index=True))

        registry_index[(repeat, fold_idx)] = {
            "Repeat": repeat, "Fold": fold_idx, "FoldID": fold_id,
            "FinalEpoch": final_epoch, "SWA_StartEpoch": swa_start,
            "SWA_NumModels": swa_updates, "Use_SWA": bool(swa_updates > 0),
            "Test_Pearson_R2": te_pr2, "Test_R2": te_r2,
            "ModelPath": model_path, "NormPath": norm_path,
            "ScalerPath": scaler_path, "MetaPath": meta_path,
        }
        if te_r2 > best_test_r2_global:
            best_test_r2_global = te_r2
            best_fold_info = {"repeat": repeat, "fold": fold_idx, "fold_id": fold_id,
                              "epoch": final_epoch, "test_r2": te_r2}
            print(f"  [New best R{repeat}F{fold_idx} R2={te_r2:.4f}]")

        pd.DataFrame(summary_list).to_excel(SUMMARY_PATH, index=False)
        pd.concat(pred_list, ignore_index=True).to_excel(PRED_PATH, index=False)
        pd.DataFrame(sorted(registry_index.values(), key=lambda r: (r["Repeat"], r["Fold"]))).to_excel(REGISTRY_PATH, index=False)
        print(f"  [Checkpoint {len(summary_list)}/{TOTAL_FOLDS}]")

summary_df  = pd.DataFrame(summary_list)
registry_df = pd.DataFrame(sorted(registry_index.values(), key=lambda r: (r["Repeat"], r["Fold"])))
pred_df     = pd.concat(pred_list, ignore_index=True) if pred_list else pd.read_excel(PRED_PATH)
if len(registry_df) != TOTAL_FOLDS:
    raise RuntimeError(f"Expected {TOTAL_FOLDS} fold models, found {len(registry_df)}.")

# -
# STEP 3 - Ensemble construction
# -
print("\n[STEP 3] Building ensemble...")

fold_weights    = normalized_weights(registry_df["Test_Pearson_R2"].values)
registry_df["Weight"] = fold_weights
full_pred_matrix, fold_pred_rows = [], []

for row in registry_df.to_dict("records"):
    preds_f, trues_f, sidx_f = predict_indices_with_artifact(
        row["ModelPath"], row["NormPath"], row["ScalerPath"], list(range(N)), best_params_global, bs
    )
    if not np.array_equal(sidx_f, np.arange(N)):
        order  = np.argsort(sidx_f)
        preds_f, trues_f, sidx_f = preds_f[order], trues_f[order], sidx_f[order]
    full_pred_matrix.append(preds_f)
    fold_pred_rows.append(pd.DataFrame({
        "Source": "FullModel", "Repeat": int(row["Repeat"]), "Fold": int(row["Fold"]),
        "FoldID": int(row["FoldID"]), "Weight": float(row["Weight"]),
        "SampleIdx": sidx_f, "Compound": df.loc[sidx_f, "Compound"].values,
        "Observed": trues_f, "Predicted": preds_f,
    }))

full_pred_matrix   = np.asarray(full_pred_matrix, float)
weighted_full_pred = np.average(full_pred_matrix, axis=0, weights=fold_weights)
rank_full_pred     = weighted_rank_ensemble(full_pred_matrix, fold_weights, target_y)

# Leakage-safe repeated OOF ensemble
test_pred_df = pred_df[pred_df["Dataset"] == "Test"].copy()
repeat_oof_vecs, repeat_records = [], []
for repeat in range(N_REPEATS):
    rep  = test_pred_df[test_pred_df["Repeat"] == repeat].sort_values("SampleIdx")
    if rep["SampleIdx"].nunique() != N:
        raise RuntimeError(f"Repeat {repeat} OOF does not cover all {N} samples.")
    rp, rt = rep["Predicted"].to_numpy(float), rep["Observed"].to_numpy(float)
    repeat_oof_vecs.append(rp)
    repeat_records.append({"Repeat": repeat, "OOF_R2": safe_r2(rt, rp),
                            "OOF_RMSE": safe_rmse(rt, rp), "OOF_Pearson_R2": safe_pearson_r2(rt, rp)})

repeat_oof_matrix  = np.asarray(repeat_oof_vecs, float)
repeat_weights     = normalized_weights([r["OOF_Pearson_R2"] for r in repeat_records])
weighted_oof_pred  = np.average(repeat_oof_matrix, axis=0, weights=repeat_weights)
rank_oof_pred      = weighted_rank_ensemble(repeat_oof_matrix, repeat_weights, target_y)
repeat_metrics_df  = pd.DataFrame(repeat_records)
repeat_metrics_df["Weight"] = repeat_weights

ensemble_pred_df = df[["ValidIndex", "Compound", "logk", "SMILES"]].rename(
    columns={"ValidIndex": "SampleIdx", "logk": "Observed"}
)
ensemble_pred_df["WeightedFull30_Pred"]     = weighted_full_pred
ensemble_pred_df["RankFull30_Pred"]         = rank_full_pred
ensemble_pred_df["WeightedOOF6Repeat_Pred"] = weighted_oof_pred
ensemble_pred_df["RankOOF6Repeat_Pred"]     = rank_oof_pred

ensemble_summary_df = pd.DataFrame([
    metric_row("WeightedFull30",     target_y, weighted_full_pred),
    metric_row("RankFull30",         target_y, rank_full_pred),
    metric_row("WeightedOOF6Repeat", target_y, weighted_oof_pred),
    metric_row("RankOOF6Repeat",     target_y, rank_oof_pred),
])

# -
# STEP 4 - FG Profiling  (detection mode, RDKit SMARTS, rulebook v0.3)
# See fg_profiler.py for SMARTS dictionary and tier definitions.
# -
print(f"\n[STEP 4] FG profiling ({RULEBOOK_VERSION})...")

profiles = [profile_smiles(str(smi)) for smi in ensemble_pred_df["SMILES"]]
n_errors = sum(1 for p in profiles if "error" in p)
if n_errors:
    print(f"  [WARN] {n_errors} SMILES failed RDKit parsing")

# 4A. Per-compound JSON
fg_legend = [{"FG_ID": k, "Name": FG_NAME_MAP[k], "Tier": FG_TIER_MAP[k], "SMARTS": FG_DICT[k][1]}
             for k in sorted(FG_DICT.keys())]

json_records = []
for (_, row), prof in zip(ensemble_pred_df.iterrows(), profiles):
    rec = {
        "Compound":                 row["Compound"],
        "SMILES":                   row["SMILES"],
        "log_kO3_obs":              round(float(row["Observed"]),               4),
        "log_kO3_pred_WeightedOOF": round(float(row["WeightedOOF6Repeat_Pred"]), 4),
        "log_kO3_pred_RankOOF":     round(float(row["RankOOF6Repeat_Pred"]),    4),
        "detected_FGs":             prof["detected_fg_ids"],
        "reactive_FGs":             prof["reactive_fg_ids"],
        "tier_A_count":             prof["tier_counts"]["A"],
        "tier_B_count":             prof["tier_counts"]["B"],
        "tier_C_count":             prof["tier_counts"]["C"],
    }
    if "error" in prof:
        rec["parse_error"] = prof["error"]
    json_records.append(rec)

save_json(FG_PROFILE_JSON_PATH, {
    "rulebook_version": RULEBOOK_VERSION,
    "n_compounds":      len(json_records),
    "FG_TIER_MAP":      {str(k): v for k, v in FG_TIER_MAP.items()},
    "FG_NAME_MAP":      {str(k): v for k, v in FG_NAME_MAP.items()},
    "compounds":        json_records,
})
print(f"  FG profile JSON  -> {FG_PROFILE_JSON_PATH}")

# 4B. Wide FG count table
fg_wide_df = build_fg_wide_df(ensemble_pred_df["Compound"].tolist(), ensemble_pred_df["SMILES"].tolist())
fg_wide_df.insert(2, "Observed",                ensemble_pred_df["Observed"].values)
fg_wide_df.insert(3, "WeightedOOF6Repeat_Pred", ensemble_pred_df["WeightedOOF6Repeat_Pred"].values)
fg_wide_df.insert(4, "RankOOF6Repeat_Pred",     ensemble_pred_df["RankOOF6Repeat_Pred"].values)
fg_wide_df.to_excel(FG_WIDE_XLSX_PATH, index=False)
print(f"  FG wide table    -> {FG_WIDE_XLSX_PATH}")

# 4C. Ensemble Excel: original sheets + FG columns + FG_Legend sheet
ensemble_fg_df = ensemble_pred_df.copy()
ensemble_fg_df["detected_FG_ids"] = [str(p["detected_fg_ids"]) for p in profiles]
ensemble_fg_df["reactive_FG_ids"] = [str(p["reactive_fg_ids"]) for p in profiles]
for tier in "ABCDE":
    ensemble_fg_df[f"tier_{tier}_count"] = [p["tier_counts"][tier] for p in profiles]

with pd.ExcelWriter(ENSEMBLE_PATH) as writer:
    ensemble_fg_df.to_excel(writer,                               sheet_name="SamplePredictions",    index=False)
    fg_wide_df.to_excel(writer,                                   sheet_name="FG_Wide",              index=False)
    pd.DataFrame(fg_legend).to_excel(writer,                      sheet_name="FG_Legend",            index=False)
    registry_df.to_excel(writer,                                  sheet_name="FoldRegistry",         index=False)
    repeat_metrics_df.to_excel(writer,                            sheet_name="RepeatOOFWeights",     index=False)
    pd.concat(fold_pred_rows, ignore_index=True).to_excel(writer, sheet_name="FullModelPredictions", index=False)

ensemble_summary_df.to_excel(ENSEMBLE_SUMMARY_PATH, index=False)
print(f"  Ensemble Excel   -> {ENSEMBLE_PATH}")

# -
# Summary
# -
print("\nEnsemble summary:")
for row in ensemble_summary_df.to_dict("records"):
    print(f"  {row['Ensemble']:25s} R2={row['R2']:.4f}  RMSE={row['RMSE']:.4f}  PR2={row['Pearson_R2']:.4f}")

print(f"\n{'='*70}")
print("Done. GINE_ImplicitH_Kekule_Multi_v4")
print(f"{'='*70}")
print(f"30-fold: Train R2 {summary_df.Train_R2.mean():.3f}+/-{summary_df.Train_R2.std():.3f} | "
      f"Test R2 {summary_df.Test_R2.mean():.3f}+/-{summary_df.Test_R2.std():.3f}")
print(f"Best fold: R{best_fold_info['repeat']}F{best_fold_info['fold']}  "
      f"Test R2={best_fold_info['test_r2']:.4f}  epoch={best_fold_info['epoch']}")
print(f"FG outputs -> {FG_RESULTS_DIR}")

# - Auto-append metrics row to results/experiments.csv -
sys.path.insert(0, os.path.join(ROOT_DIR, "utils"))
from experiment_tracker import track  # noqa: E402
track(__file__, RESULTS_DIR, FG_RESULTS_DIR)
