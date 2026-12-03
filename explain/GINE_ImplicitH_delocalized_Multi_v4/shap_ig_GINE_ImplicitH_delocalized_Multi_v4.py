"""
shap_ig_GINE_ImplicitH_delocalized_Multi_v4.py
==============================================
GradientSHAP and Integrated Gradients analysis for
GINE_ImplicitH_delocalized_Multi_v4.

References adapted from:
  - Benchmark/GINE/ImplicitH_delocalized/Multi/shap_v4_28_peratom.py
  - Multimodal/v4_23/ig_v4_23.py
  - Multimodal/v4_23/ig_v4_23_ensemble_peratom.py

The script is self-contained on purpose. Importing the training script would
rerun training, so the data/model helpers are mirrored here with v4 paths and
v4 feature dimensions.

Outputs under:
  results_GINE_ImplicitH_delocalized_Multi_v4/
    shap_results/
      shap_values_oof_GINE_ImplicitH_delocalized_Multi_v4.xlsx
      shap_values_full_GINE_ImplicitH_delocalized_Multi_v4.xlsx
      shap_peratom_oof_GINE_ImplicitH_delocalized_Multi_v4.pkl
      shap_peratom_full_GINE_ImplicitH_delocalized_Multi_v4.pkl
    ig_results/
      ig_values_oof_GINE_ImplicitH_delocalized_Multi_v4.xlsx
      ig_values_full_GINE_ImplicitH_delocalized_Multi_v4.xlsx
      ig_peratom_oof_GINE_ImplicitH_delocalized_Multi_v4.pkl
      ig_peratom_full_GINE_ImplicitH_delocalized_Multi_v4.pkl
"""

# --- repository paths --------------------------------------------------------
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
from project_paths import REPO_ROOT, RESULTS_ROOT, FULLDATASET_V4_XLSX, model_dir  # noqa: E402,F401
_sys.path.insert(0, str(model_dir("GINE_ImplicitH_delocalized_Multi_v4")))  # mol_features_GINE_ImplicitH_delocalized_Multi_v4
# -----------------------------------------------------------------------------
import argparse
import glob
import json
import os
import pickle
import re
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import GINEConv, global_max_pool, global_mean_pool

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = str(REPO_ROOT)
for _p in [ROOT_DIR, BASE_DIR]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from project_paths import (  # noqa: E402
    DATASET2_V3_ASSET_MANIFEST_XLSX,
    DATASET2_V3_FUKUI_BY_INDEX_PKL,
    DATASET2_V3_SDF_DIR,
    FULLDATASET_V4_XLSX,
    HOMO_DATASET2_V3_BY_INDEX_PKL,
    HOMO_GLOBAL_PKL,
)
from utils.common import (  # noqa: E402
    load_norm_params_json,
    load_tab_scaler_json,
    normalize_node_features,
    safe_name,
    scale_tabular_with_minmax,
)
from mol_features_GINE_ImplicitH_delocalized_Multi_v4 import (  # noqa: E402
    ATOMIC_FEATURE_NAMES,
    TABULAR_FEATURE_NAMES_V23,
    compute_tabular_features_v23,
    get_atom_features_raw,
    read_sdf_graph,
)


# Paths and constants
MODEL_TAG = "GINE_ImplicitH_delocalized_Multi_v4"
MODEL_PREFIX = "GINE_ImplicitH_delocalized_Multi_v4"

RESULTS_DIR = os.path.join(str(RESULTS_ROOT), "results_GINE_ImplicitH_delocalized_Multi_v4")
MODEL_DIR = os.path.join(RESULTS_DIR, "fold_models")
NORM_DIR = os.path.join(RESULTS_DIR, "fold_norms")
SCALER_DIR = os.path.join(RESULTS_DIR, "fold_scalers")
META_DIR = os.path.join(RESULTS_DIR, "fold_meta")

FG_DIR = os.path.join(str(RESULTS_ROOT), "results_GINE_ImplicitH_delocalized_Multi_v4_FGs")
FG_JSON_PATH = os.path.join(FG_DIR, "FG_Profile_per_compound.json")
FG_ENSEMBLE_XL = os.path.join(FG_DIR, "CrossValidation_Ensemble_Predictions.xlsx")

SHAP_RESULTS_DIR = os.path.join(RESULTS_DIR, "shap_results")
SHAP_RAW_DIR = os.path.join(SHAP_RESULTS_DIR, "shap_raw_peratom")
IG_RESULTS_DIR = os.path.join(RESULTS_DIR, "ig_results")
IG_RAW_DIR = os.path.join(IG_RESULTS_DIR, "ig_raw_peratom")

N_REPEATS = 6
N_FOLDS = 5
EDGE_DIM = 4
TAB_DIM = 9
NODE_DIM = 19

NODE_FEATURE_NAMES = ATOMIC_FEATURE_NAMES
EDGE_FEATURE_NAMES = [
    "Bond Order (norm)",
    "Is Conjugated",
    "Ring Size (norm)",
    "E/Z Flag",
]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run GradientSHAP and/or IG for GINE ImplicitH delocalized Multi v4."
    )
    parser.add_argument(
        "--analysis",
        choices=["shap", "ig", "both"],
        default="both",
        help="Which analysis to run.",
    )
    parser.add_argument(
        "--n-baselines",
        type=int,
        default=50,
        help="Number of baselines for GradientSHAP.",
    )
    parser.add_argument(
        "--ig-steps",
        type=int,
        default=50,
        help="Number of Riemann steps for Integrated Gradients.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for GradientSHAP baseline sampling.",
    )
    parser.add_argument(
        "--max-compounds",
        type=int,
        default=None,
        help="Optional smoke-test limit. Aggregated outputs are written for this subset only.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute raw per-model caches even when pkl cache files exist.",
    )
    return parser.parse_args()


def resolve_sdf_path(compound_name, dataset_idx):
    candidates = [str(compound_name).strip()]
    base_name = re.sub(
        r"\s*\((anion|cation|protonated|deprotonated|monoanion|dianion)\)\s*$",
        "",
        candidates[0],
        flags=re.IGNORECASE,
    )
    if base_name != candidates[0]:
        candidates.append(base_name)
    for name in candidates:
        sdf_path = os.path.join(str(DATASET2_V3_SDF_DIR), f"{safe_name(name)}_{dataset_idx}.sdf")
        if os.path.exists(sdf_path):
            return sdf_path
    return os.path.join(str(DATASET2_V3_SDF_DIR), f"{safe_name(candidates[0])}_{dataset_idx}.sdf")


def load_raw_inputs(max_compounds=None):
    print("Loading Fukui/HOMO payloads...")
    with open(str(DATASET2_V3_FUKUI_BY_INDEX_PKL), "rb") as f:
        fukui_dict = pickle.load(f)
    with open(str(HOMO_GLOBAL_PKL), "rb") as f:
        homo_dict = pickle.load(f)

    homo_by_index = {}
    if HOMO_DATASET2_V3_BY_INDEX_PKL.exists():
        with open(str(HOMO_DATASET2_V3_BY_INDEX_PKL), "rb") as f:
            homo_by_index = pickle.load(f)
    homo_norm_dict = {safe_name(k).lower(): float(v) for k, v in homo_dict.items()}

    df_raw = pd.read_excel(str(FULLDATASET_V4_XLSX), sheet_name="Sheet1")
    df_raw = df_raw[["Compound", "logk", "SMILES"]].dropna(subset=["logk", "SMILES"]).reset_index(drop=True)
    manifest = pd.read_excel(str(DATASET2_V3_ASSET_MANIFEST_XLSX))
    df_raw["DatasetIdx"] = df_raw["SMILES"].map(
        manifest.set_index("SMILES")["DatasetIdx"].to_dict()
    ).astype(int)

    print("Building v4 graphs + tabular features...")
    adjacency_raw_list, atom_features_raw_list, tabular_raw_list, valid_mask = [], [], [], []
    skipped_fukui = skipped_homo = 0

    for i, row in df_raw.iterrows():
        cname = str(row["Compound"])
        dataset_idx = int(row["DatasetIdx"])
        sdf_path = resolve_sdf_path(cname, dataset_idx)
        if not os.path.exists(sdf_path) or dataset_idx not in fukui_dict:
            skipped_fukui += 1
            continue

        homo_value = None
        if dataset_idx in homo_by_index:
            homo_value = float(homo_by_index[dataset_idx])
        elif cname in homo_dict:
            homo_value = float(homo_dict[cname])
        else:
            homo_value = homo_norm_dict.get(safe_name(cname).lower())
        if homo_value is None:
            skipped_homo += 1
            continue

        try:
            atom_nums, ei_list, ef_list, mol_ob = read_sdf_graph(sdf_path)
            feat_raw = get_atom_features_raw(atom_nums, mol_ob, fukui_dict[dataset_idx], sdf_path)
            tab_feat = compute_tabular_features_v23(row["SMILES"], float(homo_value), fukui_dict[dataset_idx])
            if len(atom_nums) > 0 and feat_raw.shape[0] == len(atom_nums):
                adjacency_raw_list.append((ei_list, ef_list))
                atom_features_raw_list.append(feat_raw)
                tabular_raw_list.append(tab_feat)
                valid_mask.append(i)
        except Exception as exc:
            print(f"  [SKIP] {cname}: {exc}")

    df = df_raw.loc[valid_mask].reset_index(drop=True)
    target_y = df["logk"].values.astype(np.float32)

    if max_compounds is not None:
        max_compounds = int(max_compounds)
        df = df.iloc[:max_compounds].reset_index(drop=True)
        target_y = target_y[:max_compounds]
        adjacency_raw_list = adjacency_raw_list[:max_compounds]
        atom_features_raw_list = atom_features_raw_list[:max_compounds]
        tabular_raw_list = tabular_raw_list[:max_compounds]

    print(
        f"Graphs built: {len(df)} | node_dim={atom_features_raw_list[0].shape[1]} "
        f"| skipped_fukui_or_sdf={skipped_fukui} skipped_homo={skipped_homo}"
    )
    if atom_features_raw_list[0].shape[1] != NODE_DIM:
        raise RuntimeError(f"Expected NODE_DIM={NODE_DIM}, got {atom_features_raw_list[0].shape[1]}")
    return df, target_y, adjacency_raw_list, atom_features_raw_list, tabular_raw_list


def make_gine_mlp(hidden_dim):
    return nn.Sequential(
        nn.Linear(hidden_dim, hidden_dim),
        nn.ReLU(),
        nn.Dropout(0.0),
        nn.Linear(hidden_dim, hidden_dim),
    )


class EdgeGIN_v417(nn.Module):
    def __init__(self, node_dim, edge_dim, conv_dims, tab_dim, hidden_dims, dropout):
        super().__init__()
        self.node_encoder = nn.Linear(node_dim, conv_dims[0])
        self.conv1 = GINEConv(make_gine_mlp(conv_dims[0]), eps=0.0, train_eps=True, edge_dim=edge_dim)
        self.bridge = nn.Linear(conv_dims[0], conv_dims[1])
        self.conv2 = GINEConv(make_gine_mlp(conv_dims[1]), eps=0.0, train_eps=True, edge_dim=edge_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(conv_dims[1] * 2 + tab_dim, hidden_dims[0])
        self.fc2 = nn.Linear(hidden_dims[0], hidden_dims[1])
        self.fc_out = nn.Linear(hidden_dims[1], 1)

    def forward(self, x, edge_index, edge_attr, batch, tabular):
        x = F.relu(self.conv1(self.node_encoder(x), edge_index, edge_attr))
        x = self.dropout(x)
        x = F.relu(self.conv2(self.bridge(x), edge_index, edge_attr))
        x = torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch), tabular], dim=-1)
        x = self.dropout(F.relu(self.fc1(x)))
        return self.fc_out(F.relu(self.fc2(x))).squeeze(-1)


def load_model(r, f):
    pth_files = sorted(glob.glob(os.path.join(MODEL_DIR, f"{MODEL_PREFIX}_R{r}F{f}_epoch*_swa.pth")))
    if not pth_files:
        pth_files = sorted(glob.glob(os.path.join(MODEL_DIR, f"{MODEL_PREFIX}_R{r}F{f}_epoch*.pth")))
    if not pth_files:
        raise FileNotFoundError(f"No model pth for R{r}F{f} in {MODEL_DIR}")
    sd = torch.load(pth_files[0], map_location=device, weights_only=False)
    c1 = sd["node_encoder.weight"].shape[0]
    c2 = sd["bridge.weight"].shape[0]
    h1 = sd["fc1.weight"].shape[0]
    h2 = sd["fc2.weight"].shape[0]
    model = EdgeGIN_v417(NODE_DIM, EDGE_DIM, [c1, c2], TAB_DIM, [h1, h2], dropout=0.0).to(device)
    model.load_state_dict(sd)
    model.eval()
    return model


def load_norm_scaler(r, f):
    norm_params = load_norm_params_json(os.path.join(NORM_DIR, f"norm_params_R{r}F{f}.json"))
    tab_min, tab_max = load_tab_scaler_json(os.path.join(SCALER_DIR, f"tab_scaler_R{r}F{f}.json"))
    return norm_params, tab_min, tab_max


def make_data(mol_idx, adjacency_raw_list, atom_features_list, tabular_scaled, target_y):
    ei_list, ef_list = adjacency_raw_list[mol_idx]
    if len(ei_list) == 0:
        ei_t = torch.zeros((2, 1), dtype=torch.long)
        ea_t = torch.zeros((1, EDGE_DIM), dtype=torch.float32)
    else:
        ei_t = torch.tensor(ei_list, dtype=torch.long).t().contiguous()
        ea_t = torch.tensor(ef_list, dtype=torch.float32)
    x_t = torch.tensor(atom_features_list[mol_idx], dtype=torch.float32)
    tab_t = torch.tensor(tabular_scaled[mol_idx], dtype=torch.float32).unsqueeze(0)
    data = Data(
        x=x_t,
        edge_index=ei_t,
        edge_attr=ea_t,
        y=torch.tensor(target_y[mol_idx], dtype=torch.float32),
    )
    data.batch = torch.zeros(x_t.size(0), dtype=torch.long)
    data.tabular = tab_t
    return data


def build_edge_pool(adjacency_raw_list):
    all_edges, edge_owner = [], []
    for ci, (_, ef_list) in enumerate(adjacency_raw_list):
        if len(ef_list) == 0:
            continue
        arr = np.asarray(ef_list, dtype=np.float32)
        all_edges.append(arr)
        edge_owner.append(np.full(arr.shape[0], ci, dtype=np.int32))
    if not all_edges:
        return np.zeros((1, EDGE_DIM), dtype=np.float32), np.zeros((1,), dtype=np.int32)
    return np.vstack(all_edges), np.concatenate(edge_owner)


def load_test_membership(r, f, n_compounds):
    meta_path = os.path.join(META_DIR, f"fold_meta_R{r}F{f}.json")
    with open(meta_path) as fp:
        meta = json.load(fp)
    train_indices = [i for i in meta["TrainIndices"] if i < n_compounds]
    test_indices = [i for i in meta["TestIndices"] if i < n_compounds]
    return train_indices, test_indices


def grad_shap_node_full(data, model, baseline_atom_pool, n_baselines, rng):
    x_act = data.x.clone().to(device)
    ea = data.edge_attr.clone().to(device)
    ei = data.edge_index.to(device)
    b = data.batch.to(device)
    tab = data.tabular.clone().to(device)
    attr_sum = torch.zeros_like(x_act)

    for _ in range(n_baselines):
        idx = rng.integers(0, baseline_atom_pool.shape[0], size=x_act.size(0))
        baseline = torch.from_numpy(baseline_atom_pool[idx]).to(device).float()
        alpha = float(rng.uniform(0.0, 1.0))
        xi = (baseline + alpha * (x_act - baseline)).detach().requires_grad_(True)
        model.zero_grad()
        model(xi, ei, ea, b, tab).backward()
        attr_sum += (x_act - baseline) * xi.grad.detach()

    attr = (attr_sum / n_baselines).cpu().numpy()
    return attr.sum(axis=0), attr.sum(axis=1)


def grad_shap_edge_full(data, model, baseline_edge_pool, n_baselines, rng):
    x = data.x.clone().to(device)
    ea_act = data.edge_attr.clone().to(device)
    ei = data.edge_index.to(device)
    b = data.batch.to(device)
    tab = data.tabular.clone().to(device)
    attr_sum = torch.zeros_like(ea_act)

    for _ in range(n_baselines):
        idx = rng.integers(0, baseline_edge_pool.shape[0], size=ea_act.size(0))
        baseline = torch.from_numpy(baseline_edge_pool[idx]).to(device).float()
        alpha = float(rng.uniform(0.0, 1.0))
        eai = (baseline + alpha * (ea_act - baseline)).detach().requires_grad_(True)
        model.zero_grad()
        model(x, ei, eai, b, tab).backward()
        attr_sum += (ea_act - baseline) * eai.grad.detach()

    attr = (attr_sum / n_baselines).cpu().numpy()
    return attr.sum(axis=0) / 2.0, attr.sum(axis=1) / 2.0


def grad_shap_tab_full(data, model, baseline_tab_pool, n_baselines, rng):
    x = data.x.clone().to(device)
    ea = data.edge_attr.clone().to(device)
    ei = data.edge_index.to(device)
    b = data.batch.to(device)
    tab_act = data.tabular.clone().to(device)
    attr_sum = torch.zeros_like(tab_act)

    for _ in range(n_baselines):
        idx = rng.integers(0, baseline_tab_pool.shape[0])
        baseline = torch.from_numpy(baseline_tab_pool[idx]).to(device).float().unsqueeze(0)
        alpha = float(rng.uniform(0.0, 1.0))
        ti = (baseline + alpha * (tab_act - baseline)).detach().requires_grad_(True)
        model.zero_grad()
        model(x, ei, ea, b, ti).backward()
        attr_sum += (tab_act - baseline) * ti.grad.detach()

    return (attr_sum / n_baselines).cpu().numpy().squeeze()


def ig_node_full(data, model, n_steps, baseline_mean):
    x_act = data.x.clone().to(device)
    ea = data.edge_attr.clone().to(device)
    ei = data.edge_index.to(device)
    b = data.batch.to(device)
    tab = data.tabular.clone().to(device)

    # Broadcast baseline (NODE_DIM,) -> (n_atoms, NODE_DIM)
    baseline = torch.from_numpy(baseline_mean).to(device).float()
    baseline = baseline.unsqueeze(0).expand_as(x_act).contiguous()

    grad_sum = torch.zeros_like(x_act)
    for alpha in torch.linspace(0, 1, n_steps + 1, device=device)[1:]:
        xi = (baseline + alpha * (x_act - baseline)).detach().requires_grad_(True)
        model.zero_grad()
        model(xi, ei, ea, b, tab).backward()
        grad_sum += xi.grad.detach()

    attr = ((x_act - baseline) * (grad_sum / n_steps)).cpu().numpy()
    return attr.sum(axis=0), attr.sum(axis=1)


def ig_edge_full(data, model, n_steps, baseline_mean):
    x = data.x.clone().to(device)
    ea_act = data.edge_attr.clone().to(device)
    ei = data.edge_index.to(device)
    b = data.batch.to(device)
    tab = data.tabular.clone().to(device)

    # Broadcast baseline (EDGE_DIM,) -> (n_edges, EDGE_DIM)
    baseline = torch.from_numpy(baseline_mean).to(device).float()
    baseline = baseline.unsqueeze(0).expand_as(ea_act).contiguous()

    grad_sum = torch.zeros_like(ea_act)
    for alpha in torch.linspace(0, 1, n_steps + 1, device=device)[1:]:
        eai = (baseline + alpha * (ea_act - baseline)).detach().requires_grad_(True)
        model.zero_grad()
        model(x, ei, eai, b, tab).backward()
        grad_sum += eai.grad.detach()

    attr = ((ea_act - baseline) * (grad_sum / n_steps)).cpu().numpy()
    return attr.sum(axis=0) / 2.0, attr.sum(axis=1) / 2.0


def ig_tab_full(data, model, n_steps, baseline_mean):
    x = data.x.clone().to(device)
    ea = data.edge_attr.clone().to(device)
    ei = data.edge_index.to(device)
    b = data.batch.to(device)
    tab_act = data.tabular.clone().to(device)

    # Broadcast baseline (TAB_DIM,) -> (1, TAB_DIM)
    baseline = torch.from_numpy(baseline_mean).to(device).float().unsqueeze(0)
    baseline = baseline.expand_as(tab_act).contiguous()

    grad_sum = torch.zeros_like(tab_act)
    for alpha in torch.linspace(0, 1, n_steps + 1, device=device)[1:]:
        ti = (baseline + alpha * (tab_act - baseline)).detach().requires_grad_(True)
        model.zero_grad()
        model(x, ei, ea, b, ti).backward()
        grad_sum += ti.grad.detach()

    return ((tab_act - baseline) * (grad_sum / n_steps)).cpu().numpy().squeeze()


def init_arrays(n_models, n_compounds):
    return {
        "node_attr": np.zeros((n_models, n_compounds, NODE_DIM), dtype=np.float32),
        "edge_attr": np.zeros((n_models, n_compounds, EDGE_DIM), dtype=np.float32),
        "tab_attr": np.zeros((n_models, n_compounds, TAB_DIM), dtype=np.float32),
        "node_fv": np.zeros((n_models, n_compounds, NODE_DIM), dtype=np.float32),
        "edge_fv": np.zeros((n_models, n_compounds, EDGE_DIM), dtype=np.float32),
        "tab_fv": np.zeros((n_models, n_compounds, TAB_DIM), dtype=np.float32),
        "test_membership": np.zeros((n_models, n_compounds), dtype=bool),
        "node_peratom": [[None] * n_compounds for _ in range(n_models)],
        "edge_peratom": [[None] * n_compounds for _ in range(n_models)],
    }


def compute_per_model_attributions(
    method,
    df,
    target_y,
    adjacency_raw_list,
    atom_features_raw_list,
    tabular_raw_list,
    raw_dir,
    force,
    n_baselines,
    ig_steps,
    seed,
):
    os.makedirs(raw_dir, exist_ok=True)
    n_compounds = len(df)
    n_models = N_REPEATS * N_FOLDS
    arrays = init_arrays(n_models, n_compounds)
    all_edges_arr, edge_owner_arr = build_edge_pool(adjacency_raw_list)

    print(f"\nStarting {method.upper()} loop: {n_models} models x {n_compounds} compounds")
    for r in range(N_REPEATS):
        for f in range(N_FOLDS):
            model_idx = r * N_FOLDS + f
            pkl_path = os.path.join(raw_dir, f"model_R{r}F{f}.pkl")

            if os.path.exists(pkl_path) and not force:
                print(f"R{r}F{f} ({model_idx + 1}/{n_models}): checking cached attributions...")
                with open(pkl_path, "rb") as fp:
                    cached = pickle.load(fp)
                cache_ok = (
                    cached.get("node_attr", np.empty((0,))).shape == (n_compounds, NODE_DIM)
                    and cached.get("edge_attr", np.empty((0,))).shape == (n_compounds, EDGE_DIM)
                    and cached.get("tab_attr", np.empty((0,))).shape == (n_compounds, TAB_DIM)
                    and len(cached.get("node_peratom", [])) == n_compounds
                    and len(cached.get("edge_peratom", [])) == n_compounds
                )
                if cache_ok:
                    print("  cache shape matches; loading.")
                    for key in ["node_attr", "edge_attr", "tab_attr", "node_fv", "edge_fv", "tab_fv", "test_membership"]:
                        arrays[key][model_idx] = cached[key]
                    arrays["node_peratom"][model_idx] = cached["node_peratom"]
                    arrays["edge_peratom"][model_idx] = cached["edge_peratom"]
                    continue
                print("  cache shape differs from current dataset; recomputing this model.")

            t0 = time.time()
            train_indices, test_indices = load_test_membership(r, f, n_compounds)
            arrays["test_membership"][model_idx, test_indices] = True

            model = load_model(r, f)
            norm_params, tab_min, tab_max = load_norm_scaler(r, f)
            atom_feats = [normalize_node_features(feat, norm_params) for feat in atom_features_raw_list]
            tab_scaled = np.array(
                [scale_tabular_with_minmax(t, tab_min, tab_max) for t in tabular_raw_list],
                dtype=np.float32,
            )

            # Baseline pools are needed by both methods: SHAP samples from them,
            # IG uses their per-feature means as the integration baseline.
            atom_pool = np.vstack([atom_feats[i] for i in train_indices if atom_feats[i].shape[0] > 0]).astype(np.float32)
            edge_mask = np.isin(edge_owner_arr, train_indices)
            edge_pool = all_edges_arr[edge_mask].astype(np.float32)
            if edge_pool.shape[0] == 0:
                edge_pool = np.zeros((1, EDGE_DIM), dtype=np.float32)
            tab_pool = tab_scaled[train_indices].astype(np.float32)

            atom_baseline_mean = atom_pool.mean(axis=0).astype(np.float32)
            edge_baseline_mean = edge_pool.mean(axis=0).astype(np.float32)
            tab_baseline_mean  = tab_pool.mean(axis=0).astype(np.float32)

            if method == "shap":
                rng = np.random.default_rng(seed + model_idx)
                print(
                    f"R{r}F{f} ({model_idx + 1}/{n_models}): SHAP baselines "
                    f"{atom_pool.shape[0]} atoms, {edge_pool.shape[0]} edges, {tab_pool.shape[0]} compounds"
                )
            else:
                rng = None
                print(f"R{r}F{f} ({model_idx + 1}/{n_models}): IG steps={ig_steps}")

            for c in range(n_compounds):
                data = make_data(c, adjacency_raw_list, atom_feats, tab_scaled, target_y)

                if method == "shap":
                    feat_node, peratom = grad_shap_node_full(data, model, atom_pool, n_baselines, rng)
                    feat_edge, peredge = grad_shap_edge_full(data, model, edge_pool, n_baselines, rng)
                    tab_attr = grad_shap_tab_full(data, model, tab_pool, n_baselines, rng)
                else:
                    feat_node, peratom = ig_node_full(data, model, ig_steps, atom_baseline_mean)
                    feat_edge, peredge = ig_edge_full(data, model, ig_steps, edge_baseline_mean)
                    tab_attr = ig_tab_full(data, model, ig_steps, tab_baseline_mean)

                arrays["node_attr"][model_idx, c] = feat_node
                arrays["edge_attr"][model_idx, c] = feat_edge
                arrays["tab_attr"][model_idx, c] = tab_attr
                arrays["node_peratom"][model_idx][c] = peratom
                arrays["edge_peratom"][model_idx][c] = peredge
                arrays["node_fv"][model_idx, c] = atom_feats[c].mean(axis=0)
                arrays["edge_fv"][model_idx, c] = (
                    data.edge_attr.numpy().mean(axis=0)
                    if data.edge_attr.size(0) > 0
                    else np.zeros(EDGE_DIM, dtype=np.float32)
                )
                arrays["tab_fv"][model_idx, c] = tab_scaled[c]

                if (c + 1) % 50 == 0:
                    elapsed = time.time() - t0
                    eta = elapsed / (c + 1) * (n_compounds - c - 1)
                    print(f"  {c + 1}/{n_compounds} elapsed={elapsed:.0f}s eta_fold={eta:.0f}s")

            payload = {
                "node_attr": arrays["node_attr"][model_idx],
                "edge_attr": arrays["edge_attr"][model_idx],
                "tab_attr": arrays["tab_attr"][model_idx],
                "node_fv": arrays["node_fv"][model_idx],
                "edge_fv": arrays["edge_fv"][model_idx],
                "tab_fv": arrays["tab_fv"][model_idx],
                "test_membership": arrays["test_membership"][model_idx],
                "node_peratom": arrays["node_peratom"][model_idx],
                "edge_peratom": arrays["edge_peratom"][model_idx],
            }
            with open(pkl_path, "wb") as fp:
                pickle.dump(payload, fp, protocol=4)
            print(f"  -> R{r}F{f} done in {time.time() - t0:.0f}s (saved {pkl_path})")

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return arrays


def fg_classes_for_samples(df):
    if not os.path.exists(FG_JSON_PATH) or not os.path.exists(FG_ENSEMBLE_XL):
        print("FG artifacts not found; FG_class will be set to Unknown.")
        return ["Unknown"] * len(df)

    with open(FG_JSON_PATH) as fp:
        fg_payload = json.load(fp)
    fg_tier_map = {int(k): v for k, v in fg_payload["FG_TIER_MAP"].items()}
    sample_df = pd.read_excel(FG_ENSEMBLE_XL, sheet_name="SamplePredictions")
    fg_by_sidx = {
        int(s): c for s, c in zip(sample_df["SampleIdx"].values, fg_payload["compounds"])
    }

    reactive_tiers = {"A", "B", "C"}
    higher_than_eh = {1, 2, 3, 4, 5, 6, 12, 13, 23, 25}
    eh_fgs = {9, 14, 24, 26, 30}   # 30 = Pyrrole_like (rulebook v0.4)

    def get_fg_class(detected_fgs):
        reactive = [fg for fg in detected_fgs if fg_tier_map.get(fg) in reactive_tiers]
        all_det = set(detected_fgs)
        has_phenol = bool({1, 2} & set(reactive))
        has_arylamine = bool({3, 4, 23} & set(reactive))
        has_alkylamine = bool({5, 6} & set(reactive))
        has_aryl_ether = 25 in all_det
        has_al_s = bool({12, 13} & set(reactive))
        has_alkene = 15 in all_det
        has_eh = bool(eh_fgs & all_det) and not bool(higher_than_eh & all_det)
        if not reactive and not has_aryl_ether and not has_alkene and not has_eh:
            return "Others"
        if has_phenol and has_arylamine:
            return "Phenol + Arylamine"
        if has_phenol:
            return "Phenol/Phenoxide"
        if has_arylamine:
            return "Arylamine"
        if has_alkylamine:
            return "Alkylamine"
        if has_aryl_ether:
            return "Aryl Ether"
        if has_al_s:
            return "Aliphatic S"
        if has_alkene:
            return "Alkene"
        if has_eh:
            return "Heteroaromatic"
        return "Others"

    classes = []
    for c in range(len(df)):
        payload = fg_by_sidx.get(c, {})
        classes.append(get_fg_class(payload.get("detected_FGs", [])))
    return classes


def aggregate_attributions(arrays):
    n_models, n_compounds = arrays["test_membership"].shape
    out = {
        "oof_node": np.zeros((n_compounds, NODE_DIM), dtype=np.float32),
        "oof_edge": np.zeros((n_compounds, EDGE_DIM), dtype=np.float32),
        "oof_tab": np.zeros((n_compounds, TAB_DIM), dtype=np.float32),
        "oof_node_fv": np.zeros((n_compounds, NODE_DIM), dtype=np.float32),
        "oof_edge_fv": np.zeros((n_compounds, EDGE_DIM), dtype=np.float32),
        "oof_tab_fv": np.zeros((n_compounds, TAB_DIM), dtype=np.float32),
        "oof_node_peratom": [None] * n_compounds,
        "oof_edge_peratom": [None] * n_compounds,
        "full_node_peratom": [None] * n_compounds,
        "full_edge_peratom": [None] * n_compounds,
    }

    for c in range(n_compounds):
        oof_models = np.where(arrays["test_membership"][:, c])[0]
        if len(oof_models) == 0:
            raise RuntimeError(f"Compound {c} has no OOF models.")
        out["oof_node"][c] = arrays["node_attr"][oof_models, c].mean(axis=0)
        out["oof_edge"][c] = arrays["edge_attr"][oof_models, c].mean(axis=0)
        out["oof_tab"][c] = arrays["tab_attr"][oof_models, c].mean(axis=0)
        out["oof_node_fv"][c] = arrays["node_fv"][oof_models, c].mean(axis=0)
        out["oof_edge_fv"][c] = arrays["edge_fv"][oof_models, c].mean(axis=0)
        out["oof_tab_fv"][c] = arrays["tab_fv"][oof_models, c].mean(axis=0)
        out["oof_node_peratom"][c] = np.stack([arrays["node_peratom"][m][c] for m in oof_models]).mean(axis=0)
        out["oof_edge_peratom"][c] = np.stack([arrays["edge_peratom"][m][c] for m in oof_models]).mean(axis=0)
        out["full_node_peratom"][c] = np.stack(
            [arrays["node_peratom"][m][c] for m in range(n_models)]
        ).mean(axis=0)
        out["full_edge_peratom"][c] = np.stack(
            [arrays["edge_peratom"][m][c] for m in range(n_models)]
        ).mean(axis=0)

    out["full_node"] = arrays["node_attr"].mean(axis=0)
    out["full_edge"] = arrays["edge_attr"].mean(axis=0)
    out["full_tab"] = arrays["tab_attr"].mean(axis=0)
    out["full_node_fv"] = arrays["node_fv"].mean(axis=0)
    out["full_edge_fv"] = arrays["edge_fv"].mean(axis=0)
    out["full_tab_fv"] = arrays["tab_fv"].mean(axis=0)
    return out


def build_dataframe(df, target_y, fg_classes, node_attr, edge_attr, tab_attr, node_fv, edge_fv, tab_fv, prefix):
    rows = []
    for c in range(len(df)):
        rec = {
            "SampleIdx": int(c),
            "Compound": str(df.loc[c, "Compound"]),
            "Observed": float(target_y[c]),
            "FG_class": fg_classes[c],
        }
        rec.update({f"node_{prefix}_{n}": float(v) for n, v in zip(NODE_FEATURE_NAMES, node_attr[c])})
        rec.update({f"edge_{prefix}_{n}": float(v) for n, v in zip(EDGE_FEATURE_NAMES, edge_attr[c])})
        rec.update({f"tab_{prefix}_{n}": float(v) for n, v in zip(TABULAR_FEATURE_NAMES_V23, tab_attr[c])})
        rec.update({f"node_fv_{n}": float(v) for n, v in zip(NODE_FEATURE_NAMES, node_fv[c])})
        rec.update({f"edge_fv_{n}": float(v) for n, v in zip(EDGE_FEATURE_NAMES, edge_fv[c])})
        rec.update({f"tab_fv_{n}": float(v) for n, v in zip(TABULAR_FEATURE_NAMES_V23, tab_fv[c])})
        rows.append(rec)
    return pd.DataFrame(rows)


def save_feature_xlsx(out_path, df_full, prefix):
    node_cols = [f"node_{prefix}_{n}" for n in NODE_FEATURE_NAMES]
    edge_cols = [f"edge_{prefix}_{n}" for n in EDGE_FEATURE_NAMES]
    tab_cols = [f"tab_{prefix}_{n}" for n in TABULAR_FEATURE_NAMES_V23]
    node_fv_cols = [f"node_fv_{n}" for n in NODE_FEATURE_NAMES]
    edge_fv_cols = [f"edge_fv_{n}" for n in EDGE_FEATURE_NAMES]
    tab_fv_cols = [f"tab_fv_{n}" for n in TABULAR_FEATURE_NAMES_V23]
    meta = ["SampleIdx", "Compound", "Observed", "FG_class"]

    summary_rows = []
    for scope, cols, names in [
        ("node", node_cols, NODE_FEATURE_NAMES),
        ("edge", edge_cols, EDGE_FEATURE_NAMES),
        ("tab", tab_cols, TABULAR_FEATURE_NAMES_V23),
    ]:
        vals = df_full[cols].values
        for name, mean_abs, mean_signed in zip(names, np.abs(vals).mean(axis=0), vals.mean(axis=0)):
            summary_rows.append(
                {
                    "Scope": scope,
                    "Feature": name,
                    f"mean_abs_{prefix}": float(mean_abs),
                    f"mean_signed_{prefix}": float(mean_signed),
                }
            )

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        df_full[meta + node_cols].to_excel(writer, sheet_name=f"Node_{prefix}", index=False)
        df_full[meta + edge_cols].to_excel(writer, sheet_name=f"Edge_{prefix}", index=False)
        df_full[meta + tab_cols].to_excel(writer, sheet_name=f"Tabular_{prefix}", index=False)
        df_full[meta + node_fv_cols].to_excel(writer, sheet_name="Node_FeatVal", index=False)
        df_full[meta + edge_fv_cols].to_excel(writer, sheet_name="Edge_FeatVal", index=False)
        df_full[meta + tab_fv_cols].to_excel(writer, sheet_name="Tab_FeatVal", index=False)
        pd.DataFrame(summary_rows).to_excel(writer, sheet_name="Summary", index=False)
    print(f"Saved: {out_path}")


def save_peratom_pkl(out_path, df, adjacency_raw_list, atom_features_raw_list, node_peratom, edge_peratom):
    meta_list = []
    for c in range(len(df)):
        ei_list, _ = adjacency_raw_list[c]
        meta_list.append(
            {
                "SampleIdx": int(c),
                "Compound": str(df.loc[c, "Compound"]),
                "n_atoms": int(atom_features_raw_list[c].shape[0]),
                "n_edges": int(len(ei_list)),
            }
        )
    with open(out_path, "wb") as fp:
        pickle.dump(
            {
                "meta": meta_list,
                "node_peratom": node_peratom,
                "edge_peratom": edge_peratom,
            },
            fp,
            protocol=4,
        )
    print(f"Saved: {out_path}")


def save_outputs(method, df, target_y, adjacency_raw_list, atom_features_raw_list, aggregated):
    prefix = "SHAP" if method == "shap" else "IG"
    out_dir = SHAP_RESULTS_DIR if method == "shap" else IG_RESULTS_DIR
    os.makedirs(out_dir, exist_ok=True)
    fg_classes = fg_classes_for_samples(df)

    oof_df = build_dataframe(
        df,
        target_y,
        fg_classes,
        aggregated["oof_node"],
        aggregated["oof_edge"],
        aggregated["oof_tab"],
        aggregated["oof_node_fv"],
        aggregated["oof_edge_fv"],
        aggregated["oof_tab_fv"],
        prefix,
    )
    full_df = build_dataframe(
        df,
        target_y,
        fg_classes,
        aggregated["full_node"],
        aggregated["full_edge"],
        aggregated["full_tab"],
        aggregated["full_node_fv"],
        aggregated["full_edge_fv"],
        aggregated["full_tab_fv"],
        prefix,
    )

    lower = method
    save_feature_xlsx(os.path.join(out_dir, f"{lower}_values_oof_{MODEL_TAG}.xlsx"), oof_df, prefix)
    save_feature_xlsx(os.path.join(out_dir, f"{lower}_values_full_{MODEL_TAG}.xlsx"), full_df, prefix)
    save_peratom_pkl(
        os.path.join(out_dir, f"{lower}_peratom_oof_{MODEL_TAG}.pkl"),
        df,
        adjacency_raw_list,
        atom_features_raw_list,
        aggregated["oof_node_peratom"],
        aggregated["oof_edge_peratom"],
    )
    save_peratom_pkl(
        os.path.join(out_dir, f"{lower}_peratom_full_{MODEL_TAG}.pkl"),
        df,
        adjacency_raw_list,
        atom_features_raw_list,
        aggregated["full_node_peratom"],
        aggregated["full_edge_peratom"],
    )

    print(f"\n{prefix} FG class distribution:")
    print(oof_df["FG_class"].value_counts().to_string())
    print(f"{prefix} global top tabular features by mean absolute attribution:")
    tab_cols = [f"tab_{prefix}_{n}" for n in TABULAR_FEATURE_NAMES_V23]
    mean_abs = np.abs(oof_df[tab_cols].values).mean(axis=0)
    for i in np.argsort(mean_abs)[::-1][:5]:
        print(f"  {TABULAR_FEATURE_NAMES_V23[i]}: {mean_abs[i]:.5f}")


def run_method(
    method,
    df,
    target_y,
    adjacency_raw_list,
    atom_features_raw_list,
    tabular_raw_list,
    args,
):
    raw_dir = SHAP_RAW_DIR if method == "shap" else IG_RAW_DIR
    arrays = compute_per_model_attributions(
        method=method,
        df=df,
        target_y=target_y,
        adjacency_raw_list=adjacency_raw_list,
        atom_features_raw_list=atom_features_raw_list,
        tabular_raw_list=tabular_raw_list,
        raw_dir=raw_dir,
        force=args.force,
        n_baselines=args.n_baselines,
        ig_steps=args.ig_steps,
        seed=args.seed,
    )
    aggregated = aggregate_attributions(arrays)
    save_outputs(method, df, target_y, adjacency_raw_list, atom_features_raw_list, aggregated)


def main():
    args = parse_args()
    print(f"Device: {device}")
    print(f"Analysis: {args.analysis} | n_baselines={args.n_baselines} | ig_steps={args.ig_steps}")

    df, target_y, adjacency_raw_list, atom_features_raw_list, tabular_raw_list = load_raw_inputs(
        max_compounds=args.max_compounds
    )

    if args.analysis in {"shap", "both"}:
        run_method(
            "shap",
            df,
            target_y,
            adjacency_raw_list,
            atom_features_raw_list,
            tabular_raw_list,
            args,
        )

    if args.analysis in {"ig", "both"}:
        run_method(
            "ig",
            df,
            target_y,
            adjacency_raw_list,
            atom_features_raw_list,
            tabular_raw_list,
            args,
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
