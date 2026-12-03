"""
sme_true_GINE_ImplicitH_delocalized_Multi_v4.py
================================================
True SME (Substructure Mask Explanation) following Wu et al. (2023)
Nat Commun doi:10.1038/s41467-023-38192-3, adapted to EdgeGIN_v417.

    Attribution(S) = mean_over_folds(Y_fold − Y_sub,fold)

where Y_sub,fold is the model prediction when substructure S's atoms are
excluded from the pooling step.  Message passing is NOT changed; masking
only affects which atom hidden-states contribute to global mean/max pooling.

Fragmentation: BRICS + functional groups (FG only, NO Murcko).

We adopt the SME formulation of Wu et al. (2023) restricted to
single-substructure masking using BRICS and functional-group fragmentations.
The combination strategy proposed by Wu et al. for multi-toxicophore
degeneracy in classification tasks is omitted here, as our log kO3
regression target does not exhibit the same saturation behaviour.

Outputs under:
  results_GINE_ImplicitH_delocalized_Multi_v4/sme_results/true/
    sme_local_fg_true_GINE_ImplicitH_delocalized_Multi_v4.{csv,pkl,xlsx}
    sme_local_brics_true_GINE_ImplicitH_delocalized_Multi_v4.{csv,pkl,xlsx}

The XLSX output matches the column schema of the IG/SHAP SME outputs so the
existing renderer can be reused with --method true.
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
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import BRICS
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import GINEConv, global_max_pool, global_mean_pool

RDLogger.DisableLog("rdApp.*")

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = REPO_ROOT
for _p in [str(ROOT_DIR), str(BASE_DIR)]:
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
    compute_tabular_features_v23,
    get_atom_features_raw,
    read_sdf_graph,
)
from utils.fg_profiler import FG_NAME_MAP, FG_TIER_MAP, _COMPILED  # noqa: E402

# ── Paths ──────────────────────────────────────────────────────────────────────
MODEL_TAG = "GINE_ImplicitH_delocalized_Multi_v4"
RESULTS_DIR   = RESULTS_ROOT / f"results_{MODEL_TAG}"
FG_RESULTS_DIR = RESULTS_ROOT / f"results_{MODEL_TAG}_FGs"
MODEL_DIR  = RESULTS_DIR / "fold_models"
NORM_DIR   = RESULTS_DIR / "fold_norms"
SCALER_DIR = RESULTS_DIR / "fold_scalers"
META_DIR   = RESULTS_DIR / "fold_meta"
SME_TRUE_DIR = RESULTS_DIR / "sme_results" / "true"

# ── Constants ──────────────────────────────────────────────────────────────────
N_REPEATS = 6
N_FOLDS   = 5
EDGE_DIM  = 4
TAB_DIM   = 9
NODE_DIM  = 19

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ══════════════════════════════════════════════════════════════════════════════
# Model definition (mirrors shap_ig script exactly)
# ══════════════════════════════════════════════════════════════════════════════

def make_gine_mlp(hidden_dim):
    return nn.Sequential(
        nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        nn.Dropout(0.0),
        nn.Linear(hidden_dim, hidden_dim),
    )


class EdgeGIN_v417(nn.Module):
    def __init__(self, node_dim, edge_dim, conv_dims, tab_dim, hidden_dims, dropout):
        super().__init__()
        self.node_encoder = nn.Linear(node_dim, conv_dims[0])
        self.conv1   = GINEConv(make_gine_mlp(conv_dims[0]), eps=0.0, train_eps=True, edge_dim=edge_dim)
        self.bridge  = nn.Linear(conv_dims[0], conv_dims[1])
        self.conv2   = GINEConv(make_gine_mlp(conv_dims[1]), eps=0.0, train_eps=True, edge_dim=edge_dim)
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


def load_model(r, f):
    pth_files = sorted(glob.glob(str(MODEL_DIR / f"{MODEL_TAG}_R{r}F{f}_epoch*_swa.pth")))
    if not pth_files:
        pth_files = sorted(glob.glob(str(MODEL_DIR / f"{MODEL_TAG}_R{r}F{f}_epoch*.pth")))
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
    norm_params = load_norm_params_json(str(NORM_DIR / f"norm_params_R{r}F{f}.json"))
    tab_min, tab_max = load_tab_scaler_json(str(SCALER_DIR / f"tab_scaler_R{r}F{f}.json"))
    return norm_params, tab_min, tab_max


# ══════════════════════════════════════════════════════════════════════════════
# True SME: masked forward pass
# ══════════════════════════════════════════════════════════════════════════════

def forward_with_atom_mask(model, data, mask_atoms):
    """
    Forward pass with atoms in mask_atoms excluded from global pooling.

    Masking strategy (Wu et al. 2023 adapted for mean+max pooling):
      1. Edges where BOTH endpoints are in mask_atoms are removed before conv layers.
         Edges with only one masked endpoint are kept (they carry valid information
         from unmasked neighbours).
      2. Message passing runs on the filtered graph (identical for all kept atoms).
      3. At pooling:
         - Mean pool: average hidden states of kept atoms only.
         - Max pool:  set masked atoms' hidden states to -1e9 so they are never
                      selected as the per-feature max.
      4. Tabular features are molecule-level and are unchanged.

    Returns scalar prediction (float tensor, shape []).
    If all atoms are masked the function returns NaN.
    """
    x          = data.x.to(device)
    edge_index = data.edge_index.to(device)
    edge_attr  = data.edge_attr.to(device)
    batch      = data.batch.to(device)
    tabular    = data.tabular.to(device)

    n_atoms = x.size(0)
    mask_set = {int(a) for a in mask_atoms if int(a) < n_atoms}

    # ── Filter edges: drop those with both endpoints in mask_set ──────────────
    if mask_set and edge_index.size(1) > 0:
        src, dst = edge_index[0], edge_index[1]
        mask_t = torch.tensor(sorted(mask_set), dtype=torch.long, device=device)
        src_masked = torch.isin(src, mask_t)
        dst_masked = torch.isin(dst, mask_t)
        edge_keep  = ~(src_masked & dst_masked)
        edge_index = edge_index[:, edge_keep]
        edge_attr  = edge_attr[edge_keep]

    # ── Message passing (identical to unmasked) ───────────────────────────────
    h = F.relu(model.conv1(model.node_encoder(x), edge_index, edge_attr))
    h = model.dropout(h)
    h = F.relu(model.conv2(model.bridge(h), edge_index, edge_attr))

    # ── Build keep mask ───────────────────────────────────────────────────────
    keep_mask = torch.ones(n_atoms, dtype=torch.bool, device=device)
    if mask_set:
        idx_t = torch.tensor(sorted(mask_set), dtype=torch.long, device=device)
        keep_mask[idx_t] = False

    n_kept = int(keep_mask.sum().item())
    if n_kept == 0:
        return torch.tensor(float("nan"), device=device)

    # ── Masked mean pool ──────────────────────────────────────────────────────
    # For single-molecule data (batch all zeros), this is equivalent to
    # global_mean_pool over kept atoms only.
    h_mean = h[keep_mask].mean(dim=0, keepdim=True)   # (1, conv2_dim)

    # ── Masked max pool ───────────────────────────────────────────────────────
    h_for_max = h.clone()
    if mask_set:
        h_for_max[~keep_mask] = -1e9
    h_max = global_max_pool(h_for_max, batch)          # (1, conv2_dim)

    # ── FC head ───────────────────────────────────────────────────────────────
    out = torch.cat([h_mean, h_max, tabular], dim=-1)
    out = model.dropout(F.relu(model.fc1(out)))
    return model.fc_out(F.relu(model.fc2(out))).squeeze(-1)


def compute_sme_attribution(model, data, atom_indices):
    """
    Return Y_full − Y_masked for one model and one substructure.
    Both values are computed with torch.no_grad().
    Returns NaN if the masked forward returns NaN (all atoms masked).
    """
    with torch.no_grad():
        y_full   = model(
            data.x.to(device), data.edge_index.to(device),
            data.edge_attr.to(device), data.batch.to(device),
            data.tabular.to(device),
        ).item()
        y_masked = forward_with_atom_mask(model, data, atom_indices).item()
    if y_masked != y_masked:   # NaN check
        return float("nan")
    return y_full - y_masked


# ══════════════════════════════════════════════════════════════════════════════
# Data loading
# ══════════════════════════════════════════════════════════════════════════════

def resolve_sdf_path(compound_name, dataset_idx):
    candidates = [str(compound_name).strip()]
    base_name = re.sub(
        r"\s*\((anion|cation|protonated|deprotonated|monoanion|dianion)\)\s*$",
        "", candidates[0], flags=re.IGNORECASE,
    )
    if base_name != candidates[0]:
        candidates.append(base_name)
    for name in candidates:
        p = Path(DATASET2_V3_SDF_DIR) / f"{safe_name(name)}_{dataset_idx}.sdf"
        if p.exists():
            return str(p)
    return str(Path(DATASET2_V3_SDF_DIR) / f"{safe_name(candidates[0])}_{dataset_idx}.sdf")


def load_raw_data(max_compounds=None):
    print("Loading Fukui/HOMO payloads...")
    with open(str(DATASET2_V3_FUKUI_BY_INDEX_PKL), "rb") as f:
        fukui_dict = pickle.load(f)
    with open(str(HOMO_GLOBAL_PKL), "rb") as f:
        homo_dict = pickle.load(f)
    homo_by_index = {}
    if Path(HOMO_DATASET2_V3_BY_INDEX_PKL).exists():
        with open(str(HOMO_DATASET2_V3_BY_INDEX_PKL), "rb") as f:
            homo_by_index = pickle.load(f)
    homo_norm_dict = {safe_name(k).lower(): float(v) for k, v in homo_dict.items()}

    df_raw = pd.read_excel(str(FULLDATASET_V4_XLSX), sheet_name="Sheet1")
    df_raw = df_raw[["Compound", "logk", "SMILES"]].dropna(subset=["logk", "SMILES"]).reset_index(drop=True)
    manifest = pd.read_excel(str(DATASET2_V3_ASSET_MANIFEST_XLSX))
    df_raw["DatasetIdx"] = df_raw["SMILES"].map(
        manifest.set_index("SMILES")["DatasetIdx"].to_dict()
    ).astype(int)

    print("Building graphs and tabular features...")
    adjacency_raw, feat_raw_list, tabular_raw, samples = [], [], [], []
    skipped = 0

    for i, row in df_raw.iterrows():
        cname       = str(row["Compound"])
        smiles      = str(row["SMILES"])
        dataset_idx = int(row["DatasetIdx"])
        sdf_path    = resolve_sdf_path(cname, dataset_idx)

        if not Path(sdf_path).exists() or dataset_idx not in fukui_dict:
            skipped += 1; continue

        homo_value = None
        if dataset_idx in homo_by_index:
            homo_value = float(homo_by_index[dataset_idx])
        elif cname in homo_dict:
            homo_value = float(homo_dict[cname])
        else:
            homo_value = homo_norm_dict.get(safe_name(cname).lower())
        if homo_value is None:
            skipped += 1; continue

        try:
            atom_nums, ei_list, ef_list, mol_ob = read_sdf_graph(sdf_path)
            feat = get_atom_features_raw(atom_nums, mol_ob, fukui_dict[dataset_idx], sdf_path)
            tab  = compute_tabular_features_v23(smiles, float(homo_value), fukui_dict[dataset_idx])
            if len(atom_nums) == 0 or feat.shape[0] != len(atom_nums):
                continue
            mol_rd = Chem.MolFromMolFile(sdf_path, removeHs=False, sanitize=True)
            if mol_rd is None:
                mol_rd = Chem.MolFromSmiles(smiles)
            if mol_rd is None:
                continue

            sample_idx = len(samples)
            adjacency_raw.append((ei_list, ef_list))
            feat_raw_list.append(feat)
            tabular_raw.append(tab)
            samples.append({
                "sample_idx":      sample_idx,
                "compound":        cname,
                "smiles":          smiles,
                "observed":        float(row["logk"]),
                "dataset_idx":     dataset_idx,
                "sdf_path":        sdf_path,
                "n_atoms":         int(feat.shape[0]),
                "edge_index_list": ei_list,
                "mol_rd":          mol_rd,
            })
        except Exception as exc:
            print(f"  [SKIP] {cname}: {exc}")

    if max_compounds is not None:
        samples        = samples[:int(max_compounds)]
        adjacency_raw  = adjacency_raw[:int(max_compounds)]
        feat_raw_list  = feat_raw_list[:int(max_compounds)]
        tabular_raw    = tabular_raw[:int(max_compounds)]

    target_y = np.array([s["observed"] for s in samples], dtype=np.float32)
    print(f"Dataset ready: {len(samples)} compounds  (skipped {skipped})")
    return samples, adjacency_raw, feat_raw_list, tabular_raw, target_y


def make_data(mol_idx, adjacency_raw, atom_feats_norm, tab_scaled, target_y):
    ei_list, ef_list = adjacency_raw[mol_idx]
    if len(ei_list) == 0:
        ei_t = torch.zeros((2, 1), dtype=torch.long)
        ea_t = torch.zeros((1, EDGE_DIM), dtype=torch.float32)
    else:
        ei_t = torch.tensor(ei_list, dtype=torch.long).t().contiguous()
        ea_t = torch.tensor(ef_list, dtype=torch.float32)
    x_t   = torch.tensor(atom_feats_norm[mol_idx], dtype=torch.float32)
    tab_t = torch.tensor(tab_scaled[mol_idx], dtype=torch.float32).unsqueeze(0)
    data  = Data(x=x_t, edge_index=ei_t, edge_attr=ea_t,
                 y=torch.tensor(target_y[mol_idx], dtype=torch.float32))
    data.batch   = torch.zeros(x_t.size(0), dtype=torch.long)
    data.tabular = tab_t
    return data


# ══════════════════════════════════════════════════════════════════════════════
# Fragmentation helpers (reused from sme_from_shap_ig)
# ══════════════════════════════════════════════════════════════════════════════

def extended_brics_fragmentize(mol):
    n_atoms_orig = mol.GetNumAtoms()
    extra_bonds_to_cut = set()
    ring_atoms = set()
    for ring in mol.GetRingInfo().AtomRings():
        ring_atoms.update(ring)

    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.rdchem.BondType.SINGLE:
            continue
        if bond.IsInRing():
            continue
        a1, a2 = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if (a1 in ring_atoms) != (a2 in ring_atoms):
            extra_bonds_to_cut.add(bond.GetIdx())

    fragmented_brics = BRICS.BreakBRICSBonds(mol)
    if extra_bonds_to_cut:
        try:
            fragmented_ext = Chem.FragmentOnBonds(mol, list(extra_bonds_to_cut), addDummies=False)
            fragments_ext   = Chem.GetMolFrags(fragmented_ext,   asMols=True, sanitizeFrags=False)
            fragments_brics = Chem.GetMolFrags(fragmented_brics, asMols=True, sanitizeFrags=True)
            if len(fragments_ext) > len(fragments_brics):
                fragmented = fragmented_ext
                fragments  = fragments_ext
            else:
                fragmented = fragmented_brics
                fragments  = fragments_brics
        except Exception:
            fragmented = fragmented_brics
            fragments  = Chem.GetMolFrags(fragmented_brics, asMols=True, sanitizeFrags=True)
    else:
        fragmented = fragmented_brics
        fragments  = Chem.GetMolFrags(fragmented_brics, asMols=True, sanitizeFrags=True)

    frag_atom_indices_raw = Chem.GetMolFrags(fragmented, asMols=False, sanitizeFrags=False)
    out = []
    for fi, frag in enumerate(fragments):
        atom_indices = tuple(sorted({int(a) for a in frag_atom_indices_raw[fi] if int(a) < n_atoms_orig}))
        if not atom_indices:
            continue
        try:
            frag_smiles = Chem.MolToSmiles(frag)
        except Exception:
            frag_smiles = ""
        out.append({
            "fragment_idx": int(fi),
            "label":        frag_smiles or f"BRICS_{fi}",
            "atom_indices": atom_indices,
        })
    return out


def get_fg_instance_matches(mol):
    rows = []
    seen = set()
    for fg_id, patt in _COMPILED.items():
        for match in mol.GetSubstructMatches(patt):
            atom_indices = tuple(sorted({int(a) for a in match}))
            if not atom_indices:
                continue
            dedup_key = (int(fg_id), atom_indices)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            rows.append({
                "fg_id":       int(fg_id),
                "fg_name":     FG_NAME_MAP[int(fg_id)],
                "tier":        FG_TIER_MAP[int(fg_id)],
                "label":       FG_NAME_MAP[int(fg_id)],
                "atom_indices": atom_indices,
            })
    return rows


def count_internal_directed_edges(edge_index_list, atom_indices):
    atom_set = set(int(a) for a in atom_indices)
    return sum(
        1 for (src, dst) in edge_index_list
        if int(src) in atom_set and int(dst) in atom_set
    )


# ══════════════════════════════════════════════════════════════════════════════
# Sanity checks (printed before the full run)
# ══════════════════════════════════════════════════════════════════════════════

def run_sanity_checks(samples, adjacency_raw, feat_raw_list, tabular_raw, target_y):
    print("\n" + "=" * 60)
    print("SANITY CHECKS  (compound 0 only)")
    print("=" * 60)
    sample = samples[0]

    r, f = 0, 0
    model = load_model(r, f)
    norm_params, tab_min, tab_max = load_norm_scaler(r, f)
    atom_feats = [normalize_node_features(feat, norm_params) for feat in feat_raw_list]
    tab_scaled = [scale_tabular_with_minmax(t, tab_min, tab_max) for t in tabular_raw]

    data = make_data(0, adjacency_raw, atom_feats, tab_scaled, target_y)
    with torch.no_grad():
        y_full_r0f0 = model(
            data.x.to(device), data.edge_index.to(device),
            data.edge_attr.to(device), data.batch.to(device),
            data.tabular.to(device),
        ).item()

    print(f"  Compound       : {sample['compound']}")
    print(f"  Observed logk  : {sample['observed']:.4f}")
    print(f"  Y_full (R0F0)  : {y_full_r0f0:.4f}")

    # Mask all atoms → prediction should change
    all_atoms = set(range(sample["n_atoms"]))
    y_all_masked = forward_with_atom_mask(model, data, all_atoms)
    print(f"  Y_all_masked   : {y_all_masked}  (expect NaN — all atoms masked)")

    # Mask first atom only → small change expected
    y_one_masked = forward_with_atom_mask(model, data, {0}).item()
    print(f"  Y_one_masked   : {y_one_masked:.4f}  (mask atom 0 only)")
    print(f"  Delta (1 atom) : {y_full_r0f0 - y_one_masked:+.4f}")

    # Mask BRICS fragment 0
    brics_subs = extended_brics_fragmentize(sample["mol_rd"])
    if brics_subs:
        sub0 = brics_subs[0]
        y_brics0_masked = forward_with_atom_mask(model, data, set(sub0["atom_indices"])).item()
        print(f"  BRICS frag 0   : {sub0['label']}  atoms={sub0['atom_indices']}")
        print(f"  Y_brics_masked : {y_brics0_masked:.4f}")
        print(f"  Attribution    : {y_full_r0f0 - y_brics0_masked:+.4f}")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("=" * 60 + "\n")


# ══════════════════════════════════════════════════════════════════════════════
# Main computation loop
# ══════════════════════════════════════════════════════════════════════════════

def build_sme_tables(samples, adjacency_raw, feat_raw_list, tabular_raw, target_y):
    """
    Performance-optimal loop: outer = folds, inner = compounds × substructures.
    Models are loaded once per fold; data is normalised once per fold per
    compound.  Expected: ~30 folds × 435 compounds × ~30 substructures ≈ 400k
    masked forward passes.
    """
    n_compounds = len(samples)
    n_models    = N_REPEATS * N_FOLDS

    # Pre-collect substructures (fold-independent)
    print("Pre-computing substructures for all compounds...")
    brics_subs_all = []
    fg_subs_all    = []
    for sample in samples:
        brics_subs_all.append(extended_brics_fragmentize(sample["mol_rd"]))
        fg_subs_all.append(get_fg_instance_matches(sample["mol_rd"]))

    # Accumulator: (compound_idx, sub_idx) → list of per-fold attributions
    # Also track y_full per fold per compound to derive Pred_Mean
    brics_attrs   = [[[] for _ in brics_subs_all[c]] for c in range(n_compounds)]
    fg_attrs      = [[[] for _ in fg_subs_all[c]]    for c in range(n_compounds)]
    y_full_folds  = [[] for _ in range(n_compounds)]

    fold_counter = 0
    for r in range(N_REPEATS):
        for f in range(N_FOLDS):
            fold_counter += 1
            t0 = time.time()
            print(f"\nFold R{r}F{f} ({fold_counter}/{n_models})...")

            model = load_model(r, f)
            norm_params, tab_min, tab_max = load_norm_scaler(r, f)
            atom_feats_norm = [normalize_node_features(feat, norm_params) for feat in feat_raw_list]
            tab_scaled      = [scale_tabular_with_minmax(t, tab_min, tab_max) for t in tabular_raw]

            for c in range(n_compounds):
                data = make_data(c, adjacency_raw, atom_feats_norm, tab_scaled, target_y)

                with torch.no_grad():
                    y_full = model(
                        data.x.to(device), data.edge_index.to(device),
                        data.edge_attr.to(device), data.batch.to(device),
                        data.tabular.to(device),
                    ).item()
                y_full_folds[c].append(y_full)

                # BRICS substructures
                for si, sub in enumerate(brics_subs_all[c]):
                    attr = compute_sme_attribution(model, data, sub["atom_indices"])
                    brics_attrs[c][si].append(attr)

                # FG substructures
                for si, sub in enumerate(fg_subs_all[c]):
                    attr = compute_sme_attribution(model, data, sub["atom_indices"])
                    fg_attrs[c][si].append(attr)

                if (c + 1) % 50 == 0:
                    elapsed = time.time() - t0
                    eta     = elapsed / (c + 1) * (n_compounds - c - 1)
                    print(f"  {c + 1}/{n_compounds}  elapsed={elapsed:.0f}s  eta_fold={eta:.0f}s")

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"  Fold R{r}F{f} done in {time.time() - t0:.0f}s")

    # ── Assemble output rows ──────────────────────────────────────────────────
    brics_rows, fg_rows = [], []

    for c, sample in enumerate(samples):
        pred_mean = float(np.mean(y_full_folds[c]))
        residual  = pred_mean - sample["observed"]

        # BRICS rows
        for si, sub in enumerate(brics_subs_all[c]):
            attrs_valid = [a for a in brics_attrs[c][si] if a == a]  # drop NaN
            if not attrs_valid:
                continue
            attr_mean = float(np.mean(attrs_valid))
            atom_indices = [int(a) for a in sub["atom_indices"] if int(a) < sample["n_atoms"]]
            brics_rows.append({
                "SubstructureType":         "brics",
                "SampleIdx":                int(sample["sample_idx"]),
                "Compound":                 sample["compound"],
                "SMILES":                   sample["smiles"],
                "Observed":                 float(sample["observed"]),
                "Pred_Mean":                pred_mean,
                "Residual":                 residual,
                "fg_id":                    None,
                "fg_name":                  None,
                "fg_tier":                  None,
                "fragment_idx":             int(sub["fragment_idx"]),
                "label":                    sub["label"],
                "AtomIndices":              str(atom_indices),
                "N_Atoms":                  int(len(atom_indices)),
                "Attr_Node":                float("nan"),
                "Attr_Edge_Internal":       float("nan"),
                "Attr_Mean":                attr_mean,
                "Attr_Std":                 float(np.std(attrs_valid)),
                "Attr_Abs":                 float(abs(attr_mean)),
                "N_Models":                 int(len(attrs_valid)),
                "N_Internal_Directed_Edges": count_internal_directed_edges(
                    sample["edge_index_list"], atom_indices
                ),
            })

        # FG rows
        for si, sub in enumerate(fg_subs_all[c]):
            attrs_valid = [a for a in fg_attrs[c][si] if a == a]
            if not attrs_valid:
                continue
            attr_mean = float(np.mean(attrs_valid))
            atom_indices = [int(a) for a in sub["atom_indices"] if int(a) < sample["n_atoms"]]
            fg_rows.append({
                "SubstructureType":         "fg",
                "SampleIdx":                int(sample["sample_idx"]),
                "Compound":                 sample["compound"],
                "SMILES":                   sample["smiles"],
                "Observed":                 float(sample["observed"]),
                "Pred_Mean":                pred_mean,
                "Residual":                 residual,
                "fg_id":                    int(sub["fg_id"]),
                "fg_name":                  sub["fg_name"],
                "fg_tier":                  sub["tier"],
                "fragment_idx":             None,
                "label":                    sub["label"],
                "AtomIndices":              str(atom_indices),
                "N_Atoms":                  int(len(atom_indices)),
                "Attr_Node":                float("nan"),
                "Attr_Edge_Internal":       float("nan"),
                "Attr_Mean":                attr_mean,
                "Attr_Std":                 float(np.std(attrs_valid)),
                "Attr_Abs":                 float(abs(attr_mean)),
                "N_Models":                 int(len(attrs_valid)),
                "N_Internal_Directed_Edges": count_internal_directed_edges(
                    sample["edge_index_list"], atom_indices
                ),
            })

    return pd.DataFrame(brics_rows), pd.DataFrame(fg_rows)


# ══════════════════════════════════════════════════════════════════════════════
# Output saving
# ══════════════════════════════════════════════════════════════════════════════

COLUMN_ORDER = [
    "SubstructureType", "SampleIdx", "Compound", "SMILES", "Observed",
    "Pred_Mean", "Residual", "fg_id", "fg_name", "fg_tier",
    "fragment_idx", "label", "AtomIndices", "N_Atoms",
    "Attr_Node", "Attr_Edge_Internal", "Attr_Mean", "Attr_Std",
    "Attr_Abs", "N_Models", "N_Internal_Directed_Edges",
]


def save_tables(brics_df, fg_df, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)

    def _reorder(df):
        cols = [c for c in COLUMN_ORDER if c in df.columns]
        extras = [c for c in df.columns if c not in cols]
        return df[cols + extras].reset_index(drop=True)

    brics_df = _reorder(brics_df)
    fg_df    = _reorder(fg_df)

    base_brics = out_dir / f"sme_local_brics_true_{MODEL_TAG}"
    base_fg    = out_dir / f"sme_local_fg_true_{MODEL_TAG}"

    brics_df.to_csv(str(base_brics) + ".csv",  index=False)
    fg_df.to_csv(   str(base_fg)    + ".csv",  index=False)

    with open(str(base_brics) + ".pkl", "wb") as fp:
        pickle.dump(brics_df, fp, protocol=4)
    with open(str(base_fg)    + ".pkl", "wb") as fp:
        pickle.dump(fg_df, fp, protocol=4)

    # XLSX copies with renderer-compatible names:
    #   sme_local_{kind}_true_full_{MODEL_TAG}.xlsx
    # The renderer expects: sme_local_{kind}_{method}_{mode}_{MODEL_TAG}.xlsx
    # so --method true --mode full will resolve to these paths.
    brics_df.to_excel(str(out_dir / f"sme_local_brics_true_full_{MODEL_TAG}.xlsx"), index=False)
    fg_df.to_excel(   str(out_dir / f"sme_local_fg_true_full_{MODEL_TAG}.xlsx"),    index=False)

    print(f"Saved BRICS true-SME  -> {base_brics}.{{csv,pkl,xlsx}}")
    print(f"Saved FG true-SME     -> {base_fg}.{{csv,pkl,xlsx}}")


# ══════════════════════════════════════════════════════════════════════════════
# Dry-run comparison report
# ══════════════════════════════════════════════════════════════════════════════

def print_comparison_report(samples, brics_df, fg_df):
    """Print top-3 / bottom-3 true-SME attributions for one example compound
    and compare against existing IG-aggregated attributions (if available)."""

    if fg_df.empty:
        return

    # Pick first compound with at least 3 FG substructures
    ref_sidx = None
    for sidx in fg_df["SampleIdx"].unique():
        if (fg_df["SampleIdx"] == sidx).sum() >= 3:
            ref_sidx = int(sidx)
            break
    if ref_sidx is None:
        return

    sample  = next(s for s in samples if s["sample_idx"] == ref_sidx)
    sub_fg  = fg_df[fg_df["SampleIdx"] == ref_sidx].sort_values("Attr_Mean", ascending=False)

    print("\n" + "=" * 70)
    print(f"DRY-RUN COMPARISON REPORT  —  {sample['compound']}")
    print(f"obs={sample['observed']:.3f}  pred_mean={sub_fg['Pred_Mean'].iloc[0]:.3f}")
    print("=" * 70)
    print("\n  TRUE-SME top/bottom FG attributions:")
    top3    = sub_fg.head(3)[["fg_name", "Attr_Mean", "N_Atoms"]]
    bottom3 = sub_fg.tail(3)[["fg_name", "Attr_Mean", "N_Atoms"]]
    print(pd.concat([top3, bottom3]).to_string(index=False))

    # Compare with IG-aggregated attributions (optional)
    ig_path = (RESULTS_DIR / "sme_results" / "ig" /
               f"sme_local_fg_ig_oof_{MODEL_TAG}.xlsx")
    if ig_path.exists():
        ig_df = pd.read_excel(str(ig_path))
        ig_sub = ig_df[ig_df["SampleIdx"] == ref_sidx].sort_values("Attr_Mean", ascending=False)
        if not ig_sub.empty:
            print("\n  IG-aggregated (existing) top/bottom FG attributions:")
            ig_top3    = ig_sub.head(3)[["fg_name", "Attr_Mean", "N_Atoms"]]
            ig_bottom3 = ig_sub.tail(3)[["fg_name", "Attr_Mean", "N_Atoms"]]
            print(pd.concat([ig_top3, ig_bottom3]).to_string(index=False))
    else:
        print("\n  (IG-aggregated file not found; skipping comparison)")
    print("=" * 70 + "\n")


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def parse_args():
    parser = argparse.ArgumentParser(
        description="True SME (Wu et al. 2023) for GINE_ImplicitH_delocalized_Multi_v4."
    )
    parser.add_argument(
        "--max-compounds",
        type=int,
        default=None,
        help="Smoke-test: limit dataset to first N compounds.",
    )
    parser.add_argument(
        "--skip-sanity",
        action="store_true",
        help="Skip sanity checks (useful when running headless).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    print(f"Device: {device}")
    print(f"True-SME output dir: {SME_TRUE_DIR}")

    samples, adjacency_raw, feat_raw_list, tabular_raw, target_y = load_raw_data(
        max_compounds=args.max_compounds
    )

    if not args.skip_sanity:
        run_sanity_checks(samples, adjacency_raw, feat_raw_list, tabular_raw, target_y)

    brics_df, fg_df = build_sme_tables(
        samples, adjacency_raw, feat_raw_list, tabular_raw, target_y
    )

    save_tables(brics_df, fg_df, SME_TRUE_DIR)
    print_comparison_report(samples, brics_df, fg_df)
    print("Done.")


if __name__ == "__main__":
    main()
