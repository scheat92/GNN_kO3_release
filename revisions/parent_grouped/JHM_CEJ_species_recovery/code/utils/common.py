"""
utils/common.py
===============
Project-wide pure utility functions for the GNN-kO3 pipeline.
No molecule/graph logic here — those live in utils/mol_features.py.

What lives here
---------------
  I/O helpers       : safe_name, save_json, load_json
  Metrics           : safe_r2, safe_rmse, safe_pearson_r2, metric_row
  Ensemble math     : normalized_weights, values_to_percentiles,
                      percentiles_to_values, weighted_rank_ensemble
  Feature scaling   : scale_tabular_with_minmax, normalize_node_features
  Norm/scaler I/O   : save_norm_params_json, load_norm_params_json,
                      save_tab_scaler_json,   load_tab_scaler_json
  Training helpers  : get_swa_start_epoch, make_norm_params, make_tab_scaler

Dependency graph (no circular imports)
---------------------------------------
  utils/common.py   ← no project imports
  utils/mol_features.py ← imports from project_paths only
  Multimodal/v*/script  ← imports from utils.common + utils.mol_features
"""

import json

import numpy as np
from scipy.stats import pearsonr, rankdata
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler

# ── I/O helpers ───────────────────────────────────────────────────────────────

def safe_name(compound: str) -> str:
    """Filesystem-safe version of a compound name (used to build SDF file paths)."""
    return (
        str(compound)
        .replace(" ", "_").replace("/", "_").replace("\\", "_")
        .replace("*", "").replace("(", "_").replace(")", "_")
        .replace(",", "_").replace("'", "_")
    )


def save_json(path: str, payload) -> None:
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def load_json(path: str):
    with open(path) as f:
        return json.load(f)


# ── Metrics ───────────────────────────────────────────────────────────────────

def safe_r2(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) < 2 or np.allclose(np.var(y_true), 0.0):
        return np.nan
    return float(r2_score(y_true, y_pred))


def safe_rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(
        np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    )))


def safe_pearson_r2(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) < 2:
        return np.nan
    if np.allclose(np.std(y_true), 0.0) or np.allclose(np.std(y_pred), 0.0):
        return np.nan
    try:
        return float(pearsonr(y_true, y_pred)[0] ** 2)
    except Exception:
        return np.nan


def metric_row(name: str, y_true, y_pred) -> dict:
    return {
        "Ensemble":   name,
        "R2":         safe_r2(y_true, y_pred),
        "RMSE":       safe_rmse(y_true, y_pred),
        "Pearson_R2": safe_pearson_r2(y_true, y_pred),
    }


# ── Ensemble math ─────────────────────────────────────────────────────────────

def normalized_weights(raw_weights) -> np.ndarray:
    """Clip-to-zero then L1-normalise; falls back to uniform if all zero."""
    w = np.asarray(raw_weights, dtype=float)
    w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
    w = np.clip(w, 0.0, None)
    if np.allclose(w.sum(), 0.0):
        w = np.ones_like(w, dtype=float)
    return w / w.sum()


def values_to_percentiles(values) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if len(values) == 1:
        return np.array([0.5], dtype=float)
    ranks = rankdata(values, method="average")
    return (ranks - 1.0) / (len(values) - 1.0)


def percentiles_to_values(percentiles, reference_values) -> np.ndarray:
    return np.quantile(
        np.asarray(reference_values, dtype=float),
        np.clip(np.asarray(percentiles, dtype=float), 0.0, 1.0),
    )


def weighted_rank_ensemble(pred_matrix, weights, reference_values) -> np.ndarray:
    """
    Rank-based ensemble: convert each fold's predictions to percentiles,
    take weighted average of percentiles, then map back to the value scale.
    More robust to outlier folds than direct weighted average.
    pred_matrix: (n_folds, n_samples)
    """
    percentiles  = np.vstack([values_to_percentiles(row) for row in pred_matrix])
    avg_pct      = np.average(percentiles, axis=0, weights=weights)
    return percentiles_to_values(avg_pct, reference_values)


# ── Feature scaling ───────────────────────────────────────────────────────────

def scale_tabular_with_minmax(tab_raw, tab_min, tab_max) -> np.ndarray:
    rng = tab_max - tab_min
    rng[rng == 0] = 1.0
    return (np.asarray(tab_raw, dtype=np.float32) - tab_min) / rng


def normalize_node_features(feat_raw: np.ndarray, norm_params: dict) -> np.ndarray:
    """
    Min-max normalise selected node feature columns in-place on a copy.
    norm_params: {feature_idx: (min_val, max_val)} — built by make_norm_params().
    Only indices listed in norm_params are touched; all others pass through.
    """
    feat = feat_raw.copy()
    for fi, (fmin_v, fmax_v) in norm_params.items():
        feat[:, fi] = (feat[:, fi] - fmin_v) / (fmax_v - fmin_v) if fmax_v > fmin_v else 0.0
    return feat


# ── Norm/scaler persistence ───────────────────────────────────────────────────
# feature_names is passed explicitly so this module has no dependency on
# ATOMIC_FEATURE_NAMES or TABULAR_FEATURE_NAMES (those live in mol_features.py).

def save_norm_params_json(norm_params: dict, path: str, feature_names: list) -> None:
    payload = {
        str(k): {
            "feature_idx":  int(k),
            "feature_name": feature_names[int(k)],
            "min": v[0],
            "max": v[1],
        }
        for k, v in norm_params.items()
    }
    save_json(path, payload)


def load_norm_params_json(path: str) -> dict:
    payload = load_json(path)
    return {int(k): (float(v["min"]), float(v["max"])) for k, v in payload.items()}


def save_tab_scaler_json(tab_scaler, path: str, feature_names: list) -> None:
    save_json(path, {
        "feature_names": feature_names,
        "min": tab_scaler.data_min_.tolist(),
        "max": tab_scaler.data_max_.tolist(),
    })


def load_tab_scaler_json(path: str):
    """Returns (tab_min, tab_max) as float32 arrays."""
    payload = load_json(path)
    return (
        np.asarray(payload["min"], dtype=np.float32),
        np.asarray(payload["max"], dtype=np.float32),
    )


# ── Training helpers ──────────────────────────────────────────────────────────

def get_swa_start_epoch(final_epoch: int, swa_last_epochs: int) -> int:
    """First epoch at which SWA averaging begins (0-indexed)."""
    if final_epoch <= 1:
        return 0
    return max(0, final_epoch - swa_last_epochs - 1)


def make_norm_params(indices: list, feat_list: list, norm_indices: list) -> dict:
    """
    Compute per-feature (min, max) from training-split atom feature arrays.
    feat_list : list of (n_atoms, n_features) arrays, one per molecule
    norm_indices : feature column indices to normalise (see NORM_INDICES in mol_features)
    """
    raw = np.vstack([feat_list[i] for i in indices])
    return {fi: (float(raw[:, fi].min()), float(raw[:, fi].max())) for fi in norm_indices}


def make_tab_scaler(indices: list, tab_array: np.ndarray) -> MinMaxScaler:
    """Fit MinMaxScaler on tabular features for the given split indices."""
    scaler = MinMaxScaler()
    scaler.fit(tab_array[indices])
    return scaler
