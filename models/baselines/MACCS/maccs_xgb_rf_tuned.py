"""
MACCS fingerprint -> XGBoost / Random Forest for log kO3, with Optuna tuning.

Honest evaluation on a small dataset (432 mols) via NESTED cross-validation:
  - outer 5-fold  : unbiased generalization estimate (out-of-fold predictions)
  - inner Optuna  : hyperparameter search on each outer-train fold only
Then a final model is tuned on ALL data (full inner CV) and saved.

Input : data/FullDataset_ready_v4.xlsx  (columns: Compound, logk, SMILES)
Output: nested-CV metrics, best params, parity plots, OOF predictions.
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
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rdkit import Chem
from rdkit.Chem import MACCSkeys

import optuna
from sklearn.model_selection import KFold, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor

optuna.logging.set_verbosity(optuna.logging.WARNING)

# ----------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = str(REPO_ROOT)
DATA = str(FULLDATASET_V4_XLSX)
OUTDIR = str(RESULTS_ROOT / "baselines" / "MACCS")
os.makedirs(OUTDIR, exist_ok=True)
SEED = 42
N_OUTER = 5
N_INNER = 4
N_TRIALS = 60


def smiles_to_maccs(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.int8)


def metrics(y_true, y_pred):
    return {
        "R2": r2_score(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": mean_absolute_error(y_true, y_pred),
    }


def make_model(name, params):
    if name == "XGBoost":
        return XGBRegressor(random_state=SEED, n_jobs=-1, **params)
    return RandomForestRegressor(random_state=SEED, n_jobs=-1, **params)


def suggest_params(name, trial):
    if name == "XGBoost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 1200, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "gamma": trial.suggest_float("gamma", 1e-4, 5.0, log=True),
        }
    return {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1200, step=100),
        "max_depth": trial.suggest_int("max_depth", 3, 30),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 12),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.3, 0.5, 1.0]),
    }


def tune(name, X, y, cv, n_trials):
    """Return best params maximizing mean CV R2."""
    def objective(trial):
        params = suggest_params(name, trial)
        model = make_model(name, params)
        scores = cross_val_score(model, X, y, cv=cv, scoring="r2", n_jobs=-1)
        return float(np.mean(scores))

    sampler = optuna.samplers.TPESampler(seed=SEED)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params, study.best_value


def parity_plot(y_true, y_pred, title, path):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_true, y_pred, s=18, alpha=0.6, edgecolor="k", linewidth=0.3)
    lo = min(np.min(y_true), np.min(y_pred))
    hi = max(np.max(y_true), np.max(y_pred))
    ax.plot([lo, hi], [lo, hi], "r--", lw=1)
    ax.set_xlabel("Experimental log k")
    ax.set_ylabel("Predicted log k")
    ax.set_title(title)
    ax.set_aspect("equal", "box")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    df = pd.read_excel(DATA).dropna(subset=["SMILES", "logk"]).reset_index(drop=True)
    feats, keep = [], []
    for i, smi in enumerate(df["SMILES"]):
        v = smiles_to_maccs(str(smi))
        if v is not None:
            feats.append(v); keep.append(i)
    df = df.iloc[keep].reset_index(drop=True)
    X = np.vstack(feats)
    y = df["logk"].to_numpy(dtype=float)
    print(f"Dataset: {X.shape[0]} molecules, {X.shape[1]} MACCS bits")

    outer = KFold(n_splits=N_OUTER, shuffle=True, random_state=SEED)
    summary, final_params = [], {}

    for name in ["XGBoost", "RandomForest"]:
        print(f"\n### {name}: nested CV ({N_OUTER} outer x Optuna {N_TRIALS} trials) ...")
        oof = np.zeros_like(y)
        fold_params = []
        for k, (tr, te) in enumerate(outer.split(X), 1):
            inner = KFold(n_splits=N_INNER, shuffle=True, random_state=SEED + k)
            best, val = tune(name, X[tr], y[tr], inner, N_TRIALS)
            model = make_model(name, best)
            model.fit(X[tr], y[tr])
            oof[te] = model.predict(X[te])
            fold_params.append(best)
            print(f"  fold {k}: inner-CV R2={val:.3f}")
        m = metrics(y, oof)
        print(f"  -> nested-CV  R2={m['R2']:.3f}  RMSE={m['RMSE']:.3f}  MAE={m['MAE']:.3f}")
        summary.append({"Model": name, **{f"nestedCV_{kk}": vv for kk, vv in m.items()}})
        parity_plot(y, oof, f"{name} (nested CV, tuned)",
                    os.path.join(OUTDIR, f"parity_{name}_nestedcv_tuned.png"))
        pred = df[["Compound", "logk"]].copy()
        pred[f"pred_{name}_nestedcv"] = oof
        pred.to_csv(os.path.join(OUTDIR, f"oof_predictions_{name}_tuned.csv"), index=False)

        # final tuning on ALL data for a deployable model + reported best params
        full_cv = KFold(n_splits=N_INNER, shuffle=True, random_state=SEED)
        best_all, val_all = tune(name, X, y, full_cv, N_TRIALS)
        final_params[name] = {"best_params": best_all, "inner_cv_r2": val_all}
        print(f"  final best params (full-data inner-CV R2={val_all:.3f}): {best_all}")

    res = pd.DataFrame(summary)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    print("\n=== Tuned performance (nested CV, unbiased) ===")
    print(res.to_string(index=False))
    res.to_csv(os.path.join(OUTDIR, "metrics_summary_tuned.csv"), index=False)
    with open(os.path.join(OUTDIR, "best_params.json"), "w") as f:
        json.dump(final_params, f, indent=2)
    print(f"\nSaved outputs to: {OUTDIR}")


if __name__ == "__main__":
    main()
