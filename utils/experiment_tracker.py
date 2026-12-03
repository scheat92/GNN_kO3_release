"""
Benchmark experiment tracker.

Collects per-combo metrics from a finished run's results folder and writes one
row to `results/experiments.csv`. Combo metadata (gnn, h_rep, aromaticity,
modality) is INFERRED from the path:
    models/{gnn}/{h_rep}_{aromaticity}/{modality}/...

A run is versioned by its results directory name:
    results_<combo>/      -> version "v1"
    results_<combo>_v2/   -> version "v2"

Rows are UPSERTed: an existing row with the same (combo_id, version) is
replaced, not duplicated.

Sources read (from the explicitly given directories, no ambiguous os.walk
across sibling v1/v2 folders):
    <results_dir>/*_Results_Summary.xlsx          (30 fold rows)
    <fg_results_dir>/*Ensemble_Summary*.xlsx      (4-row ensemble metrics)

Python (one-liner at the end of a training script):
    from experiment_tracker import track
    track(__file__, RESULTS_DIR, FG_RESULTS_DIR)

CLI:
    python utils/experiment_tracker.py <results_dir> [<fg_results_dir>]
"""
from __future__ import annotations

import os
import sys
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BENCHMARK_DIR = os.path.join(_REPO_ROOT, "models")          # models/{gnn}/{h_rep}_{arom}/{modality}/
EXPERIMENTS_CSV = os.path.join(_REPO_ROOT, "results", "experiments.csv")
sys.path.insert(0, os.path.dirname(__file__))  # so `import experiment_tracker` works

ENSEMBLE_NAMES = ["WeightedFull30", "RankFull30", "WeightedOOF6Repeat", "RankOOF6Repeat"]

CSV_COLUMNS = [
    "combo_id", "version", "gnn", "h_rep", "aromaticity", "modality",
    "run_date", "results_dir",
    "Train_R2_Best", "Train_R2_Mean", "Train_R2_Median",
    "Train_RMSE_Best", "Train_RMSE_Mean", "Train_RMSE_Median",
    "Test_R2_Best", "Test_R2_Mean", "Test_R2_Median",
    "Test_RMSE_Best", "Test_RMSE_Mean", "Test_RMSE_Median",
] + [f"{name}_{m}" for name in ENSEMBLE_NAMES for m in ("R2", "RMSE")]


def _infer_from_path(path: str) -> dict:
    """Parse models/{gnn}/{h_rep}_{aromaticity}/{modality}/... from `path`."""
    abspath = os.path.abspath(path)
    rel = os.path.relpath(abspath, BENCHMARK_DIR)
    parts = rel.split(os.sep)
    if len(parts) < 3 or parts[0].startswith(".."):
        raise ValueError(
            f"Path {path!r} is not under {BENCHMARK_DIR}. "
            "Expected models/{gnn}/{h_rep}_{aromaticity}/{modality}/..."
        )
    gnn, h_arom, modality = parts[0], parts[1], parts[2]
    if "_" not in h_arom:
        raise ValueError(f"Cannot parse h_rep/aromaticity from {h_arom!r}")
    h_rep, aromaticity = h_arom.split("_", 1)
    combo_dir = os.path.join(BENCHMARK_DIR, gnn, h_arom, modality)
    return {
        "combo_id": f"{gnn}_{h_rep}_{aromaticity}_{modality}",
        "gnn": gnn, "h_rep": h_rep, "aromaticity": aromaticity, "modality": modality,
        "combo_dir": combo_dir,
    }


def _best_mean_median(series: pd.Series, metric: str) -> tuple[float, float, float]:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return (np.nan, np.nan, np.nan)
    best = s.max() if metric == "R2" else s.min()
    return (float(best), float(s.mean()), float(s.median()))


def _summary_metrics(summary_path: str) -> dict:
    df = pd.read_excel(summary_path)
    out = {}
    for split in ("Train", "Test"):
        for metric in ("R2", "RMSE"):
            best, mean, med = _best_mean_median(df[f"{split}_{metric}"], metric)
            out[f"{split}_{metric}_Best"]   = best
            out[f"{split}_{metric}_Mean"]   = mean
            out[f"{split}_{metric}_Median"] = med
    return out


def _ensemble_metrics(ensemble_path: str) -> dict:
    df = pd.read_excel(ensemble_path).set_index("Ensemble")
    out = {}
    for name in ENSEMBLE_NAMES:
        if name in df.index:
            out[f"{name}_R2"]   = float(df.loc[name, "R2"])
            out[f"{name}_RMSE"] = float(df.loc[name, "RMSE"])
        else:
            out[f"{name}_R2"]   = np.nan
            out[f"{name}_RMSE"] = np.nan
    return out


def _find_first(root: str, substr: str, suffix: str = ".xlsx") -> Optional[str]:
    if not root or not os.path.isdir(root):
        return None
    for dirpath, _, filenames in os.walk(root, followlinks=True):
        for f in sorted(filenames):
            if substr in f and f.endswith(suffix):
                return os.path.join(dirpath, f)
    return None


def _version_of(results_dir: str) -> str:
    """A results directory ending in `_v2` is version v2; otherwise v1."""
    base = os.path.basename(os.path.normpath(results_dir))
    return "v2" if base.endswith("_v2") else "v1"


def track(
    path: str,
    results_dir: Optional[str] = None,
    fg_results_dir: Optional[str] = None,
    csv_path: str = EXPERIMENTS_CSV,
) -> dict:
    """Infer combo metadata from `path`, read metrics from the given directories,
    and UPSERT one row into experiments.csv.

    Parameters
    ----------
    path : str
        Anything under models/{gnn}/{combo}/{modality}/ — typically __file__.
        Used only to infer combo metadata.
    results_dir : str, optional
        The run's main results directory (holds *_Results_Summary.xlsx). When
        omitted, falls back to an ambiguous combo-wide os.walk and prints a
        warning — pass it explicitly to avoid picking up a sibling v1/v2 folder.
    fg_results_dir : str, optional
        The run's FG results directory (holds *Ensemble_Summary*.xlsx).
        Defaults to `results_dir + "_FGs"`.
    """
    meta = _infer_from_path(path)
    combo_dir = meta.pop("combo_dir")

    if results_dir is None:
        print("[WARN] track() called without results_dir; falling back to "
              "ambiguous combo-wide search. Pass RESULTS_DIR explicitly.")
        summary_path  = _find_first(combo_dir, "_Results_Summary")
        ensemble_path = _find_first(combo_dir, "Ensemble_Summary")
        version = "v1"
    else:
        results_dir = os.path.abspath(results_dir)
        if fg_results_dir is None:
            fg_results_dir = results_dir + "_FGs"
        summary_path  = _find_first(results_dir, "_Results_Summary")
        ensemble_path = _find_first(fg_results_dir, "Ensemble_Summary")
        version = _version_of(results_dir)

    row = {
        **meta,
        "version": version,
        "run_date": datetime.now().strftime("%Y-%m-%d"),
        "results_dir": os.path.relpath(combo_dir, BENCHMARK_DIR),
    }
    if summary_path:
        row.update(_summary_metrics(summary_path))
    else:
        print(f"[WARN] *_Results_Summary.xlsx not found for {row['combo_id']} ({version})")
    if ensemble_path:
        row.update(_ensemble_metrics(ensemble_path))
    else:
        print(f"[WARN] *Ensemble_Summary*.xlsx not found for {row['combo_id']} ({version}); "
              "ensemble metrics NaN")
        for name in ENSEMBLE_NAMES:
            row[f"{name}_R2"] = np.nan
            row[f"{name}_RMSE"] = np.nan

    row = {k: row.get(k, np.nan) for k in CSV_COLUMNS}

    # ---- UPSERT: replace any existing (combo_id, version) row -----------------
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        if "version" not in df.columns:
            df["version"] = "v1"  # legacy csv predates versioning
        df = df.reindex(columns=CSV_COLUMNS)
        mask = (df["combo_id"] == row["combo_id"]) & (df["version"] == version)
        n_replaced = int(mask.sum())
        df = df[~mask]
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        n_replaced = 0
        df = pd.DataFrame([row], columns=CSV_COLUMNS)

    df.to_csv(csv_path, index=False)
    action = f"replaced {n_replaced} row(s)" if n_replaced else "appended"
    print(f"[track] {action}: {row['combo_id']} ({version}) "
          f"-> {os.path.relpath(csv_path, BENCHMARK_DIR)}")
    return row


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        print("Usage: python experiment_tracker.py <results_dir> [<fg_results_dir>]")
        sys.exit(1)
    rd = sys.argv[1]
    fg = sys.argv[2] if len(sys.argv) == 3 else None
    track(rd, results_dir=rd, fg_results_dir=fg)
