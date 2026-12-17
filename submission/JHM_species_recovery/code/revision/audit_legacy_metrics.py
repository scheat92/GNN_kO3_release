"""Reconstruct the historical row-wise GINE summaries from published prediction files."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from utils.common import normalized_weights, safe_pearson_r2, safe_r2, safe_rmse, weighted_rank_ensemble


def reconstruct(tag):
    folder = REPO / "results" / ("results_" + tag)
    rows = pd.read_excel(folder / (tag + "_Results_Prediction.xlsx"))
    held = rows.loc[rows.Dataset.eq("Test")]
    matrix = held.pivot(index="Repeat", columns="SampleIdx", values="Predicted")
    obs = held.pivot(index="Repeat", columns="SampleIdx", values="Observed")
    if matrix.shape != (6, 432) or matrix.isna().any().any() or not np.allclose(obs, obs.iloc[0]):
        raise ValueError(tag + ": incomplete raw held-out predictions")
    y = obs.iloc[0].to_numpy()
    w = normalized_weights([safe_pearson_r2(y, v) for v in matrix.to_numpy()])
    preds = {"equal_raw_OOF": matrix.mean(axis=0).to_numpy(),
             "WeightedOOF6Repeat": np.average(matrix, weights=w, axis=0),
             "RankOOF6Repeat": weighted_rank_ensemble(matrix.to_numpy(), w, y)}
    ens_folder = REPO / "results" / ("results_" + tag + "_FGs")
    archived = pd.read_excel(ens_folder / "CrossValidation_Ensemble_Predictions.xlsx", sheet_name="SamplePredictions")
    archived = archived.set_index("SampleIdx").loc[matrix.columns]
    if not np.allclose(archived.Observed, y, atol=2e-6):
        raise ValueError(tag + ": observed values disagree with archive")
    # Saved Excel observed and float32 fold labels differ by rounding.
    for method in ("WeightedOOF6Repeat", "RankOOF6Repeat"):
        if not np.allclose(preds[method], archived[method + "_Pred"], atol=3e-6):
            raise ValueError(tag + ": reconstruction disagrees with " + method)
    for method in ("WeightedFull30", "RankFull30"):
        preds[method] = archived[method + "_Pred"].to_numpy()
    return [{"release_tag": tag, "prediction": method, "n_rows": len(y),
             "predictive_R2": safe_r2(y, v), "pearson_r_squared": safe_pearson_r2(y, v),
             "RMSE": safe_rmse(y, v), "MAE": float(np.abs(y-v).mean()),
             "label_dependent_aggregation": method != "equal_raw_OOF",
             "contains_training_predictions": method.endswith("Full30")}
            for method, v in preds.items()]


if __name__ == "__main__":
    tags = ("GINE_ImplicitH_Kekule_Multi_v4", "GINE_ImplicitH_Kekule_Single_v4", "GINE_ImplicitH_Kekule_Multi_v5")
    out = REPO.parent / "results" / "legacy_metric_audit.csv"
    pd.DataFrame([row for tag in tags for row in reconstruct(tag)]).to_csv(out, index=False)

