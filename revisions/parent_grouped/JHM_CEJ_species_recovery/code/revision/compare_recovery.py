"""Compare paired, parent-held-out predictions with and without the recovered rows."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"


def summarize(frame, cohort):
    folds = []
    for (model, fold), values in frame.groupby(["model", "outer_fold"]):
        y = values.logk
        p = values.predicted
        folds.append(dict(model=model, outer_fold=fold, records=len(values),
                          parents=values.parent_id.nunique(), R2=r2_score(y, p),
                          RMSE=mean_squared_error(y, p) ** 0.5, MAE=mean_absolute_error(y, p)))
    fold_table = pd.DataFrame(folds)
    summary = fold_table.groupby("model").agg(
        test_rows=("records", "sum"), test_parents=("parents", "sum"),
        mean_test_R2=("R2", "mean"), sd_test_R2=("R2", "std"),
        mean_test_RMSE=("RMSE", "mean"), mean_test_MAE=("MAE", "mean")).reset_index()
    summary.insert(0, "cohort", cohort)
    fold_table.insert(0, "cohort", cohort)
    return summary, fold_table


def main():
    keys = ["model", "row_id"]
    old = pd.read_csv(ROOT / "code/data/strict376_predictions.csv").set_index(keys, verify_integrity=True)
    new = pd.read_csv(RESULTS / "oof_predictions.csv").set_index(keys, verify_integrity=True)
    added = pd.read_csv(ROOT / "code/data/recovered_species.csv")
    old_ids = set(old.index.get_level_values("row_id"))
    all_ids = set(new.index.get_level_values("row_id"))
    if not old_ids < all_ids or all_ids - old_ids != set(added.row_id) or len(old_ids) != 376:
        raise ValueError("The two cohorts differ beyond the 13 documented species corrections.")
    common = new.loc[old.index]
    if (not np.allclose(old.logk, common.logk, atol=1e-8, rtol=0)
            or not old[["outer_fold", "parent_id"]].equals(common[["outer_fold", "parent_id"]])):
        raise ValueError("A common record changed its target, fold, or parent.")
    sets = [(old, "strict_376"), (new, "recovered_389"), (common, "recovered_model_on_original_376")]
    tables = [summarize(frame.reset_index(), cohort) for frame, cohort in sets]
    for idx, file in enumerate(["cohort_comparison.csv", "cohort_comparison_by_fold.csv"]):
        pd.concat([t[idx] for t in tables], ignore_index=True).to_csv(RESULTS / file, index=False)
    extra = new.reset_index().merge(added[["row_id", "source_doi"]], on="row_id", validate="many_to_one")
    extra["error_log10"] = extra.predicted - extra.logk
    extra.to_csv(RESULTS / "recovered_records_oof.csv", index=False)


if __name__ == "__main__":
    main()
