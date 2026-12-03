"""
reclassify_fg_cohorts_GINE_ImplicitH_delocalized_Multi_v4.py
=============================================================
Re-applies the updated FG rulebook (v0.4-rulebook_v3) and cohort
classification to existing analysis artifacts WITHOUT rerunning the model
or recomputing SHAP values.

Changes applied
---------------
1. FG30 Pyrrole_like (Tier B) added to fg_profiler.py — pyrrole-like
   compounds previously landing in "Others" are now classified as
   "Heteroaromatic".
2. "Electron-rich Heteroaromatic" cohort renamed → "Heteroaromatic".

What this script does
---------------------
Step 1  Re-run profile_smiles (updated fg_profiler) on all compound SMILES
        from CrossValidation_Ensemble_Predictions.xlsx.
Step 2  Rebuild FG_Profile_per_compound.json with updated FG detections.
Step 3  Re-apply updated get_fg_class() → new FG_class per SampleIdx.
Step 4  Patch FG_class column in all sheets of the OOF SHAP xlsx.

Inputs
------
  results_GINE_ImplicitH_delocalized_Multi_v4_FGs/
      CrossValidation_Ensemble_Predictions.xlsx
  results_GINE_ImplicitH_delocalized_Multi_v4/shap_results/
      shap_values_oof_GINE_ImplicitH_delocalized_Multi_v4.xlsx

Outputs
-------
  results_GINE_ImplicitH_delocalized_Multi_v4_FGs/
      FG_Profile_per_compound.json          (updated, overwrites old)
  results_GINE_ImplicitH_delocalized_Multi_v4/shap_results/
      shap_values_oof_GINE_ImplicitH_delocalized_Multi_v4.xlsx  (updated in-place)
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
import json
import os
import sys
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = REPO_ROOT
for _p in [str(ROOT_DIR), str(BASE_DIR)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from utils.common import save_json  # noqa: E402
from utils.fg_profiler import (  # noqa: E402
    FG_DICT, FG_NAME_MAP, FG_TIER_MAP, RULEBOOK_VERSION, profile_smiles,
)

TAG        = "GINE_ImplicitH_delocalized_Multi_v4"
RESULTS_DIR = RESULTS_ROOT / f"results_{TAG}"
FG_DIR      = RESULTS_ROOT / f"results_{TAG}_FGs"
FG_JSON     = FG_DIR / "FG_Profile_per_compound.json"
PRED_XLSX   = FG_DIR / "CrossValidation_Ensemble_Predictions.xlsx"
SHAP_XLSX   = RESULTS_DIR / "shap_results" / f"shap_values_oof_{TAG}.xlsx"

print(f"Rulebook version : {RULEBOOK_VERSION}")


# ── Updated FG cohort assignment (mirrors shap_ig get_fg_class, v0.4) ──────────
_REACTIVE_TIERS  = {"A", "B", "C"}
_HIGHER_THAN_EH  = {1, 2, 3, 4, 5, 6, 12, 13, 23, 25}
_EH_FGS          = {9, 14, 24, 26, 30}    # 30 = Pyrrole_like


def get_fg_class(detected_fgs: list) -> str:
    reactive  = [fg for fg in detected_fgs if FG_TIER_MAP.get(fg) in _REACTIVE_TIERS]
    all_det   = set(detected_fgs)
    has_phenol     = bool({1, 2} & set(reactive))
    has_arylamine  = bool({3, 4, 23} & set(reactive))
    has_alkylamine = bool({5, 6} & set(reactive))
    has_aryl_ether = 25 in all_det
    has_al_s       = bool({12, 13} & set(reactive))
    has_alkene     = 15 in all_det
    has_eh         = bool(_EH_FGS & all_det) and not bool(_HIGHER_THAN_EH & all_det)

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


# ── Step 1: Re-run profile_smiles ───────────────────────────────────────────────
print(f"\n[Step 1] Re-profiling compounds with updated rulebook …")
pred_df = pd.read_excel(PRED_XLSX, sheet_name="SamplePredictions")
print(f"  {len(pred_df)} compounds")

profiles = []
for smiles in pred_df["SMILES"]:
    profiles.append(profile_smiles(str(smiles)))

n_errors = sum(1 for p in profiles if "error" in p)
if n_errors:
    print(f"  [WARN] {n_errors} SMILES failed RDKit parsing")


# ── Step 2: Rebuild FG JSON ─────────────────────────────────────────────────────
print(f"\n[Step 2] Rebuilding {FG_JSON.name} …")

fg_legend = [
    {"FG_ID": k, "Name": FG_NAME_MAP[k], "Tier": FG_TIER_MAP[k], "SMARTS": FG_DICT[k][1]}
    for k in sorted(FG_DICT.keys())
]

json_records = []
for (_, row), prof in zip(pred_df.iterrows(), profiles):
    rec = {
        "Compound":                 row["Compound"],
        "SMILES":                   row["SMILES"],
        "log_kO3_obs":              round(float(row["Observed"]),                  4),
        "log_kO3_pred_WeightedOOF": round(float(row["WeightedOOF6Repeat_Pred"]),   4),
        "log_kO3_pred_RankOOF":     round(float(row["RankOOF6Repeat_Pred"]),       4),
        "detected_FGs":             prof["detected_fg_ids"],
        "reactive_FGs":             prof["reactive_fg_ids"],
        "tier_A_count":             prof["tier_counts"]["A"],
        "tier_B_count":             prof["tier_counts"]["B"],
        "tier_C_count":             prof["tier_counts"]["C"],
    }
    if "error" in prof:
        rec["parse_error"] = prof["error"]
    json_records.append(rec)

save_json(str(FG_JSON), {
    "rulebook_version": RULEBOOK_VERSION,
    "n_compounds":      len(json_records),
    "FG_TIER_MAP":      {str(k): v for k, v in FG_TIER_MAP.items()},
    "FG_NAME_MAP":      {str(k): v for k, v in FG_NAME_MAP.items()},
    "compounds":        json_records,
})
print(f"  Saved → {FG_JSON}")


# ── Step 3: Compute new FG_class per SampleIdx ─────────────────────────────────
print(f"\n[Step 3] Applying updated get_fg_class …")

new_fg_class = {}
for (_, row), prof in zip(pred_df.iterrows(), profiles):
    sidx = int(row["SampleIdx"])
    new_fg_class[sidx] = get_fg_class(prof["detected_fg_ids"])

# Compare with old FG_class (from current SHAP XLSX)
old_tab = pd.read_excel(SHAP_XLSX, sheet_name="Tabular_SHAP",
                        usecols=["SampleIdx", "Compound", "FG_class"])
changes = []
for _, row in old_tab.iterrows():
    sidx    = int(row["SampleIdx"])
    old_cls = str(row["FG_class"])
    new_cls = new_fg_class.get(sidx, old_cls)
    if old_cls != new_cls:
        changes.append({
            "SampleIdx": sidx,
            "Compound":  row["Compound"],
            "Old":       old_cls,
            "New":       new_cls,
        })

print(f"  Reclassified compounds: {len(changes)}")
if changes:
    changes_df = pd.DataFrame(changes)
    print(changes_df.to_string(index=False))

# New distribution
new_dist = pd.Series(new_fg_class.values()).value_counts().sort_values(ascending=False)
print(f"\n  New FG_class distribution:")
print(new_dist.to_string())


# ── Step 4: Patch FG_class in all SHAP XLSX sheets ─────────────────────────────
print(f"\n[Step 4] Patching {SHAP_XLSX.name} …")

xl         = pd.ExcelFile(SHAP_XLSX)
sheet_dfs  = {}
for sheet in xl.sheet_names:
    df = xl.parse(sheet)
    if "FG_class" in df.columns and "SampleIdx" in df.columns:
        df["FG_class"] = df["SampleIdx"].map(
            lambda x: new_fg_class.get(int(x), df.loc[df["SampleIdx"] == x, "FG_class"].iloc[0])
        )
    sheet_dfs[sheet] = df

with pd.ExcelWriter(SHAP_XLSX, engine="openpyxl") as writer:
    for sheet, df in sheet_dfs.items():
        df.to_excel(writer, sheet_name=sheet, index=False)

print(f"  Saved (in-place) → {SHAP_XLSX}")
print("\nDone. Re-run shap_heatmap_FG to regenerate the figure.")
