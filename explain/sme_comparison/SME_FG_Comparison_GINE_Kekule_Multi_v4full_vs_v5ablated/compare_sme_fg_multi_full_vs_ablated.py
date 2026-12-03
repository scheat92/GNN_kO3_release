"""
compare_sme_fg_multi_full_vs_ablated.py
=======================================
Within-multi-modal ablation: pair SME (Substructure-Mask-Explanation) FG-level
attributions between the FULL multi-modal model (GINE ImplicitH Kekule Multi v4,
which includes the global aliphatic C=C-count tabular descriptor) and the
ABLATED multi-modal model (Multi v5 = identical except n_aliphatic_CC removed).

Both models are multi-modal and differ in exactly one tabular feature, so this
isolates the effect of the global C=C-count descriptor on local site attribution.
Pairing is by (SampleIdx, Compound, fg_id, fg_name, AtomIndices); fg_name is
normalized first (legacy N-heteroaromatic fallback rename).

Outputs (next to this script):
  SME_FG_Comparison_stats.xlsx   per-cohort statistics (Ablated - Full)
  SME_FG_Comparison_pairs.xlsx   raw paired fragments (cols Attr_Mean_Full / _Ablated)
"""

# --- repository paths --------------------------------------------------------
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
from project_paths import REPO_ROOT, RESULTS_ROOT, FULLDATASET_V4_XLSX, model_dir  # noqa: E402,F401
# -----------------------------------------------------------------------------
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = RESULTS_ROOT / "sme_comparison" / BASE_DIR.name
OUT_DIR.mkdir(parents=True, exist_ok=True)
ROOT_DIR = REPO_ROOT

FULL_SME_CSV = (
    RESULTS_ROOT / "results_GINE_ImplicitH_Kekule_Multi_v4" / "sme_results" / "true"
    / "sme_local_fg_true_GINE_ImplicitH_Kekule_Multi_v4.csv"
)
ABLATED_SME_CSV = (
    RESULTS_ROOT / "results_GINE_ImplicitH_Kekule_Multi_v5" / "sme_results" / "true"
    / "sme_local_fg_true_GINE_ImplicitH_Kekule_Multi_v5.csv"
)
COHORT_XLSX = (
    RESULTS_ROOT / "results_GINE_ImplicitH_Kekule_Multi_v5" / "shap_results"
    / "shap_values_oof_GINE_ImplicitH_Kekule_Multi_v5.xlsx"
)

OUT_STATS = OUT_DIR / "SME_FG_Comparison_stats.xlsx"
OUT_PAIRS = OUT_DIR / "SME_FG_Comparison_pairs.xlsx"

COHORT_FG_IDS = {
    "Phenol/Phenoxide": {1, 2},
    "Arylamine":        {3, 4, 23},
    "Alkylamine":       {5, 6},
    "Aryl Ether":       {25},
    "Aliphatic S":      {12, 13},
    "Alkene":           {15},
    "Heteroaromatic":   {8, 9, 10, 11, 14, 24, 30, 31},
}
COHORT_ORDER = [
    "Phenol/Phenoxide", "Arylamine", "Heteroaromatic",
    "Alkene", "Aliphatic S", "Aryl Ether", "Alkylamine",
]
FGNAME_REMAP = {"ElectronRich_HetAryl_N_fallback": "HetAryl_N_fallback"}

print("Loading SME csvs ...")
df_full = pd.read_csv(FULL_SME_CSV)
df_abl = pd.read_csv(ABLATED_SME_CSV)
df_full["fg_name"] = df_full["fg_name"].replace(FGNAME_REMAP)
df_abl["fg_name"] = df_abl["fg_name"].replace(FGNAME_REMAP)
print(f"  Full rows: {len(df_full)}  |  Ablated rows: {len(df_abl)}")

cohort_df = pd.read_excel(COHORT_XLSX, sheet_name="Tabular_SHAP")[
    ["SampleIdx", "Compound", "FG_class"]
]


def build_paired(cohort_name, fg_ids):
    members = set(cohort_df.loc[cohort_df["FG_class"] == cohort_name, "SampleIdx"].astype(int))

    def _slice(df):
        m = df[df["SampleIdx"].isin(members) & df["fg_id"].isin(fg_ids)].copy()
        return m[["SampleIdx", "Compound", "fg_id", "fg_name",
                  "AtomIndices", "Attr_Mean"]]

    f = _slice(df_full).rename(columns={"Attr_Mean": "Attr_Mean_Full"})
    a = _slice(df_abl).rename(columns={"Attr_Mean": "Attr_Mean_Ablated"})
    paired = f.merge(a, on=["SampleIdx", "Compound", "fg_id", "fg_name", "AtomIndices"],
                     how="inner", validate="one_to_one")
    paired["Cohort"] = cohort_name
    return paired


def summarize(paired, cohort_name):
    n = len(paired)
    if n == 0:
        return {"Cohort": cohort_name, "N_pairs": 0}
    f = paired["Attr_Mean_Full"].to_numpy(float)
    a = paired["Attr_Mean_Ablated"].to_numpy(float)
    d = a - f
    t_stat, t_p = stats.ttest_rel(a, f)
    se = d.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
    tcrit = stats.t.ppf(0.975, df=max(n - 1, 1))
    return {
        "Cohort": cohort_name, "N_pairs": n,
        "Full_Mean": float(f.mean()), "Full_Median": float(np.median(f)),
        "Ablated_Mean": float(a.mean()), "Ablated_Median": float(np.median(a)),
        "MeanDiff_Ablated_minus_Full": float(d.mean()),
        "MeanDiff_95CI_low": float(d.mean() - tcrit * se),
        "MeanDiff_95CI_high": float(d.mean() + tcrit * se),
        "Paired_t": float(t_stat), "Paired_t_p": float(t_p),
    }


all_pairs, all_stats = [], []
print("\nBuilding paired comparisons ...")
for cohort in COHORT_ORDER:
    paired = build_paired(cohort, COHORT_FG_IDS[cohort])
    print(f"  {cohort:30s}  paired fragments: {len(paired)}")
    if not paired.empty:
        all_pairs.append(paired)
    all_stats.append(summarize(paired, cohort))

stats_df = pd.DataFrame(all_stats)
print("\nPer-cohort statistics:")
print(stats_df.round(3).to_string(index=False))

with pd.ExcelWriter(OUT_STATS) as w:
    stats_df.to_excel(w, sheet_name="PerCohortStats", index=False)
with pd.ExcelWriter(OUT_PAIRS) as w:
    for paired in all_pairs:
        sheet = paired["Cohort"].iloc[0].replace("/", "_").replace(" ", "_")[:31]
        paired.to_excel(w, sheet_name=sheet, index=False)

print(f"\nDone.\n  Stats: {OUT_STATS}\n  Pairs: {OUT_PAIRS}")
