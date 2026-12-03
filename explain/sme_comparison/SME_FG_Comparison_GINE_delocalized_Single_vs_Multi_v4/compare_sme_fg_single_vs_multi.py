"""
compare_sme_fg_single_vs_multi.py
==================================
Compare SME (Substructure-Mask-Explanation) FG-level attributions between
GINE_ImplicitH_delocalized Single v4 and Multi v4 models.

For each FG cohort (assigned per-compound by the priority-based classification
used in the SHAP heatmap), this script extracts fragment-level Attr_Mean for
the cohort-defining FG(s), pairs the values across Single and Multi by
(SampleIdx, fg_id, AtomIndices), and computes:
  - N matched pairs
  - Single / Multi mean, std, median
  - Multi - Single mean difference + 95% CI
  - paired t-test  (parametric)
  - Wilcoxon signed-rank test  (non-parametric)
  - Cohen's d (paired)

Cohort -> target FG IDs (from fg_aromatic_composition_*_v4.py docstring):
  Phenol/Phenoxide               {1, 2}
  Arylamine                      {3, 4, 23}
  Alkylamine                     {5, 6}
  Aryl Ether                     {25}
  Aliphatic S                    {12, 13}
  Alkene                         {15}
  Electron-rich Heteroaromatic   {9, 14, 24, 26}

Outputs (next to this script):
  SME_FG_Comparison_stats.xlsx          per-cohort statistics
  SME_FG_Comparison_pairs.xlsx          raw paired fragments per cohort
  plots/<cohort>_boxplot.png            distribution of Attr_Mean by model
  plots/<cohort>_scatter.png            Single vs Multi paired scatter
  plots/cohort_meandiff_summary.png     summary bar chart of mean differences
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
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# -- Paths ---------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = RESULTS_ROOT / "sme_comparison" / BASE_DIR.name
OUT_DIR.mkdir(parents=True, exist_ok=True)
ROOT_DIR = REPO_ROOT

SINGLE_SME_CSV = (
    RESULTS_ROOT / "results_GINE_ImplicitH_delocalized_Single_v4" / "sme_results" / "true"
    / "sme_local_fg_true_GINE_ImplicitH_delocalized_Single_v4.csv"
)
MULTI_SME_CSV = (
    RESULTS_ROOT / "results_GINE_ImplicitH_delocalized_Multi_v4" / "sme_results" / "true"
    / "sme_local_fg_true_GINE_ImplicitH_delocalized_Multi_v4.csv"
)
COHORT_XLSX = (
    RESULTS_ROOT / "results_GINE_ImplicitH_delocalized_Multi_v4" / "shap_results"
    / "shap_values_oof_GINE_ImplicitH_delocalized_Multi_v4.xlsx"
)

OUT_STATS = OUT_DIR / "SME_FG_Comparison_stats.xlsx"
OUT_PAIRS = OUT_DIR / "SME_FG_Comparison_pairs.xlsx"
PLOTS_DIR = OUT_DIR / "plots"
PLOTS_DIR.mkdir(exist_ok=True)

# -- Cohort -> target FG ID set -----------------------------------------------
COHORT_FG_IDS = {
    "Phenol/Phenoxide":             {1, 2},
    "Arylamine":                    {3, 4, 23},
    "Alkylamine":                   {5, 6},
    "Aryl Ether":                   {25},
    "Aliphatic S":                  {12, 13},
    "Alkene":                       {15},
    "Electron-rich Heteroaromatic": {9, 14, 24, 26},
}
# Cohort display order (decreasing O3 reactivity, roughly)
COHORT_ORDER = [
    "Phenol/Phenoxide", "Arylamine", "Electron-rich Heteroaromatic",
    "Alkene", "Aliphatic S", "Aryl Ether", "Alkylamine",
]


# -- Load data -----------------------------------------------------------------
print(f"Loading SME csvs ...")
df_single = pd.read_csv(SINGLE_SME_CSV)
df_multi  = pd.read_csv(MULTI_SME_CSV)
print(f"  Single rows: {len(df_single)}  |  Multi rows: {len(df_multi)}")

print(f"Loading cohort assignments from Multi v4 SHAP xlsx ...")
cohort_df = pd.read_excel(COHORT_XLSX, sheet_name="Tabular_SHAP")[
    ["SampleIdx", "Compound", "FG_class"]
]
print(f"  cohort rows: {len(cohort_df)}  |  cohorts: {cohort_df['FG_class'].nunique()}")
print(cohort_df["FG_class"].value_counts())


# -- Build paired fragment dataframe per cohort -------------------------------
def build_paired(cohort_name: str, fg_ids: set) -> pd.DataFrame:
    """Return paired rows for one cohort.

    Filters by:
      - SampleIdx in cohort
      - fg_id in target set
    Then inner-joins Single & Multi on (SampleIdx, fg_id, AtomIndices).
    """
    members = cohort_df.loc[cohort_df["FG_class"] == cohort_name, "SampleIdx"]
    members = set(members.astype(int))

    def _slice(df):
        m = df[df["SampleIdx"].isin(members) & df["fg_id"].isin(fg_ids)].copy()
        return m[["SampleIdx", "Compound", "fg_id", "fg_name",
                  "AtomIndices", "Attr_Mean", "Attr_Std", "Attr_Abs"]]

    s = _slice(df_single).rename(
        columns={"Attr_Mean": "Attr_Mean_Single",
                 "Attr_Std":  "Attr_Std_Single",
                 "Attr_Abs":  "Attr_Abs_Single"}
    )
    m = _slice(df_multi).rename(
        columns={"Attr_Mean": "Attr_Mean_Multi",
                 "Attr_Std":  "Attr_Std_Multi",
                 "Attr_Abs":  "Attr_Abs_Multi"}
    )
    paired = s.merge(
        m, on=["SampleIdx", "Compound", "fg_id", "fg_name", "AtomIndices"],
        how="inner", validate="one_to_one",
    )
    paired["Cohort"] = cohort_name
    paired["Diff_Multi_minus_Single"] = (
        paired["Attr_Mean_Multi"] - paired["Attr_Mean_Single"]
    )
    return paired


def cohen_d_paired(diff: np.ndarray) -> float:
    sd = diff.std(ddof=1)
    return float(diff.mean() / sd) if sd > 0 else float("nan")


def summarize(paired: pd.DataFrame, cohort_name: str) -> dict:
    n = len(paired)
    if n == 0:
        return {"Cohort": cohort_name, "N_pairs": 0}

    s = paired["Attr_Mean_Single"].to_numpy(float)
    m = paired["Attr_Mean_Multi"].to_numpy(float)
    d = m - s

    # paired t-test
    t_stat, t_p = stats.ttest_rel(m, s)
    # Wilcoxon (signed-rank); needs nonzero diffs
    try:
        w_stat, w_p = stats.wilcoxon(d, zero_method="wilcox")
    except ValueError:
        w_stat, w_p = float("nan"), float("nan")

    # 95% CI for mean diff
    se   = d.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
    tcrit = stats.t.ppf(0.975, df=max(n - 1, 1))
    ci_lo = d.mean() - tcrit * se
    ci_hi = d.mean() + tcrit * se

    return {
        "Cohort":         cohort_name,
        "N_compounds":    int(paired["SampleIdx"].nunique()),
        "N_pairs":        n,
        "FG_IDs":         ",".join(str(x) for x in sorted(set(paired["fg_id"]))),
        "FG_Names":       ",".join(sorted(set(paired["fg_name"]))),

        "Single_Mean":    float(s.mean()),
        "Single_Std":     float(s.std(ddof=1)),
        "Single_Median":  float(np.median(s)),
        "Multi_Mean":     float(m.mean()),
        "Multi_Std":      float(m.std(ddof=1)),
        "Multi_Median":   float(np.median(m)),

        "MeanDiff_Multi_minus_Single": float(d.mean()),
        "MeanDiff_95CI_low":           float(ci_lo),
        "MeanDiff_95CI_high":          float(ci_hi),
        "Cohen_d_paired":              cohen_d_paired(d),

        "Paired_t":      float(t_stat),
        "Paired_t_p":    float(t_p),
        "Wilcoxon_W":    float(w_stat),
        "Wilcoxon_p":    float(w_p),
    }


# -- Run per cohort ------------------------------------------------------------
print("\nBuilding paired comparisons ...")
all_pairs, all_stats = [], []
for cohort in COHORT_ORDER:
    paired = build_paired(cohort, COHORT_FG_IDS[cohort])
    print(f"  {cohort:30s}  paired fragments: {len(paired)}")
    if not paired.empty:
        all_pairs.append(paired)
    all_stats.append(summarize(paired, cohort))

stats_df = pd.DataFrame(all_stats)
print("\nPer-cohort statistics:")
print(stats_df.to_string(index=False))


# -- Save Excel ----------------------------------------------------------------
print(f"\nWriting Excel: {OUT_STATS.name}")
with pd.ExcelWriter(OUT_STATS) as w:
    stats_df.to_excel(w, sheet_name="PerCohortStats", index=False)

print(f"Writing raw pairs: {OUT_PAIRS.name}")
with pd.ExcelWriter(OUT_PAIRS) as w:
    for paired in all_pairs:
        sheet = paired["Cohort"].iloc[0].replace("/", "_").replace(" ", "_")[:31]
        paired.to_excel(w, sheet_name=sheet, index=False)


# -- Plots ---------------------------------------------------------------------
print(f"\nWriting plots to {PLOTS_DIR}/ ...")

# (a) Per-cohort boxplot + scatter
for paired in all_pairs:
    cohort = paired["Cohort"].iloc[0]
    fname  = cohort.replace("/", "_").replace(" ", "_")

    # Boxplot Single vs Multi
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.boxplot(
        [paired["Attr_Mean_Single"], paired["Attr_Mean_Multi"]],
        labels=["Single v4", "Multi v4"],
        showmeans=True,
        meanprops=dict(marker="D", markerfacecolor="white",
                       markeredgecolor="black", markersize=6),
    )
    # scatter overlay
    for i, col in enumerate(["Attr_Mean_Single", "Attr_Mean_Multi"], start=1):
        x = np.random.normal(i, 0.04, size=len(paired))
        ax.scatter(x, paired[col], alpha=0.4, s=14, color="tab:blue")
    ax.axhline(0, color="grey", lw=0.6, ls="--")
    ax.set_ylabel("Attr_Mean (SME)")
    ax.set_title(f"{cohort}\nFG fragments (n={len(paired)})")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / f"{fname}_boxplot.png", dpi=160)
    plt.close(fig)

    # Paired scatter Single vs Multi
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(paired["Attr_Mean_Single"], paired["Attr_Mean_Multi"],
               alpha=0.55, s=22, edgecolor="black", linewidth=0.3)
    lo = min(paired["Attr_Mean_Single"].min(), paired["Attr_Mean_Multi"].min())
    hi = max(paired["Attr_Mean_Single"].max(), paired["Attr_Mean_Multi"].max())
    pad = (hi - lo) * 0.05
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad],
            color="grey", lw=0.7, ls="--", label="y = x")
    ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlabel("Attr_Mean (Single v4)")
    ax.set_ylabel("Attr_Mean (Multi v4)")
    ax.set_title(f"{cohort} (n={len(paired)})")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / f"{fname}_scatter.png", dpi=160)
    plt.close(fig)

# (b) Summary mean-diff bar chart with 95% CI + p-value annotations
fig, ax = plt.subplots(figsize=(8.5, 4.8))
plot_df = stats_df[stats_df["N_pairs"] > 0].copy()
xs = np.arange(len(plot_df))
heights = plot_df["MeanDiff_Multi_minus_Single"].to_numpy(float)
errs_lo = heights - plot_df["MeanDiff_95CI_low"].to_numpy(float)
errs_hi = plot_df["MeanDiff_95CI_high"].to_numpy(float) - heights
colors  = ["tab:red" if p < 0.05 else "tab:grey"
           for p in plot_df["Paired_t_p"]]
ax.bar(xs, heights, yerr=[errs_lo, errs_hi], color=colors, capsize=4,
       edgecolor="black", linewidth=0.5)
ax.axhline(0, color="black", lw=0.6)
ax.set_xticks(xs)
ax.set_xticklabels(plot_df["Cohort"], rotation=25, ha="right")
ax.set_ylabel("Mean Δ Attr_Mean  (Multi − Single)")
ax.set_title("Per-cohort SME attribution: Multi v4 − Single v4 (95% CI)\n"
             "red = paired t-test p < 0.05")
for x, p, n in zip(xs, plot_df["Paired_t_p"], plot_df["N_pairs"]):
    ax.text(x, ax.get_ylim()[1] * 0.97,
            f"p={p:.2g}\nn={n}", ha="center", va="top", fontsize=8)
fig.tight_layout()
fig.savefig(PLOTS_DIR / "cohort_meandiff_summary.png", dpi=160)
plt.close(fig)

print("\nDone.")
print(f"  Stats:  {OUT_STATS}")
print(f"  Pairs:  {OUT_PAIRS}")
print(f"  Plots:  {PLOTS_DIR}/")
