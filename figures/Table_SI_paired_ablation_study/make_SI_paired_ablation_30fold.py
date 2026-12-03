"""
make_SI_paired_ablation_30fold.py
=================================
Rebuild Table S_ (paired comparison of model performance across the 30 nested-CV
folds) from the per-fold training summaries, so the numbers quoted in the text
are reproducible rather than hand-computed.

Unit of comparison is the FOLD (n = 30 = 6 repeats x 5 folds), not the compound
and not the SME fragment. The three models share bit-identical splits because
the outer split is KFold(n_splits=5, shuffle=True, random_state=repeat), whose
seed depends only on the repeat index — so Test metrics pair fold-by-fold on
FoldID. The script asserts that FoldID and n_test match across models before
testing anything.

Statistics per (metric, comparison):
  - two-sided paired t-test        scipy.stats.ttest_rel
  - two-sided Wilcoxon signed-rank scipy.stats.wilcoxon
  - Cohen's d_z                    mean(d) / sd(d, ddof=1)
  - 95% CI of the mean difference  t-based
  - folds favouring A              direction-aware (lower is better for RMSE)

Inputs:
  results/results_GINE_ImplicitH_Kekule_{Multi_v4, Multi_v5, Single_v4}
      /results_*/*_Results_Summary.xlsx

Output (next to this script):
  SI_paired_ablation_30fold_regenerated.xlsx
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
ROOT_DIR = REPO_ROOT
KEKULE = RESULTS_ROOT

OUT_XLSX = BASE_DIR / "SI_paired_ablation_30fold_regenerated.xlsx"

# Display name -> per-fold summary workbook
MODELS = {
    "Multi-modal (full)": (
        RESULTS_ROOT / "results_GINE_ImplicitH_Kekule_Multi_v4"
        / "GINE_ImplicitH_Kekule_Multi_v4_Results_Summary.xlsx"
    ),
    "Multi-modal (C=C ablated)": (
        RESULTS_ROOT / "results_GINE_ImplicitH_Kekule_Multi_v5"
        / "GINE_ImplicitH_Kekule_Multi_v5_Results_Summary.xlsx"
    ),
    "Single-modal": (
        RESULTS_ROOT / "results_GINE_ImplicitH_Kekule_Single_v4"
        / "GINE_ImplicitH_Kekule_Single_v4_Results_Summary.xlsx"
    ),
}

# (display label, column, higher_is_better)
METRICS = [
    ("Test R2",         "Test_R2",         True),
    ("Test RMSE",       "Test_RMSE",       False),
    ("Test Pearson R2", "Test_Pearson_R2", True),
]

COMPARISONS = [
    ("Multi-modal (full)",        "Single-modal"),
    ("Multi-modal (C=C ablated)", "Single-modal"),
    ("Multi-modal (full)",        "Multi-modal (C=C ablated)"),
]

NOTES = [
    "Notes:",
    "All comparisons use the identical 30 cross-validation splits (FoldID and n_test "
    "matched across models); n = 30 paired folds.",
    "Mean A and Mean B are the across-fold means of the test metric. "
    "Mean D = mean of per-fold (A - B).",
    'For Test RMSE, lower is better; "Folds favoring A" is reported direction-aware '
    "(i.e., folds where A has lower RMSE).",
    "p-values from two-sided paired t-test and Wilcoxon signed-rank test. "
    "Cohen dz is the paired effect size. 95% CI is for the mean paired difference.",
    "Models: Single-modal = graph-only GNN; Multi-modal (full) = graph + 9 tabular "
    "descriptors; Multi-modal (C=C ablated) = full multi-modal with the aliphatic C=C "
    "count descriptor removed (8 tabular descriptors).",
]


def load_folds():
    """Read each model's per-fold summary, indexed by FoldID, and check pairing."""
    frames = {}
    for name, path in MODELS.items():
        d = pd.read_excel(path).sort_values("FoldID").reset_index(drop=True)
        frames[name] = d
        print(f"  {name:28s}  {len(d)} folds  <- {path.relative_to(ROOT_DIR)}")

    ref_name, ref = next(iter(frames.items()))
    for name, d in frames.items():
        if name == ref_name:
            continue
        if not np.array_equal(d["FoldID"].to_numpy(), ref["FoldID"].to_numpy()):
            raise ValueError(f"FoldID mismatch between {ref_name} and {name}")
        if not np.array_equal(d["n_test"].to_numpy(), ref["n_test"].to_numpy()):
            raise ValueError(f"n_test mismatch between {ref_name} and {name} "
                             "- the folds are not the same splits")
    print(f"  Pairing verified: FoldID and n_test identical across all "
          f"{len(frames)} models ({len(ref)} folds)")
    return frames


def compare(a, b, higher_is_better):
    """Paired statistics for one metric, arrays already aligned by FoldID."""
    d = a - b
    n = len(d)
    t_stat, t_p = stats.ttest_rel(a, b)
    w_stat, w_p = stats.wilcoxon(a, b)

    sd = d.std(ddof=1)
    dz = d.mean() / sd if sd > 0 else np.nan
    se = sd / np.sqrt(n)
    tcrit = stats.t.ppf(0.975, df=n - 1)

    favour_a = int((d > 0).sum()) if higher_is_better else int((d < 0).sum())

    return {
        "Mean A": a.mean(),
        "Mean B": b.mean(),
        "Mean D (A-B)": d.mean(),
        "t": t_stat,
        "p (paired t)": t_p,
        "p (Wilcoxon)": w_p,
        "Cohen dz": dz,
        "95% CI of D": f"[{d.mean() - tcrit * se:+.4f}, {d.mean() + tcrit * se:+.4f}]",
        "Folds favoring A": f"{favour_a}/{n}",
    }


print("Loading per-fold summaries ...")
folds = load_folds()

print("\nComputing paired statistics ...")
rows = []
for metric_label, col, higher_is_better in METRICS:
    for a_name, b_name in COMPARISONS:
        a = folds[a_name][col].to_numpy(float)
        b = folds[b_name][col].to_numpy(float)
        rows.append({
            "Metric": metric_label,
            "Comparison (A vs B)": f"{a_name} vs {b_name}",
            **compare(a, b, higher_is_better),
        })

table = pd.DataFrame(rows)

show = table.copy()
for c in ["Mean A", "Mean B", "Mean D (A-B)"]:
    show[c] = show[c].map(lambda v: f"{v:+.4f}")
for c in ["t", "Cohen dz"]:
    show[c] = show[c].map(lambda v: f"{v:+.3f}")
for c in ["p (paired t)", "p (Wilcoxon)"]:
    show[c] = show[c].map(lambda v: f"{v:.4f}")
print(show.to_string(index=False))

title = ("Table S_. Paired comparison of model performance across 30 cross-validation "
         "folds (6 repeats x 5 folds)")
SHEET = "paired_ablation"
with pd.ExcelWriter(OUT_XLSX) as w:
    # Title row, then the table, then the notes — written as frames so this does
    # not depend on which Excel engine pandas picked.
    pd.DataFrame([title]).to_excel(w, sheet_name=SHEET, index=False, header=False)
    table.to_excel(w, sheet_name=SHEET, index=False, startrow=2)
    pd.DataFrame(NOTES).to_excel(w, sheet_name=SHEET, index=False, header=False,
                                 startrow=len(table) + 4)

print(f"\nSaved: {OUT_XLSX}")
