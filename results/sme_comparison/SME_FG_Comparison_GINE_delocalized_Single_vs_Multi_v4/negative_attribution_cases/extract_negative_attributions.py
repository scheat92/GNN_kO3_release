"""
extract_negative_attributions.py
=================================
From SME_FG_Comparison_pairs.xlsx, extract every cohort fragment whose
cohort-defining FG receives a NEGATIVE Attr_Mean.

A negative SME attribution means the model believes that FG REDUCES the
predicted logk for that molecule -- a counter-intuitive result for an
ozone-reactive group (Phenol, Alkene, Arylamine, etc.).

Per-model output:
  negative_Single_v4.xlsx   one sheet per cohort, fragments where Single Attr_Mean < 0
  negative_Multi_v4.xlsx    one sheet per cohort, fragments where Multi  Attr_Mean < 0
  negative_summary.xlsx     counts of negative cases per cohort per model
"""

from pathlib import Path
import pandas as pd

BASE_DIR  = Path(__file__).resolve().parent
PAIRS_XLSX = BASE_DIR.parent / "SME_FG_Comparison_pairs.xlsx"

OUT_SINGLE = BASE_DIR / "negative_Single_v4.xlsx"
OUT_MULTI  = BASE_DIR / "negative_Multi_v4.xlsx"
OUT_SUMMARY = BASE_DIR / "negative_summary.xlsx"

KEEP_COLS = [
    "Cohort", "SampleIdx", "Compound", "fg_id", "fg_name",
    "AtomIndices", "N_Atoms_x",
    "Attr_Mean_Single", "Attr_Std_Single", "Attr_Abs_Single",
    "Attr_Mean_Multi",  "Attr_Std_Multi",  "Attr_Abs_Multi",
    "Diff_Multi_minus_Single",
]

xl = pd.ExcelFile(PAIRS_XLSX)
print(f"Sheets in pairs xlsx: {xl.sheet_names}")

summary_rows = []
single_writer = pd.ExcelWriter(OUT_SINGLE)
multi_writer  = pd.ExcelWriter(OUT_MULTI)

for sheet in xl.sheet_names:
    df = pd.read_excel(xl, sheet_name=sheet)
    cohort = df["Cohort"].iloc[0]

    # Keep only columns that exist (handle the N_Atoms_x naming)
    cols = [c for c in KEEP_COLS if c in df.columns]
    df = df[cols].copy()

    neg_single = df[df["Attr_Mean_Single"] < 0].sort_values("Attr_Mean_Single")
    neg_multi  = df[df["Attr_Mean_Multi"]  < 0].sort_values("Attr_Mean_Multi")

    print(f"  {cohort:30s}  total={len(df):3d}  "
          f"Single<0 = {len(neg_single):3d}  Multi<0 = {len(neg_multi):3d}")

    if not neg_single.empty:
        neg_single.to_excel(single_writer, sheet_name=sheet[:31], index=False)
    if not neg_multi.empty:
        neg_multi.to_excel(multi_writer, sheet_name=sheet[:31], index=False)

    summary_rows.append({
        "Cohort":              cohort,
        "N_total_fragments":   len(df),
        "N_negative_Single":   len(neg_single),
        "N_negative_Multi":    len(neg_multi),
        "Frac_negative_Single": len(neg_single) / len(df) if len(df) else 0.0,
        "Frac_negative_Multi":  len(neg_multi)  / len(df) if len(df) else 0.0,
        "N_unique_compounds_neg_Single": neg_single["SampleIdx"].nunique() if not neg_single.empty else 0,
        "N_unique_compounds_neg_Multi":  neg_multi["SampleIdx"].nunique() if not neg_multi.empty else 0,
    })

single_writer.close()
multi_writer.close()

summary_df = pd.DataFrame(summary_rows)
totals = pd.DataFrame([{
    "Cohort":              "TOTAL",
    "N_total_fragments":   summary_df["N_total_fragments"].sum(),
    "N_negative_Single":   summary_df["N_negative_Single"].sum(),
    "N_negative_Multi":    summary_df["N_negative_Multi"].sum(),
    "Frac_negative_Single": summary_df["N_negative_Single"].sum() / summary_df["N_total_fragments"].sum(),
    "Frac_negative_Multi":  summary_df["N_negative_Multi"].sum()  / summary_df["N_total_fragments"].sum(),
    "N_unique_compounds_neg_Single": "-",
    "N_unique_compounds_neg_Multi":  "-",
}])
summary_df = pd.concat([summary_df, totals], ignore_index=True)
summary_df.to_excel(OUT_SUMMARY, index=False)

print("\nSummary:")
print(summary_df.to_string(index=False))
print(f"\nOutputs:\n  {OUT_SINGLE}\n  {OUT_MULTI}\n  {OUT_SUMMARY}")
