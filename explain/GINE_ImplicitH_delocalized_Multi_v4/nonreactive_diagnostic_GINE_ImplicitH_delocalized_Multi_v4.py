"""
nonreactive_diagnostic_GINE_ImplicitH_delocalized_Multi_v4.py
=============================================================
Diagnostic for the "Non-reactive" FG cohort.

Questions answered
------------------
1. Does the Non-reactive cohort actually have lower logk than other cohorts?
   → FG-class-wise logk boxplot.

2. What functional groups ARE detected in Non-reactive compounds (Tier D/E)?
   → Frequency table of detected FGs among Non-reactive compounds.

3. Are there high-logk outliers inside Non-reactive that might be
   misclassified (a reactive FG missed by the rulebook)?
   → Ranked list of Non-reactive compounds by observed logk.

4. For aromatic Non-reactive compounds specifically:
   → What structural patterns do they show?  (deactivated ring vs. other)

Outputs
-------
  results_GINE_ImplicitH_delocalized_Multi_v4/
      nonreactive_diagnostic_logk_boxplot.png / .pdf
      nonreactive_diagnostic_fg_profile.csv      (per-compound FG details)
      nonreactive_diagnostic_fg_freq.csv         (FG frequency table)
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
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ── Paths ───────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = REPO_ROOT
for _p in [str(ROOT_DIR), str(BASE_DIR)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from project_paths import DATASET2_V3_SDF_DIR  # noqa: E402
from openbabel import openbabel  # noqa: E402

openbabel.obErrorLog.SetOutputLevel(0)

TAG         = "GINE_ImplicitH_delocalized_Multi_v4"
RESULTS_DIR = RESULTS_ROOT / f"results_{TAG}"
FG_DIR      = RESULTS_ROOT / f"results_{TAG}_FGs"
SHAP_XLSX   = RESULTS_DIR / "shap_results" / f"shap_values_oof_{TAG}.xlsx"
FG_JSON     = FG_DIR / "FG_Profile_per_compound.json"

OUT_BOX_PNG = RESULTS_DIR / "nonreactive_diagnostic_logk_boxplot.png"
OUT_BOX_PDF = RESULTS_DIR / "nonreactive_diagnostic_logk_boxplot.pdf"
OUT_PROFILE = RESULTS_DIR / "nonreactive_diagnostic_fg_profile.csv"
OUT_FREQ    = RESULTS_DIR / "nonreactive_diagnostic_fg_freq.csv"

# ── Fonts ───────────────────────────────────────────────────────────────────────
for _p in ["/mnt/c/Windows/Fonts/arial.ttf", "/mnt/c/Windows/Fonts/Arial.ttf",
           "/usr/share/fonts/truetype/msttcorefonts/Arial.ttf"]:
    if os.path.exists(_p):
        fm.fontManager.addfont(_p)
        break
plt.rcParams["font.family"] = ["Arial", "DejaVu Sans"]
plt.rcParams["pdf.fonttype"] = 42

EXCLUDE_FG = {"Phenol + Arylamine"}

FG_RENAME = {"Electron-rich Heteroaromatic": "e⁻-rich\nHetarom."}

COHORT_ORDER = [
    "Phenol/Phenoxide", "Arylamine", "Alkylamine",
    "Aryl Ether", "Aliphatic S", "Alkene",
    "Electron-rich Heteroaromatic", "Non-reactive",
]

# Highlight color for Non-reactive
PALETTE = {c: "#4c72b0" for c in COHORT_ORDER}
PALETTE["Non-reactive"] = "#dd4444"


# ── Load data ────────────────────────────────────────────────────────────────────
print("Reading SHAP xlsx …")
shap_df = pd.read_excel(SHAP_XLSX, sheet_name="Tabular_SHAP",
                        usecols=["SampleIdx", "Compound", "Observed", "FG_class"])
shap_df = shap_df[~shap_df["FG_class"].isin(EXCLUDE_FG)].reset_index(drop=True)

print("Reading FG JSON …")
with open(FG_JSON) as f:
    fg_payload = json.load(f)

fg_name_map = {int(k): v for k, v in fg_payload["FG_NAME_MAP"].items()}
fg_tier_map = {int(k): v for k, v in fg_payload["FG_TIER_MAP"].items()}

# Build SampleIdx → FG profile dict
pred_xlsx = FG_DIR / "CrossValidation_Ensemble_Predictions.xlsx"
pred_df   = pd.read_excel(pred_xlsx, sheet_name="SamplePredictions")
fg_by_sidx = {
    int(s): c
    for s, c in zip(pred_df["SampleIdx"].values, fg_payload["compounds"])
}


# ── Aromaticity check (OpenBabel, matching model feature 13) ─────────────────────
def ob_has_aromatic_from_smiles(smiles: str) -> bool:
    conv = openbabel.OBConversion()
    conv.SetInFormat("smi")
    mol = openbabel.OBMol()
    conv.ReadString(mol, smiles)
    if mol.NumAtoms() == 0:
        return False
    return any(atom.IsAromatic() for atom in openbabel.OBMolAtomIter(mol))


# ── Build per-compound table ──────────────────────────────────────────────────────
rows = []
for _, row in shap_df.iterrows():
    sidx     = int(row["SampleIdx"])
    cname    = str(row["Compound"])
    fg_class = str(row["FG_class"])
    logk     = float(row["Observed"])

    payload      = fg_by_sidx.get(sidx, {})
    detected_ids = payload.get("detected_FGs", [])
    reactive_ids = payload.get("reactive_FGs", [])
    smiles       = payload.get("SMILES", "")

    detected_names = [fg_name_map.get(i, f"FG{i}") for i in detected_ids]
    reactive_names = [fg_name_map.get(i, f"FG{i}") for i in reactive_ids]
    tier_d_e_names = [fg_name_map.get(i, f"FG{i}") for i in detected_ids
                      if fg_tier_map.get(i, "") in ("D", "E")]

    is_aromatic = ob_has_aromatic_from_smiles(smiles) if smiles else None

    rows.append({
        "SampleIdx":      sidx,
        "Compound":       cname,
        "FG_class":       fg_class,
        "logk_obs":       logk,
        "SMILES":         smiles,
        "N_detected_FGs": len(detected_ids),
        "Detected_FGs":   ", ".join(detected_names) if detected_names else "—",
        "Reactive_FGs":   ", ".join(reactive_names) if reactive_names else "—",
        "TierDE_FGs":     ", ".join(tier_d_e_names) if tier_d_e_names else "—",
        "Is_Aromatic":    is_aromatic,
    })

all_df = pd.DataFrame(rows)
nr_df  = all_df[all_df["FG_class"] == "Non-reactive"].copy()

print(f"\nAll compounds: {len(all_df)}")
print(f"Non-reactive : {len(nr_df)}")


# ── 1. logk boxplot ───────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 4))

groups     = [g for g in COHORT_ORDER if g in all_df["FG_class"].values]
data       = [all_df.loc[all_df["FG_class"] == g, "logk_obs"].values for g in groups]
labels     = [FG_RENAME.get(g, g) for g in groups]
colors     = [PALETTE[g] for g in groups]
positions  = list(range(len(groups)))

bp = ax.boxplot(data, positions=positions, patch_artist=True,
                widths=0.55, showfliers=True,
                flierprops=dict(marker="o", markersize=3, alpha=0.5),
                medianprops=dict(color="black", linewidth=1.5))

for patch, color in zip(bp["boxes"], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.75)

ax.set_xticks(positions)
ax.set_xticklabels(labels, fontsize=7.5, rotation=30, ha="right")
ax.set_ylabel("log $k_{O_3}$ (M⁻¹s⁻¹)", fontsize=9)
ax.set_title("logk distribution by FG cohort", fontsize=10)

# Annotate n per group
for i, (g, d) in enumerate(zip(groups, data)):
    ax.text(i, ax.get_ylim()[0] - 0.15 * (ax.get_ylim()[1] - ax.get_ylim()[0]),
            f"n={len(d)}", ha="center", va="top", fontsize=6.5, color="#555555")

ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.6)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
fig.savefig(OUT_BOX_PNG, dpi=200, bbox_inches="tight")
fig.savefig(OUT_BOX_PDF, bbox_inches="tight")
plt.close(fig)
print(f"\nSaved boxplot → {OUT_BOX_PNG}")


# ── 2. Non-reactive logk summary vs. other cohorts ───────────────────────────────
print("\n── logk summary by FG cohort ──────────────────────────────────────────")
summary = (all_df.groupby("FG_class")["logk_obs"]
           .agg(n="count", mean="mean", median="median",
                q25=lambda x: x.quantile(0.25),
                q75=lambda x: x.quantile(0.75),
                min="min", max="max")
           .reset_index())
summary = summary.sort_values("median", ascending=False)
print(summary.to_string(index=False, float_format="{:.2f}".format))


# ── 3. FG frequency table for Non-reactive ───────────────────────────────────────
print("\n── Detected FGs in Non-reactive compounds ─────────────────────────────")
fg_counter: Counter = Counter()
for _, row in nr_df.iterrows():
    payload = fg_by_sidx.get(int(row["SampleIdx"]), {})
    for fg_id in payload.get("detected_FGs", []):
        name = fg_name_map.get(fg_id, f"FG{fg_id}")
        tier = fg_tier_map.get(fg_id, "?")
        fg_counter[(fg_id, name, tier)] += 1

freq_rows = [
    {"FG_ID": fid, "FG_Name": name, "Tier": tier,
     "N_compounds": cnt,
     "Frac_NonReactive": round(cnt / len(nr_df), 3)}
    for (fid, name, tier), cnt in fg_counter.most_common()
]
freq_df = pd.DataFrame(freq_rows)
freq_df.to_csv(OUT_FREQ, index=False)
print(freq_df.to_string(index=False))


# ── 4. Non-reactive: aromatic breakdown ──────────────────────────────────────────
nr_arom    = nr_df[nr_df["Is_Aromatic"] == True]
nr_nonarom = nr_df[nr_df["Is_Aromatic"] == False]

print(f"\n── Non-reactive aromatic breakdown ────────────────────────────────────")
print(f"  Aromatic     : {len(nr_arom):3d} / {len(nr_df)}")
print(f"  Non-aromatic : {len(nr_nonarom):3d} / {len(nr_df)}")


# ── 5. Ranked Non-reactive compound list (high logk first) ────────────────────────
nr_sorted = nr_df.sort_values("logk_obs", ascending=False).reset_index(drop=True)
nr_sorted.to_csv(OUT_PROFILE, index=False)

print(f"\n── Non-reactive compounds ranked by logk (high → low) ──────────────────")
display_cols = ["Compound", "logk_obs", "Is_Aromatic", "Detected_FGs", "TierDE_FGs"]
print(nr_sorted[display_cols].to_string(index=True))

# Highlight potential misclassifications: logk > 4 in Non-reactive
high_nr = nr_sorted[nr_sorted["logk_obs"] > 4.0]
if len(high_nr):
    print(f"\n⚠  Non-reactive compounds with logk > 4.0  (potential misclassification):")
    print(high_nr[display_cols].to_string(index=False))
else:
    print("\nNo Non-reactive compound has logk > 4.0.")

print(f"\nSaved per-compound profile → {OUT_PROFILE}")
print(f"Saved FG frequency table  → {OUT_FREQ}")
