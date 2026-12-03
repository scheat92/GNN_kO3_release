"""
fg_aromatic_composition_GINE_ImplicitH_delocalized_Multi_v4.py
==============================================================
Compute the fraction of molecules in each FG cohort (heatmap column) that
contain at least one aromatic atom.

Purpose
-------
Diagnose whether the universally high `aromatic atom` SHAP attribution in
multi-modal model heatmaps — even for nominally non-aromatic FG groups such as
Alkene, Aliphatic S, and Alkylamine — reflects dataset-composition bias
(i.e., many molecules in those cohorts happen to also carry an aromatic ring).

Aromatic-atom definition
------------------------
Matches the model exactly: uses OpenBabel's atom.IsAromatic() as applied in
get_atom_features_raw() (mol_features_GINE_ImplicitH_delocalized_Multi_v4.py,
feature index 13 "Is Aromatic").  A molecule is classified as "aromatic-
containing" iff at least one heavy atom in its SDF structure satisfies
atom.IsAromatic() == True when parsed with OpenBabel.

FG cohort assignment
--------------------
Reads the pre-computed FG_class column from the OOF SHAP xlsx
(shap_values_oof_GINE_ImplicitH_delocalized_Multi_v4.xlsx, sheet
"Tabular_SHAP").  This assignment is the same priority-based exclusive
classification used when generating the heatmap columns:

  Priority (high → low):
    Phenol + Arylamine  (excluded from heatmap, n=1)
    Phenol/Phenoxide    FG IDs {1, 2}
    Arylamine           FG IDs {3, 4, 23}
    Alkylamine          FG IDs {5, 6}
    Aryl Ether          FG ID  {25}
    Aliphatic S         FG IDs {12, 13}
    Alkene              FG ID  {15}
    Electron-rich Heteroaromatic  FG IDs {9, 14, 24, 26} and none higher
    Non-reactive        (none of the above)

Output
------
  results_GINE_ImplicitH_delocalized_Multi_v4/fg_aromatic_composition.csv

Sanity checks (exits with error if violated):
  1. Phenol/Phenoxide  → Frac_Aromatic ≈ 1.0  (phenols are aromatic by definition)
  2. Arylamine         → Frac_Aromatic = 1.0   (arylamines bear an aromatic ring)
  3. e⁻-rich Hetarom.  → Frac_Aromatic = 1.0   (hetaromatic = aromatic)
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
import os
import re
import sys
from pathlib import Path

import pandas as pd
from openbabel import openbabel

openbabel.obErrorLog.SetOutputLevel(0)

# ── Path setup ─────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = REPO_ROOT
for _p in [str(ROOT_DIR), str(BASE_DIR)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from project_paths import (  # noqa: E402
    DATASET2_V3_ASSET_MANIFEST_XLSX,
    DATASET2_V3_SDF_DIR,
    FULLDATASET_V4_XLSX,
)
from utils.common import safe_name  # noqa: E402

TAG         = "GINE_ImplicitH_delocalized_Multi_v4"
RESULTS_DIR = RESULTS_ROOT / f"results_{TAG}"
SHAP_XLSX   = RESULTS_DIR / "shap_results" / f"shap_values_oof_{TAG}.xlsx"
OUT_CSV     = RESULTS_DIR / "fg_aromatic_composition.csv"

EXCLUDE_FG = {"Phenol + Arylamine"}   # n=1, excluded from heatmap

FG_RENAME = {
    "Electron-rich Heteroaromatic": "e⁻-rich Hetarom.",
}


# ── Helpers ────────────────────────────────────────────────────────────────────

def cohort_label(fg_class: str) -> str:
    return FG_RENAME.get(fg_class, fg_class)


def resolve_sdf_path(compound_name: str, dataset_idx: int) -> Path:
    """Replicate the SDF lookup from old_sme_from_shap_ig_..._v4.py."""
    candidates = [str(compound_name).strip()]
    base_name = re.sub(
        r"\s*\((anion|cation|protonated|deprotonated|monoanion|dianion)\)\s*$",
        "",
        candidates[0],
        flags=re.IGNORECASE,
    )
    if base_name != candidates[0]:
        candidates.append(base_name)
    for name in candidates:
        p = Path(DATASET2_V3_SDF_DIR) / f"{safe_name(name)}_{dataset_idx}.sdf"
        if p.exists():
            return p
    return Path(DATASET2_V3_SDF_DIR) / f"{safe_name(candidates[0])}_{dataset_idx}.sdf"


def ob_has_aromatic(sdf_path: Path) -> bool:
    """
    Return True iff the molecule contains at least one aromatic heavy atom,
    using OpenBabel atom.IsAromatic() — the same method as feature index 13
    ("Is Aromatic") in mol_features_GINE_ImplicitH_delocalized_Multi_v4.py.
    """
    conv = openbabel.OBConversion()
    conv.SetInFormat("sdf")
    mol = openbabel.OBMol()
    ok = conv.ReadFile(mol, str(sdf_path))
    if not ok or mol.NumAtoms() == 0:
        return False
    return any(atom.IsAromatic() for atom in openbabel.OBMolAtomIter(mol))


# ── Load compound → FG_class mapping from SHAP xlsx ───────────────────────────
print(f"Reading SHAP xlsx: {SHAP_XLSX}")
shap_df = pd.read_excel(SHAP_XLSX, sheet_name="Tabular_SHAP",
                        usecols=["SampleIdx", "Compound", "FG_class"])

# Each row is one unique compound in the OOF dataset
compound_df = shap_df[~shap_df["FG_class"].isin(EXCLUDE_FG)].copy()
compound_df = compound_df[["SampleIdx", "Compound", "FG_class"]].reset_index(drop=True)
print(f"Compounds after excluding {EXCLUDE_FG}: {len(compound_df)}")

# ── Build compound → dataset_idx mapping via full-dataset + manifest ───────────
print(f"Reading FullDataset: {FULLDATASET_V4_XLSX}")
full_df = pd.read_excel(str(FULLDATASET_V4_XLSX), sheet_name="Sheet1")
full_df = full_df[["Compound", "SMILES"]].dropna(subset=["SMILES"]).reset_index(drop=True)

print(f"Reading manifest: {DATASET2_V3_ASSET_MANIFEST_XLSX}")
manifest = pd.read_excel(str(DATASET2_V3_ASSET_MANIFEST_XLSX))
smiles_to_idx = manifest.set_index("SMILES")["DatasetIdx"].to_dict()

full_df["DatasetIdx"] = full_df["SMILES"].map(smiles_to_idx)
compound_to_idx = (
    full_df.dropna(subset=["DatasetIdx"])
    .set_index("Compound")["DatasetIdx"]
    .astype(int)
    .to_dict()
)

# ── Determine aromaticity per compound ─────────────────────────────────────────
records = []
skipped = []

for _, row in compound_df.iterrows():
    cname      = str(row["Compound"])
    fg_class   = str(row["FG_class"])
    dataset_idx = compound_to_idx.get(cname)

    if dataset_idx is None:
        skipped.append((cname, "no DatasetIdx"))
        continue

    sdf_path = resolve_sdf_path(cname, int(dataset_idx))
    if not sdf_path.exists():
        skipped.append((cname, f"SDF not found: {sdf_path.name}"))
        continue

    is_aromatic = ob_has_aromatic(sdf_path)
    records.append({
        "compound":     cname,
        "fg_class":     fg_class,
        "cohort":       cohort_label(fg_class),
        "is_aromatic":  is_aromatic,
    })

if skipped:
    print(f"\nSkipped {len(skipped)} compounds:")
    for name, reason in skipped[:10]:
        print(f"  [{reason}] {name}")
    if len(skipped) > 10:
        print(f"  ... and {len(skipped) - 10} more")

df = pd.DataFrame(records)
print(f"\nProcessed {len(df)} compounds.")

# ── Build per-cohort summary ────────────────────────────────────────────────────
cohort_order = [cohort_label(c) for c in [
    "Phenol/Phenoxide", "Alkene", "Aryl Ether", "Non-reactive",
    "Arylamine", "Electron-rich Heteroaromatic", "Aliphatic S", "Alkylamine",
]]

rows = []
for cohort in cohort_order:
    sub = df[df["cohort"] == cohort]
    n_total = len(sub)
    if n_total == 0:
        continue
    n_arom  = int(sub["is_aromatic"].sum())
    n_non   = n_total - n_arom
    frac    = round(n_arom / n_total, 3)
    non_arom_names = sub[~sub["is_aromatic"]]["compound"].tolist()
    examples = ", ".join(non_arom_names[:5])
    rows.append({
        "FG_Cohort":                    cohort,
        "N_Total":                      n_total,
        "N_Aromatic":                   n_arom,
        "N_NonAromatic":                n_non,
        "Frac_Aromatic":                frac,
        "Example_NonAromatic_Compounds": examples,
    })

result_df = pd.DataFrame(rows).sort_values("Frac_Aromatic").reset_index(drop=True)

# ── Sanity checks ───────────────────────────────────────────────────────────────
def _frac(cohort_name):
    row = result_df[result_df["FG_Cohort"] == cohort_name]
    if row.empty:
        return None
    return float(row["Frac_Aromatic"].iloc[0])

CHECKS = [
    ("Phenol/Phenoxide", 1.0,  "Phenols contain aromatic rings by definition"),
    ("Arylamine",        1.0,  "Arylamines bear an aromatic ring by definition"),
    ("e⁻-rich Hetarom.", 1.0,  "Hetaromatic groups are aromatic by definition"),
]

print("\n── Sanity checks ──────────────────────────────────────────")
all_ok = True
for cohort, expected, reason in CHECKS:
    frac = _frac(cohort)
    if frac is None:
        print(f"  MISSING cohort: {cohort!r}")
        all_ok = False
        continue
    if frac < 0.99:
        print(f"  FAIL  {cohort}: Frac_Aromatic={frac:.3f} (expected ≈{expected}). {reason}.")
        all_ok = False
    else:
        print(f"  OK    {cohort}: Frac_Aromatic={frac:.3f}")

if not all_ok:
    print("\nSanity checks FAILED. Stopping before writing misleading output.")
    sys.exit(1)

print("All sanity checks passed.\n")

# ── Print stdout summary ────────────────────────────────────────────────────────
print("── Per-cohort aromatic composition ──────────────────────────")
for _, row in result_df.iterrows():
    n_total = int(row["N_Total"])
    n_arom  = int(row["N_Aromatic"])
    n_non   = int(row["N_NonAromatic"])
    frac_a  = float(row["Frac_Aromatic"])
    cohort  = row["FG_Cohort"]
    examples = row["Example_NonAromatic_Compounds"]
    pct_a   = frac_a * 100
    pct_n   = (1 - frac_a) * 100
    print(f"{cohort}: {n_total} unique compounds, "
          f"{n_arom} aromatic ({pct_a:.1f}%), {n_non} non-aromatic ({pct_n:.1f}%)")
    if examples:
        print(f"  Examples of non-aromatic {cohort} compounds: {examples}")

total_unique = df["compound"].nunique()
total_sum    = result_df["N_Total"].sum()
print(f"\nSum of N_Total across cohorts: {total_sum}  "
      f"(unique compounds in dataset: {total_unique})")
if total_sum < total_unique:
    print("WARNING: sum < unique count — unexpected!")

# ── Save CSV ────────────────────────────────────────────────────────────────────
result_df.to_csv(OUT_CSV, index=False)
print(f"\nSaved: {OUT_CSV}")
