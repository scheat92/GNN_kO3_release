"""
reclassify_fg_cohorts_GINE_ImplicitH_Kekule_Multi_v4.py
=======================================================
Re-applies the updated FG rulebook (v0.5-rulebook_v4) and cohort
classification to existing analysis artifacts WITHOUT retraining the model
or recomputing SHAP/IG values.

Why this is safe: trained models, predictions, and per-atom SHAP/IG values
are unchanged. Only (a) FG detection (fg_profiler: FG12/14/30/31) and
(b) the FG_class cohort (get_fg_class) changed. This script re-profiles the
SMILES and re-derives FG_class, then patches the existing artifacts in place.

The get_fg_class below is a byte-for-byte mirror of the one in
shap_ig_GINE_ImplicitH_Kekule_Multi_v4.py, so a future canonical re-run of
shap_ig (cache-reuse) reproduces these exact cohorts.

Usage:
    python reclassify_fg_cohorts_GINE_ImplicitH_Kekule_Multi_v4.py          # dry-run (no writes)
    python reclassify_fg_cohorts_GINE_ImplicitH_Kekule_Multi_v4.py --apply  # back up + patch in place

Patches (with --apply):
  results_*_FGs/FG_Profile_per_compound.json   (rebuilt)
  results_*_FGs/FG_Profile_wide.xlsx           (rebuilt)
  results_*_FGs/CrossValidation_Ensemble_Predictions.xlsx  (FG columns refreshed)
  results_*/shap_results/*.xlsx                (FG_class column patched)
  results_*/ig_results/*.xlsx                  (FG_class column patched)
Every file is copied to <name>.bak before being overwritten.
"""
# --- repository paths --------------------------------------------------------
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
from project_paths import REPO_ROOT, RESULTS_ROOT, FULLDATASET_V4_XLSX, model_dir  # noqa: E402,F401
_sys.path.insert(0, str(model_dir("GINE_ImplicitH_Kekule_Multi_v4")))  # mol_features_GINE_ImplicitH_Kekule_Multi_v4
# -----------------------------------------------------------------------------
import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = REPO_ROOT
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils.common import save_json  # noqa: E402
from utils.fg_profiler import (  # noqa: E402
    FG_DICT, FG_NAME_MAP, FG_TIER_MAP, RULEBOOK_VERSION,
    build_fg_wide_df, profile_smiles,
)

TAG = "GINE_ImplicitH_Kekule_Multi_v4"
RESULTS_DIR = RESULTS_ROOT / f"results_{TAG}"
FG_DIR      = RESULTS_ROOT / f"results_{TAG}_FGs"
FG_JSON     = FG_DIR / "FG_Profile_per_compound.json"
FG_WIDE     = FG_DIR / "FG_Profile_wide.xlsx"
ENSEMBLE    = FG_DIR / "CrossValidation_Ensemble_Predictions.xlsx"
SHAP_DIR    = RESULTS_DIR / "shap_results"
IG_DIR      = RESULTS_DIR / "ig_results"

# ── Cohort logic — MUST stay identical to shap_ig get_fg_class (rulebook_v4) ──
REACTIVE_TIERS = {"A", "B", "C"}
HIGHER_THAN_EH = {1, 2, 3, 4, 5, 6, 12, 13, 23, 25}
EH_FGS         = {8, 9, 10, 11, 14, 24, 30, 31}


def get_fg_class(detected_fgs):
    reactive = [fg for fg in detected_fgs if FG_TIER_MAP.get(fg) in REACTIVE_TIERS]
    all_det = set(detected_fgs)
    has_phenol = bool({1, 2} & set(reactive))
    has_arylamine = bool({3, 4, 23} & set(reactive))
    has_alkylamine = bool({5, 6} & set(reactive))
    has_aryl_ether = 25 in all_det
    has_al_s = bool({12, 13} & set(reactive))
    has_alkene = 15 in all_det
    has_eh = bool(EH_FGS & all_det) and not bool(HIGHER_THAN_EH & all_det)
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


def backup(path: Path):
    bak = path.with_suffix(path.suffix + ".bak")
    if not bak.exists():
        shutil.copy2(path, bak)
        print(f"    backup -> {bak.name}")
    else:
        print(f"    backup exists, kept -> {bak.name}")


def main(apply: bool):
    print(f"=== reclassify {TAG}  (RULEBOOK_VERSION={RULEBOOK_VERSION}) ===")
    print(f"mode: {'APPLY (writes + backups)' if apply else 'DRY-RUN (no writes)'}\n")

    # 1. Re-profile from existing ensemble SamplePredictions (raw SMILES, exact pipeline order)
    samp = pd.read_excel(ENSEMBLE, sheet_name="SamplePredictions")
    profiles = [profile_smiles(str(s)) for s in samp["SMILES"]]
    n_err = sum(1 for p in profiles if "error" in p)
    if n_err:
        print(f"[WARN] {n_err} SMILES failed RDKit parsing")

    new_class = {int(sid): get_fg_class(p["detected_fg_ids"])
                 for sid, p in zip(samp["SampleIdx"], profiles)}
    compound_by_sidx = dict(zip(samp["SampleIdx"].astype(int), samp["Compound"]))

    dist = pd.Series(list(new_class.values())).value_counts()
    print("New FG_class distribution (from re-profiled ensemble):")
    print(dist.to_string(), "\n")

    # 2. Show before->after vs current SHAP xlsx FG_class (the authoritative 'old')
    ref = SHAP_DIR / f"shap_values_oof_{TAG}.xlsx"
    if ref.exists():
        old_tab = pd.read_excel(ref, sheet_name=0, usecols=lambda c: c in ("SampleIdx", "FG_class"))
        if {"SampleIdx", "FG_class"}.issubset(old_tab.columns):
            changes = []
            for _, r in old_tab.drop_duplicates("SampleIdx").iterrows():
                sid = int(r["SampleIdx"]); old = str(r["FG_class"]); new = new_class.get(sid, old)
                if old != new:
                    changes.append((sid, compound_by_sidx.get(sid, "?"), old, new))
            print(f"Compounds whose FG_class changes: {len(changes)}")
            for sid, name, old, new in sorted(changes, key=lambda x: (x[3], x[1])):
                print(f"  [{sid:>4}] {name:<34} {old:<18} -> {new}")
            print()

    if not apply:
        print("DRY-RUN complete. Re-run with --apply to write changes.")
        return

    # 3. Rebuild FG_Profile JSON (mirror of main script STEP 4A)
    json_records = []
    for (_, row), prof in zip(samp.iterrows(), profiles):
        rec = {
            "Compound": row["Compound"], "SMILES": row["SMILES"],
            "log_kO3_obs": round(float(row["Observed"]), 4),
            "log_kO3_pred_WeightedOOF": round(float(row["WeightedOOF6Repeat_Pred"]), 4),
            "log_kO3_pred_RankOOF": round(float(row["RankOOF6Repeat_Pred"]), 4),
            "detected_FGs": prof["detected_fg_ids"], "reactive_FGs": prof["reactive_fg_ids"],
            "tier_A_count": prof["tier_counts"]["A"], "tier_B_count": prof["tier_counts"]["B"],
            "tier_C_count": prof["tier_counts"]["C"],
        }
        if "error" in prof:
            rec["parse_error"] = prof["error"]
        json_records.append(rec)
    print(f"[JSON] {FG_JSON.name}")
    backup(FG_JSON)
    save_json(str(FG_JSON), {
        "rulebook_version": RULEBOOK_VERSION, "n_compounds": len(json_records),
        "FG_TIER_MAP": {str(k): v for k, v in FG_TIER_MAP.items()},
        "FG_NAME_MAP": {str(k): v for k, v in FG_NAME_MAP.items()},
        "compounds": json_records,
    })

    # 4. Rebuild FG_wide + ensemble FG columns (STEP 4B/4C), preserving other sheets
    fg_legend = [{"FG_ID": k, "Name": FG_NAME_MAP[k], "Tier": FG_TIER_MAP[k], "SMARTS": FG_DICT[k][1]}
                 for k in sorted(FG_DICT.keys())]
    fg_wide = build_fg_wide_df(samp["Compound"].tolist(), samp["SMILES"].tolist())
    fg_wide.insert(2, "Observed", samp["Observed"].values)
    fg_wide.insert(3, "WeightedOOF6Repeat_Pred", samp["WeightedOOF6Repeat_Pred"].values)
    fg_wide.insert(4, "RankOOF6Repeat_Pred", samp["RankOOF6Repeat_Pred"].values)
    print(f"[XLSX] {FG_WIDE.name}")
    backup(FG_WIDE)
    fg_wide.to_excel(FG_WIDE, index=False)

    ens = samp.copy()
    ens["detected_FG_ids"] = [str(p["detected_fg_ids"]) for p in profiles]
    ens["reactive_FG_ids"] = [str(p["reactive_fg_ids"]) for p in profiles]
    for tier in "ABCDE":
        ens[f"tier_{tier}_count"] = [p["tier_counts"][tier] for p in profiles]
    xl = pd.ExcelFile(ENSEMBLE)
    preserved = {s: xl.parse(s) for s in xl.sheet_names
                 if s not in ("SamplePredictions", "FG_Wide", "FG_Legend")}
    print(f"[XLSX] {ENSEMBLE.name}")
    backup(ENSEMBLE)
    with pd.ExcelWriter(ENSEMBLE, engine="openpyxl") as w:
        ens.to_excel(w, sheet_name="SamplePredictions", index=False)
        fg_wide.to_excel(w, sheet_name="FG_Wide", index=False)
        pd.DataFrame(fg_legend).to_excel(w, sheet_name="FG_Legend", index=False)
        for s, df in preserved.items():
            df.to_excel(w, sheet_name=s, index=False)

    # 5. Patch FG_class in all shap/ig result xlsx (by SampleIdx)
    for d in (SHAP_DIR, IG_DIR):
        if not d.exists():
            continue
        for path in sorted(d.glob("*.xlsx")):
            xl = pd.ExcelFile(path)
            sheets, total_changed = {}, 0
            for s in xl.sheet_names:
                df = xl.parse(s)
                if {"FG_class", "SampleIdx"}.issubset(df.columns):
                    new_col = [new_class.get(int(sx), old) for sx, old in zip(df["SampleIdx"], df["FG_class"])]
                    total_changed += int((pd.Series(new_col, index=df.index) != df["FG_class"]).sum())
                    df["FG_class"] = new_col
                sheets[s] = df
            print(f"[XLSX] {path.relative_to(RESULTS_DIR)}  (FG_class cells changed: {total_changed})")
            backup(path)
            with pd.ExcelWriter(path, engine="openpyxl") as w:
                for s, df in sheets.items():
                    df.to_excel(w, sheet_name=s, index=False)

    print("\nDONE. Re-run cohort figure scripts (shap_heatmap_FG, shap_combined, sme_render).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="write changes (default: dry-run)")
    main(ap.parse_args().apply)
