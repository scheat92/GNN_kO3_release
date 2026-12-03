"""
verify_fg_assignments_GINE_ImplicitH_delocalized_Multi_v4.py
=============================================================
Visual verification of FG cohort assignments.

Output layout
-------------
One PNG per cohort, molecules sorted by logk descending.
Each molecule shows:
  - Structure with highest-priority detected FG atoms highlighted
  - Label: compound name  |  logk = X.XX
  - Red border for Others compounds with logk > 3.0 (suspected misclassification)

Outputs
-------
  results_GINE_ImplicitH_delocalized_Multi_v4/verify_fg_assignments/
      cohort_01_Phenol_Phenoxide.png
      cohort_02_Arylamine.png
      ...
      cohort_08_Others.png
      all_cohorts.pdf            (combined, one page per cohort)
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
from PIL import Image
from rdkit import Chem, RDLogger
from rdkit.Chem import Draw
from rdkit.Chem.Draw import rdMolDraw2D

RDLogger.DisableLog("rdApp.*")

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = REPO_ROOT
for _p in [str(ROOT_DIR), str(BASE_DIR)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from utils.fg_profiler import FG_NAME_MAP, FG_TIER_MAP, _COMPILED  # noqa: E402

TAG        = "GINE_ImplicitH_delocalized_Multi_v4"
RESULTS_DIR = RESULTS_ROOT / f"results_{TAG}"
FG_DIR      = RESULTS_ROOT / f"results_{TAG}_FGs"
SHAP_XLSX   = RESULTS_DIR / "shap_results" / f"shap_values_oof_{TAG}.xlsx"
FG_JSON     = FG_DIR / "FG_Profile_per_compound.json"
OUT_DIR     = RESULTS_DIR / "verify_fg_assignments"
OUT_DIR.mkdir(exist_ok=True)

# ── Config ──────────────────────────────────────────────────────────────────────
COLS_PER_ROW   = 5
MOL_SIZE       = (280, 200)   # pixels per molecule
OTHERS_WARN_LOGK = 3.0        # logk threshold to flag in Others cohort
FONT_SIZE      = 7

COHORT_ORDER = [
    "Phenol/Phenoxide",
    "Arylamine",
    "Alkylamine",
    "Aryl Ether",
    "Aliphatic S",
    "Alkene",
    "Heteroaromatic",
    "Others",
]

# Highlight colour per FG tier (RGB 0-1)
TIER_COLORS = {
    "A": (0.95, 0.25, 0.25),   # red    – highest priority
    "B": (0.20, 0.55, 0.95),   # blue
    "C": (0.15, 0.75, 0.35),   # green
    "D": (0.85, 0.65, 0.10),   # yellow
    "E": (0.70, 0.40, 0.85),   # purple
}


# ── Load data ────────────────────────────────────────────────────────────────────
print("Loading SHAP xlsx …")
tab_df = pd.read_excel(SHAP_XLSX, sheet_name="Tabular_SHAP",
                       usecols=["SampleIdx", "Compound", "Observed", "FG_class"])

print("Loading FG JSON …")
with open(FG_JSON) as f:
    fg_payload = json.load(f)

pred_xlsx = FG_DIR / "CrossValidation_Ensemble_Predictions.xlsx"
pred_df   = pd.read_excel(pred_xlsx, sheet_name="SamplePredictions")
fg_by_sidx = {
    int(s): c
    for s, c in zip(pred_df["SampleIdx"].values, fg_payload["compounds"])
}


# ── Helpers ──────────────────────────────────────────────────────────────────────

def get_primary_fg_highlight(mol, detected_fg_ids):
    """
    Return (atom_indices, bond_indices, color) for the highest-priority
    detected FG match. Falls back to empty if nothing matches.
    """
    tier_rank = {"A": 5, "B": 4, "C": 3, "D": 2, "E": 1}
    best_rank  = 0
    best_atoms = []
    best_bonds = []
    best_color = (0.8, 0.8, 0.8)

    for fg_id in detected_fg_ids:
        rank  = tier_rank.get(FG_TIER_MAP.get(fg_id, "E"), 1)
        patt  = _COMPILED.get(fg_id)
        if patt is None or rank < best_rank:
            continue
        matches = mol.GetSubstructMatches(patt)
        if not matches:
            continue
        best_rank  = rank
        best_atoms = list(matches[0])
        # collect bonds inside the match atom set
        atom_set = set(matches[0])
        best_bonds = [
            b.GetIdx() for b in mol.GetBonds()
            if b.GetBeginAtomIdx() in atom_set and b.GetEndAtomIdx() in atom_set
        ]
        best_color = TIER_COLORS.get(FG_TIER_MAP.get(fg_id, "E"), (0.8, 0.8, 0.8))

    return best_atoms, best_bonds, best_color


def draw_molecule(smiles, detected_fg_ids, size=MOL_SIZE):
    """Return a PIL Image of the molecule with FG atoms highlighted."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        img = Image.new("RGB", size, color=(240, 240, 240))
        return img

    atoms, bonds, color = get_primary_fg_highlight(mol, detected_fg_ids)

    drawer = rdMolDraw2D.MolDraw2DSVG(size[0], size[1])
    drawer.drawOptions().addAtomIndices = False
    drawer.drawOptions().addStereoAnnotation = False

    if atoms:
        atom_colors = {a: color for a in atoms}
        bond_colors = {b: color for b in bonds}
        drawer.DrawMolecule(
            mol,
            highlightAtoms=atoms,
            highlightBonds=bonds,
            highlightAtomColors=atom_colors,
            highlightBondColors=bond_colors,
        )
    else:
        drawer.DrawMolecule(mol)

    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()

    # Convert SVG → PIL via cairosvg if available, else plain white
    try:
        import cairosvg, io
        png_bytes = cairosvg.svg2png(bytestring=svg.encode(), output_width=size[0], output_height=size[1])
        img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    except ImportError:
        # Fallback: use RDKit's MolToImage (no SVG highlighting but always works)
        from rdkit.Chem import Draw as D
        if atoms:
            img = D.MolToImage(mol, size=size, highlightAtoms=atoms, highlightBonds=bonds,
                               highlightColor=color)
        else:
            img = D.MolToImage(mol, size=size)
        img = img.convert("RGB")

    return img


def make_cohort_grid(rows, cohort_name, cols=COLS_PER_ROW):
    """
    rows : list of dicts with keys: compound, logk, smiles, detected_fgs, warn
    Returns a matplotlib Figure.
    """
    n      = len(rows)
    n_rows = max(1, (n + cols - 1) // cols)
    mw, mh = MOL_SIZE

    fig_w = cols * mw / 100
    fig_h = n_rows * (mh + 38) / 100   # +38 px for label
    fig   = plt.figure(figsize=(fig_w, fig_h), dpi=100)

    for i, row in enumerate(rows):
        ax = fig.add_subplot(n_rows, cols, i + 1)
        img = draw_molecule(row["smiles"], row["detected_fgs"])
        ax.imshow(img)
        ax.axis("off")

        # Label
        name = row["compound"]
        if len(name) > 28:
            name = name[:26] + "…"
        label = f"{name}\nlogk = {row['logk']:.2f}"
        color = "#cc0000" if row.get("warn") else "#111111"
        ax.set_title(label, fontsize=FONT_SIZE, color=color,
                     pad=2, linespacing=1.3)

        # Red border for warning
        if row.get("warn"):
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_edgecolor("#cc0000")
                spine.set_linewidth(2)

    # Legend for tier colours
    legend_patches = [
        mpatches.Patch(color=c, label=f"Tier {t}")
        for t, c in TIER_COLORS.items()
    ]
    fig.legend(handles=legend_patches, loc="lower right",
               fontsize=FONT_SIZE, ncol=5, framealpha=0.8,
               title="Highlighted FG tier", title_fontsize=FONT_SIZE)

    fig.suptitle(f"{cohort_name}  (n={n})", fontsize=10, fontweight="bold", y=1.0)
    fig.tight_layout(pad=0.4, h_pad=0.8, w_pad=0.2)
    return fig


# ── Build per-cohort rows ────────────────────────────────────────────────────────
cohort_data = {c: [] for c in COHORT_ORDER}

for _, row in tab_df.iterrows():
    sidx    = int(row["SampleIdx"])
    cohort  = str(row["FG_class"])
    if cohort not in cohort_data:
        continue
    payload = fg_by_sidx.get(sidx, {})
    logk    = float(row["Observed"])
    cohort_data[cohort].append({
        "compound":     str(row["Compound"]),
        "logk":         logk,
        "smiles":       payload.get("SMILES", ""),
        "detected_fgs": payload.get("detected_FGs", []),
        "warn":         cohort == "Others" and logk > OTHERS_WARN_LOGK,
    })

# Sort each cohort by logk descending
for cohort in cohort_data:
    cohort_data[cohort].sort(key=lambda x: x["logk"], reverse=True)


# ── Generate figures ─────────────────────────────────────────────────────────────
out_pdf = OUT_DIR / f"all_cohorts_{TAG}.pdf"
print(f"\nGenerating figures → {OUT_DIR}")

with PdfPages(out_pdf) as pdf:
    for idx, cohort in enumerate(COHORT_ORDER, 1):
        rows = cohort_data[cohort]
        if not rows:
            print(f"  [{idx}/{len(COHORT_ORDER)}] {cohort}: no compounds, skipping")
            continue
        print(f"  [{idx}/{len(COHORT_ORDER)}] {cohort}: {len(rows)} compounds …", end=" ")

        fig = make_cohort_grid(rows, cohort)

        # Save PNG
        safe = cohort.replace("/", "_").replace(" ", "_")
        png_path = OUT_DIR / f"cohort_{idx:02d}_{safe}.png"
        fig.savefig(png_path, dpi=120, bbox_inches="tight")

        # Add to PDF
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)
        print(f"saved.")

print(f"\nCombined PDF → {out_pdf}")

# ── Warn summary ─────────────────────────────────────────────────────────────────
others_warns = [r for r in cohort_data.get("Others", []) if r["warn"]]
if others_warns:
    print(f"\n⚠  Others cohort: {len(others_warns)} compounds with logk > {OTHERS_WARN_LOGK} (red border):")
    for r in others_warns:
        det = [FG_NAME_MAP.get(i, f"FG{i}") for i in r["detected_fgs"]]
        print(f"   logk={r['logk']:.2f}  {r['compound']}  [{', '.join(det) or '—'}]")
