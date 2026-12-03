"""
Figure S — SI variant of Figure 4.1 (SME site-attribution split violins).

Same layout as Figure4_1_SME_cohort_violin, but compares
  Multi-modal = GINE ImplicitH Kekule Multi v5   (left half, blue)
  Single-modal = GINE ImplicitH Kekule Single v4 (right half, orange)
whereas the main-text Figure 4.1 uses Multi v4.

Purpose: the Alkene cohort lost local site attribution in the model without the
global C=C-count tabular feature; this checks whether Multi v5 restores it.

Source: results/sme_comparison/SME_FG_Comparison_GINE_Kekule_Single_v4_vs_Multi_v5/
        SME_FG_Comparison_pairs.xlsx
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

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Rectangle

for _p in ("/mnt/c/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arial.ttf"):
    if Path(_p).exists():
        fm.fontManager.addfont(_p)
        break
plt.rcParams.update({
    "font.family": "Arial", "font.size": 10,
    "axes.labelsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 10, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
})

PAIRS = (RESULTS_ROOT / "sme_comparison"
         / "SME_FG_Comparison_GINE_Kekule_Single_v4_vs_Multi_v5"
         / "SME_FG_Comparison_pairs.xlsx")

COHORT_ORDER = [
    "Phenol/Phenoxide", "Arylamine", "Heteroaromatic",
    "Alkene", "Aliphatic S", "Aryl Ether", "Alkylamine",
]
DISPLAY = {
    "All": "All",
    "Phenol/Phenoxide": "Phenol/\nphenoxide",
    "Arylamine": "Arylamine",
    "Heteroaromatic": "Hetero-\naromatic",
    "Alkene": "Alkene",
    "Aliphatic S": "Aliphatic\nS",
    "Aryl Ether": "Aryl\nether",
    "Alkylamine": "Alkylamine",
}
COHORT_REMAP = {
    "Electron-rich Heteroaromatic": "Heteroaromatic",
    "Non-reactive": "Others",
}

# --- Load paired SME attributions, reshape to long form --------------------
xl = pd.ExcelFile(PAIRS)
frames = []
for sheet in xl.sheet_names:
    d = pd.read_excel(PAIRS, sheet_name=sheet)
    d["Cohort"] = d["Cohort"].replace(COHORT_REMAP)
    for model, col in (("Multi", "Attr_Mean_Multi"), ("Single", "Attr_Mean_Single")):
        frames.append(pd.DataFrame(
            {"Cohort": d["Cohort"], "Model": model, "Attr": d[col]}))
long = pd.concat(frames, ignore_index=True)
long = pd.concat([long.assign(Cohort="All"), long], ignore_index=True)
PLOT_ORDER = ["All"] + COHORT_ORDER
print(long[long["Model"] == "Multi"].groupby("Cohort").size().reindex(PLOT_ORDER))

# --- Split violin with per-side inner boxplots -----------------------------
CM = 1 / 2.54
COLORS = {"Multi": "#4C72B0", "Single": "#DD8452"}
BOX_DARK = {"Multi": "#1A2E5A", "Single": "#5A2D0C"}

fig, ax = plt.subplots(figsize=(19 * CM, 8 * CM))

ai = PLOT_ORDER.index("Alkene")
ax.axvspan(ai - 0.5, ai + 0.5, color="#FFF3CC", zorder=0)
ax.axhline(0, color="grey", lw=0.8, ls="-", zorder=1)
ax.axvline(0.5, color="grey", lw=0.9, ls="-", zorder=1)

sns.violinplot(
    data=long, x="Cohort", y="Attr", hue="Model",
    order=PLOT_ORDER, hue_order=["Multi", "Single"],
    split=True, palette=COLORS, inner=None,
    density_norm="width", cut=0, linewidth=0.8, ax=ax, zorder=2,
)


def inner_box(ax, x, vals, color, w=0.075):
    q1, med, q3 = np.percentile(vals, [25, 50, 75])
    iqr = q3 - q1
    lo = vals[vals >= q1 - 1.5 * iqr].min()
    hi = vals[vals <= q3 + 1.5 * iqr].max()
    ax.plot([x, x], [lo, hi], color=color, lw=0.8, zorder=4, solid_capstyle="butt")
    ax.add_patch(Rectangle((x - w / 2, q1), w, iqr,
                           facecolor=color, edgecolor=color, lw=0.5, zorder=5))
    ax.plot([x - w / 2, x + w / 2], [med, med], color="white", lw=1.0, zorder=6)


for i, coh in enumerate(PLOT_ORDER):
    for mod, xoff in (("Multi", -0.11), ("Single", 0.11)):
        vals = long[(long["Cohort"] == coh) & (long["Model"] == mod)]["Attr"].to_numpy()
        inner_box(ax, i + xoff, vals, BOX_DARK[mod])

ax.set_xticks(range(len(PLOT_ORDER)))
ax.set_xticklabels([DISPLAY[c] for c in PLOT_ORDER])
ax.set_xlabel("")
ax.set_ylabel("SME site attribution (log $k_\\mathrm{O_3}$)")
ax.set_ylim(-3, 8.5)
ax.set_xlim(-0.5, len(PLOT_ORDER) - 0.5)

handles, _ = ax.get_legend_handles_labels()
ax.legend(handles, ["Multi-modal (C=C count ablated)", "Single-modal"], frameon=False,
          loc="upper right", handlelength=1.2, fontsize=9)

for sp in ax.spines.values():
    sp.set_linewidth(0.8)
ax.tick_params(length=3)

fig.tight_layout(pad=0.3)
fig.savefig("FigureS_SME_cohort_violin_Multiv5_vs_Singlev4.png", dpi=600, bbox_inches="tight")
fig.savefig("FigureS_SME_cohort_violin_Multiv5_vs_Singlev4.pdf", bbox_inches="tight")
print("Saved FigureS_SME_cohort_violin_Multiv5_vs_Singlev4.png / .pdf")
