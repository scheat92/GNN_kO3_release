"""
Combined Figure 4 — SME site attribution by cohort, stacked (a)/(b).

(a) Multi-modal (Multi v4) vs Single-modal (Single v4)           [main comparison]
(b) Multi-modal full (Multi v4) vs Multi-modal C=C-count ablated (Multi v5)

Shared cohort x-axis; split violins with inner boxplots; Alkene highlighted.

Sources:
  (a) results/sme_comparison/SME_FG_Comparison_GINE_Kekule_Single_vs_Multi_v4/SME_FG_Comparison_pairs.xlsx
  (b) results/sme_comparison/SME_FG_Comparison_GINE_Kekule_Multi_v4full_vs_v5ablated/SME_FG_Comparison_pairs.xlsx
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
    "legend.fontsize": 9, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
})

ROOT = REPO_ROOT
PAIRS_A = (RESULTS_ROOT / "sme_comparison"
           / "SME_FG_Comparison_GINE_Kekule_Single_vs_Multi_v4"
           / "SME_FG_Comparison_pairs.xlsx")
PAIRS_B = (RESULTS_ROOT / "sme_comparison"
           / "SME_FG_Comparison_GINE_Kekule_Multi_v4full_vs_v5ablated"
           / "SME_FG_Comparison_pairs.xlsx")
OUT = Path(__file__).resolve().parent

COHORT_ORDER = [
    "Phenol/Phenoxide", "Arylamine", "Heteroaromatic",
    "Alkene", "Aliphatic S", "Aryl Ether", "Alkylamine",
]
PLOT_ORDER = ["All"] + COHORT_ORDER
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
COHORT_REMAP = {"Electron-rich Heteroaromatic": "Heteroaromatic", "Non-reactive": "Others"}


def build_long(pairs_path, models):
    """models = [(name, column), ...] -> long df with pooled 'All'."""
    xl = pd.ExcelFile(pairs_path)
    frames = []
    for sheet in xl.sheet_names:
        d = pd.read_excel(pairs_path, sheet_name=sheet)
        d["Cohort"] = d["Cohort"].replace(COHORT_REMAP)
        for name, col in models:
            frames.append(pd.DataFrame({"Cohort": d["Cohort"], "Model": name, "Attr": d[col]}))
    long = pd.concat(frames, ignore_index=True)
    return pd.concat([long.assign(Cohort="All"), long], ignore_index=True)


def inner_box(ax, x, vals, color, w=0.075):
    q1, med, q3 = np.percentile(vals, [25, 50, 75])
    iqr = q3 - q1
    lo = vals[vals >= q1 - 1.5 * iqr].min()
    hi = vals[vals <= q3 + 1.5 * iqr].max()
    ax.plot([x, x], [lo, hi], color=color, lw=0.8, zorder=4, solid_capstyle="butt")
    ax.add_patch(Rectangle((x - w / 2, q1), w, iqr, facecolor=color, edgecolor=color,
                           lw=0.5, zorder=5))
    ax.plot([x - w / 2, x + w / 2], [med, med], color="white", lw=1.0, zorder=6)


def draw_panel(ax, long, hue_order, palette, box_dark, legend_labels, panel, show_xticklabels):
    ai = PLOT_ORDER.index("Alkene")
    ax.axvspan(ai - 0.5, ai + 0.5, color="#FFF3CC", zorder=0)
    ax.axhline(0, color="grey", lw=0.8, ls="-", zorder=1)
    ax.axvline(0.5, color="grey", lw=0.9, ls="-", zorder=1)

    sns.violinplot(
        data=long, x="Cohort", y="Attr", hue="Model",
        order=PLOT_ORDER, hue_order=hue_order, split=True, palette=palette,
        inner=None, density_norm="width", cut=0, linewidth=0.8, ax=ax, zorder=2,
    )
    for i, coh in enumerate(PLOT_ORDER):
        for mod, xoff in zip(hue_order, (-0.11, 0.11)):
            vals = long[(long["Cohort"] == coh) & (long["Model"] == mod)]["Attr"].to_numpy()
            inner_box(ax, i + xoff, vals, box_dark[mod])

    ax.set_xticks(range(len(PLOT_ORDER)))
    ax.set_xticklabels([DISPLAY[c] for c in PLOT_ORDER] if show_xticklabels else [])
    ax.set_xlabel("")
    ax.set_ylabel("SME site attribution (log $k_\\mathrm{O_3}$)")
    ax.set_ylim(-3, 8.5)
    ax.set_xlim(-0.5, len(PLOT_ORDER) - 0.5)

    handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles, legend_labels, frameon=False, loc="upper right", handlelength=1.2)
    for sp in ax.spines.values():
        sp.set_linewidth(0.8)
    ax.tick_params(length=3)
    ax.text(-0.075, 1.0, panel, transform=ax.transAxes, fontsize=12, fontweight="bold",
            va="top", ha="right")


CM = 1 / 2.54
fig, (axa, axb) = plt.subplots(2, 1, figsize=(19 * CM, 15.5 * CM), sharex=True)

long_a = build_long(PAIRS_A, [("Multi", "Attr_Mean_Multi"), ("Single", "Attr_Mean_Single")])
draw_panel(
    axa, long_a,
    hue_order=["Multi", "Single"],
    palette={"Multi": "#4C72B0", "Single": "#DD8452"},
    box_dark={"Multi": "#1A2E5A", "Single": "#5A2D0C"},
    legend_labels=["multi-modal", "single-modal"],
    panel="(a)", show_xticklabels=False,
)

long_b = build_long(PAIRS_B, [("Full", "Attr_Mean_Full"), ("Ablated", "Attr_Mean_Ablated")])
draw_panel(
    axb, long_b,
    hue_order=["Full", "Ablated"],
    palette={"Full": "#4C72B0", "Ablated": "#55A868"},
    box_dark={"Full": "#1A2E5A", "Ablated": "#1E4D2B"},
    legend_labels=["multi-modal (full)", "multi-modal (C=C count ablated)"],
    panel="(b)", show_xticklabels=True,
)

fig.subplots_adjust(left=0.085, right=0.985, top=0.985, bottom=0.085, hspace=0.08)
fig.savefig(OUT / "Figure4_SME_cohort_violin_ab.png", dpi=600, bbox_inches="tight")
fig.savefig(OUT / "Figure4_SME_cohort_violin_ab.pdf", bbox_inches="tight")
print("Saved: Figure4_SME_cohort_violin_ab.png / .pdf")
