"""
Figure 4 (JHM) - Multi-modal vs single-modal performance of three GNN architectures.

Same layout and styling as the original manuscript figure
(figures/Figure_Benchmark/Figure3_1_OOF_R2_benchmark.ipynb): two 8 cm x 8 cm
dot-and-whisker panels, (a) test R^2 and (b) test RMSE (log kO3 units), GINE / GAT / MPNN
on the x-axis, multi-modal (blue) and single-modal (orange) side by side. KANO is not
part of this re-analysis and is left out.

What changed from the original figure:
- 6 x 5 repeated parent-grouped CV on the 413-species dataset (30 outer folds).
- Marker = mean of the 30 fold-level test scores; error bar = SD over the 30 folds
  (was: pooled rank-weighted OOF ensemble with a bootstrap 95% CI).
- All six models share one template (conv -> conv -> mean|max pool [| 9 descriptors]
  -> MLP); only the convolution differs (GINEConv, GATv2Conv with 4 heads, edge-conditioned
  MPNN). Epoch budget by early stopping on the inner parent-grouped split (up to 3000
  epochs, patience 300; SWA 50), seeds 17 and 53 averaged.

Data: revisions/parent_grouped/JHM_rerun/architecture_comparison/early_stopping/summary/
    fold_metrics_30_es.csv   model, repeat, outer_fold, R2, RMSE, n_test
Output: figure4_architectures.png / .pdf and figure4_values.csv (this folder)
"""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "revisions").is_dir())
SUMMARY = (REPO / "revisions" / "parent_grouped" / "JHM_rerun" / "architecture_comparison"
           / "early_stopping" / "summary")
# JHM_TUNED=1: nested-tuned GINE / MPNN / GAT (nested_tuning/results/figure_data) plus KANO (upstream settings)
TUNED = os.environ.get("JHM_TUNED") == "1"
if TUNED:
    SUMMARY = REPO / "revisions/parent_grouped/JHM_rerun/nested_tuning/results/figure_data"
SFX = "_tuned" if TUNED else ""

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

for _p in ("/mnt/c/Windows/Fonts/arial.ttf", "/mnt/c/Windows/Fonts/arialbd.ttf",
           "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"):
    if os.path.exists(_p):
        fm.fontManager.addfont(_p)
plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"], "font.size": 10,
    "axes.labelsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
})

ARCH_ORDER = ["GINE", "GAT", "MPNN"] + (["KANO"] if TUNED else [])
MODALITIES = ["Multi", "Single"]
SUFFIX = {"Multi": "full", "Single": "graph"}
COLORS = {"Multi": "#4C72B0", "Single": "#DD8452"}
LABELS = {"Multi": "Multi-modal", "Single": "Single-modal"}
CM = 1 / 2.54

folds = pd.read_csv(SUMMARY / "fold_metrics_30_es.csv")
rows = []
for a in ARCH_ORDER:
    for mod in MODALITIES:
        f = folds[folds.model == f"{a}_{SUFFIX[mod]}"]
        assert len(f) == 30, (a, mod, len(f))
        rows.append(dict(architecture=a, modality=mod, folds=len(f),
                         R2_mean=f.R2.mean(), R2_sd=f.R2.std(ddof=1),
                         RMSE_mean=f.RMSE.mean(), RMSE_sd=f.RMSE.std(ddof=1)))
vals = pd.DataFrame(rows)
vals.round(4).to_csv(HERE / f"figure4_values{SFX}.csv", index=False)

x = np.arange(len(ARCH_ORDER))
dx = 0.16
offset = {"Multi": -dx, "Single": dx}


def draw(ax, metric, ylabel, ylim, legend=False):
    for mod in MODALITIES:
        v = vals[vals.modality == mod].set_index("architecture").loc[ARCH_ORDER]
        ax.errorbar(x + offset[mod], v[f"{metric}_mean"], yerr=v[f"{metric}_sd"],
                    fmt="o", color=COLORS[mod], label=LABELS[mod],
                    markersize=5, markeredgecolor="black", markeredgewidth=0.5,
                    elinewidth=1.0, capsize=2.5, capthick=1.0, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(ARCH_ORDER)
    ax.set_xlim(-0.5, len(ARCH_ORDER) - 0.5)
    ax.set_ylabel(ylabel)
    ax.set_ylim(*ylim)
    if legend:
        ax.legend(frameon=False, loc="upper right", handlelength=1.0, numpoints=1)
    for sp in ax.spines.values():
        sp.set_linewidth(0.8)
    ax.tick_params(length=3)


fig, (axA, axB) = plt.subplots(1, 2, figsize=(16 * CM, 8 * CM))
draw(axA, "R2", "Test $R^2$", (0.5, 0.9) if TUNED else (0.6, 0.9), legend=True)
draw(axB, "RMSE", "Test RMSE", (0.9, 1.75) if TUNED else (0.9, 1.6))
for ax, tag in ((axA, "(a)"), (axB, "(b)")):
    ax.text(-0.22, 1.02, tag, transform=ax.transAxes,
            fontsize=12, fontweight="bold", va="bottom", ha="left")
fig.tight_layout(pad=0.5)

fig.savefig(HERE / f"figure4_architectures{SFX}.png", dpi=600, bbox_inches="tight")
fig.savefig(HERE / f"figure4_architectures{SFX}.pdf", bbox_inches="tight")
print(vals.round(3).to_string(index=False))
print("Saved:", HERE / f"figure4_architectures{SFX}.png")
